"""The evaluation, as stages that run as separate jobs or one after another.

``render``    (GPU, one task per shard) renders the shard's galaxies in every
              scene and ring station and writes their noisy galaxy and PSF
              stamps and TRUTH rows, as HDF5;
``prepare``   (CPUs, one task per shard) makes the metacal products of those
              stamps, fits them with ngmix, and writes the shard's TRUTH, STAMP
              and NGMIX rows and the stamps ShearNet will be shown; the rendered
              stamps are deleted then, unless ``evaluation.keep_images``;
``predict``   (GPU, one task per shard) runs ShearNet on those stamps and
              nothing else, so the GPU never waits for CPU work;
``assemble``  joins every shard into the catalog.

:func:`evaluate` runs all four in one process. A shard is a contiguous range of
catalog rows in every scene and station, so a galaxy's observations, which
share its PSF fits, stay together, and both estimators measure the very same
stamps. Every shard file is written next to its name and renamed into place
when it is complete, so a file at its name is always whole: a stage skips the
shards already there, and rerunning it after an interruption repeats only the
rest.
"""
import contextlib
import hashlib
import io
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np

from ..artifacts import provenance
from ..artifacts.runs import atomic_write, write_json
from ..artifacts.recovery import Interrupted, StopRequest, exclusive, sync_directory
from ..io import catalog_schema as schema
from ..io.fits_catalog import CatalogWriter, _fill_value, numeric_hdu, key_value_hdu
from ..logging_utils import get_logger
from ..parallel import resolve_nproc
from .identity import digest, file_digest, implementation, observation_recipe
from .rendering import EvaluationRenderer, quarter_turns
from .shards import (images_path, predictions_path, rendered_path, shard_count, shard_rows,
                     tables_path)
from .measurements import stamp_observables
from .workers import Workers

logger = get_logger(__name__)

#: The catalog an evaluation directory ends with.
CATALOG = "merged.fits"


def plan(config):
    n = config.get("evaluation.nobj")
    scenes = config.get("evaluation.scenes")
    rotations = config.get("evaluation.rotations_deg")
    return {"objects": n, "scenes": [s["name"] for s in scenes],
            "rotations_deg": rotations, "records": n * len(scenes) * len(rotations),
            "shards": shard_count(config)}


def columns(config):
    """The per-record tables, by name, for the configured estimators."""
    outputs = config.get("model.output_keys")
    estimators = config.get("evaluation.estimators")
    tables = {"TRUTH": schema.TRUTH_COLUMNS + [
        schema.Column(f"label_{k}", "f8", description=f"training target {k}") for k in outputs],
        "STAMP": schema.STAMP_COLUMNS}
    if "shearnet" in estimators:
        tables["SHEARNET"] = schema.shearnet_columns(
            outputs, metacal=config.get("evaluation.metacal.shearnet"))
    if "ngmix" in estimators:
        tables["NGMIX"] = schema.ngmix_columns()
    return tables


def _variants(config):
    return ("original",) + (schema.METACAL_TYPES if config.get("evaluation.metacal.shearnet")
                            else ())


def render_identity(config, renderer):
    """What a rendered shard depends on: the observations, the code and the
    split into shards."""
    return {"observation": renderer.recipe, "implementation": implementation(),
            "shards": shard_count(config)}


def prepare_identity(config, renderer):
    """What a prepared shard depends on: the rendered stamps and the ngmix
    settings."""
    estimators = sorted(config.get("evaluation.estimators"))
    return {"render": render_identity(config, renderer), "estimators": estimators,
            "ngmix": config.get("evaluation.ngmix") if "ngmix" in estimators else None,
            "shearnet_metacal": config.get("evaluation.metacal.shearnet")}


def predict_identity(config, run, prepared):
    """What ShearNet's shard depends on: the prepared stamps and the model."""
    return {"prepare": prepared, "checkpoint": file_digest(run.best_params),
            "model": config.get("model"),
            "normalizers": [file_digest(p) for p in (run.label_normalizer,
                                                      run.image_normalizer) if p.exists()]}


def _signature(path):
    import h5py
    with h5py.File(path, "r") as f:
        return f.attrs["identity"]


def _check(path, signature):
    if _signature(path) != signature:
        raise ValueError(f"{path}: shard belongs to another evaluation (resume inputs, "
                         "implementation or model differ); move it aside to redo it")


def _patiently(call, *args, patience=600.0):
    """``call(*args)``, tried again while it fails with EAGAIN, for up to
    ``patience`` seconds."""
    deadline = time.monotonic() + patience
    delay = 0.5
    while True:
        try:
            return call(*args)
        except BlockingIOError:
            if time.monotonic() > deadline:
                raise
            if delay == 0.5:
                logger.warning("file system busy (EAGAIN); retrying for up to %.0f s", patience)
            time.sleep(delay)
            delay = min(2 * delay, 30.0)


class _PatientFile(io.FileIO):
    """A new file for h5py whose reads and writes wait out EAGAIN.

    Turing's /scratch (CephFS) fails the writes in flight with EAGAIN for up to
    half a minute at the top of every hour. HDF5 gives up on the first one, which
    loses the shard being written, so h5py writes through this file instead."""

    def __init__(self, path):
        super().__init__(path, "w+")

    def write(self, data):
        view = memoryview(data).cast("B")
        at, done = self.tell(), 0
        while done < len(view):
            done += _patiently(os.pwrite, self.fileno(), view[done:], at + done)
        self.seek(at + done)
        return done

    def readinto(self, buffer):
        at = self.tell()
        count = _patiently(os.preadv, self.fileno(), [memoryview(buffer).cast("B")], at)
        self.seek(at + count)
        return count


@contextlib.contextmanager
def _writing(path):
    """A new HDF5 file at ``path``, written through a :class:`_PatientFile`."""
    import h5py
    with _PatientFile(path) as raw, h5py.File(raw, "w") as handle:
        yield handle


def _publish(tmp, path):
    """Rename a finished HDF5 file into place, durably."""
    with open(tmp, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    sync_directory(path.parent)


def _write_tables(handle, tables, arrays):
    for name in tables:
        group = handle.create_group(name)
        for column in tables[name]:
            group.create_dataset(column.name, data=arrays[name][column.name])


def _read_tables(handle, names):
    return {name: {key: handle[name][key][...] for key in handle[name]} for name in names
            if name in handle}


# ----------------------------------------------------------------------
# render: the stamps, on the GPU
# ----------------------------------------------------------------------
def render(config, output, index, *, chunk_size=None, stop=None):
    """Render shard ``index`` on JAX's default device; returns its path."""
    import h5py
    import jax

    if not jax.config.jax_enable_x64:
        raise ValueError("evaluation requires JAX_ENABLE_X64=1")
    output = Path(output)
    renderer = EvaluationRenderer(config)
    signature = digest(render_identity(config, renderer))
    target = rendered_path(output, index)
    if target.exists():
        _check(target, signature)
        return target
    stop = stop or StopRequest()
    chunk_size = chunk_size or config.get("simulation.jax_batch_size")
    rows = shard_rows(config, index)
    first, m = int(rows[0]), len(rows)
    n, npix = renderer.nobj, renderer.cfg.npix
    scenes = config.get("evaluation.scenes")
    rotations = config.get("evaluation.rotations_deg")
    output_keys = tuple(config.get("model.output_keys"))
    nrec = m * len(scenes) * len(rotations)
    tables = {"TRUTH": columns(config)["TRUTH"]}
    truth = {c.name: np.full((nrec,) + c.shape, _fill_value(c), dtype=np.dtype(c.dtype))
             for c in tables["TRUTH"]}
    # each distinct PSF stamp once, and which one every observation has
    psf_stamps, distinct = [], {}
    psf_index = np.full(nrec, -1, np.int32)
    spent = {"render_seconds": 0.0}
    began = time.monotonic()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".writing")
    with _writing(tmp) as handle:
        galaxy = handle.create_dataset("galaxy", (nrec, npix, npix), "f4")
        for start in range(first, first + m, chunk_size):
            catalog_rows = np.arange(start, min(first + m, start + chunk_size))
            object_uids = [digest([renderer.random_identity, int(r)]) for r in catalog_rows]
            for s, scene in enumerate(scenes):
                for k, angle in enumerate(rotations):
                    stop.check()
                    tick = time.perf_counter()
                    block = renderer.render(scene["g1"], scene["g2"], angle, catalog_rows)
                    spent["render_seconds"] += time.perf_counter() - tick
                    base = (s * len(rotations) + k) * m + (start - first)
                    where = slice(base, base + len(catalog_rows))
                    galaxy[where] = block.galaxy
                    for j, stamp in enumerate(block.psf):
                        key = hashlib.sha256(np.ascontiguousarray(stamp)).digest()
                        if key not in distinct:
                            distinct[key] = len(psf_stamps)
                            psf_stamps.append(stamp)
                        psf_index[base + j] = distinct[key]
                    values = dict(
                        block.truth, record_id=(s * len(rotations) + k) * n + catalog_rows,
                        catalog_row=catalog_rows, scene_id=s, rotation_id=k,
                        rotation_deg=angle, object_uid=object_uids,
                        observation_uid=[digest([uid, scene["g1"], scene["g2"], angle])
                                         for uid in object_uids],
                        **{f"label_{name}": block.labels[:, c]
                           for c, name in enumerate(output_keys)})
                    for key, value in values.items():
                        truth[key][where] = value
        if observation_recipe(config, renderer.psf_files) != renderer.recipe:
            raise ValueError("evaluation inputs changed during the job")
        handle.create_dataset("psf", data=np.stack(psf_stamps))
        handle.create_dataset("psf_index", data=psf_index)
        _write_tables(handle, tables, {"TRUTH": truth})
        handle.attrs["identity"] = signature
        device = jax.devices()[0]
        handle.attrs["timing"] = _json({
            **spent, "device": device.platform, "device_kind": device.device_kind,
            "seconds": time.monotonic() - began})
    _publish(tmp, target)
    logger.info("rendered shard %d: %d observations of catalog rows %d-%d in %.0f s on the "
                "%s", index, nrec, first, first + m - 1, spent["render_seconds"],
                jax.devices()[0].platform)
    return target


# ----------------------------------------------------------------------
# prepare: everything the CPUs do
# ----------------------------------------------------------------------
def prepare(config, output, index, *, stop=None):
    """Metacal and fit the rendered shard ``index``; returns its tables path."""
    import h5py

    output = Path(output)
    renderer = EvaluationRenderer(config)
    signature = digest(prepare_identity(config, renderer))
    target = tables_path(output, index)
    if target.exists():
        _check(target, signature)
        return target
    source = rendered_path(output, index)
    if not source.exists():
        raise FileNotFoundError(f"{source}: shard {index} is not rendered")
    _check(source, digest(render_identity(config, renderer)))
    stop = stop or StopRequest()
    chunk_size = config.get("simulation.jax_batch_size")
    estimators = set(config.get("evaluation.estimators"))
    tables = {name: cols for name, cols in columns(config).items() if name != "SHEARNET"}
    rows = shard_rows(config, index)
    first, m = int(rows[0]), len(rows)
    n = renderer.nobj
    scenes = config.get("evaluation.scenes")
    rotations = config.get("evaluation.rotations_deg")
    variants = _variants(config) if "shearnet" in estimators else ()
    nrec = m * len(scenes) * len(rotations)
    arrays = {name: {c.name: np.full((nrec,) + c.shape, _fill_value(c), dtype=np.dtype(c.dtype))
                     for c in cols} for name, cols in tables.items()}
    filled = np.zeros(nrec, bool)
    workers = resolve_nproc(config.get("run_options.ncores"), n_tasks=m)
    settings = dict(scale=renderer.cfg.scale, step=config.get("evaluation.metacal.step"),
                    psf=config.get("evaluation.metacal.psf"), estimators=tuple(estimators),
                    psf_model=config.get("evaluation.ngmix.psf_model"),
                    gal_model=config.get("evaluation.ngmix.gal_model"))
    spent = {"psf_fits": 0, "psf_cpu_seconds": 0.0, "failures": 0}
    began = time.monotonic()

    def put(table, i, values):
        for key, value in values.items():
            arrays[table][key][i] = value

    def tasks(rendered):
        """One task per galaxy: every observation of it in the shard."""
        galaxy, psf_table = rendered["galaxy"], rendered["psf"][...]
        psf_index = rendered["psf_index"][...]
        truth = arrays["TRUTH"]
        for start in range(first, first + m, chunk_size):
            catalog_rows = np.arange(start, min(first + m, start + chunk_size))
            pending = {int(r): [] for r in catalog_rows}
            for block in range(len(scenes) * len(rotations)):
                stop.check()
                base = block * m + (start - first)
                where = slice(base, base + len(catalog_rows))
                stamps = galaxy[where]
                observations = renderer.observations(stamps, psf_table[psf_index[where]])
                keys = {c.name: truth[c.name][where] for c in schema.KEY_COLUMNS}
                put("STAMP", where, dict(keys, **stamp_observables(
                    stamps, config.get("simulation.noise_sigma"))))
                if "NGMIX" in arrays:
                    put("NGMIX", where, keys)
                for j, catalog_row in enumerate(catalog_rows):
                    pending[int(catalog_row)].append((int(keys["record_id"][j]),
                                                      keys["observation_uid"][j].decode(),
                                                      observations[j]))
            for catalog_row, observations in pending.items():
                object_uid = digest([renderer.random_identity, catalog_row])
                yield catalog_row, dict(settings, object_uid=object_uid,
                                        observations=observations)

    output.joinpath("prepare").mkdir(parents=True, exist_ok=True)
    images, images_open = None, contextlib.ExitStack()
    if variants:
        images_tmp = images_path(output, index).with_suffix(".writing")
        images = images_open.enter_context(_writing(images_tmp))
        npix = renderer.cfg.npix
        galaxy = images.create_dataset("galaxy", (nrec, len(variants), npix, npix), "f4",
                                       chunks=(1, len(variants), npix, npix))
        # each distinct PSF stamp once (a galaxy's 6), and which one every stamp uses
        psf_stamps, distinct = [], {}
        psf_index = np.full((nrec, len(variants)), -1, np.int32)
    try:
        with h5py.File(source, "r") as rendered, Workers(workers) as pool:
            for c in tables["TRUTH"]:
                arrays["TRUTH"][c.name][...] = rendered["TRUTH"][c.name][...]
            render_timing = rendered.attrs["timing"]
            for completed in pool.map(tasks(rendered), stop):
                if completed is None:
                    continue
                _, result = completed
                spent["psf_fits"] += result["psf_fits"]
                spent["psf_cpu_seconds"] += result["psf_seconds"]
                spent["failures"] += len(result["errors"])
                for record, message in result["errors"]:
                    logger.warning("record %d: flagged, %s", record, message)
                for record, measured in result["records"].items():
                    block, catalog_row = divmod(record, n)
                    i = block * m + (catalog_row - first)
                    put("STAMP", i, dict(measured["moments"],
                                         input_fingerprint=measured["input_fingerprint"],
                                         metacal_fingerprint=measured["metacal_fingerprint"]))
                    if "NGMIX" in arrays:
                        put("NGMIX", i, measured["values"])
                    if images is not None:
                        galaxy[i] = measured["galaxy"][:len(variants)]
                        for v, stamp in enumerate(measured["psf"][:len(variants)]):
                            key = hashlib.sha256(np.ascontiguousarray(stamp)).digest()
                            if key not in distinct:
                                distinct[key] = len(psf_stamps)
                                psf_stamps.append(stamp)
                            psf_index[i, v] = distinct[key]
                    filled[i] = True
        stop.check()
        if not filled.all():
            raise RuntimeError(f"shard {index} ended with missing observations")
        if images is not None:
            images.create_dataset("psf", data=np.stack(psf_stamps).astype(np.float32))
            images.create_dataset("psf_index", data=psf_index)
            images.attrs["identity"] = signature
            images_open.close()
            images = None
            _publish(images_tmp, images_path(output, index))
        tmp = target.with_suffix(".writing")
        with _writing(tmp) as handle:
            _write_tables(handle, tables, arrays)
            handle.attrs["identity"] = signature
            handle.attrs["first_row"] = first
            handle.attrs["rows"] = m
            handle.attrs["render_timing"] = render_timing
            handle.attrs["timing"] = _json({
                **spent, "workers": workers, "cpus": len(os.sched_getaffinity(0)),
                "cpu_model": _cpu_model(), "seconds": time.monotonic() - began})
        _publish(tmp, target)
    finally:
        images_open.close()
    if not config.get("evaluation.keep_images"):
        source.unlink()
    logger.info("prepared shard %d: %d observations of catalog rows %d-%d", index, nrec,
                first, first + m - 1)
    return target


def _json(value):
    """``value`` as JSON text, for an HDF5 attribute."""
    import json
    return json.dumps(value, sort_keys=True, default=str)


# ----------------------------------------------------------------------
# predict: ShearNet on the GPU, nothing else
# ----------------------------------------------------------------------
def predict(config, output, index, run, *, predictor=None, stop=None):
    """ShearNet's measurements of shard ``index``; returns their path.

    The stamps are read a block at a time in a second thread while the
    previous block is on the GPU. Unless ``evaluation.keep_images``, the
    shard's stamps are deleted once its measurements are saved.
    """
    import h5py
    import jax
    from .predictor import RunPredictor

    output = Path(output)
    stop = stop or StopRequest()
    prepared_path = tables_path(output, index)
    if not prepared_path.exists():
        raise FileNotFoundError(f"{prepared_path}: shard {index} is not prepared")
    run.require_completed()
    if file_digest(run.best_params) != run.read_manifest()["checkpoint"]["sha256"]:
        raise ValueError("model checkpoint differs from the training manifest")
    prepared = _signature(prepared_path)
    signature = digest(predict_identity(config, run, prepared))
    target = predictions_path(output, index)
    if target.exists():
        _check(target, signature)
        return target
    source = images_path(output, index)
    if not source.exists():
        raise FileNotFoundError(f"{source}: the stamps of shard {index} were deleted after an "
                                "earlier ShearNet measurement; prepare the shard again")
    began = time.monotonic()
    spent = {"compile_seconds": 0.0, "inference_seconds": 0.0, "images": 0}
    if predictor is None:
        predictor = RunPredictor(run, config)
    batch = config.get("evaluation.batch_size")
    output_keys = tuple(config.get("model.output_keys"))
    variants = _variants(config)
    with h5py.File(prepared_path, "r") as handle:
        keys = {c.name: handle["TRUTH"][c.name][...] for c in schema.KEY_COLUMNS}
    _check(source, prepared)
    with h5py.File(source, "r") as images:
        galaxy, psf_table = images["galaxy"], images["psf"][...]
        psf_index = images["psf_index"][...]
        nrec, npix = galaxy.shape[0], galaxy.shape[-1]
        tick = time.perf_counter()
        predictor.compile([1], batch, npix, npix)
        spent["compile_seconds"] = time.perf_counter() - tick
        # blocks of whole records, a few batches each
        block = max(1, (16 * batch) // len(variants))
        predictions = np.full((nrec, len(variants), len(output_keys)), np.nan)

        def read(start):
            stop_ = min(nrec, start + block)
            gal = galaxy[start:stop_].reshape(-1, npix, npix)
            psf = (psf_table[psf_index[start:stop_]].reshape(-1, npix, npix)
                   if predictor.uses_psf else None)
            return start, stop_, gal, psf

        reader = _Prefetch(read, range(0, nrec, block))
        kept = None
        for start, stop_, gal, psf in reader:
            stop.check()
            if kept is None:
                kept = (gal, psf)
            tick = time.perf_counter()
            values = predictor(gal, psf, batch)
            spent["inference_seconds"] += time.perf_counter() - tick
            spent["images"] += len(gal)
            predictions[start:stop_] = values.reshape(stop_ - start, len(variants), -1)
        benchmark = {}
        if index == 0 and config.get("evaluation.benchmark.stamps"):
            benchmark = _benchmark(predictor, kept, config.get("evaluation.benchmark.stamps"),
                                   npix, config.get("evaluation.benchmark.batch_sizes"))
    values = dict(keys)
    for j, variant in enumerate(variants):
        prediction = predictions[:, j]
        values[f"flags_{variant}"] = (~np.isfinite(prediction).all(axis=1)).astype(np.int32)
        if "g1" in output_keys:
            values[f"g_{variant}"] = prediction[:, [output_keys.index("g1"),
                                                    output_keys.index("g2")]]
        for c, key in enumerate(output_keys):
            if key not in ("g1", "g2"):
                values[f"{key}_{variant}"] = prediction[:, c]
    cols = columns(config)["SHEARNET"]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".writing")
    with _writing(tmp) as handle:
        _write_tables(handle, {"SHEARNET": cols}, {"SHEARNET": values})
        handle.attrs["identity"] = signature
        handle.attrs["timing"] = _json({
            **spent, **benchmark, "device": jax.devices()[0].platform,
            "device_kind": jax.devices()[0].device_kind, "cpu_model": _cpu_model(),
            "cpus": len(os.sched_getaffinity(0)), "seconds": time.monotonic() - began})
    _publish(tmp, target)
    if not config.get("evaluation.keep_images"):
        source.unlink()
    logger.info("ShearNet measured shard %d: %d images in %.0f s on the device", index,
                spent["images"], spent["inference_seconds"])
    return target


class _Prefetch:
    """``fn`` over ``items`` with the next result read in a background thread."""

    def __init__(self, fn, items):
        self.fn, self.items = fn, iter(items)

    def __iter__(self):
        result, error = {}, {}

        def work(item):
            try:
                result["value"] = self.fn(item)
            except BaseException as exc:  # re-raised in the caller's thread
                error["value"] = exc

        item = next(self.items, None)
        thread = None
        if item is not None:
            thread = threading.Thread(target=work, args=(item,), daemon=True)
            thread.start()
        while thread is not None:
            thread.join()
            if error:
                raise error.pop("value")
            value = result.pop("value")
            item = next(self.items, None)
            thread = None
            if item is not None:
                thread = threading.Thread(target=work, args=(item,), daemon=True)
                thread.start()
            yield value


def _benchmark(predictor, kept, stamps, npix, batch_sizes):
    """The network alone on ``stamps`` stamp pairs, for the TIMING table: this
    shard's first stamps, repeated if it has fewer, already on the device."""
    galaxy, psf = kept
    copies = -(-stamps // len(galaxy))
    galaxy = np.tile(galaxy, (copies, 1, 1))[:stamps]
    psf = None if psf is None else np.tile(psf, (copies, 1, 1))[:stamps]
    source = "this job's stamps" + (f", repeated {copies}x" if copies > 1 else "")
    seconds = predictor.benchmark(galaxy, psf if predictor.uses_psf else None, batch_sizes)
    if not seconds:
        raise RuntimeError(f"no benchmark batch size in {batch_sizes} fits {stamps} stamps "
                           "on the device")
    best = min(seconds, key=seconds.get)
    logger.info("ShearNet alone: %.3g ms per stamp at batch size %d (%s)",
                1e3 * seconds[best], best, source)
    return {"shearnet_benchmark_seconds_per_stamp": {str(k): v for k, v in seconds.items()},
            "shearnet_benchmark_best_seconds_per_stamp": seconds[best],
            "shearnet_benchmark_best_batch_size": best,
            "shearnet_benchmark_stamps": stamps,
            "shearnet_benchmark_input": source}


# ----------------------------------------------------------------------
# assemble: the catalog from every shard
# ----------------------------------------------------------------------
def assemble(config, output, run=None):
    """Join every shard into ``output/merged.fits``; returns its path."""
    import json

    import h5py

    output = Path(output)
    renderer = EvaluationRenderer(config)
    prepared = digest(prepare_identity(config, renderer))
    estimators = config.get("evaluation.estimators")
    count = shard_count(config)
    tables = columns(config)
    work = plan(config)
    checkpoint = None
    if "shearnet" in estimators:
        if run is None:
            raise ValueError("ShearNet measurements need the training run")
        checkpoint = file_digest(run.best_params)
    writer = CatalogWriter(output / ".assembly", tables, work["records"])
    render_timing, prepare_timing, predict_timing = [], [], []
    for index in range(count):
        path = tables_path(output, index)
        if not path.exists():
            raise FileNotFoundError(f"{path}: shard {index} is not prepared")
        _check(path, prepared)
        with h5py.File(path, "r") as handle:
            values = _read_tables(handle, [name for name in tables if name != "SHEARNET"])
            prepare_timing.append(json.loads(handle.attrs["timing"]))
            render_timing.append(json.loads(handle.attrs["render_timing"]))
        ids = values["TRUTH"]["record_id"]
        for name, table in values.items():
            writer.fill(name, ids, table)
        if "shearnet" in estimators:
            path = predictions_path(output, index)
            if not path.exists():
                raise FileNotFoundError(f"{path}: ShearNet has not measured shard {index}")
            _check(path, digest(predict_identity(config, run, prepared)))
            with h5py.File(path, "r") as handle:
                table = _read_tables(handle, ["SHEARNET"])["SHEARNET"]
                predict_timing.append(json.loads(handle.attrs["timing"]))
            if not np.array_equal(table["record_id"], ids):
                raise ValueError(f"shard {index}: ShearNet's records differ from the prepared")
            writer.fill("SHEARNET", ids, table)

    date_path = output / "created.txt"
    if not date_path.exists():
        atomic_write(date_path, time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()).encode())
    scenes = config.get("evaluation.scenes")
    rotations = work["rotations_deg"]
    identity = prepare_identity(config, renderer)
    header = {"SCHEMA": (schema.SCHEMA_NAME, "catalog layout"),
              "SCHEMAV": (schema.SCHEMA_VERSION, "catalog layout version"),
              "RUNNAME": (config.get("run_options.run_name"), "run"),
              "DATE": (date_path.read_text(), "evaluation created, UTC"),
              "BACKEND": (f"jax-galsim/{render_timing[0]['device']}",
                          "renderer and its device"),
              "PSFMODE": (config.get("simulation.psf.mode"), "PSF source"),
              "X64": (True, "rendering precision"),
              "ESTIMATR": (",".join(e for e in ("shearnet", "ngmix") if e in estimators),
                           "estimators"),
              "OBSSHA": (renderer.identity, ""),
              "IMPLSHA": (digest(identity["render"]["implementation"]), ""),
              "NOBJ": (work["objects"], "objects per scene and rotation"),
              "NRECORD": (work["records"], "complete observations"),
              "NSCENE": (len(scenes), "scenes"), "NROT": (len(rotations), "rotations"),
              "NSHARD": (count, "shards the evaluation ran in"),
              "MCALSTEP": (config.get("evaluation.metacal.step"), "one-sided shear"),
              "MCALPSF": (config.get("evaluation.metacal.psf"), "reconvolution PSF"),
              "TPSFDEF": ("superbit", "NGMIX Tpsf_<t> as superbit-lensing's ngmix_fit")}
    if checkpoint:
        header["CKPTSHA"] = (checkpoint, "")
        header["CKPTEPO"] = (run.read_manifest()["checkpoint"]["epoch"], "model epoch")
    timing = {
        "render.device": render_timing[0]["device"],
        "render.device_kind": render_timing[0]["device_kind"],
        "render.render_seconds": sum(t["render_seconds"] for t in render_timing),
        "render.task_seconds": [t["seconds"] for t in render_timing],
        "ngmix.cpu_model": prepare_timing[0]["cpu_model"],
        "ngmix.cpus": max(t["cpus"] for t in prepare_timing),
        "ngmix.workers": max(t["workers"] for t in prepare_timing),
        "ngmix.ngmix_psf_fits": sum(t["psf_fits"] for t in prepare_timing),
        "ngmix.ngmix_psf_cpu_seconds": sum(t["psf_cpu_seconds"] for t in prepare_timing),
        "ngmix.failures_raised": sum(t["failures"] for t in prepare_timing),
        "ngmix.prepare_task_seconds": [t["seconds"] for t in prepare_timing],
    }
    if predict_timing:
        first = predict_timing[0]
        timing.update({
            "shearnet.device": first["device"], "shearnet.device_kind": first["device_kind"],
            "shearnet.cpu_model": first["cpu_model"], "shearnet.cpus": first["cpus"],
            "shearnet.shearnet_inference_seconds": sum(t["inference_seconds"]
                                                       for t in predict_timing),
            "shearnet.shearnet_images": sum(t["images"] for t in predict_timing),
            "shearnet.shearnet_compile_seconds": sum(t["compile_seconds"]
                                                     for t in predict_timing),
            "shearnet.predict_task_seconds": [t["seconds"] for t in predict_timing],
            **{f"shearnet.{k}": v for k, v in first.items()
               if k.startswith("shearnet_benchmark_")}})
    timing["note"] = (
        "render.* is the render stage: the noisy stamps, drawn on its device, summed over "
        "shards. ngmix.* is the prepare stage: making the metacal products both estimators "
        "use, and the ngmix fits, summed over shards (cpus and workers are per task). ngmix fitted each distinct PSF stamp once per galaxy: ngmix_psf_fits "
        "fits took ngmix_psf_cpu_seconds, which the NGMIX *_psf_cpu_seconds columns sum to; "
        "*_psf_uncached_cpu_seconds estimate a refit everywhere. shearnet.* is the GPU "
        "stage: inference on the prepared stamps (compilation kept out), summed over shards; "
        "shearnet_benchmark_* time the network alone on stamps already on the device")
    extra = metadata(config, renderer, run, identity) + [key_value_hdu("TIMING", timing)]
    path = writer.write(output / CATALOG, header, extra)
    writer.cleanup()
    return path


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def metadata(config, renderer, run, identity):
    scenes = config.get("evaluation.scenes")
    rotations = config.get("evaluation.rotations_deg")
    blocks = len(scenes) * len(rotations)
    return [
        numeric_hdu("SCENES", {"scene_id": np.arange(len(scenes)),
                               "name": np.array([s["name"] for s in scenes]),
                               "g1": np.array([s["g1"] for s in scenes]),
                               "g2": np.array([s["g2"] for s in scenes])}),
        numeric_hdu("ROTATIONS", {
            "rotation_id": np.arange(len(rotations)),
            "rotation_deg": np.array(rotations),
            "noise_quarter_turns": np.array([quarter_turns(a) for a in rotations])}),
        numeric_hdu("BLOCKS", {"scene_id": np.repeat(np.arange(len(scenes)), len(rotations)),
                               "rotation_id": np.tile(np.arange(len(rotations)), len(scenes)),
                               "first_record": np.arange(blocks) * renderer.nobj,
                               "n_records": np.full(blocks, renderer.nobj)}),
        numeric_hdu("PSF_FILES", {"psf_file_id": np.arange(max(1, len(renderer.psf_files))),
                                  "path": np.array(renderer.psf_files or ["<ideal Gaussian>"])}),
        key_value_hdu("PROTOCOL", {
            "version": 3, "identity": identity,
            "row_order": "scene, rotation, catalog row",
            "pairing": "every scene and station of a galaxy shares its offset, PSF and noise "
                       "(the noise turned with the station by quarter turns) and its metacal "
                       "fixnoise field",
            "metacal": "ngmix.get_all_metacal, once per observation; ngmix fits and ShearNet "
                       "measures the same products",
            "psf_fits": "each distinct PSF stamp of a galaxy is fitted once, seeded from the "
                        "stamp, and that fit serves every observation that has it",
            "shards": "contiguous catalog-row ranges, each in every scene and station",
            "timing": "see the TIMING table"}),
        key_value_hdu("CONFIG", {"evaluation": config.to_yaml(),
                                "training": run.config_resolved.read_text() if run else ""}),
        key_value_hdu("PROVENANCE", {**provenance.collect(),
                                     "training_manifest": run.read_manifest() if run else None}),
    ]


# ----------------------------------------------------------------------
# all of it in one process
# ----------------------------------------------------------------------
def evaluate(config, output, *, run=None, resume=False, chunk_size=None, stop=None):
    """Every stage, in this process: the catalog at ``output/merged.fits``.

    An ``output`` that already holds shards is continued only with ``resume``.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if "shearnet" in config.get("evaluation.estimators") and run is None:
        raise ValueError("ShearNet evaluation requires the training run")
    with exclusive(output / ".writer.lock"), StopRequest() as signals:
        stop = stop or signals
        if not resume and any(output.glob("*/shard-*.h5")):
            raise FileExistsError(f"{output} already has shards; use --resume")
        status = output / "status.json"
        write_json(status, {"state": "running"})
        began = time.monotonic()
        try:
            count = shard_count(config)
            for index in range(count):
                if not tables_path(output, index).exists():
                    render(config, output, index, chunk_size=chunk_size, stop=stop)
                prepare(config, output, index, stop=stop)
            if "shearnet" in config.get("evaluation.estimators"):
                from .predictor import RunPredictor
                predictor = None
                for index in range(count):
                    if predictions_path(output, index).exists():
                        predict(config, output, index, run, stop=stop)
                        continue
                    predictor = predictor or RunPredictor(run, config)
                    predict(config, output, index, run, predictor=predictor, stop=stop)
            path = assemble(config, output, run)
        except BaseException as exc:
            write_json(status, {"state": "paused" if isinstance(exc, Interrupted) else "failed",
                                "error": str(exc)})
            raise
        write_json(status, {"state": "completed", "catalog": str(path),
                            "attempt_seconds": time.monotonic() - began})
        return path

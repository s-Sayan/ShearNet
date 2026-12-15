"""Staged evaluation: shards, identical measurements, and recovery after interruption."""
import json
import numpy as np
import pytest
from astropy.io import fits
from shearnet.config import Config
from shearnet.artifacts import RunDir
from shearnet.artifacts.recovery import Interrupted
from shearnet.training.service import train
from shearnet.evaluation import service
from shearnet.evaluation.service import evaluate
from shearnet.evaluation.shards import (images_path, predictions_path, rendered_path,
                                        tables_path)
from shearnet.evaluation.rendering import EvaluationRenderer
from shearnet.io.catalog_schema import METACAL_TYPES
from shearnet.evaluation.workers import perform
from shearnet.evaluation.identity import digest, fingerprint

TINY = {
    "schema_version": 1, "run_options": {"run_name": "tiny", "ncores": 1},
    "simulation": {"backend": "jax-galsim", "noise_sigma": 1., "stamp_size": 21,
                   "jax_fft_size": 64, "jax_batch_size": 2},
    "model": {"type": "mlp", "output_keys": ["g1", "g2"]},
    "training": {"nobj": 40, "epochs": 2, "batch_size": 8},
    "evaluation": {"seed": 7, "nobj": 2, "batch_size": 8, "shards": 2,
                   "benchmark": {"stamps": 64, "batch_sizes": [8, 32, 1000]},
                   "scenes": [{"name": "plus", "g1": .01, "g2": 0.},
                              {"name": "minus", "g1": -.01, "g2": 0.}],
                   "rotations_deg": [0., 90.]}}


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("staged")
    config = Config.from_dict(TINY)
    run = RunDir(root / "training")
    train(config, run)
    catalog = evaluate(config, root / "eval", run=run, chunk_size=2)
    return root, config, run, catalog


def _measurements(path):
    """Every per-record value of a catalog but the CPU timings."""
    with fits.open(path) as hdul:
        return {(table, name): np.array(hdul[table].data[name])
                for table in ("TRUTH", "STAMP", "SHEARNET", "NGMIX")
                for name in hdul[table].columns.names if not name.endswith("cpu_seconds")}


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=str(key))


def test_one_catalog_measures_both_estimators_on_the_same_stamps(experiment):
    _, _, _, catalog = experiment
    with fits.open(catalog) as c:
        assert c[0].header["SCHEMAV"] == 2 and c[0].header["NSHARD"] == 2
        assert c[0].header["ESTIMATR"] == "shearnet,ngmix"
        assert len(np.unique(c["TRUTH"].data["observation_uid"])) == 8
        uids = c["TRUTH"].data["object_uid"].reshape(4, 2)
        assert np.all(uids == uids[0])
        assert np.array_equal(c["TRUTH"].data["record_id"], np.arange(8))
        for table in ("STAMP", "SHEARNET", "NGMIX"):
            assert np.array_equal(c[table].data["observation_uid"],
                                  c["TRUTH"].data["observation_uid"])
        assert np.all(c["SHEARNET"].data["flags_original"] == 0)
        assert np.all(c["NGMIX"].data["flags_original"] == 0)


def test_shards_workers_and_chunks_do_not_change_measurements(experiment):
    root, config, run, catalog = experiment
    other = config.with_overrides({"run_options": {"ncores": 2},
                                   "evaluation": {"shards": 1}})
    again = evaluate(other, root / "one-shard", run=run, chunk_size=1)
    _assert_same(_measurements(catalog), _measurements(again))


def test_shearnet_measures_the_very_images_ngmix_fitted(experiment, tmp_path):
    """Each stored stamp's fingerprint is the one the prepare stage took of the
    image ngmix fitted: the original galaxy and PSF, which are the rendered
    stamps, and every metacal product."""
    _, config, run, _ = experiment
    kept = config.with_overrides({"evaluation": {"keep_images": True}})
    catalog = evaluate(kept, tmp_path, run=run)
    import h5py
    with fits.open(catalog) as c:
        stamp = c["STAMP"].data
        for index in range(2):
            with h5py.File(images_path(tmp_path, index), "r") as images:
                galaxy, psf = images["galaxy"][...], images["psf"][...]
                which = images["psf_index"][...]
            with h5py.File(tables_path(tmp_path, index), "r") as tables:
                ids = tables["TRUTH"]["record_id"][...]
            with h5py.File(rendered_path(tmp_path, index), "r") as rendered:
                np.testing.assert_array_equal(rendered["galaxy"][...], galaxy[:, 0])
                np.testing.assert_array_equal(rendered["psf"][...][rendered["psf_index"][...]],
                                              psf[which[:, 0]])
                np.testing.assert_array_equal(rendered["TRUTH"]["record_id"][...], ids)
            for i, record in enumerate(ids):
                np.testing.assert_allclose(fingerprint(galaxy[i, 0]),
                                           stamp["input_fingerprint"][record, 0], rtol=1e-6)
                np.testing.assert_allclose(fingerprint(psf[which[i, 0]]),
                                           stamp["input_fingerprint"][record, 1], rtol=1e-6)
                for v in range(1, 10):
                    expected = stamp["metacal_fingerprint"][record, v - 1]
                    np.testing.assert_allclose(fingerprint(galaxy[i, v]), expected[0],
                                               rtol=1e-5, atol=1e-4)
                    np.testing.assert_allclose(fingerprint(psf[which[i, v]]), expected[1],
                                               rtol=1e-5, atol=1e-6)
            # a galaxy's 10 PSF stamps are 6 distinct images, stored once each
            assert len(psf) == 6


def test_stamps_are_deleted_once_measured_unless_kept(experiment, tmp_path):
    _, config, run, _ = experiment
    evaluate(config, tmp_path, run=run)
    assert all(tables_path(tmp_path, i).exists() and predictions_path(tmp_path, i).exists()
               and not images_path(tmp_path, i).exists()
               and not rendered_path(tmp_path, i).exists() for i in range(2))
    predictions_path(tmp_path, 0).unlink()
    with pytest.raises(FileNotFoundError, match="prepare the shard again"):
        service.predict(config, tmp_path, 0, run)
    tables_path(tmp_path, 0).unlink()
    with pytest.raises(FileNotFoundError, match="not rendered"):
        service.prepare(config, tmp_path, 0)


def test_resume_repeats_only_unfinished_shards(experiment):
    root, config, run, catalog = experiment
    output = root / "interrupted"

    class StopAfterFirstShard:
        def check(self):
            if tables_path(output, 0).exists():
                raise Interrupted("test interruption")

    with pytest.raises(Interrupted):
        evaluate(config, output, run=run, stop=StopAfterFirstShard())
    assert json.loads((output / "status.json").read_text())["state"] == "paused"
    first = tables_path(output, 0).read_bytes()
    assert not tables_path(output, 1).exists()
    with pytest.raises(FileExistsError, match="--resume"):
        evaluate(config, output, run=run)
    resumed = evaluate(config, output, run=run, resume=True)
    assert tables_path(output, 0).read_bytes() == first
    _assert_same(_measurements(catalog), _measurements(resumed))


def test_resume_rejects_a_changed_seed(experiment):
    root, config, run, _ = experiment
    wrong = config.with_overrides({"evaluation": {"seed": 11}})
    with pytest.raises(ValueError, match="another evaluation"):
        evaluate(wrong, root / "eval", run=run, resume=True)


def test_the_catalog_says_what_the_work_cost(experiment):
    _, _, _, catalog = experiment
    with fits.open(catalog) as c:
        timing = {r["key"]: r["value"] for r in c["TIMING"].data}
        assert int(timing["shearnet.shearnet_images"]) == 8 * 10
        assert float(timing["shearnet.shearnet_compile_seconds"]) > 0
        assert float(timing["shearnet.shearnet_inference_seconds"]) > 0
        # the network alone, on the first shard's stamps already on the device; a
        # batch size larger than the stamps is skipped, the fastest is reported
        per_stamp = json.loads(timing["shearnet.shearnet_benchmark_seconds_per_stamp"])
        assert set(per_stamp) == {"8", "32"} and all(v > 0 for v in per_stamp.values())
        best = int(timing["shearnet.shearnet_benchmark_best_batch_size"])
        assert float(timing["shearnet.shearnet_benchmark_best_seconds_per_stamp"]) == min(
            per_stamp.values()) == per_stamp[str(best)]
        assert int(timing["shearnet.shearnet_benchmark_stamps"]) == 64
        assert timing["shearnet.shearnet_benchmark_input"].startswith("this job's stamps")
        for estimator in ("shearnet", "ngmix"):  # the hardware is named for both
            assert timing[f"{estimator}.cpu_model"] and int(timing[f"{estimator}.cpus"]) >= 1
        assert timing["shearnet.device_kind"]
        assert timing["render.device"] == "cpu" and timing["render.device_kind"]
        assert float(timing["render.render_seconds"]) > 0
        assert len(json.loads(timing["render.task_seconds"])) == 2
        assert c[0].header["BACKEND"] == "jax-galsim/cpu"
        assert c[0].header["TPSFDEF"] == "superbit"
        # two galaxies, six distinct PSF stamps each
        assert int(timing["ngmix.ngmix_psf_fits"]) == 12
        assert int(timing["ngmix.failures_raised"]) == 0
        table = c["NGMIX"].data
        assert np.all(table["metacal_psf_cpu_seconds"] < table["metacal_cpu_seconds"])
        assert np.all(table["metacal_image_cpu_seconds"] > 0)
        assert np.all(table["metacal_image_cpu_seconds"] + table["metacal_psf_cpu_seconds"]
                      < table["metacal_cpu_seconds"])
        assert np.all(table["metacal_psf_uncached_cpu_seconds"]
                      >= table["metacal_psf_cpu_seconds"])
        spent = table["fit_psf_cpu_seconds"].sum() + table["metacal_psf_cpu_seconds"].sum()
        np.testing.assert_allclose(spent, float(timing["ngmix.ngmix_psf_cpu_seconds"]),
                                   rtol=1e-6)


def test_shearnet_preparation_never_fits_em5(monkeypatch):
    import shearnet.methods.ngmix as methods
    config = Config.from_dict(TINY)
    renderer = EvaluationRenderer(config)
    block = renderer.render(.01, 0, indices=np.array([0]))
    observation = renderer.observations(block.galaxy, block.psf)[0]

    def forbidden(*args, **kwargs):
        pytest.fail("ShearNet preparation called a model fitter")

    monkeypatch.setattr(methods, "build_runners", forbidden)
    result = perform(_task([(0, digest("observation"), observation)], "shearnet"))
    assert result["psf_fits"] == 0
    images = result["records"][0]["galaxy"]
    assert images.shape == (10, 21, 21) and np.isfinite(images).all()


def _task(observations, estimator, object_uid=None):
    return dict(object_uid=object_uid or digest("object"), observations=observations,
                scale=.141, step=.01, psf="dilate", estimators=(estimator,),
                psf_model="em3", gal_model="gauss")


def _observations(config, scenes):
    renderer = EvaluationRenderer(config)
    out = []
    for i, (g1, angle) in enumerate(scenes):
        block = renderer.render(g1, 0, angle, indices=np.array([0]))
        out.append((i, digest(["observation", i]), renderer.observations(block.galaxy,
                                                                            block.psf)[0]))
    return out


def test_each_distinct_psf_is_fitted_once_per_galaxy():
    """The PSF is the same in every scene and station, and metacal makes only 6
    distinct PSF stamps from it, so 3 observations x 10 fits are 6 PSF fits."""
    observations = _observations(Config.from_dict(TINY), [(.01, 0.), (-.01, 0.), (.01, 90.)])
    result = perform(_task(observations, "ngmix"))
    assert result["psf_fits"] == 6 and not result["errors"]
    measured = [m["values"] for m in result["records"].values()]
    for values in measured:
        assert values["flags_original"] == 0 and values["flags_noshear"] == 0
        # the estimate counts every PSF fit where it is used, as a refit would
        assert values["metacal_psf_uncached_cpu_seconds"] > 0
    # the measured columns charge each PSF fit once, to the observation that ran it
    spent = sum(v["fit_psf_cpu_seconds"] + v["metacal_psf_cpu_seconds"] for v in measured)
    np.testing.assert_allclose(spent, result["psf_seconds"])
    assert measured[1]["metacal_psf_cpu_seconds"] == 0


def test_tpsf_is_the_adaptive_moment_trace_superbit_records():
    """noshear's is the original PSF's, every other variant's is its own PSF's --
    as superbit-lensing's ngmix_fit.py records it. Not the PSF model's own T,
    which for an EM mixture its wings inflate."""
    import ngmix
    from shearnet.evaluation.measurements import measure_psf

    observations = _observations(Config.from_dict(TINY), [(.01, 0.)])
    record = perform(_task(observations, "ngmix"))["records"][0]
    values = record["values"]
    assert values["Tpsf_original"] == record["moments"]["psf_T_admom"]
    assert values["Tpsf_noshear"] == values["Tpsf_original"]
    # the reconvolution PSF is the original deconvolved, dilated by 1 + 2 step
    assert 1.0 < values["Tpsf_1p"] / values["Tpsf_original"] < 1.1
    assert values["Tpsf_1m"] == values["Tpsf_2p"] == values["Tpsf_2m"] == values["Tpsf_1p"]
    reconvolved = ngmix.metacal.get_all_metacal(
        observations[0][2], step=.01, psf="dilate", types=["1p"],
        rng=np.random.RandomState(0))["1p"].psf.image
    expected = measure_psf(np.asarray([reconvolved]), .141, seed=0)["psf_T_admom"][0]
    np.testing.assert_allclose(values["Tpsf_1p"], expected, rtol=1e-4)  # admom tolerance


def test_a_shared_psf_fit_does_not_depend_on_which_observation_came_first():
    observations = _observations(Config.from_dict(TINY), [(.01, 0.), (-.01, 0.)])
    alone = perform(_task(observations[1:], "ngmix"))["records"][1]["values"]
    shared = perform(_task(observations, "ngmix"))["records"][1]["values"]
    for name, value in alone.items():
        if not name.endswith("cpu_seconds"):
            np.testing.assert_array_equal(value, shared[name], err_msg=name)


def _assert_all_flagged(result, message):
    from shearnet.evaluation.measurements import FLAG_MISSING

    values = result["records"][0]["values"]
    for variant in ("original",) + METACAL_TYPES:
        assert values[f"flags_{variant}"] == FLAG_MISSING, variant
        assert np.isnan(values[f"g_{variant}"]).all()
    assert len(result["errors"]) == 10
    assert all(message in error for _, error in result["errors"])


def test_a_failing_size_guess_is_a_flagged_row(monkeypatch):
    """Seeds are deterministic, so an error escaping a fit would recur on every
    resume: everything from building the runner on is inside the boundary."""
    import shearnet.methods.ngmix as methods

    def broken(runner, obs):
        raise np.linalg.LinAlgError("singular moments")

    monkeypatch.setattr(methods, "set_tguess", broken)
    observations = _observations(Config.from_dict(TINY), [(.01, 0.)])
    _assert_all_flagged(perform(_task(observations, "ngmix")), "LinAlgError: singular")


def test_a_psf_mixture_that_cannot_be_attached_is_a_flagged_row(monkeypatch):
    import shearnet.methods.ngmix as methods

    class Result(dict):
        def get_gmix(self):
            raise ValueError("bad mixture")

    class Runner:
        guesser = type("Guesser", (), {"T": None})()

        def go(self, obs):
            return Result(flags=0)

    monkeypatch.setattr(methods, "build_runners", lambda *a, **k: (Runner(), Runner()))
    observations = _observations(Config.from_dict(TINY), [(.01, 0.)])
    _assert_all_flagged(perform(_task(observations, "ngmix")), "ValueError: bad mixture")


def test_fingerprints_see_where_the_pixels_are():
    """Sums alone cannot tell an image from its rotation; the projections can."""
    image = _observations(Config.from_dict(TINY), [(.01, 0.)])[0][2].image
    base = fingerprint(image)
    scale = abs(base[0])
    assert np.all(np.abs(fingerprint(image * (1 + 1e-7)) - base) <= 1e-5 * scale)
    for moved in (np.rot90(image), np.fliplr(image), np.roll(image, 1, axis=0)):
        assert np.max(np.abs(fingerprint(moved) - base)) > 1e-3 * scale


def test_allocation_kill_preserves_finished_shards(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time
    config = Config.from_dict(TINY).with_overrides({"evaluation": {
        "nobj": 8, "shards": 4, "estimators": ["ngmix"], "metacal": {"shearnet": False}}})
    config_path = tmp_path / "config.yaml"
    config.save(config_path)
    output = tmp_path / "killed"
    args = [sys.executable, "-m", "shearnet.cli.evaluate", "--config", str(config_path),
            "--output", str(output), "--chunk-size", "1", "--quiet"]
    with (tmp_path / "eval.log").open("w") as log:
        process = subprocess.Popen(args, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 120
            while not tables_path(output, 0).exists():
                assert process.poll() is None, (tmp_path / "eval.log").read_text()
                if time.monotonic() >= deadline:
                    pytest.fail("evaluation did not finish a shard within 120 seconds")
                time.sleep(.05)
            os.killpg(process.pid, signal.SIGKILL)
            assert process.wait(timeout=10) == -signal.SIGKILL
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
    finished = {p.name: p.read_bytes() for p in (output / "prepare").glob("shard-*.h5")}
    assert finished
    result = subprocess.run(args + ["--resume"], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    for name, data in finished.items():
        assert (output / "prepare" / name).read_bytes() == data
    with fits.open(output / "merged.fits") as hdul:
        assert len(hdul["NGMIX"].data) == 32 and "SHEARNET" not in hdul
        assert np.array_equal(hdul["TRUTH"].data["record_id"], np.arange(32))


def test_shard_files_wait_out_a_busy_file_system(tmp_path, monkeypatch):
    """/scratch fails writes with EAGAIN for a while at the top of every hour;
    a shard file written through it must come out whole, not end the job."""
    import os
    import h5py

    real, calls = os.pwrite, {"n": 0}

    def busy(fd, data, offset):
        calls["n"] += 1
        if calls["n"] % 3 == 1:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        if calls["n"] % 3 == 2:  # a short write
            return real(fd, bytes(data)[: max(1, len(data) // 2)], offset)
        return real(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", busy)
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)
    stamps = np.random.default_rng(1).normal(size=(40, 10, 13, 13)).astype("f4")
    path = tmp_path / "shard.h5"
    with service._writing(path) as handle:
        galaxy = handle.create_dataset("galaxy", stamps.shape, "f4", chunks=(1, 10, 13, 13))
        for i in np.random.default_rng(2).permutation(len(stamps)):
            galaxy[i] = stamps[i]
        handle.attrs["identity"] = "x"
    assert calls["n"] > 30
    monkeypatch.undo()
    with h5py.File(path, "r") as handle:
        assert handle.attrs["identity"] == "x"
        np.testing.assert_array_equal(handle["galaxy"][...], stamps)

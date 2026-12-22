"""Submit, inspect, and resume the training/evaluation job graph.

    shearnet-pipeline submit CONFIG [--time 4-00:00:00] [--training DIR]   # login node
    shearnet-pipeline status CONFIG
    shearnet-pipeline resume CONFIG [--memory prepare=256G] [--cpus STAGE=N] [--time STAGE=T]
                                    [--gres STAGE=G] [--rerun STAGE]

``status`` and ``resume`` take the config you submitted (or its run directory,
or one generation directory) and use its newest generation. ``status`` says what
each stage is doing, why a stage stopped, and the command that continues it.
``resume`` keeps everything already done and resubmits the rest -- for an array
stage only its unfinished shards -- with any resources changed on the command
line. ``--rerun`` runs a finished stage again, setting its results aside.

``submit`` makes a new ``generation-*`` directory under the config's
``run_options.outdir`` and submits five jobs (see
:mod:`shearnet.evaluation.service` for what the evaluation stages do):

* ``train``     GPU; or, with ``--training DIR``, a completed training of the
                same configuration is copied in and nothing is trained;
* ``render``    a GPU array, one task per shard, right away;
* ``prepare``   a CPU array, task *i* starting when shard *i* is rendered
                (``aftercorr``);
* ``shearnet``  a GPU array, task *i* starting when training is done and shard
                *i* is prepared;
* ``merge``     the catalog, after the prepare and shearnet arrays.

Every job reads its data from files the stage before it wrote, so a GPU job
never waits for CPU work. ``--time`` is the limit of the training job; the other
stages have their own.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ..artifacts.recovery import Interrupted, exclusive
from ..artifacts.runs import RunDir, write_json
from ..config import Config
from ..config.schema import trained_model_mismatches
from ..evaluation.identity import file_digest

STAGES = ("train", "render", "prepare", "shearnet", "merge")
#: Stages submitted as Slurm arrays, one task per shard.
ARRAYS = ("render", "prepare", "shearnet")
#: ``{stage: {dependency: kind}}``: ``afterok`` waits for the whole job,
#: ``aftercorr`` for the array task with the same index.
DEPENDENCIES = {"train": {}, "render": {}, "prepare": {"render": "aftercorr"},
                "shearnet": {"train": "afterok", "prepare": "aftercorr"},
                "merge": {"prepare": "afterok", "shearnet": "afterok"}}
#: Per-stage requests; override any of them with ``--resources FILE`` (JSON).
#:
#: ``render`` draws the stamps on any GPU. ``prepare`` runs one metacal and
#: ngmix worker per core, ~0.5 GB each (a worker imports ShearNet, so JAX and
#: Flax come with it); it costs ~0.13 CPU-hours per 1000 observations (UT4: 4M
#: observations, ~500 CPU-hours), so 20 shards on 64 cores are ~25 min each.
#: ``shearnet`` only reads stamps and runs the network: any GPU and a few cores
#: to read the next block while the GPU works -- one A100 (``TIMING_GPU``, as on
#: NERSC Perlmutter) only in a run that times the network
#: (``evaluation.benchmark.stamps``). The merge reads one shard at a time into a memory-mapped
#: catalog.
DEFAULT_RESOURCES = {
    "train": {"cpus": 8, "memory": "128G", "gres": "gpu:1"},
    "render": {"cpus": 4, "memory": "32G", "gres": "gpu:1", "time": "04:00:00"},
    "prepare": {"cpus": 64, "memory": "64G", "time": "12:00:00"},
    "shearnet": {"cpus": 4, "memory": "32G", "gres": "gpu:1", "time": "04:00:00"},
    "merge": {"cpus": 1, "memory": "32G", "time": "02:00:00"},
}
#: The ShearNet stage's GPU in a run that times the network, for the comparison
#: with NERSC Perlmutter.
TIMING_GPU = "gpu:A100:1"
#: Resource settings a stage accepts; ``throttle`` caps an array's running tasks.
SETTINGS = {"cpus", "memory", "gres", "time", "partition", "throttle"}

#: Training's time limit when none is given and this is not a Slurm job.
DEFAULT_TIME = "4-00:00:00"


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, capture_output=True, **kwargs).stdout.strip()


def seconds(value):
    days, clock = value.split("-", 1) if "-" in value else (0, value)
    parts = list(map(int, clock.split(":")))
    if len(parts) == 1:
        return int(days) * 86400 + parts[0] * 60
    if len(parts) == 2:
        return int(days) * 86400 + parts[0] * 60 + parts[1]
    return int(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def job_limit(explicit=None):
    """``--time`` if given, else this Slurm job's own limit (``sbatch --time``)."""
    if explicit:
        seconds(explicit)  # reject a malformed limit before anything is submitted
        return explicit
    if os.environ.get("SLURM_JOB_ID"):
        info = command(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"], "-o"])
        fields = dict(field.split("=", 1) for field in info.split() if "=" in field)
        return fields["TimeLimit"]
    return DEFAULT_TIME


def max_time(partition):
    """A partition's MaxTime in seconds, as Slurm reports it (None if unlimited)."""
    info = command(["scontrol", "show", "partition", partition, "-o"])
    fields = dict(f.split("=", 1) for f in info.split() if "=" in f)
    maximum = fields.get("MaxTime", "UNLIMITED")
    return None if maximum == "UNLIMITED" else seconds(maximum)


def validate_resources(resources, ceiling):
    for stage, resource in resources.items():
        limit = resource.setdefault("time", ceiling)
        if "partition" not in resource:
            # short when the limit fits in it (its queue is separate and quicker)
            short = max_time("short")
            fits = short is None or seconds(limit) <= short
            resource["partition"] = "short" if fits else "long"
        if seconds(limit) > 7 * 86400 or resource["cpus"] < 1:
            raise ValueError(f"invalid resource request for {stage}")
        maximum = max_time(resource["partition"])
        if maximum is not None and seconds(limit) > maximum:
            raise ValueError(f"{stage}: {limit} exceeds {resource['partition']}'s "
                             f"MaxTime of {maximum // 3600} h")
        if stage in ("prepare", "merge") and resource.get("gres"):
            raise ValueError(f"{stage} must not request a GPU")
        if "throttle" in resource and (stage not in ARRAYS or int(resource["throttle"]) < 1):
            raise ValueError(f"{stage}: throttle is a positive cap on an array's tasks")


def shards(root):
    """The shard count of a generation's evaluation."""
    from ..evaluation.shards import shard_count
    return shard_count(Config.from_file(root / "config.yaml"))


def missing(root, stage):
    """Shard indices of an array stage without their finished file (a shard
    is rendered once it is prepared, as its rendered stamps are deleted then)."""
    from ..evaluation.shards import predictions_path, rendered_path, tables_path
    paths = {"render": (rendered_path, tables_path), "prepare": (tables_path,),
             "shearnet": (predictions_path,)}[stage]
    return [i for i in range(shards(root)) if not any(p(root, i).exists() for p in paths)]


def completed(root, stage):
    if stage == "merge":
        return (root / "merged.fits").is_file() and (root / "merge.completed").is_file()
    if stage in ARRAYS:
        return not missing(root, stage)
    status = root / "training" / "status.json"
    return status.exists() and json.loads(status.read_text()).get("state") == "completed"


def adopt_training(config, source, target):
    """Copy a completed training of this configuration into ``target`` (its
    simulation may differ where ``evaluation.allow_simulation_mismatch`` says)."""
    run = RunDir(source)
    run.require_completed()
    differs = trained_model_mismatches(Config.from_file(run.config_resolved), config)
    if differs:
        raise ValueError(f"{source}: {', '.join(differs)} differ from this configuration "
                         "(see evaluation.allow_simulation_mismatch)")
    shutil.copytree(run.root, target)


def submit(config_path, base=None, resources_file=None, overwrite=False, time_limit=None,
           training=None):
    from .train import check_inputs

    ceiling = job_limit(time_limit)  # a bad limit fails before anything is created
    config = Config.from_file(config_path)
    if (config.get("simulation.psf.mode") == "superbit"
            and not config.get("simulation.psf.psfex_file")):
        from ..core.dataset import PSF_DATA_DIR
        psfex = str(Path(PSF_DATA_DIR).resolve())
        config = config.with_overrides({"simulation": {"psf": {"psfex_file": psfex}}})
    check_inputs(config)
    if set(config.get("evaluation.estimators")) != {"shearnet", "ngmix"}:
        raise ValueError("the pipeline requires both estimators; use shearnet-eval for one")
    base = Path(base or config.get("run_options.outdir")).resolve()
    with exclusive(base.parent / ("." + base.name + ".submission.lock")):
        if base.exists() and any(base.iterdir()) and not overwrite:
            raise FileExistsError(f"{base} exists; resume its generation or use --overwrite "
                                  "for a new one")
        root = base / ("generation-" + uuid.uuid4().hex[:12])
        root.mkdir(parents=True)
        frozen = root / "code"
        frozen.mkdir()
        source = Path(__file__).resolve().parents[2]
        shutil.copytree(source / "shearnet", frozen / "shearnet",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        config = config.with_overrides({"run_options": {"outdir": str(root / "training"),
                                                       "ncores": None}})
        if training:
            adopt_training(config, Path(training).resolve(), root / "training")
        config.save(root / "config.yaml")
        resources = {name: dict(values) for name, values in DEFAULT_RESOURCES.items()}
        if config.get("evaluation.benchmark.stamps"):
            resources["shearnet"]["gres"] = TIMING_GPU
        if resources_file:
            custom = json.loads(Path(resources_file).read_text())
            if set(custom) - set(STAGES):
                raise ValueError("unknown stage in resource file")
            for name, values in custom.items():
                if set(values) - SETTINGS:
                    raise ValueError(f"unknown resource setting for {name}")
                resources[name].update(values)
        validate_resources(resources, ceiling)
        manifest = {"id": root.name, "resources": resources, "jobs": {}, "attempts": {},
                    "config_sha256": file_digest(root / "config.yaml"),
                    "account": os.environ.get("SLURM_JOB_ACCOUNT"),
                    "qos": os.environ.get("SLURM_JOB_QOS"),
                    "training": str(Path(training).resolve()) if training else None}
        write_json(root / "pipeline.json", manifest)
        (root / "logs").mkdir()
        resume(root)
        print(f"Pipeline: {root}\nResume: shearnet-pipeline resume {root}")
        return root


def write_stage_script(root):
    """The script every stage job runs. Rewritten on each resume, so an older
    generation picks up fixes to it; the code it runs stays the frozen copy."""
    frozen = root / "code"
    (root / "stage.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1\n"
        "export JAX_ENABLE_X64=1 MPLBACKEND=Agg\nunset JAX_PLATFORMS\n"
        'if [[ "$1" == prepare || "$1" == merge ]]; then\n'
        '    export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""\nfi\n'
        # every ShearNet task compiles the same network: later ones load it
        f"export JAX_COMPILATION_CACHE_DIR={shlex.quote(str(root / '.jax-cache'))}\n"
        # Slurm starts a job where it was submitted -- usually the repository,
        # whose shearnet/ would shadow the frozen copy on `python -m`'s path
        f"cd {shlex.quote(str(root))}\n"
        "export PYTHONSAFEPATH=1\n"
        f"export PYTHONPATH={shlex.quote(str(frozen))}\n"
        f"exec {shlex.quote(sys.executable)} -m shearnet.cli.pipeline stage "
        f'{shlex.quote(str(root))} "$1"\n')


def find_generation(target):
    """The generation directory ``target`` names: a generation itself, or the
    newest generation of a run directory or of the config that was submitted."""
    target = Path(target).expanduser().resolve()
    if (target / "pipeline.json").is_file():
        return target
    if target.is_file():
        base = Path(Config.from_file(target).get("run_options.outdir")).resolve()
    else:
        base = target
    generations = [g for g in base.glob("generation-*") if (g / "pipeline.json").is_file()]
    if not generations:
        raise FileNotFoundError(f"no submitted generation under {base}")
    return max(generations, key=lambda g: (g / "config.yaml").stat().st_mtime)


def change_resources(manifest, root, changes):
    """Apply ``{stage: {setting: value}}`` to the stages still to be submitted."""
    for stage, settings in changes.items():
        if completed(root, stage):
            raise ValueError(f"{stage} has completed; its resources cannot change")
        resource = manifest["resources"][stage]
        resource.update(settings)
        if "time" in settings and "partition" not in settings:
            resource.pop("partition", None)
        validate_resources({stage: resource}, resource["time"])


#: Stages that can be run again on their own. Training is never redone in
#: place; redoing a stage redoes the stages that read its files.
RERUNNABLE = ("render", "prepare", "shearnet", "merge")
DOWNSTREAM = {"render": ("prepare", "shearnet", "merge"), "prepare": ("shearnet", "merge"),
              "shearnet": ("merge",), "merge": ()}


def set_aside(root, stages):
    """Move the saved results of ``stages`` (and of the stages that read them)
    to ``*.replaced-<UTC time>`` so the next submission runs them from the
    start; nothing is deleted."""
    stages = set(stages)
    if stages - set(RERUNNABLE):
        raise ValueError(f"only {', '.join(RERUNNABLE)} can be rerun")
    for stage in list(stages):
        stages.update(DOWNSTREAM[stage])
    from ..evaluation.shards import images_path, rendered_path
    for stage, upstream, path, reader in (("shearnet", "prepare", images_path, "ShearNet"),
                                          ("prepare", "render", rendered_path, "prepare")):
        if stage in stages and upstream not in stages:
            gone = [i for i in range(shards(root)) if not path(root, i).exists()]
            if gone:
                raise ValueError(f"the stamps of {len(gone)} shards were deleted after "
                                 f"{reader} used them (evaluation.keep_images is off): rerun "
                                 f"{upstream} too")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for stage in sorted(stages):
        if stage == "merge":
            kept = root / f"merge.replaced-{stamp}"
            for name in ("merged.fits", "merge.completed"):
                if (root / name).exists():
                    kept.mkdir(exist_ok=True)
                    (root / name).rename(kept / name)
        elif stage == "prepare":
            kept = root / f"prepare.replaced-{stamp}"
            kept.mkdir()
            for path in (root / "prepare").glob("shard-*.h5"):
                path.rename(kept / path.name)
        elif (root / stage).exists():
            (root / stage).rename(root / f"{stage}.replaced-{stamp}")
    return stages


def _queued(manifest, stage):
    """``(job, [(task, state), ...])`` of a stage's queued jobs, or ``(None, [])``.

    An array shows as one line per running task plus one for its pending ones,
    all with the same job ID before the ``_``.
    """
    queued = command(["squeue", "--noheader", "--name", f"{manifest['id']}-{stage}",
                      "--format", "%i %T"])
    lines = [line.split() for line in queued.splitlines() if line.strip()]
    jobs = {line[0].split("_")[0] for line in lines}
    if len(jobs) > 1:
        raise RuntimeError(f"multiple active jobs for {stage}: {sorted(jobs)}")
    return (jobs.pop() if jobs else None), [(line[0], line[1]) for line in lines]


def _indices(numbers):
    """``[0, 1, 2, 5]`` as Slurm's ``0-2,5``."""
    numbers, runs = sorted(numbers), []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def resume(root, changes=None, rerun=()):
    root = find_generation(root)
    with exclusive(root / ".submission.lock"):
        manifest = json.loads((root / "pipeline.json").read_text())
        if file_digest(root / "config.yaml") != manifest["config_sha256"]:
            raise ValueError("pipeline configuration changed")
        if rerun:
            redo = set(rerun)
            for stage in rerun:
                redo.update(DOWNSTREAM[stage])
            for stage in redo:
                if _live_state(manifest, stage):
                    raise RuntimeError(f"{stage} is queued or running "
                                       f"({_live_state(manifest, stage)}); scancel it first "
                                       "to run it again")
            set_aside(root, rerun)
        if changes:
            for stage in changes:
                if _live_state(manifest, stage):
                    raise RuntimeError(f"{stage} is already queued or running "
                                       f"({_live_state(manifest, stage)}); scancel it first "
                                       "to change its resources")
            change_resources(manifest, root, changes)
            write_json(root / "pipeline.json", manifest)
        write_stage_script(root)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")}
        changed = set()
        for stage in STAGES:
            if completed(root, stage):
                continue
            previous = manifest["jobs"].get(stage)
            job, tasks = _queued(manifest, stage)
            if job:
                if not any(dep in changed for dep in DEPENDENCIES[stage]):
                    if previous != job:
                        changed.add(stage)
                    manifest["jobs"][stage] = job
                    write_json(root / "pipeline.json", manifest)
                    # Submission is held until the whole graph is recorded below.
                    continue
                if any(state != "PENDING" for _, state in tasks):
                    raise RuntimeError(f"cannot replace dependency of active {stage} job {job}")
                command(["scancel", job])
            r = manifest["resources"][stage]
            log = f"{stage}-%A_%a.out" if stage in ARRAYS else f"{stage}-%j.out"
            args = ["sbatch", "--parsable", "--hold", "--nodes=1", "--ntasks=1",
                    f"--job-name={manifest['id']}-{stage}", f"--partition={r['partition']}",
                    f"--cpus-per-task={r['cpus']}", f"--mem={r['memory']}", f"--time={r['time']}",
                    "--signal=B:USR1@300", "--open-mode=append",
                    f"--output={root}/logs/{log}"]
            if stage in ARRAYS:
                spec = _indices(missing(root, stage))
                if r.get("throttle"):
                    spec += f"%{int(r['throttle'])}"
                args.append(f"--array={spec}")
            if r.get("gres"):
                args.append(f"--gres={r['gres']}")
            else:
                args.append("--gres=none")
            for key in ("account", "qos"):
                if manifest.get(key):
                    args.append(f"--{key}={manifest[key]}")
            deps = [f"{kind}:{manifest['jobs'][d]}" for d, kind in DEPENDENCIES[stage].items()
                    if not completed(root, d)]
            if deps:
                args.append("--dependency=" + ",".join(deps))
            job = command(args + [str(root / "stage.sh"), stage], env=env).split(";")[0]
            if not job.isdigit():
                raise RuntimeError(f"unexpected sbatch job ID: {job}")
            manifest["jobs"][stage] = job
            manifest["attempts"][stage] = manifest["attempts"].get(stage, 0) + 1
            write_json(root / "pipeline.json", manifest)
            if previous != job:
                changed.add(stage)
        # Release only jobs still held by the user, including a recovered submission.
        for stage, job in manifest["jobs"].items():
            info = command(["squeue", "--noheader", "--name", f"{manifest['id']}-{stage}",
                            "--format", "%r"])
            if "JobHeldUser" in info.split():
                command(["scontrol", "release", job])
        print(f"Pipeline: {root}")
        for stage in STAGES:
            print(f"  {stage:9s}" + ("completed" if completed(root, stage)
                                     else f"job {manifest['jobs'][stage]}"))
        return root


#: What Slurm's final job states mean for a stage, and what to do about it.
ADVICE = {
    "OUT_OF_MEMORY": "ran out of memory at {memory}",
    "TIMEOUT": "hit its {time} time limit",
    "NODE_FAIL": "lost its node",
    "PREEMPTED": "was preempted",
    "CANCELLED": "was cancelled",
    "FAILED": "failed",
}


def _doubled(memory):
    number, unit = int(memory[:-1]), memory[-1]
    return f"{2 * number}{unit}"


def _final_states(job):
    """The final Slurm state of each task of ``job`` (one entry for a plain job)."""
    # sacct cuts columns at 10 characters ("OUT_OF_ME+") unless told not to
    lines = command(["sacct", "--noheader", "-X", "--jobs", job,
                     "--format", "JobID%30,State%40"]).splitlines()
    states = [line.split()[1] for line in lines if len(line.split()) >= 2]
    return states or ["UNKNOWN"]


def status(target):
    """Each stage's state, why it stopped, and the command that continues it."""
    root = find_generation(target)
    manifest = json.loads((root / "pipeline.json").read_text())
    print(f"Pipeline: {root}")
    stopped, flags = False, []
    for stage in STAGES:
        job = manifest["jobs"].get(stage)
        resource = manifest["resources"][stage]
        if completed(root, stage):
            line = "completed"
            if stage == "train" and manifest.get("training"):
                line += f" (copied from {manifest['training']})"
        else:
            line = _live_state(manifest, stage)
            if line is None:
                states = [s for s in _final_states(job) if s != "COMPLETED"] or ["COMPLETED"]
                why = "; ".join(sorted({ADVICE.get(s, "stopped ({state})").format(
                    state=s, **resource) for s in states}))
                line = f"stopped: job {job} {why}"
                record = root / "training" / "status.json"
                error = (json.loads(record.read_text()).get("error")
                         if stage == "train" and record.is_file() else None)
                if error:
                    line += f" ({error})"
                stopped = True
                if "OUT_OF_MEMORY" in states:
                    flags.append(f"--memory {stage}={_doubled(resource['memory'])}")
        if stage in ARRAYS and line != "completed":
            count = shards(root)
            line += f"; {count - len(missing(root, stage))}/{count} shards done"
        print(f"  {stage:9s}{line}")
        print(f"  {'':9s}{resource['cpus']} CPUs, {resource['memory']}, {resource['time']}"
              f"{', ' + resource['gres'] if resource.get('gres') else ''}; "
              f"logs {root / 'logs'}/{stage}-*.out")
    if stopped:
        print("\nTo continue, keeping everything already saved:\n"
              f"  shearnet-pipeline resume {root}{''.join(' ' + f for f in flags)}")
    return root


def _live_state(manifest, stage):
    """``'running (job N)'`` / ``'pending (job N, reason)'``, or None if not queued;
    for an array, how many of its tasks run and wait."""
    job, tasks = _queued(manifest, stage)
    if job is None:
        return None
    if stage in ARRAYS:
        running = sum(state == "RUNNING" for _, state in tasks)
        return f"array job {job}: {running} running" + (
            ", more pending" if any(state == "PENDING" for _, state in tasks) else "")
    reason = command(["squeue", "--noheader", "--name", f"{manifest['id']}-{stage}",
                      "--format", "%r"]).strip()
    state = tasks[0][1]
    detail = f", {reason}" if reason and reason != "None" else ""
    return f"{state.lower()} (job {job}{detail})"


def stage(root, name):
    from ..artifacts.recovery import StopRequest

    root = Path(root).resolve()
    manifest = json.loads((root / "pipeline.json").read_text())
    if file_digest(root / "config.yaml") != manifest["config_sha256"]:
        raise ValueError("pipeline configuration changed")
    config = Config.from_file(root / "config.yaml")
    if name in ("train", "render", "shearnet") and "gpu" in manifest["resources"][name].get("gres", ""):
        import jax
        if not any(device.platform == "gpu" for device in jax.devices()):
            raise RuntimeError("this stage requested a GPU, but JAX cannot use one; check the "
                               "CUDA installation")
    from ..evaluation import service
    if name == "train":
        from ..training.service import train
        train(config, RunDir(root / "training"), resume=True)
    elif name in ARRAYS:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        with StopRequest() as stop:
            if name == "render":
                service.render(config, root, index, stop=stop)
            elif name == "prepare":
                service.prepare(config, root, index, stop=stop)
            else:
                service.predict(config, root, index, RunDir(root / "training"), stop=stop)
    else:
        service.assemble(config, root, RunDir(root / "training"))
        from ..artifacts.runs import atomic_write
        atomic_write(root / "merge.completed", b"complete\n")


def _parse_changes(parser, args):
    changes = {}
    for setting in ("memory", "cpus", "time", "gres"):
        for item in getattr(args, setting):
            stage, _, value = item.partition("=")
            if stage not in STAGES or not value:
                parser.error(f"--{setting} takes STAGE=VALUE with STAGE one of "
                             f"{', '.join(STAGES)}; got {item!r}")
            changes.setdefault(stage, {})[setting] = int(value) if setting == "cpus" else value
    return changes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("submit")
    p.add_argument("config")
    p.add_argument("directory", nargs="?")
    p.add_argument("--resources")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--time", help="time limit of the training job (default: this Slurm "
                   f"job's own limit, or {DEFAULT_TIME} outside Slurm); the other stages "
                   "have their own")
    p.add_argument("--training", help="a completed training directory of this same "
                   "configuration (e.g. another generation's training/) to evaluate "
                   "instead of training again")
    where = "the submitted config, its run directory, or a generation directory"
    p = sub.add_parser("status", help="what each stage is doing")
    p.add_argument("target", help=where)
    p = sub.add_parser("resume", help="resubmit what is unfinished, keeping what is saved")
    p.add_argument("target", help=where)
    for setting, example in (("memory", "prepare=256G"), ("cpus", "prepare=32"),
                             ("time", "prepare=1-00:00:00"), ("gres", "shearnet=gpu:A100:1")):
        p.add_argument(f"--{setting}", action="append", default=[], metavar="STAGE=VALUE",
                       help=f"change a stage's {setting} before resubmitting, e.g. {example}")
    p.add_argument("--rerun", action="append", default=[], choices=RERUNNABLE,
                   help="run a finished stage again, setting its results aside (with the "
                        "stages that read them); training is kept")
    p = sub.add_parser("stage", help=argparse.SUPPRESS)
    p.add_argument("directory")
    p.add_argument("stage", choices=STAGES)
    args = parser.parse_args(argv)
    try:
        if args.action == "submit":
            flags = shlex.split(os.environ.get("SHEARNET_TRAIN_ARGS", ""))
            if any(flag != "--overwrite" for flag in flags):
                parser.error("SHEARNET_TRAIN_ARGS accepts only --overwrite; configure training "
                             "in YAML")
            if os.environ.get("SHEARNET_EVAL_ARGS"):
                parser.error("set evaluation options in the configuration")
            submit(args.config, args.directory, args.resources,
                   args.overwrite or "--overwrite" in flags, args.time, args.training)
        elif args.action == "resume":
            resume(args.target, _parse_changes(parser, args), args.rerun)
        elif args.action == "stage":
            stage(args.directory, args.stage)
        else:
            status(args.target)
    except Interrupted as exc:
        print(exc, file=sys.stderr)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

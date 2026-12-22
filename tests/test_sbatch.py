"""The dispatcher allocates no GPU and submits recoverable dependencies."""
import json
from pathlib import Path
import pytest
from shearnet.cli import pipeline


class Slurm:
    def __init__(self):
        self.jobs = {}
        self.submissions = []
        self.next_id = 100
        self.fail_once = False
        self.final = {}  # job -> sacct State once it has left the queue

    def __call__(self, args, **kwargs):
        if args[:3] == ["scontrol", "show", "partition"]:
            # Turing's limits
            return "MaxTime=1-00:00:00" if args[3] == "short" else "MaxTime=7-00:00:00"
        if args[:3] == ["scontrol", "show", "job"]:
            return "TimeLimit=4-00:00:00"
        if args[0] == "squeue":
            name = args[args.index("--name") + 1]
            jobs = [(job, value) for job, value in self.jobs.items() if value["name"] == name]
            if args[-1] == "%r":
                return "\n".join(value["reason"] for _, value in jobs)
            return "\n".join(f"{job} {value['state']}" for job, value in jobs)
        if args[0] == "sbatch":
            job = str(self.next_id)
            self.next_id += 1
            name = next(a.split("=", 1)[1] for a in args if a.startswith("--job-name="))
            self.jobs[job] = {"name": name, "state": "PENDING", "reason": "JobHeldUser"}
            self.submissions.append(args)
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("connection lost after sbatch accepted job")
            return job
        if args[:2] == ["scontrol", "release"]:
            self.jobs[args[2]]["reason"] = "Resources"
            return ""
        if args[0] == "sacct":
            assert args[-1].endswith("State%40"), "sacct truncates State to 10 characters"
            job = args[args.index("--jobs") + 1]
            return f"{job} {self.final.get(job, 'COMPLETED')}"
        if args[0] == "scancel":
            del self.jobs[args[1]]
            return ""
        raise AssertionError(args)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    slurm = Slurm()
    monkeypatch.setattr(pipeline, "command", slurm)
    monkeypatch.setenv("SLURM_JOB_ID", "99")
    config = tmp_path / "config.yaml"
    config.write_text("run_options: {run_name: tiny}\nsimulation: {backend: jax-galsim}\n")
    return slurm, config, tmp_path / "runs"


def test_split_graph_and_cpu_resource_isolation(experiment):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    calls = {args[-1]: args for args in slurm.submissions}
    # prepare task i waits for shard i to be rendered; ShearNet task i for
    # training and for shard i to be prepared, nothing else
    assert f"--dependency=aftercorr:{jobs['render']}" in calls["prepare"]
    assert (f"--dependency=afterok:{jobs['train']},aftercorr:{jobs['prepare']}"
            in calls["shearnet"])
    assert (f"--dependency=afterok:{jobs['prepare']},afterok:{jobs['shearnet']}"
            in calls["merge"])
    for name in ("train", "render"):
        assert not any(a.startswith("--dependency") for a in calls[name])
    # one task per shard (evaluation.shards defaults to 20)
    for name in ("render", "prepare", "shearnet"):
        assert "--array=0-19" in calls[name]
        assert f"--output={root}/logs/{name}-%A_%a.out" in calls[name]
    for name in ("prepare", "merge"):
        assert "--gres=none" in calls[name]
    assert "--gres=gpu:1" in calls["train"] and "--gres=gpu:1" in calls["render"]
    # the GPU stage only reads stamps and runs the network, on any GPU
    assert "--gres=gpu:1" in calls["shearnet"]
    assert "--cpus-per-task=4" in calls["shearnet"] and "--mem=32G" in calls["shearnet"]
    assert "--cpus-per-task=64" in calls["prepare"] and "--mem=64G" in calls["prepare"]
    assert "--time=12:00:00" in calls["prepare"] and "--partition=short" in calls["prepare"]
    assert all(j["reason"] != "JobHeldUser" for j in slurm.jobs.values())
    assert (root / "code/shearnet/evaluation/service.py").is_file()
    script = Path(__file__).parents[1] / "scripts/shearnet.sbatch"
    assert "#SBATCH --gres=gpu" not in script.read_text()


def test_only_a_run_that_times_the_network_asks_for_an_a100(experiment):
    slurm, config, base = experiment
    config.write_text("run_options: {run_name: tiny}\nsimulation: {backend: jax-galsim}\n"
                      "evaluation: {benchmark: {stamps: 64}}\n")
    root = pipeline.submit(config, base)
    calls = {args[-1]: args for args in slurm.submissions}
    assert f"--gres={pipeline.TIMING_GPU}" in calls["shearnet"]
    assert "--gres=gpu:1" in calls["render"] and "--gres=gpu:1" in calls["train"]
    manifest = json.loads((root / "pipeline.json").read_text())
    assert manifest["resources"]["shearnet"]["gres"] == pipeline.TIMING_GPU

def test_partial_submission_is_adopted_without_duplicate_jobs(experiment):
    slurm, config, base = experiment
    slurm.fail_once = True
    with pytest.raises(RuntimeError, match="connection lost"):
        pipeline.submit(config, base)
    root = next(base.glob("generation-*"))
    pipeline.resume(root)
    assert len(slurm.submissions) == 5
    assert all(j["reason"] != "JobHeldUser" for j in slurm.jobs.values())


def test_resume_repairs_failed_dependencies(experiment):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    old = json.loads((root / "pipeline.json").read_text())["jobs"]
    del slurm.jobs[old["train"]]
    pipeline.resume(root)
    new = json.loads((root / "pipeline.json").read_text())["jobs"]
    assert new["train"] != old["train"]
    assert new["shearnet"] != old["shearnet"]
    assert new["merge"] != old["merge"]
    assert new["render"] == old["render"] and new["prepare"] == old["prepare"]


def test_overwrite_creates_a_generation_without_removing_results(experiment):
    slurm, config, base = experiment
    old = pipeline.submit(config, base)
    marker = old / "keep-me"
    marker.write_text("results")
    new = pipeline.submit(config, base, overwrite=True)
    assert new != old and marker.read_text() == "results"


def test_default_psf_path_is_resolved_before_freezing_the_package(experiment, monkeypatch,
                                                                  tmp_path):
    import shearnet.core.dataset as dataset
    slurm, config, base = experiment
    psfs = tmp_path / "psfs"
    psfs.mkdir()
    monkeypatch.setattr(dataset, "PSF_DATA_DIR", str(psfs))
    config.write_text("run_options: {run_name: tiny}\n"
                      "simulation: {backend: jax-galsim, psf: {mode: superbit}}\n")
    root = pipeline.submit(config, base)
    from shearnet.config import Config
    frozen = Config.from_file(root / "config.yaml")
    assert frozen.get("simulation.psf.psfex_file") == str(psfs)


def test_gpu_stage_refuses_a_cpu_only_jax_installation(experiment, monkeypatch):
    import jax
    from types import SimpleNamespace
    _, config, base = experiment
    root = pipeline.submit(config, base)
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="cpu")])
    for stage in ("train", "render", "shearnet"):
        with pytest.raises(RuntimeError, match="requested a GPU"):
            pipeline.stage(root, stage)
    assert not (root / "training").exists() and not (root / "render").exists()


def test_submit_from_the_login_node_takes_its_time_limit(experiment, monkeypatch):
    """Run with bash instead of sbatch, the dispatcher never waits in a queue."""
    slurm, config, base = experiment
    monkeypatch.delenv("SLURM_JOB_ID")
    pipeline.submit(config, base, time_limit="3-00:00:00")
    calls = {args[-1]: args for args in slurm.submissions}
    assert "--time=3-00:00:00" in calls["train"] and "--partition=long" in calls["train"]
    # the other stages keep their own limits
    assert "--time=12:00:00" in calls["prepare"] and "--partition=short" in calls["prepare"]
    assert "--time=04:00:00" in calls["render"] and "--time=04:00:00" in calls["shearnet"]
    assert "--time=02:00:00" in calls["merge"]
    with pytest.raises(ValueError):
        pipeline.submit(config, base / "other", time_limit="soon")
    assert not (base / "other").exists()


def test_stages_run_the_frozen_code_not_the_repository(experiment, monkeypatch):
    """A stage must import the generation's copy of ShearNet even when the job
    starts in the repository, or resuming after a git pull mixes two versions."""
    import os
    import subprocess

    _, config, base = experiment
    root = pipeline.submit(config, base)
    frozen = root / "code/shearnet/cli/pipeline.py"
    frozen.write_text("import os, sys\nif os.environ.get('SHEARNET_PROBE'):\n"
                      "    print(__file__)\n    sys.exit(0)\n" + frozen.read_text())
    repository = Path(__file__).parents[1]
    env = dict(os.environ, SHEARNET_PROBE="1")
    env.pop("SLURM_JOB_ID", None)
    result = subprocess.run(["bash", str(root / "stage.sh"), "merge"], cwd=repository,
                            env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(frozen)


def _finish(slurm, root, stage, state):
    """Take a stage's job out of the queue with a final Slurm state."""
    job = json.loads((root / "pipeline.json").read_text())["jobs"][stage]
    del slurm.jobs[job]
    slurm.final[job] = state
    return job


def test_status_explains_an_oom_and_resume_raises_the_memory(experiment, capsys):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    for job in slurm.jobs.values():
        job["state"] = "RUNNING"
    killed = _finish(slurm, root, "prepare", "OUT_OF_MEMORY")
    capsys.readouterr()
    pipeline.status(base)
    shown = capsys.readouterr().out
    assert f"stopped: job {killed} ran out of memory at 64G; 0/20 shards done" in shown
    assert f"shearnet-pipeline resume {root} --memory prepare=128G" in shown

    # the stages after it wait on the dead job, so they are replaced along with it
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    for stage in ("shearnet", "merge"):
        slurm.jobs[jobs[stage]]["state"] = "PENDING"
    before = len(slurm.submissions)
    assert pipeline.main(["resume", str(base), "--memory", "prepare=256G"]) == 0
    calls = {args[-1]: args for args in slurm.submissions[before:]}
    assert set(calls) == {"prepare", "shearnet", "merge"}
    assert "--mem=256G" in calls["prepare"]
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    assert (f"--dependency=afterok:{jobs['prepare']},afterok:{jobs['shearnet']}"
            in calls["merge"])


def test_resume_and_status_find_the_newest_generation_from_the_config(experiment, capsys):
    slurm, config, base = experiment
    config.write_text(f"run_options: {{run_name: tiny, outdir: {base}}}\n"
                      "simulation: {backend: jax-galsim}\n")
    first = pipeline.submit(config)
    newest = pipeline.submit(config, overwrite=True)
    assert pipeline.find_generation(config) == newest
    assert pipeline.find_generation(base) == newest
    assert pipeline.find_generation(first) == first
    pipeline.status(config)
    assert f"Pipeline: {newest}" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="no submitted generation"):
        pipeline.find_generation(base / "nothing-here")


def test_resume_refreshes_the_stage_script(experiment):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    (root / "stage.sh").write_text("#!/bin/bash\nexec python -m shearnet.cli.pipeline stage\n")
    pipeline.resume(root)
    assert f"cd {root}" in (root / "stage.sh").read_text()


def test_resources_of_a_queued_stage_are_not_changed_behind_its_back(experiment):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    with pytest.raises(RuntimeError, match="scancel it first"):
        pipeline.resume(root, {"prepare": {"memory": "96G"}})
    resources = json.loads((root / "pipeline.json").read_text())["resources"]
    assert resources["prepare"]["memory"] == "64G"


def test_the_partition_follows_slurms_own_limits(experiment):
    """short is a day on Turing: a longer limit goes to long, and asking short
    for more than it allows is refused before anything is submitted."""
    slurm, config, base = experiment
    root = pipeline.submit(config, base, time_limit="1-12:00:00")
    calls = {args[-1]: args for args in slurm.submissions}
    assert "--partition=long" in calls["train"] and "--partition=short" in calls["merge"]

    def unqueue(stage):
        for job in [j for j, v in slurm.jobs.items() if v["name"].endswith(f"-{stage}")]:
            del slurm.jobs[job]

    unqueue("train")
    unqueue("shearnet")
    pipeline.resume(root, {"train": {"time": "20:00:00"}})
    train = [args for args in slurm.submissions if args[-1] == "train"][-1]
    assert "--time=20:00:00" in train and "--partition=short" in train
    unqueue("shearnet")
    before = json.loads((root / "pipeline.json").read_text())["resources"]
    with pytest.raises(ValueError, match="exceeds short's MaxTime of 24 h"):
        pipeline.resume(root, {"shearnet": {"time": "2-00:00:00", "partition": "short"}})
    assert json.loads((root / "pipeline.json").read_text())["resources"] == before


def _complete(slurm, root, stage, images=True):
    """Mark a stage finished on disk and take its job out of the queue; without
    ``images``, the stamps were deleted after the next stage used them."""
    from shearnet.evaluation.shards import (images_path, predictions_path, rendered_path,
                                            tables_path)
    if stage == "merge":
        (root / "merged.fits").write_text("old merge")
        (root / "merge.completed").write_text("complete\n")
    elif stage == "train":
        (root / "training").mkdir(exist_ok=True)
        (root / "training/status.json").write_text(json.dumps({"state": "completed"}))
    else:
        for index in range(20):
            files = {"render": [rendered_path(root, index)] if images else [],
                     "prepare": [tables_path(root, index)]
                     + ([images_path(root, index)] if images else []),
                     "shearnet": [predictions_path(root, index)]}[stage]
            for path in files:
                path.parent.mkdir(exist_ok=True)
                path.write_text(stage)
    _finish(slurm, root, stage, "COMPLETED")


def test_rerun_measures_again_on_new_hardware_and_keeps_the_rest(experiment):
    """Timing ShearNet on other hardware needs only its GPU stage (and the merge
    that reads it) run again: the model and the prepared shards are kept."""
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    for stage in pipeline.STAGES:
        _complete(slurm, root, stage)
    before = len(slurm.submissions)
    assert pipeline.main(["resume", str(base), "--rerun", "shearnet",
                          "--gres", "shearnet=gpu:H100:1"]) == 0
    calls = {args[-1]: args for args in slurm.submissions[before:]}
    assert set(calls) == {"shearnet", "merge"}      # no retraining, no re-preparing
    assert "--gres=gpu:H100:1" in calls["shearnet"] and "--array=0-19" in calls["shearnet"]
    assert not any(a.startswith("--dependency") for a in calls["shearnet"])
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    assert f"--dependency=afterok:{jobs['shearnet']}" in calls["merge"]
    kept = list(root.glob("shearnet.replaced-*"))
    assert len(kept) == 1 and len(list(kept[0].glob("shard-*.h5"))) == 20
    assert (next(root.glob("merge.replaced-*")) / "merged.fits").read_text() == "old merge"
    assert not (root / "merged.fits").exists()
    assert (root / "training/status.json").is_file()
    assert len(list((root / "prepare").glob("shard-*.h5"))) == 20
    # rendering is kept too, so preparing could also run again on its own
    before = len(slurm.submissions)
    _finish(slurm, root, "shearnet", "COMPLETED")
    _finish(slurm, root, "merge", "COMPLETED")
    pipeline.resume(root, rerun=["prepare"])
    calls = {args[-1]: args for args in slurm.submissions[before:]}
    assert set(calls) == {"prepare", "shearnet", "merge"}
    assert not any(a.startswith("--dependency") for a in calls["prepare"])


def test_rerunning_render_redoes_everything_that_reads_it(experiment):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    for stage in pipeline.STAGES:
        _complete(slurm, root, stage, images=False)
    assert pipeline.completed(root, "render")  # its stamps are gone once prepared
    # the stamps were deleted once used: a stage cannot run again without its source
    with pytest.raises(ValueError, match="rerun prepare too"):
        pipeline.resume(root, rerun=["shearnet"])
    with pytest.raises(ValueError, match="rerun render too"):
        pipeline.resume(root, rerun=["prepare"])
    before = len(slurm.submissions)
    pipeline.resume(root, rerun=["render"])
    calls = {args[-1]: args for args in slurm.submissions[before:]}
    assert set(calls) == {"render", "prepare", "shearnet", "merge"}
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    assert f"--dependency=aftercorr:{jobs['render']}" in calls["prepare"]
    assert f"--dependency=aftercorr:{jobs['prepare']}" in calls["shearnet"]
    assert len(list(next(root.glob("prepare.replaced-*")).glob("shard-*.h5"))) == 20


def test_resume_submits_only_the_unfinished_shards(experiment):
    from shearnet.evaluation.shards import tables_path
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    _complete(slurm, root, "render")
    for index in (0, 1, 2, 5, 19):
        tables_path(root, index).parent.mkdir(exist_ok=True)
        tables_path(root, index).write_text("done")
    _finish(slurm, root, "prepare", "TIMEOUT")
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    for stage in ("shearnet", "merge"):
        slurm.jobs[jobs[stage]]["state"] = "PENDING"
    before = len(slurm.submissions)
    pipeline.resume(root, {"prepare": {"time": "20:00:00"}})
    calls = {args[-1]: args for args in slurm.submissions[before:]}
    assert "--array=3-4,6-18" in calls["prepare"]
    assert "--time=20:00:00" in calls["prepare"]
    assert not any(a.startswith("--dependency") for a in calls["prepare"])
    # ShearNet still runs every shard, each after its own
    assert "--array=0-19" in calls["shearnet"]


def test_a_completed_training_is_copied_instead_of_trained_again(experiment, tmp_path):
    from shearnet.config import Config
    slurm, config, base = experiment
    training = tmp_path / "trained"
    training.mkdir()
    resolved = Config.from_file(config).with_overrides({"run_options": {"ncores": None}})
    resolved.save(training / "config.resolved.yaml")
    for name in ("manifest.json", "model/best.msgpack", "normalizers/labels.npz"):
        (training / name).parent.mkdir(exist_ok=True)
        (training / name).write_text("{}")
    (training / "status.json").write_text(json.dumps({"state": "completed"}))
    root = pipeline.submit(config, base, training=training)
    calls = {args[-1]: args for args in slurm.submissions}
    assert set(calls) == {"render", "prepare", "shearnet", "merge"}
    jobs = json.loads((root / "pipeline.json").read_text())["jobs"]
    assert f"--dependency=aftercorr:{jobs['prepare']}" in calls["shearnet"]
    assert (root / "training/model/best.msgpack").is_file()
    other = tmp_path / "other.yaml"
    other.write_text("run_options: {run_name: tiny}\n"
                     "simulation: {backend: jax-galsim, noise_sigma: 3.0}\n")
    with pytest.raises(ValueError, match="simulation.noise_sigma differ"):
        pipeline.submit(other, base / "x", training=training)


def test_rerun_refuses_a_queued_stage_and_training(experiment):
    slurm, config, base = experiment
    root = pipeline.submit(config, base)
    with pytest.raises(RuntimeError, match="scancel it first"):
        pipeline.resume(root, rerun=["prepare"])
    with pytest.raises(SystemExit):
        pipeline.main(["resume", str(base), "--rerun", "train"])

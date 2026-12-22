"""Evaluate a trained model and ngmix on the same stamps, resumably.

    shearnet-eval --config C --output DIR --run RUN            # every stage, here
    shearnet-eval ... --stage render --shard 3                 # one shard's stamps
    shearnet-eval ... --stage prepare --shard 3                # one shard's CPU work
    shearnet-eval ... --stage shearnet --shard 3               # one shard on the GPU
    shearnet-eval ... --stage assemble                         # the catalog

The stages are those ``shearnet-pipeline`` submits as separate jobs; see
:mod:`shearnet.evaluation.service`.
"""
import argparse
import logging
from ..artifacts import RunDir
from ..artifacts.recovery import Interrupted, StopRequest
from ..config import Config
from ..config.schema import trained_model_mismatches
from ..logging_utils import configure_logging


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="complete experiment configuration")
    parser.add_argument("--output", required=True, help="evaluation directory")
    parser.add_argument("--run", help="completed training directory; required for ShearNet")
    parser.add_argument("--stage", choices=("render", "prepare", "shearnet", "assemble"),
                        help="run one stage (default: all of them)")
    parser.add_argument("--shard", type=int, help="the shard a render, prepare or shearnet "
                        "stage runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--chunk-size", type=int,
                        help="galaxies rendered at a time (default: simulation.jax_batch_size)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    configure_logging(level=logging.WARNING if args.quiet else logging.INFO, force=True)
    if (args.stage in ("render", "prepare", "shearnet")) != (args.shard is not None):
        parser.error("--shard goes with --stage render, prepare or shearnet")
    try:
        config = Config.from_file(args.config)
        run = RunDir(args.run) if args.run else None
        if "shearnet" in config.get("evaluation.estimators"):
            if run is None and args.stage not in ("render", "prepare"):
                parser.error("ShearNet needs --run")
            if run is not None:
                run.require_completed()
                differs = trained_model_mismatches(Config.from_file(run.config_resolved),
                                                   config)
                if differs:
                    raise ValueError(f"{', '.join(differs)} differ from the trained model "
                                     "configuration (see evaluation.allow_simulation_mismatch)")
        from ..evaluation import service
        if args.dry_run:
            print(service.plan(config))
            return 0
        if args.stage is None:
            service.evaluate(config, args.output, run=run, resume=args.resume,
                             chunk_size=args.chunk_size)
        elif args.stage == "assemble":
            print(service.assemble(config, args.output, run))
        else:
            with StopRequest() as stop:
                if args.stage == "render":
                    service.render(config, args.output, args.shard,
                                   chunk_size=args.chunk_size, stop=stop)
                elif args.stage == "prepare":
                    service.prepare(config, args.output, args.shard, stop=stop)
                else:
                    service.predict(config, args.output, args.shard, run, stop=stop)
    except Interrupted as exc:
        logging.warning("%s", exc)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Scan the RDSM Stage 1 score over sigma and conditioning, without training ShearNet.

Stage 1 runs on the truth catalogue alone -- no rendering, no PSFs -- so it
takes seconds to minutes. Run this before committing GPU time to a Stage 2
training run: it reports, on held-out truth rows, the noiseless analogue of the
paper's Table 3 (shape noise of the plain ellipticity vs. the score label, the
implied gain in effective number density) and its two monotonicity checks.

The noiseless gain is an upper bound: pixel noise Gaussianises the observed
shape distribution and shrinks it (Lin et al. 2026, Sec. 4.3).

    python research/slay_the_shear/stage1_scan.py --config configs/slay/ut4_rdsm.yaml \\
        --sigma 0.3 0.4 0.5 0.6 --condition none hlr,flux --out stage1_scan.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging

import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="a training config (inloop)")
    parser.add_argument("--sigma", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6])
    parser.add_argument(
        "--condition",
        nargs="+",
        default=["none"],
        help="conditioning sets: 'none' or comma-separated truth columns, e.g. hlr,flux",
    )
    parser.add_argument("--form", nargs="+", default=["scalar"], choices=["scalar", "hadamard"])
    parser.add_argument("--nobj", type=int, default=None, help="override training.nobj")
    parser.add_argument("--epochs", type=int, default=None, help="override score epochs")
    parser.add_argument("--out", default=None, help="write the results table as JSON")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from shearnet.config import Config
    from shearnet.core.score import ScoreTarget, fit_score_target
    from shearnet.core.specs import DatasetSpec

    config = Config.from_file(args.config)
    spec = DatasetSpec.from_config(config)
    if args.nobj is not None:
        spec = dataclasses.replace(spec, samples=args.nobj)
    truth, _ = spec.sample_inloop_truth()
    split = int(spec.samples * (1 - config.get("training.val_split")))
    base = ScoreTarget.from_config(dict(config.get("training.score"), enabled=True))
    if args.epochs is not None:
        base = dataclasses.replace(base, epochs=args.epochs)

    rows = []
    for form in args.form:
        for cond in args.condition:
            condition = () if cond == "none" else tuple(c for c in cond.split(",") if c)
            for sigma in args.sigma:
                target = dataclasses.replace(base, sigma=sigma, condition=condition, form=form)
                model = fit_score_target(truth.params, np.arange(split), target)
                rows.append(dict(form=form, condition=",".join(condition) or "none",
                                 **model.diagnostics))

    keys = ["form", "condition", "sigma", "sigma_e", "sigma_score", "neff_gain", "cos_theta",
            "spearman", "bulk_slope", "R_score_12"]
    print(" ".join(f"{k:>11}" for k in keys))
    for r in rows:
        print(" ".join(f"{r[k]:>11.4f}" if isinstance(r[k], float) else f"{r[k]:>11}"
                       for k in keys))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(rows, handle, indent=2)


if __name__ == "__main__":
    main()

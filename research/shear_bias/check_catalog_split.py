"""Report the facts the paper states about the train and evaluation catalogs.

    python research/shear_bias/check_catalog_split.py --config configs/paper/unit_tests/fourth.yaml

Reads the two catalogs a config names and prints:

* the header ``build_catalogs.py`` wrote (split seed, source counts, NAUG,
  size floor);
* how many rows each source galaxy contributes, and whether its orientations
  are evenly spaced or random (spacings of ``PHI`` mod pi within a source);
* how many source galaxies appear in both catalogs (should be 0);
* where the training/validation boundary falls, and whether it splits the
  orientations of one source between the two sets (rows are read in file
  order, ``0 .. training.nobj - 1``, split at ``int(nobj * (1 - val_split))``);
* the smallest half-light radius, and the PSF file or directory that both
  training and evaluation draw from.

A source galaxy is identified by its orientation-independent columns
``(Q, HLR, FLUX)``.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from astropy.io import fits

from shearnet.config.config_handler import load_config
from shearnet.core.dataset import PSF_DATA_DIR, search_psf_files

HEADER_KEYS = ("SUBSET", "RNDSD", "NGAL", "NAUG", "NPARENT", "HLRFLOOR", "GRPSPLIT", "ORIGIN")


def read(path):
    with fits.open(path) as hdul:
        header, data = hdul[1].header, hdul[1].data
        table = {c: np.asarray(data[c], dtype=float) for c in ("Q", "PHI", "HLR", "FLUX")}
    _, source = np.unique(np.stack([table["Q"], table["HLR"], table["FLUX"]], axis=1),
                          axis=0, return_inverse=True)
    table["source"] = source.ravel()
    return header, table


def orientation_spacing(phi, source):
    """Sorted spacings of the position angles (mod pi) within each source,
    normalized by the even spacing pi/n. Even spacing gives exactly 1."""
    ratios = []
    for s in np.unique(source):
        angles = np.sort(np.mod(phi[source == s], np.pi))
        if len(angles) < 2:
            continue
        gaps = np.diff(np.append(angles, angles[0] + np.pi))
        ratios.append(gaps / (np.pi / len(angles)))
    return np.concatenate(ratios) if ratios else np.array([])


def keys(table, rows=slice(None)):
    return {tuple(x) for x in np.stack([table["Q"][rows], table["HLR"][rows],
                                        table["FLUX"][rows]], axis=1)}


def report(config):
    train_path = config.get("simulation.catalogs.train_file")
    eval_path = config.get("simulation.catalogs.eval_file")
    nobj, val_split = config.get("training.nobj"), config.get("training.val_split")
    tables = {}
    for name, path in (("train", train_path), ("eval", eval_path)):
        header, table = read(path)
        tables[name] = table
        print(f"{name}: {path}  ({len(table['Q'])} rows)")
        for key in HEADER_KEYS:
            if key in header:
                print(f"  {key:<9}{header[key]!s:<12}{header.comments[key]}")
        counts = np.bincount(table["source"])
        print(f"  sources  {len(counts)}; rows per source min {counts.min()} "
              f"median {int(np.median(counts))} max {counts.max()}")
        ratio = orientation_spacing(table["PHI"], table["source"])
        if len(ratio):
            even = np.allclose(ratio, 1.0, atol=1e-6)
            print(f"  orientations: gap / (pi/n) spans {ratio.min():.3f} to {ratio.max():.3f} "
                  f"(std {ratio.std():.3f}) -> {'evenly spaced' if even else 'random'}")
        print(f"  min HLR  {table['HLR'].min():.4f} arcsec")

    shared = keys(tables["train"]) & keys(tables["eval"])
    print(f"\nsource galaxies in both catalogs: {len(shared)}")

    train = tables["train"]
    if nobj > len(train["Q"]):
        raise SystemExit(f"training.nobj = {nobj} exceeds the {len(train['Q'])} training rows")
    split = int(nobj * (1 - val_split))
    used = train["source"][:nobj]
    straddle = np.intersect1d(used[:split], used[split:])
    print(f"training reads rows 0..{nobj - 1}: {len(np.unique(used))} sources; "
          f"training/validation boundary at row {split}")
    print(f"  sources with rows on both sides of the boundary: {len(straddle)}"
          + (f" (source of row {split - 1} / {split})" if len(straddle) else ""))

    psf = config.get("simulation.psf.psfex_file") or PSF_DATA_DIR
    if config.get("simulation.psf.mode") == "superbit":
        files = [psf] if os.path.isfile(psf) else sorted(search_psf_files(psf))
        print(f"\nPSF pool ({config.get('simulation.psf.mode')}): {psf} -> {len(files)} files, "
              "the same pool for training and evaluation")
    else:
        print(f"\nPSF: {config.get('simulation.psf.mode')} (no PSFEx pool)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="a run or paper config")
    args = parser.parse_args(argv)
    report(load_config(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

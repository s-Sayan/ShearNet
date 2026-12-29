"""Compare ngmix's s2n from the em5 fit with the weighted s2n of the GalsimFitter fit.

Renders zero-shear stamps of an evaluation config with the evaluation's own
renderer, picks catalog rows spread evenly over log(FLUX) x HLR so the whole
range is covered, and fits each object's original stamp and its metacal
noshear image twice: ngmix with the em5 PSF model, and ngmix's GalsimFitter
(measurements.fit_galaxy_from_boot). Writes a FITS table, a plot of one s2n
against the other and the same plot for T.

    python research/galsim_s2n/compare_s2n.py \
        --config configs/paper/unit_tests/fourth_worstpsf.yaml \
        --n 40000 --workers 64 --minutes 45 --out runs/galsim_s2n

--replot redraws the plots from the FITS table already in --out.
"""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

FIELDS = ("s2n", "T", "flags")
FITTERS = ("em5", "galsim")
VARIANTS = ("original", "noshear")


def pick_rows(catalog, nobj, n, nflux, nhlr, seed):
    """Up to n catalog rows spread evenly over bins of log10(FLUX) and HLR."""
    from astropy.io import fits

    with fits.open(catalog) as hdul:
        flux = np.asarray(hdul[1].data["FLUX"][:nobj], dtype=float)
        hlr = np.asarray(hdul[1].data["HLR"][:nobj], dtype=float)
    ok = np.flatnonzero((flux > 0) & (hlr > 0))
    logf = np.log10(flux[ok])
    fbin = np.minimum((nflux * (logf - logf.min()) / np.ptp(logf)).astype(int), nflux - 1)
    hbin = np.minimum((nhlr * (hlr[ok] - hlr[ok].min()) / np.ptp(hlr[ok])).astype(int), nhlr - 1)
    cell = fbin * nhlr + hbin
    rs = np.random.RandomState(seed)
    groups = [rs.permutation(ok[cell == c]) for c in np.unique(cell)]
    rows = []
    # take one row per cell in turn, so sparse cells are kept whole
    for depth in range(max(len(g) for g in groups)):
        rows += [g[depth] for g in groups if depth < len(g)]
        if len(rows) >= n:
            break
    return np.sort(np.asarray(rows[:n]))


def measure(task):
    """Fit one object's original and noshear stamps with em5 and with galsim."""
    import ngmix

    from shearnet.evaluation.workers import _measure, _ObjectPSFs

    row, galaxy, psf, scale, noise_sd, step = task
    centre = (galaxy.shape[0] - 1.0) / 2.0
    jac = ngmix.DiagonalJacobian(row=centre, col=centre, scale=scale)
    psf_noise = max(float(np.max(psf)) / 1000.0, np.finfo(float).tiny)
    psf_obs = ngmix.Observation(psf.astype(np.float64), jacobian=jac,
                                weight=np.full(psf.shape, 1.0 / psf_noise**2))
    obs = ngmix.Observation(galaxy.astype(np.float64), jacobian=jac, psf=psf_obs,
                            weight=np.full(galaxy.shape, 1.0 / noise_sd**2))
    out = {}
    try:
        noshear = ngmix.metacal.get_all_metacal(obs, rng=np.random.RandomState(row), step=step,
                                                psf="dilate", types=["noshear"])["noshear"]
    except Exception:
        noshear = None
    for fitter in FITTERS:
        psfs = _ObjectPSFs(int(row), scale, fitter, "gauss")
        for variant, target in (("original", obs), ("noshear", noshear)):
            if target is None:
                fit = {"s2n": np.nan, "T": np.nan, "flags": -1}
            else:
                fit = _measure(variant, target, obs, int(row), psfs)[0]
            for name in FIELDS:
                out[f"{name}_{fitter}_{variant}"] = fit[name]
    return row, out


LABELS = {"s2n": ("s2n", "s2n, GalsimFitter (weighted)", (0.8, 1.2)),
          "T": ("T [arcsec$^2$]", "T, GalsimFitter [arcsec$^2$]", (0.6, 1.4))}


def plot(table, path, field):
    """galsim against em5 for ``field`` (top) and their ratio against the em5 s2n (bottom)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for col, variant in enumerate(VARIANTS):
        s2n = np.asarray(table[f"s2n_em5_{variant}"], dtype=float)
        a = np.asarray(table[f"{field}_em5_{variant}"], dtype=float)
        b = np.asarray(table[f"{field}_galsim_{variant}"], dtype=float)
        ok = ((np.asarray(table[f"flags_em5_{variant}"]) == 0)
              & (np.asarray(table[f"flags_galsim_{variant}"]) == 0) & (s2n > 0) & (a > 0) & (b > 0))
        s2n, a, b, hlr = s2n[ok], a[ok], b[ok], np.asarray(table["hlr"])[ok]
        name, ylabel, ylim = LABELS[field]
        ax = axes[0, col]
        sc = ax.scatter(a, b, c=hlr, s=2, cmap="viridis", rasterized=True)
        lim = [min(a.min(), b.min()), max(a.max(), b.max())]
        ax.plot(lim, lim, "k--", lw=1, label="1:1")
        if field == "s2n":
            ax.axvline(10, color="r", lw=0.8, ls=":")
            ax.axhline(10, color="r", lw=0.8, ls=":", label="s2n = 10")
        ax.set(xscale="log", yscale="log", xlabel=f"{name}, ngmix em5 fit", ylabel=ylabel,
               title=f"{variant}: {ok.sum()} objects")
        ax.legend(loc="upper left")
        fig.colorbar(sc, ax=ax, label="true HLR [arcsec]")
        ax = axes[1, col]
        ratio = b / a
        ax.scatter(s2n, ratio, s=2, color=".6", rasterized=True)
        edges = np.logspace(np.log10(s2n.min()), np.log10(s2n.max()), 25)
        idx = np.digitize(s2n, edges)
        centres, med, lo, hi = [], [], [], []
        for i in range(1, len(edges)):
            r = ratio[idx == i]
            if len(r) >= 10:
                centres.append(np.sqrt(edges[i - 1] * edges[i]))
                med.append(np.median(r))
                lo.append(np.percentile(r, 16))
                hi.append(np.percentile(r, 84))
        ax.plot(centres, med, "k-", label="median")
        ax.fill_between(centres, lo, hi, color="k", alpha=0.2, label="16-84%")
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.axvline(10, color="r", lw=0.8, ls=":")
        ax.set(xscale="log", xlabel="s2n, ngmix em5 fit", ylabel=f"{field} galsim / em5",
               ylim=ylim)
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="evaluation config (catalog, PSF, noise)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--n", type=int, default=20000, help="number of objects")
    p.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--minutes", type=float, default=50.0,
                   help="stop fitting after this long and keep what is done")
    p.add_argument("--nflux", type=int, default=20, help="log10(FLUX) bins for picking rows")
    p.add_argument("--nhlr", type=int, default=10, help="HLR bins for picking rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--replot", action="store_true",
                   help="only redraw the plots from the FITS table in --out")
    args = p.parse_args(argv)

    from astropy.table import Table

    began = time.monotonic()
    out = Path(args.out)
    if args.replot:
        table = Table.read(out / "s2n_comparison.fits")
    elif args.config is None:
        p.error("--config is required unless --replot")
    else:
        table = run(args, out)
    for field in LABELS:
        plot(table, out / f"{field}_comparison.png", field)
    for variant in VARIANTS:
        a = np.asarray(table[f"s2n_em5_{variant}"], dtype=float)
        b = np.asarray(table[f"s2n_galsim_{variant}"], dtype=float)
        ok = ((np.asarray(table[f"flags_em5_{variant}"]) == 0)
              & (np.asarray(table[f"flags_galsim_{variant}"]) == 0) & (a > 0) & (b > 0))
        r = b[ok] / a[ok]
        flipped = ok & ((a > 10) != (b > 10))
        print(f"{variant}: {ok.sum()} fitted by both; galsim/em5 median {np.median(r):.4f}, "
              f"16-84% {np.percentile(r, 16):.4f}-{np.percentile(r, 84):.4f}; "
              f"{flipped.sum()} objects on different sides of s2n = 10")
        cut = ok & (a > 10)
        t = (np.asarray(table[f"T_galsim_{variant}"], dtype=float)[cut]
             / np.asarray(table[f"T_em5_{variant}"], dtype=float)[cut])
        print(f"{variant}: T galsim/em5 for s2n > 10: median {np.median(t):.4f}, "
              f"16-84% {np.percentile(t, 16):.4f}-{np.percentile(t, 84):.4f}")
    print(f"wrote {out} in {time.monotonic() - began:.0f} s")


def run(args, out):
    """Render and fit the picked rows; writes and returns the FITS table."""
    from astropy.table import Table

    from shearnet.config import Config
    from shearnet.evaluation.rendering import EvaluationRenderer

    began = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    config = Config.from_file(args.config)
    renderer = EvaluationRenderer(config)
    rows = pick_rows(renderer.catalog, renderer.nobj, args.n, args.nflux, args.nhlr, args.seed)
    print(f"{len(rows)} rows picked; rendering", flush=True)
    scale = renderer.cfg.scale
    noise_sd = float(config.get("simulation.noise_sigma"))
    step = float(config.get("evaluation.metacal.step"))
    batch = int(config.get("simulation.jax_batch_size"))
    truth = {"catalog_row": [], "flux": [], "hlr": []}
    tasks = []
    for start in range(0, len(rows), batch):
        block = renderer.render(0.0, 0.0, 0.0, rows[start:start + batch])
        truth["catalog_row"] += list(block.truth["catalog_row"])
        truth["flux"] += list(block.truth["flux_model"])
        truth["hlr"] += list(block.truth["hlr"])
        tasks += [(int(r), np.asarray(g), np.asarray(f), scale, noise_sd, step)
                  for r, g, f in zip(block.truth["catalog_row"], block.galaxy, block.psf)]
    print(f"rendered in {time.monotonic() - began:.0f} s; fitting with {args.workers} "
          "workers", flush=True)

    results = {}
    deadline = began + 60.0 * args.minutes
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for row, values in pool.imap_unordered(measure, tasks, chunksize=8):
            results[row] = values
            if len(results) % 1000 == 0:
                print(f"{len(results)} objects, {time.monotonic() - began:.0f} s", flush=True)
            if time.monotonic() > deadline:
                print("time limit reached", flush=True)
                pool.terminate()
                break

    keep = [i for i, r in enumerate(truth["catalog_row"]) if int(r) in results]
    table = Table({name: np.asarray(values)[keep] for name, values in truth.items()})
    for key in results[int(table["catalog_row"][0])]:
        table[key] = [results[int(r)][key] for r in table["catalog_row"]]
    table.write(out / "s2n_comparison.fits", overwrite=True)
    return table


if __name__ == "__main__":
    main()

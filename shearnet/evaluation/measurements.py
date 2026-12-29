"""PSF moments, stamp observables, and the ngmix galaxy fit."""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..logging_utils import get_logger

logger = get_logger(__name__)

__all__ = [
    "FIT_FIELDS",
    "FLAG_MISSING",
    "empty_fit",
    "fit_galaxy",
    "fit_galaxy_from_boot",
    "measure_psf",
    "stamp_observables",
]

#: The fit values kept for every ngmix measurement, with their per-object shape.
FIT_FIELDS = {
    "g": (2,),
    "g_cov": (2, 2),
    "T": (),
    "Tpsf": (),
    "flux": (),
    "s2n": (),
    "flags": (),
}

#: Flag for "ngmix returned no result of this type at all".
FLAG_MISSING = 1 << 30
# hlr -> sigma conversion factor for a 2D Gaussian: sigma = hlr / sqrt(2 ln 2)
_HLR_TO_SIGMA = 1.0 / np.sqrt(2.0 * np.log(2.0))


def _T_from_hlr(hlr, g=0.0, hlr_err=0.0):
    """Compute (T, T_err) from the half-light radius in pars[4], assuming a
    Gaussian profile: sigma = hlr / sqrt(2 ln2), T = 2 sigma^2 when round.
    GalsimFitter shears the round profile keeping its area, which multiplies
    T by (1 + g^2) / (1 - g^2) for a shear of size g (pars[2:4])."""
    sigma = hlr * _HLR_TO_SIGMA
    sigma_err = hlr_err * _HLR_TO_SIGMA
    stretch = (1.0 + g**2) / (1.0 - g**2)
    T = 2.0 * sigma**2 * stretch
    T_err = 4.0 * sigma * sigma_err * stretch  # dT/dsigma = 4 sigma
    return T, T_err


def _galsim_s2n(fit, obs):
    """ngmix's weighted S/N, sum(I m w) / sqrt(sum(m^2 w)), for a GalsimFitter fit.

    ``m`` is the best-fit model convolved with the PSF image (lanczos15, as
    GalsimFitter uses) and drawn on the stamp, the same quantity ngmix's own
    fits report as ``s2n`` (``gmix_nb.get_loglike``). GalsimFitter's centre is
    relative to the stamp centre, so the model is drawn there.
    """
    import galsim

    psf = galsim.InterpolatedImage(galsim.Image(obs.psf.image, wcs=obs.psf.jacobian.get_galsim_wcs()),
                                   x_interpolant="lanczos15")
    nrow, ncol = obs.image.shape
    model = galsim.Convolve(fit.make_model(fit["pars"]), psf).drawImage(
        nx=ncol, ny=nrow, wcs=obs.jacobian.get_galsim_wcs(), method="no_pixel").array
    denom = np.sum(model * model * obs.weight)
    return float(np.sum(obs.image * model * obs.weight) / np.sqrt(denom)) if denom > 0 else 0.0


# ----------------------------------------------------------------------
# what the stamps themselves say
# ----------------------------------------------------------------------
def measure_psf(psf_images, scale: float, seed: int = 0) -> Dict[str, np.ndarray]:
    """Adaptive moments of each PSF stamp.

    ngmix starts each fit from a randomized guess; it is seeded here with
    ``seed + i`` per object so the shapes reproduce exactly (unseeded, they
    move at the fit tolerance, ~1e-5, from one call to the next).

    ``psf_g`` is the ngmix adaptive-moment shape converted to the reduced-shear
    (epsilon) convention; ``psf_T_hsm`` is GalSim HSM's determinant size
    ``2 sigma^2`` (the ``psf_T`` label); ``psf_T_admom`` is the ngmix
    adaptive-moment trace. Both sizes are
    arcsec^2. ``psf_flags`` is non-zero where either fit failed.
    """
    import ngmix

    from ..core.moments import get_admoms_ngmix_fit

    n = len(psf_images)
    out = {
        "psf_g": np.full((n, 2), np.nan),
        "psf_T_hsm": np.full(n, np.nan),
        "psf_T_admom": np.full(n, np.nan),
        "psf_flags": np.ones(n, dtype=np.int32),
    }
    centre = (psf_images.shape[1] - 1.0) / 2.0
    jacobian = ngmix.DiagonalJacobian(row=centre, col=centre, scale=scale)
    for i, image in enumerate(psf_images):
        obs = ngmix.Observation(np.ascontiguousarray(image, dtype=np.float64),
                                jacobian=jacobian)
        try:
            fit = get_admoms_ngmix_fit(obs, reduced=True,
                                       rng=np.random.RandomState(seed + i))
        except Exception as exc:  # HSM and admom both raise on hopeless stamps
            logger.debug("PSF moments failed on object %d: %s", i, exc)
            continue
        out["psf_flags"][i] = fit["flags"]
        if fit["flags"] == 0:
            out["psf_g"][i] = (fit["e1"], fit["e2"])
            out["psf_T_hsm"][i] = fit["T"]
            out["psf_T_admom"][i] = fit["T_admom"]
    return out


def stamp_observables(galaxy_images, noise_sigma: float) -> Dict[str, np.ndarray]:
    """``flux_stamp`` (sum of the noisy stamp) and ``s2n_stamp``.

    ``s2n_stamp = sqrt(sum I^2) / sigma`` on the noisy stamp.
    It is not ngmix's ``s2n`` and not a matched
    filter S/N.
    """
    gal = np.asarray(galaxy_images, dtype=float)
    return {
        "flux_stamp": gal.sum(axis=(1, 2)),
        "s2n_stamp": np.sqrt(np.sum(gal**2, axis=(1, 2))) / max(float(noise_sigma), 1e-12),
    }


# ----------------------------------------------------------------------
# ngmix fits
# ----------------------------------------------------------------------
def empty_fit():
    """A fit row that failed: NaN values, flagged :data:`FLAG_MISSING`."""
    row = {name: np.full(shape, np.nan) for name, shape in FIT_FIELDS.items()}
    row["flags"] = FLAG_MISSING
    return row


def fit_galaxy(runner, obs, psf_result, Tpsf):
    """Fit ``obs`` with its PSF already fitted (``psf_result``, flags 0).

    The PSF result is attached to ``obs.psf`` the way ngmix's ``PSFRunner``
    would have, so the galaxy fit is the one a refit of that PSF would give.
    ``Tpsf`` is the adaptive-moment trace of a PSF stamp, the ``Tpsf``
    superbit-lensing's ``ngmix_fit.py`` records (see :func:`workers._measure`). Not the PSF model's own T: an
    em5 mixture's ``get_T`` is its unweighted second moment, which its broad,
    faint components put at ~8x the PSF's size on the SuperBIT PSFs.
    Errors propagate: the caller decides what a failed measurement records.
    """
    obs.psf.meta["result"] = psf_result
    obs.psf.gmix = psf_result.get_gmix()
    row = empty_fit()
    row["Tpsf"] = Tpsf
    res = runner.go(obs=obs)
    row["flags"] = int(res.get("flags", FLAG_MISSING))
    if row["flags"] == 0:
        for name in ("g", "g_cov", "T", "flux", "s2n"):
            row[name] = np.asarray(res[name], dtype=float)
    return row


def fit_galaxy_from_boot(rng, psf_model, gal_model, obs, guess_obs, Tpsf):
    """Fit ``obs`` with an ngmix Bootstrapper (:func:`build_boot`).

    The T and flux guesses come from ``GaussMom(1.2)`` on ``guess_obs``, the
    original stamp, as in :func:`fit_galaxy`; for galsim the T guess is turned
    into an r50 guess. ``Tpsf`` is recorded as in :func:`fit_galaxy`.
    GalsimFitter gives r50 but no T or s2n: T is :func:`_T_from_hlr` of r50 and
    the fitted shear (the T the ngmix Gaussian fit reports) and s2n is
    :func:`_galsim_s2n`.
    Errors propagate: the caller decides what a failed measurement records.
    """
    import ngmix

    from ..methods.ngmix import TGUESS_GAUSSMOM_FWHM, build_boot

    gm = ngmix.gaussmom.GaussMom(fwhm=TGUESS_GAUSSMOM_FWHM).go(guess_obs)
    Tguess = gm["T"]
    if psf_model == "galsim":
        Tguess = np.sqrt(Tguess / 2.0) / _HLR_TO_SIGMA

    boot = build_boot(
        rng,
        psf_model=psf_model,
        gal_model=gal_model,
        ntry=20,
        Tguess=Tguess,
        flux_guess=gm["flux"],
        prior=None,
    )

    row = empty_fit()
    row["Tpsf"] = Tpsf
    res = boot.go(obs=obs)
    row["flags"] = int(res.get("flags", FLAG_MISSING))
    if row["flags"] != 0:
        return row

    for name in ("g", "g_cov", "flux"):
        row[name] = np.asarray(res[name], dtype=float)

    row["T"] = float(res["T"] if "T" in res
                     else _T_from_hlr(res["pars"][4], np.hypot(*res["pars"][2:4]))[0])
    row["s2n"] = float(res["s2n"] if "s2n" in res else _galsim_s2n(res, obs))
    return row

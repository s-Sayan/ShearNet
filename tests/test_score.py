"""Tests for the RDSM score-projected training target (``training.score``)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")
import jax.numpy as jnp  # noqa: E402

from shearnet.core.score import (  # noqa: E402
    ScoreTarget,
    ellipticity_label_map,
    ellipticity_response,
    ensemble_response,
    fit_score_target,
    load_score_model,
)
from shearnet.core.shear_algebra import compose_shear  # noqa: E402

FAST = dict(enabled=True, epochs=15, batch_size=2048, width=64, head_depth=1)


def _population(kind, n, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "gauss":
        e = rng.normal(0.0, 0.15, (2 * n, 2))
    else:
        # mostly near-round galaxies plus a broad elliptical tail: far from
        # Gaussian, so the score must reweight by |e|
        mod = np.where(
            rng.uniform(size=2 * n) < 0.7,
            np.abs(rng.normal(0.0, 0.08, 2 * n)),
            rng.uniform(0.2, 0.8, 2 * n),
        )
        ang = rng.uniform(0.0, np.pi, 2 * n)
        e = np.stack([mod * np.cos(2 * ang), mod * np.sin(2 * ang)], axis=1)
    e = e[np.hypot(e[:, 0], e[:, 1]) < 0.95][:n]
    return {
        "g1": e[:, 0],
        "g2": e[:, 1],
        "hlr": rng.lognormal(0.0, 0.3, n),
        "flux": rng.lognormal(3.0, 1.0, n),
        "base_g1": np.zeros(n),
        "base_g2": np.zeros(n),
    }


def _q(p, rows=None):
    rows = np.arange(len(p["g1"])) if rows is None else rows
    return {k: jnp.asarray(np.asarray(v)[rows]) for k, v in p.items()}


@pytest.fixture(scope="module")
def mixture_model():
    p = _population("mixture", 20000)
    return p, fit_score_target(p, np.arange(20000), ScoreTarget(**FAST))


# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------
def test_score_is_off_by_default_and_rejects_unknown_keys():
    assert not ScoreTarget.from_config(None).enabled
    assert not ScoreTarget.from_config({}).enabled
    with pytest.raises(ValueError, match="unknown training.score keys"):
        ScoreTarget.from_config({"sigmaa": 0.5})
    with pytest.raises(ValueError, match="condition"):
        ScoreTarget(condition=("g1",))
    with pytest.raises(ValueError, match="form"):
        ScoreTarget(form="vector")
    assert ScoreTarget.from_config({"condition": ["hlr"]}).condition == ("hlr",)


def test_score_needs_inloop_and_the_shear_keys():
    from shearnet.config import Config, ConfigError

    with pytest.raises(ConfigError, match="training.score"):
        Config.from_dict({"training": {"score": {"enabled": True}}})
    with pytest.raises(ConfigError, match="g1/g2"):
        Config.from_dict(
            {
                "simulation": {"backend": "jax-galsim"},
                "model": {"output_keys": ["hlr"]},
                "training": {"generation": "inloop", "score": {"enabled": True}},
            }
        )
    Config.from_dict(
        {
            "simulation": {"backend": "jax-galsim"},
            "training": {"generation": "inloop", "score": {"enabled": True}},
        }
    )


# ----------------------------------------------------------------------
# the per-object response
# ----------------------------------------------------------------------
def test_ellipticity_response_is_one_minus_eps_squared():
    e = np.array([[0.3, 0.2], [-0.1, 0.4], [0.0, 0.0]])
    R = np.asarray(ellipticity_response(e))
    for (e1, e2), r in zip(e, R):
        assert r[0, 0] == pytest.approx(1 - (e1**2 - e2**2), abs=1e-6)
        assert r[1, 1] == pytest.approx(1 + (e1**2 - e2**2), abs=1e-6)
        assert r[0, 1] == pytest.approx(-2 * e1 * e2, abs=1e-6)
        assert r[1, 0] == pytest.approx(-2 * e1 * e2, abs=1e-6)
        h = 1e-6
        fd = (np.array(compose_shear(e1, e2, h, 0.0)) - np.array(compose_shear(e1, e2, -h, 0.0)))
        assert np.allclose(fd / (2 * h), r[:, 0], atol=1e-5)


# ----------------------------------------------------------------------
# what Stage 1 learns
# ----------------------------------------------------------------------
def test_gaussian_population_score_is_the_ellipticity():
    """For a narrow Gaussian the score is ~ e / sigma^2: no gain to be had."""
    p = _population("gauss", 20000, seed=1)
    model = fit_score_target(p, np.arange(20000), ScoreTarget(**FAST))
    d = model.diagnostics
    assert d["neff_gain"] == pytest.approx(1.0, abs=0.03)
    assert d["cos_theta"] > 0.99
    assert d["R_score_11"] == pytest.approx(1.0, abs=0.02)
    assert d["R_score_22"] == pytest.approx(1.0, abs=0.02)


def test_non_gaussian_population_reduces_shape_noise(mixture_model):
    """The Cramer-Rao argument: the score beats uniform weighting off-Gaussian."""
    _, model = mixture_model
    d = model.diagnostics
    assert d["neff_gain"] > 1.5
    assert d["sigma_score"] < d["sigma_e"]
    # the RDSM loss is beating the Gaussian (inverse-variance) proxy
    assert d["held_out_rdsm"] < d["held_out_proxy"]


def test_response_normalised_label_is_shear_calibrated(mixture_model):
    p, model = mixture_model
    r = ensemble_response(model.label_map, _q(p))
    assert np.allclose(r, np.eye(2), atol=0.02)


def test_raw_score_has_fisher_scale_response(mixture_model):
    """Without normalisation <ds/dg> = F, which is >> 1 for |e| ~ 0.1 shapes."""
    p, model = mixture_model
    r = ensemble_response(
        lambda q: model.raw_score(ellipticity_label_map(q), model.conditioning(q)), _q(p)
    )
    assert np.trace(r) / 2 == pytest.approx(model.label_scale, rel=0.02)
    assert model.label_scale > 10.0


def test_scalar_score_label_is_spin2_covariant(mixture_model):
    """Rotating the galaxy by phi rotates the label by 2 phi, at any angle."""
    p, model = mixture_model
    q = _q(p, np.arange(64))
    lab = np.asarray(model.label_map(q))
    for phi in (np.pi / 8, np.pi / 4, 1.0):
        c, s = np.cos(2 * phi), np.sin(2 * phi)
        rq = dict(q, g1=c * q["g1"] - s * q["g2"], g2=s * q["g1"] + c * q["g2"])
        rot = np.stack([c * lab[:, 0] - s * lab[:, 1], s * lab[:, 0] + c * lab[:, 1]], 1)
        assert np.allclose(np.asarray(model.label_map(rq)), rot, atol=1e-5)


def test_hadamard_form_flips_sign_under_a_90_degree_rotation():
    p = _population("mixture", 4000, seed=2)
    model = fit_score_target(
        p, np.arange(4000), ScoreTarget(**dict(FAST, form="hadamard", epochs=3))
    )
    q = _q(p, np.arange(32))
    flipped = dict(q, g1=-q["g1"], g2=-q["g2"])
    assert np.allclose(model.label_map(flipped), -np.asarray(model.label_map(q)), atol=1e-6)


def test_conditioning_on_spin0_truth_columns():
    p = _population("mixture", 4000, seed=3)
    model = fit_score_target(
        p, np.arange(4000), ScoreTarget(**dict(FAST, condition=("hlr", "flux"), epochs=3))
    )
    assert model.m_log.tolist() == [True, True]
    q = _q(p, np.arange(16))
    m = np.asarray(model.conditioning(q))
    assert m.shape == (16, 2) and np.all(np.isfinite(m))
    # the label reads hlr/flux: changing them changes it, the shape held fixed
    moved = dict(q, flux=q["flux"] * 50.0)
    assert not np.allclose(model.label_map(moved), model.label_map(q))


def test_save_and_load_reproduce_the_labels(mixture_model, tmp_path):
    p, model = mixture_model
    model.save(tmp_path / "score")
    again = load_score_model(tmp_path / "score")
    q = _q(p, np.arange(128))
    assert np.allclose(again.label_map(q), model.label_map(q), atol=1e-7)
    assert again.diagnostics["neff_gain"] == pytest.approx(model.diagnostics["neff_gain"])


# ----------------------------------------------------------------------
# Stage 2: the in-loop trainer consumes a label map
# ----------------------------------------------------------------------
def _inloop_gen(n=16, batch=8, **truth_kw):
    pytest.importorskip("jax_galsim")
    from shearnet.core.dataset_jax import JaxRenderConfig
    from shearnet.core.inloop import InLoopGenerator, sample_truth

    cfg = JaxRenderConfig(npix=33, scale=0.141, psf_fwhm=0.5, exp="ideal", fft_size=256,
                          batch_size=batch)
    truth = sample_truth(n, cfg, seed=0, nse_sd=1e-3, add_noise=False, **truth_kw)
    return InLoopGenerator(truth, cfg, batch), truth


def test_inloop_labels_are_the_observed_shape_under_applied_shear():
    """g1/g2 labels compose the applied shear, as the response target assumes."""
    gen, truth = _inloop_gen(base_shear_range=0.1)
    lab = np.asarray(gen.labels(("g1", "g2", "hlr")))
    assert np.allclose(lab[:, 0], truth.labels_raw["g1"], atol=1e-6)
    assert np.allclose(lab[:, 1], truth.labels_raw["g2"], atol=1e-6)
    assert np.allclose(lab[:, 2], truth.params["hlr"])


def test_inloop_labels_and_response_target_follow_the_label_map(mixture_model):
    from shearnet.core.inloop import make_response_report, RESPONSE_REPORT_FIELDS

    _, model = mixture_model
    gen, _ = _inloop_gen(base_shear_range=0.02)
    lab = np.asarray(gen.labels(("g1", "g2"), label_map=model.label_map))
    assert np.allclose(lab, np.asarray(model.label_map(gen.params)), atol=1e-6)

    def forward(params, gal, psf, dropout_key):
        return jnp.stack([gal.sum(axis=(1, 2)), psf.sum(axis=(1, 2))], axis=-1) * params

    report = make_response_report(gen, forward, 0.0, label_map=model.label_map)
    values, _ = report(jnp.float32(1.0), jnp.arange(8), jax.random.PRNGKey(0))
    fields = dict(zip(RESPONSE_REPORT_FIELDS, np.asarray(values)))
    q = {k: v[:8] for k, v in gen.params.items()}

    def unit(name):
        return {k: (jnp.ones_like(v) if k == name else jnp.zeros_like(v)) for k, v in q.items()}

    _, jvp = jax.linearize(model.label_map, q)
    expected = np.mean(np.asarray(jvp(unit("base_g1")))[:, 0])
    assert fields["R_gamma_target_11"] == pytest.approx(expected, rel=1e-4)


def test_fused_step_trains_on_score_labels_with_the_response_terms(mixture_model):
    import flax.linen as fnn
    import optax
    from flax.training import train_state

    from shearnet.core.inloop import (
        ResponseRegularization,
        make_fused_train_step,
        normalize_state,
    )

    _, model = mixture_model
    gen, _ = _inloop_gen()

    class Tiny(fnn.Module):
        @fnn.compact
        def __call__(self, gal, psf):
            x = jnp.stack([gal, psf], -1)
            return fnn.Dense(2)(fnn.relu(fnn.Conv(2, (3, 3))(x)).reshape(x.shape[0], -1))

    net = Tiny()
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 33, 33)), jnp.zeros((1, 33, 33)))
    state = normalize_state(
        train_state.TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(1e-3))
    )
    labels = gen.labels(("g1", "g2"), label_map=model.label_map)
    step = make_fused_train_step(
        gen,
        lambda p, g, r, k: net.apply(p, g, r),
        lambda preds, lab: jnp.mean((preds - lab) ** 2),
        labels,
        1e-3,
        response=ResponseRegularization(gamma_weight=1.0, isotropy_weight=1.0),
        return_metrics=True,
        label_map=model.label_map,
    )
    state, loss, metrics = step(state, jnp.arange(8), jax.random.PRNGKey(1), None)
    assert np.isfinite(float(loss))
    assert np.all(np.isfinite(np.asarray(metrics)))
    assert float(metrics[1]) > 0.0  # gamma term measured against the score target

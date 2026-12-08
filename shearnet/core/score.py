"""Score-projected training targets: Response-weighted Denoising Score Matching.

Lin, Li & Liu (2026), "Slay the Shear" (arXiv:2606.25596), show that for any
spin-2 shear estimator ``e(I)`` the ensemble shear response is an inner product
with the likelihood score,

.. math:: R_{ij} = \\partial \\langle e_i \\rangle / \\partial g_j = E[e_i s_j],
          \\qquad s(I) = \\partial \\ln L(I | g) / \\partial g |_{g=0},

so the response-normalised shape noise is the Cramer-Rao floor inflated by the
misalignment between ``e`` and ``s`` in ``L^2``:

.. math:: \\mathrm{Var}(e_i / R_{ii}) = F_{ii}^{-1} / \\cos^2 \\Theta.

The score is the minimum-variance unbiased estimator. A network trained to
regress the *ellipticity* (what ShearNet does) learns ``E[e | I]``, which is
not in general aligned with ``s``. Training it on score-projected labels
instead moves its target onto the score direction.

The likelihood is not available in closed form, so the score has to be learned.
RDSM does it in a low-dimensional measurement space ``M`` (here: the true
ellipticity, optionally with spin-0 truth columns). Inject controlled Gaussian
noise ``M~ = M + eps``, ``eps ~ N(0, sigma^2 I)``, and regress

.. math:: \\mathcal{L} = E \\| s_\\theta(\\tilde M) - R(I_0)^T \\epsilon / \\sigma^2 \\|^2,

whose minimiser is ``s_theta(M~) = E[R^T eps / sigma^2 | M~] = grad_g ln L(M~ | g)``
at ``g = 0`` -- the score of the smoothed measurement likelihood (their Eq. 31,
derived in their Appendix B.4). ``R(I_0)`` is the per-object response
``dM / dg``. The target is exact at finite ``sigma``; the weak-shear limit only
enters when the learned score is identified with the optimal estimator.

How this maps onto ShearNet
---------------------------
The paper is a two-stage pipeline:

* **Stage 1** fits ``s_theta`` on noiseless measurements of the *unlensed*
  population. Their ``M`` is a D4CNN ellipticity on noiseless stamps and ``R`` comes
  from analytic calibration. ShearNet already has something better for this stage: the truth
  table holds the intrinsic ellipticity, and its per-object response is exact
  and analytic -- the derivative of
  :func:`~shearnet.core.shear_algebra.compose_shear` at zero applied shear, the
  same derivative ``gamma_target: analytic`` already uses. So Stage 1 here needs
  no images at all: it runs on the truth catalogue, in seconds.
* **Stage 2** replaces the network's ``g1``/``g2`` labels with
  ``s_theta(e_obs)``, evaluated at the noiseless observed shape of each stamp.
  Here that is a :func:`ScoreModel.label_map`: a pure, differentiable function of
  the truth parameters. Because it is differentiable, the in-loop trainer's
  ``gamma_target: analytic`` becomes the exact derivative of the *score label*
  by the chain rule, and every existing response regulariser keeps its meaning.

Two departures from the paper, both deliberate:

* **Response normalisation.** The raw score has units of ``1/g`` and an
  ensemble response of ``F`` (the Fisher information). The label is divided by
  its own measured ensemble response on the Stage 1 population, i.e. it is the
  paper's ``F^{-1} s`` (their Eq. 5). The label is then shear-calibrated --
  ``<label> = g`` to first order -- so ShearNet's raw outputs, its evaluation
  catalogue and metacalibration keep their meaning, and the ``R^gamma`` targets
  stay of order one. This changes only an overall scale.
* **A shared radial weight by default** (``form: scalar``):
  ``s = e * psi(|e|^2, m)``. Their Section 2.3 and Appendix B.2 show this is the
  general SO(2)-covariant form and that ``psi(0) != 0`` is required for a finite
  response. The paper's own network uses an element-wise product with two
  weights (``form: hadamard``), which is covariant only under the 90-degree
  subgroup; it is available for replication.

Nothing here adds an image-space term: the score is learned in measurement
space, where the injected ``sigma`` is under our control. An image-space target
``J_gamma^T n / sigma_pix^2`` (the complete-data score) is also unbiased for the
marginal image score, but its variance grows as ``S/N^2`` while the signal does
not, which is why the paper smooths a low-dimensional summary instead.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from ..logging_utils import get_logger
from .shear_algebra import compose_shear

logger = get_logger(__name__)

__all__ = [
    "ScoreTarget",
    "ScoreModel",
    "fit_score_target",
    "load_score_model",
    "ellipticity_response",
    "ellipticity_label_map",
    "score_diagnostics",
    "ensemble_response",
    "SCORE_CONDITION_KEYS",
]
# ``ScoreNet`` (the flax module) is importable too, built lazily by the module
# ``__getattr__`` below so that importing this module does not import flax.

#: Spin-0 truth columns a score may condition on. Both are intrinsic, so their
#: shear response is zero: conditioning on them is the paper's "Case 1 with
#: intrinsic (mag, r_1/2)" variant, where joint and conditional scores coincide.
SCORE_CONDITION_KEYS = ("hlr", "flux")


@dataclass(frozen=True)
class ScoreTarget:
    """``training.score``: train ShearNet on RDSM score-projected labels.

    Attributes:
        enabled: off by default; an unconfigured run trains on ellipticity.
        sigma: DSM noise level in units of the pooled ellipticity scatter. The
            paper's Optuna study selected 0.5 (0.6 for the conditioned variant);
            0.3 failed their monotonicity cut at most operating points.
        condition: spin-0 truth columns to condition the score on, a subset of
            :data:`SCORE_CONDITION_KEYS`. Empty is the shape-only score.
        form: ``scalar`` (``s = e * psi``, exactly SO(2) covariant) or
            ``hadamard`` (``s = e (.) (psi1, psi2)``, the paper's network).
        width / depth / head_depth: encoder MLP width and depth, and the number
            of residual blocks in the decoder head (paper: Optuna over
            {64..2048}, [1, 4], [2, 8]).
        epochs / batch_size / learning_rate / weight_decay: Stage 1 optimiser.
        warmup: fraction of Stage 1 steps over which the target blends linearly
            from the Gaussian proxy ``r e~ / (1 + sigma^2)`` (the inverse-variance
            answer, aligned with ``e~``) into the pure DSM target. The paper
            uses a warmup of this kind because the DSM target is mostly noise.
        holdout: fraction of the Stage 1 population held out for diagnostics.
        normalize: ``response`` divides the label by its ensemble response (see
            the module docstring); ``none`` keeps the raw score.
        seed: Stage 1 initialisation and noise.
    """

    enabled: bool = False
    sigma: float = 0.5
    condition: Tuple[str, ...] = ()
    form: str = "scalar"
    width: int = 256
    depth: int = 2
    head_depth: int = 2
    epochs: int = 50
    batch_size: int = 8192
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    warmup: float = 0.2
    holdout: float = 0.1
    normalize: str = "response"
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "condition", tuple(self.condition or ()))
        bad = set(self.condition) - set(SCORE_CONDITION_KEYS)
        if bad:
            raise ValueError(
                f"score condition {sorted(bad)} not in {list(SCORE_CONDITION_KEYS)}"
            )
        if self.sigma <= 0:
            raise ValueError("score sigma must be positive")
        if self.form not in ("scalar", "hadamard"):
            raise ValueError(f"score form must be 'scalar' or 'hadamard', got {self.form!r}")
        if self.normalize not in ("response", "none"):
            raise ValueError(
                f"score normalize must be 'response' or 'none', got {self.normalize!r}"
            )
        if not 0.0 <= self.warmup <= 1.0:
            raise ValueError("score warmup is a fraction of the steps, in [0, 1]")
        if not 0.0 < self.holdout < 1.0:
            raise ValueError("score holdout must be in (0, 1)")
        for name in ("width", "depth", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"score {name} must be at least one")
        if self.head_depth < 0:
            raise ValueError("score head_depth must be non-negative")

    @classmethod
    def from_config(cls, mapping):
        """Build from a ``training.score`` block, rejecting unknown keys."""
        mapping = {k: v for k, v in dict(mapping or {}).items() if v is not None}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(mapping) - known
        if unknown:
            raise ValueError(
                f"unknown training.score keys: {sorted(unknown)}; expected a subset of "
                f"{sorted(known)}"
            )
        return cls(**mapping)


# ----------------------------------------------------------------------
# the analytic per-object response of the truth ellipticity
# ----------------------------------------------------------------------
def ellipticity_label_map(q):
    """The default label: the observed ellipticity of the stamp, ``(B, 2)``.

    The intrinsic shape composed with the applied shear. This is what ShearNet
    trains on without a score target, written as a function of the truth
    parameters so that a score label can be swapped in for it.
    """
    import jax.numpy as jnp

    o1, o2 = compose_shear(q["g1"], q["g2"], q["base_g1"], q["base_g2"])
    return jnp.stack([o1, o2], axis=-1)


def ellipticity_response(e):
    """``(N, 2, 2)`` response ``R[a, b] = d e_obs_a / d g_b`` at zero shear.

    Differentiated straight through :func:`compose_shear`, so it is the same
    derivative ``gamma_target: analytic`` uses. In complex form it is
    ``1 - eps^2``: ``R11 = 1 - (e1^2 - e2^2)``, ``R12 = R21 = -2 e1 e2``,
    ``R22 = 1 + (e1^2 - e2^2)``.
    """
    import jax
    import jax.numpy as jnp

    def observed(g, eps):
        o1, o2 = compose_shear(eps[0], eps[1], g[0], g[1])
        return jnp.stack([o1, o2])

    jac = jax.vmap(jax.jacfwd(observed), in_axes=(None, 0))
    return jac(jnp.zeros(2, dtype=jnp.asarray(e).dtype), jnp.asarray(e))


# ----------------------------------------------------------------------
# the network
# ----------------------------------------------------------------------
def _score_net_class():
    import flax.linen as nn
    import jax.numpy as jnp

    class ScoreNet(nn.Module):
        """``s = e (.) psi(h)``, ``h = MLP([m, |e|^2])`` (their Fig. 2, upper).

        The encoder sees only rotation invariants, so the direction of the
        output is fixed by ``e`` and the network can only set its magnitude:
        exactly the remaining freedom their Section 2.3 identifies. ``psi``
        starts at the constant ``psi0`` (the zero-initialised last layer makes
        the untrained net the Gaussian proxy), so training starts from the
        inverse-variance answer and only learns departures from it.
        """

        width: int = 256
        depth: int = 2
        head_depth: int = 2
        n_weights: int = 1
        psi0: float = 1.0

        @nn.compact
        def __call__(self, e, m):
            x = jnp.concatenate([m, jnp.sum(e * e, axis=-1, keepdims=True)], axis=-1)
            h = x
            for _ in range(self.depth):
                h = nn.gelu(nn.Dense(self.width)(h))
            for _ in range(self.head_depth):
                h = h + nn.Dense(self.width)(nn.gelu(nn.Dense(self.width)(h)))
            psi = self.psi0 + nn.Dense(
                self.n_weights, kernel_init=nn.initializers.zeros
            )(nn.gelu(h))
            return e * psi

    return ScoreNet


def __getattr__(name):  # lazy so importing this module does not import flax
    if name == "ScoreNet":
        return _score_net_class()
    raise AttributeError(name)


# ----------------------------------------------------------------------
# the fitted model
# ----------------------------------------------------------------------
@dataclass
class ScoreModel:
    """A fitted Stage 1 score, and the label map it induces.

    ``e_scale`` is the pooled ellipticity scatter the network's inputs are
    divided by; ``m_mean``/``m_std``/``m_log`` standardise the conditioning
    columns; ``label_scale`` is the scalar the raw score is divided by (its
    ensemble response under ``normalize: response``, else 1).
    """

    target: ScoreTarget
    params: object
    e_scale: float
    psi0: float
    m_mean: np.ndarray
    m_std: np.ndarray
    m_log: np.ndarray
    label_scale: float = 1.0
    diagnostics: Dict[str, float] = field(default_factory=dict)

    # -- evaluation ----------------------------------------------------------
    def _net(self):
        return _score_net_class()(
            width=self.target.width,
            depth=self.target.depth,
            head_depth=self.target.head_depth,
            n_weights=1 if self.target.form == "scalar" else 2,
            psi0=self.psi0,
        )

    def conditioning(self, q):
        """``(B, k)`` standardised spin-0 inputs from a truth-parameter dict."""
        import jax.numpy as jnp

        n = jnp.shape(q["g1"])[0]
        if not self.target.condition:
            return jnp.zeros((n, 0), dtype=jnp.float32)
        cols = []
        for i, key in enumerate(self.target.condition):
            v = jnp.asarray(q[key])
            if self.m_log[i]:
                v = jnp.log(v)
            cols.append((v - self.m_mean[i]) / self.m_std[i])
        return jnp.stack(cols, axis=-1).astype(jnp.float32)

    def raw_score(self, e, m):
        """Score in units of ``1/g``, for physical ellipticity ``e`` ``(B, 2)``.

        The network sees ``e / e_scale`` and was fitted against the response of
        that scaled input, ``R / e_scale``. A score is a derivative with respect
        to ``g``, which a constant rescaling of the data does not change, so
        the output is already the score of the physical shape.
        """
        import jax.numpy as jnp

        e_n = (jnp.asarray(e) / self.e_scale).astype(jnp.float32)
        return self._net().apply(self.params, e_n, m)

    def label(self, e, m):
        """The training label: the score divided by its ensemble response."""
        return self.raw_score(e, m) / self.label_scale

    def label_map(self, q):
        """Truth parameters -> ``(B, 2)`` score label of the observed shape.

        Pure and differentiable, so ``jax.linearize`` through it gives the
        exact per-object ``R^gamma`` target of the score label.
        """
        return self.label(ellipticity_label_map(q), self.conditioning(q))

    # -- persistence ---------------------------------------------------------
    def save(self, directory) -> Path:
        from flax import serialization

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "params.msgpack").write_bytes(serialization.to_bytes(self.params))
        meta = dict(
            target=asdict(self.target),
            e_scale=float(self.e_scale),
            psi0=float(self.psi0),
            m_mean=[float(v) for v in self.m_mean],
            m_std=[float(v) for v in self.m_std],
            m_log=[bool(v) for v in self.m_log],
            label_scale=float(self.label_scale),
            diagnostics={k: float(v) for k, v in self.diagnostics.items()},
        )
        (directory / "score.json").write_text(json.dumps(meta, indent=2))
        return directory


def load_score_model(directory) -> ScoreModel:
    """Inverse of :meth:`ScoreModel.save`."""
    import jax
    import jax.numpy as jnp
    from flax import serialization

    directory = Path(directory)
    meta = json.loads((directory / "score.json").read_text())
    target = ScoreTarget(**meta["target"])
    model = ScoreModel(
        target=target,
        params=None,
        e_scale=meta["e_scale"],
        psi0=meta["psi0"],
        m_mean=np.asarray(meta["m_mean"]),
        m_std=np.asarray(meta["m_std"]),
        m_log=np.asarray(meta["m_log"], dtype=bool),
        label_scale=meta["label_scale"],
        diagnostics=meta.get("diagnostics", {}),
    )
    k = len(target.condition)
    template = model._net().init(
        jax.random.PRNGKey(0), jnp.zeros((1, 2), jnp.float32), jnp.zeros((1, k), jnp.float32)
    )
    model.params = serialization.from_bytes(template, (directory / "params.msgpack").read_bytes())
    return model


# ----------------------------------------------------------------------
# Stage 1
# ----------------------------------------------------------------------
def _standardise_conditioning(columns: Sequence[np.ndarray]):
    means, stds, logs = [], [], []
    for v in columns:
        v = np.asarray(v, dtype=np.float64)
        use_log = bool(np.all(v > 0))
        w = np.log(v) if use_log else v
        sd = float(np.std(w))
        means.append(float(np.mean(w)))
        stds.append(sd if sd > 0 else 1.0)
        logs.append(use_log)
    return np.asarray(means), np.asarray(stds), np.asarray(logs, dtype=bool)


def fit_score_target(
    truth_params: Dict[str, np.ndarray],
    ids,
    target: ScoreTarget,
    log_every: int = 10,
) -> ScoreModel:
    """Stage 1: learn the score of the smoothed intrinsic-shape likelihood.

    Args:
        truth_params: the generator's truth table (``g1``/``g2`` are the
            *intrinsic* shape; ``hlr``/``flux`` the spin-0 truth).
        ids: rows forming the Stage 1 population -- the training portion only,
            so the validation objects never inform their own labels.
        target: the :class:`ScoreTarget` configuration.

    The population is the unlensed one, at zero applied shear, as in the paper:
    the score is a derivative *at* ``g = 0``.
    """
    import jax
    import jax.numpy as jnp
    import optax

    ids = np.asarray(ids)
    e = np.stack(
        [np.asarray(truth_params["g1"])[ids], np.asarray(truth_params["g2"])[ids]], axis=1
    ).astype(np.float64)
    cond_raw = [np.asarray(truth_params[k])[ids] for k in target.condition]
    m_mean, m_std, m_log = _standardise_conditioning(cond_raw)
    m = np.zeros((len(ids), 0), np.float32)
    if target.condition:
        m = np.stack(
            [
                ((np.log(v) if lg else v) - mu) / sd
                for v, mu, sd, lg in zip(cond_raw, m_mean, m_std, m_log)
            ],
            axis=1,
        ).astype(np.float32)

    # Pooled, not per-component, and no mean subtraction: either would break
    # the spin-2 covariance the scalar form is built to have.
    e_scale = float(np.sqrt(np.mean(np.sum(e * e, axis=1)) / 2.0))
    R = np.asarray(ellipticity_response(e))  # (N, 2, 2) physical units
    r_bar = float(np.mean(np.trace(R, axis1=1, axis2=2)) / 2.0)
    sigma = float(target.sigma)
    # The Gaussian proxy in scaled units: for e_n ~ N(0, I) with response
    # r_bar / e_scale, the smoothed score is r_bar / e_scale * e~ / (1 + sigma^2).
    psi0 = r_bar / e_scale / (1.0 + sigma**2)

    rng = np.random.default_rng(target.seed)
    perm = rng.permutation(len(ids))
    n_hold = max(1, int(round(target.holdout * len(ids))))
    hold, fit = perm[:n_hold], perm[n_hold:]
    if len(fit) < 2:
        raise ValueError("score Stage 1 needs at least a few objects to fit")

    e_n = (e / e_scale).astype(np.float32)
    R_n = (R / e_scale).astype(np.float32)

    net = _score_net_class()(
        width=target.width,
        depth=target.depth,
        head_depth=target.head_depth,
        n_weights=1 if target.form == "scalar" else 2,
        psi0=psi0,
    )
    key = jax.random.PRNGKey(target.seed)
    key, init_key = jax.random.split(key)
    params = net.init(init_key, jnp.zeros((1, 2), jnp.float32), jnp.zeros((1, m.shape[1]), jnp.float32))

    bs = min(int(target.batch_size), len(fit))
    steps_per_epoch = max(len(fit) // bs, 1)
    total = target.epochs * steps_per_epoch
    warm = int(target.warmup * total)
    schedule = optax.warmup_cosine_decay_schedule(
        0.0, target.learning_rate, max(int(0.05 * total), 1), max(total, 2)
    )
    tx = optax.adamw(schedule, weight_decay=target.weight_decay)
    opt_state = tx.init(params)

    E, Rd, M = jnp.asarray(e_n), jnp.asarray(R_n), jnp.asarray(m)

    def rdsm_terms(params, idx, noise_key):
        eps = sigma * jax.random.normal(noise_key, (idx.shape[0], 2), jnp.float32)
        e_t = E[idx] + eps
        pred = net.apply(params, e_t, M[idx])
        dsm = jnp.einsum("nab,na->nb", Rd[idx], eps) / sigma**2
        proxy = psi0 * e_t
        return pred, dsm, proxy

    @jax.jit
    def step(params, opt_state, idx, noise_key, lam):
        def loss_fn(params):
            pred, dsm, proxy = rdsm_terms(params, idx, noise_key)
            tgt = lam * dsm + (1.0 - lam) * proxy
            return jnp.mean(jnp.sum((pred - tgt) ** 2, axis=-1))

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def held_out(params, idx, noise_key):
        pred, dsm, proxy = rdsm_terms(params, idx, noise_key)
        return (
            jnp.mean(jnp.sum((pred - dsm) ** 2, axis=-1)),
            jnp.mean(jnp.sum((proxy - dsm) ** 2, axis=-1)),
        )

    hold_idx = jnp.asarray(hold)
    k_step = 0
    for epoch in range(target.epochs):
        order = rng.permutation(fit)
        running = 0.0
        for s in range(steps_per_epoch):
            idx = jnp.asarray(order[s * bs : (s + 1) * bs])
            lam = 1.0 if warm == 0 else min(1.0, k_step / warm)
            key, sub = jax.random.split(key)
            params, opt_state, loss = step(params, opt_state, idx, sub, jnp.float32(lam))
            running += float(loss)
            k_step += 1
        if (epoch + 1) % log_every == 0 or epoch + 1 == target.epochs:
            # The DSM loss has an irreducible floor (the target is mostly
            # noise), so it is only meaningful against the proxy's loss on the
            # same noise draw: the gap is what the network has learned.
            hl, hp = held_out(params, hold_idx, jax.random.PRNGKey(10_000 + epoch))
            logger.info(
                "score stage 1: epoch %d/%d train=%.5f held-out=%.5f (Gaussian proxy %.5f)",
                epoch + 1,
                target.epochs,
                running / steps_per_epoch,
                float(hl),
                float(hp),
            )

    model = ScoreModel(
        target=target,
        params=params,
        e_scale=e_scale,
        psi0=psi0,
        m_mean=m_mean,
        m_std=m_std,
        m_log=m_log,
    )

    # The label is divided by its own ensemble response on the fit population,
    # so it reads as a shear estimate: <label> = g to first order. A scalar, so
    # the normalisation cannot rotate or shear the estimator.
    sub = fit[: min(len(fit), 200_000)]
    q_sub = _truth_subset(truth_params, ids[sub])
    if target.normalize == "response":
        r_label = ensemble_response(model.label_map, q_sub)
        model.label_scale = float(np.trace(r_label) / 2.0)
    model.diagnostics = score_diagnostics(model, _truth_subset(truth_params, ids[hold]))
    model.diagnostics["held_out_rdsm"] = float(hl)
    model.diagnostics["held_out_proxy"] = float(hp)
    model.diagnostics["sigma"] = sigma
    _log_diagnostics(model.diagnostics)
    return model


def _truth_subset(truth_params, rows):
    """Zero-applied-shear truth for ``rows``: the population a score is taken at."""
    import jax.numpy as jnp

    rows = np.asarray(rows)
    q = {k: jnp.asarray(np.asarray(v)[rows]) for k, v in truth_params.items()}
    q["base_g1"] = jnp.zeros_like(q["g1"])
    q["base_g2"] = jnp.zeros_like(q["g2"])
    return q


def ensemble_response(label_map: Callable, q) -> np.ndarray:
    """``(2, 2)`` mean of ``d label / d (base_g1, base_g2)`` over ``q``."""
    import jax
    import jax.numpy as jnp

    def unit(name):
        return {k: (jnp.ones_like(v) if k == name else jnp.zeros_like(v)) for k, v in q.items()}

    _, jvp = jax.linearize(label_map, q)
    per = jnp.stack([jvp(unit("base_g1")), jvp(unit("base_g2"))], axis=-1)
    return np.asarray(jnp.mean(per, axis=0), dtype=np.float64)


def _shape_noise(values, response):
    """Response-normalised shape noise, rms over the two components."""
    var = np.var(values, axis=0)
    return float(np.sqrt(np.mean(var / np.diag(response) ** 2)))


def score_diagnostics(model: ScoreModel, q) -> Dict[str, float]:
    """Noiseless shape noise of the ellipticity and of the score label.

    The analogue of the paper's Table 3 on the truth catalogue: response-
    normalised shape noise of the plain ellipticity (the paper's moment-based row: uniform
    weighting) and of the score label, the implied gain in effective number
    density ``(sigma_e / sigma_s)^2``, the alignment ``cos Theta`` between the
    two in ``L^2``, and the paper's two monotonicity checks (their Section 3.4):
    Spearman ``rho(|s|, |e|) > 0.7`` and a bulk log-log slope with
    ``slope - 1 > -0.01``. Failing those is reported, not fatal.
    """
    from scipy.stats import spearmanr

    e = np.asarray(ellipticity_label_map(q), dtype=np.float64)
    s = np.asarray(model.label_map(q), dtype=np.float64)
    r_e = ensemble_response(ellipticity_label_map, q)
    r_s = ensemble_response(model.label_map, q)
    sig_e, sig_s = _shape_noise(e, r_e), _shape_noise(s, r_s)
    cos = float(np.sum(e * s) / np.sqrt(np.sum(e * e) * np.sum(s * s)))
    ae, as_ = np.linalg.norm(e, axis=1), np.linalg.norm(s, axis=1)
    rho = float(spearmanr(ae, as_).statistic)
    lo, hi = np.quantile(ae, [0.1, 0.9])
    bulk = (ae > lo) & (ae < hi) & (as_ > 0)
    slope = float(np.polyfit(np.log(ae[bulk]), np.log(as_[bulk]), 1)[0]) if bulk.sum() > 2 else np.nan
    return dict(
        sigma_e=sig_e,
        sigma_score=sig_s,
        neff_gain=(sig_e / sig_s) ** 2,
        cos_theta=cos,
        spearman=rho,
        bulk_slope=slope,
        R_score_11=float(r_s[0, 0]),
        R_score_12=float(r_s[0, 1]),
        R_score_21=float(r_s[1, 0]),
        R_score_22=float(r_s[1, 1]),
    )


def _log_diagnostics(d):
    logger.info(
        "score stage 1 (held out, noiseless): sigma_e=%.4f sigma_score=%.4f "
        "n_eff gain=%.3f cos(e,s)=%.4f R_score=[[%.4f %.4f] [%.4f %.4f]]",
        d["sigma_e"],
        d["sigma_score"],
        d["neff_gain"],
        d["cos_theta"],
        d["R_score_11"],
        d["R_score_12"],
        d["R_score_21"],
        d["R_score_22"],
    )
    if not (d["spearman"] > 0.7 and d["bulk_slope"] - 1.0 > -0.01):
        # A flag, not a verdict: the cuts were tuned on the paper's LSST
        # population, and even an exactly Gaussian intrinsic distribution gives
        # a bulk slope near 0.97 through the Moebius response.
        logger.warning(
            "score stage 1 is outside the paper's monotonicity cuts (Spearman %.3f, "
            "want > 0.7; bulk slope - 1 = %.4f, want > -0.01). They guard against "
            "radial transformations that leak calibration between g1 and g2 "
            "(Lin et al. 2026, Sec. 3.4): check R_score's off-diagonals and the "
            "Stage 2 m1/m2 before trusting the labels.",
            d["spearman"],
            d["bulk_slope"] - 1.0,
        )

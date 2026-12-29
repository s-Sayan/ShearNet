"""The paper's four unit-test configs, and their variants: what they hold each other to."""

from pathlib import Path

import pytest

from shearnet.config import Config
from shearnet.config.schema import flatten

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "configs" / "paper"
RUNGS = ("first", "second", "third", "fourth")
#: ``{variant: (rung, the settings it changes)}``: a rung run again with one
#: thing changed, in its own run directory.
VARIANTS = {**{f"{rung}_worstpsf": (rung, {"simulation.psf.psfex_file"})
               for rung in ("second", "third", "fourth")},
            "fourth_gaussgal": ("fourth", {"simulation.gal_model"}),
            # UT1's circular PSF makes the orbit term vacuous, as in UT1
            "fourth_gausspsf": ("fourth", {"simulation.psf.mode",
                                           "training.response.orbit_weight"})}
#: ``{cross-evaluation: (the evaluation it repeats, the run whose network
#: measures it, the evaluation settings it adds)}``: nothing is trained.
CROSS = {"fourth_expnet_on_gaussgal": ("fourth_gaussgal", "fourth",
                                       {"evaluation.allow_simulation_mismatch"}),
         "fourth_gaussnet_on_exp": ("fourth", "fourth_gaussgal",
                                    {"evaluation.allow_simulation_mismatch"}),
         "fourth_psfrot45": ("fourth", "fourth", {"evaluation.psf_rotation_deg"}),
         "fourth_worstpsf_galsim": ("fourth_worstpsf", "fourth_worstpsf",
                                    {"evaluation.ngmix.psf_model"})}


def _load(rung):
    folder = "cross_eval" if rung in CROSS else "unit_tests"
    return Config.from_file(PAPER / folder / f"{rung}.yaml")


def _flat(rung):
    return flatten(_load(rung).to_dict())


def test_the_paper_has_exactly_the_four_unit_tests_and_their_variants():
    yamls = sorted(p.relative_to(PAPER).as_posix() for p in PAPER.rglob("*.yaml"))
    assert yamls == sorted([f"unit_tests/{r}.yaml" for r in RUNGS + tuple(VARIANTS)]
                           + [f"cross_eval/{c}.yaml" for c in CROSS])


@pytest.mark.parametrize("name", CROSS)
def test_a_cross_evaluation_repeats_an_evaluation_with_another_network(name, monkeypatch):
    """Its images are those of the evaluation it repeats (the same observation
    recipe, so the same galaxies, noise and ngmix fits), and the network it names
    may measure them: the trained configuration differs only where it allows."""
    from shearnet.config.schema import trained_model_mismatches
    from shearnet.evaluation import identity
    from shearnet.evaluation.identity import observation_recipe, random_identity

    # the catalogs live on the cluster; the recipe only needs them to be the same
    monkeypatch.setattr(identity, "file_digest", lambda path: str(path))
    population, network, added = CROSS[name]
    flat, reference = _flat(name), _flat(population)
    assert {k for k in reference if flat[k] != reference[k] and not k.startswith(
        ("run_options.", "evaluation.benchmark."))} == added
    assert not flat["evaluation.benchmark.stamps"]
    config = _load(name)
    assert trained_model_mismatches(_load(network), config) == []
    assert config.get("run_options.outdir") == str(REPO / "runs" / "unit_tests" / name)
    recipe = observation_recipe(config, [])
    assert random_identity(recipe) == random_identity(observation_recipe(_load(population), []))
    if "evaluation.psf_rotation_deg" not in added:
        assert recipe == observation_recipe(_load(population), [])


def test_a_network_is_not_evaluated_on_a_population_it_does_not_allow():
    from shearnet.config.schema import trained_model_mismatches

    assert trained_model_mismatches(_load("fourth"), _load("fourth_gaussgal")) == [
        "simulation.gal_model"]
    # the allowance covers the galaxy profile only, not a different PSF library
    assert trained_model_mismatches(_load("fourth_worstpsf"),
                                    _load("fourth_expnet_on_gaussgal")) == [
        "simulation.psf.psfex_file"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_variant_changes_only_what_it_says(variant):
    rung, changed = VARIANTS[variant]
    flat, reference = _flat(variant), _flat(rung)
    assert {k for k in reference if flat[k] != reference[k]
            and not k.startswith(("run_options.", "evaluation.benchmark."))} == changed
    assert _load(variant).get("run_options.run_name") == f"d4_unit_{variant}"
    assert _load(variant).get("run_options.outdir") == str(REPO / "runs" / "unit_tests"
                                                         / variant)


@pytest.mark.parametrize("rung", RUNGS)
def test_each_unit_test_loads_and_lives_in_its_own_run_directory(rung):
    config = _load(rung)
    assert config.get("run_options.run_name") == f"d4_unit_{rung}"
    # relative to the config file, so the runs follow the clone wherever it lives
    assert config.get("run_options.outdir") == str(REPO / "runs" / "unit_tests" / rung)


@pytest.mark.parametrize("rung", RUNGS)
def test_ngmix_fits_the_psf_with_em5_like_litb_iii(rung):
    assert _load(rung).get("evaluation.ngmix.psf_model") == "em5"


def test_the_ladder_varies_only_the_simulation():
    """Table 1 is read down a column, which is valid only if the model is fixed.

    The one exception: UT1's circular PSF makes the PSF-orbit term a no-op
    (inloop.py refuses it), so it is switched off there and only there.
    """
    reference = _flat("fourth")
    for rung in RUNGS:
        flat = _flat(rung)
        differs = {k for k in reference if flat[k] != reference[k] and not k.startswith(
            ("simulation.", "run_options.", "evaluation.benchmark."))}
        expected = {"training.response.orbit_weight"} if rung == "first" else set()
        assert differs == expected, rung
    assert _flat("first")["training.response.orbit_weight"] == 0.0


def test_only_the_fiducial_run_times_the_network():
    """The timing benchmark measures nothing, but it puts the run's ShearNet stage
    on an A100, so it is on in the one run the timing table reads."""
    for name in RUNGS + tuple(VARIANTS):
        assert bool(_flat(name)["evaluation.benchmark.stamps"]) == (name == "fourth"), name


def test_the_rungs_agree_with_the_paper_table():
    """UT1 ideal PSF; UT2 adds the PSFEx library; UT3 adds sizes; UT4 adds fluxes."""
    f = {r: _flat(r) for r in RUNGS}
    assert f["first"]["simulation.psf.mode"] == "ideal"
    for rung in ("second", "third", "fourth"):
        assert f[rung]["simulation.psf.mode"] == "superbit"
    assert [f[r]["simulation.hlr_type"] for r in RUNGS] == \
        ["constant", "constant", "catalog", "catalog"]
    assert [f[r]["simulation.flux_type"] for r in RUNGS] == \
        ["constant", "constant", "constant", "catalog"]


def test_a_misspelt_ngmix_psf_model_fails_at_load():
    from shearnet.config import ConfigError

    with pytest.raises(ConfigError, match="psf_model"):
        Config.from_dict({"schema_version": 1, "evaluation": {"ngmix": {"psf_model": "emm5"}}})
    for good in ("gauss", "em3", "em5", "coellip2", "galsim"):
        Config.from_dict({"schema_version": 1, "evaluation": {"ngmix": {"psf_model": good}}})

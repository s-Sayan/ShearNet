# Paper configs

The four unit tests the paper reports, UT1-UT4 (its Table 1): the model fixed,
the simulation made more realistic one step at a time.

| file | PSF | half-light radius | flux |
|---|---|---|---|
| `unit_tests/first.yaml` | circular Gaussian, FWHM 0.5" | 0.5" | 12258.97 counts |
| `unit_tests/second.yaml` | empirical SuperBIT PSFEx | 0.5" | 12258.97 counts |
| `unit_tests/third.yaml` | empirical SuperBIT PSFEx | catalog | 12258.97 counts |
| `unit_tests/fourth.yaml` | empirical SuperBIT PSFEx | catalog | catalog |

They differ only in `simulation.*`, plus `training.response.orbit_weight: 0`
in UT1, where rotating a circular PSF is a no-op. `tests/test_paper_configs.py`
holds them to that. Each opens with what it changes and why.

Variants run a unit test again with one thing changed, in their own run
directory; the same test holds each to its one change:

| file | is | changes |
|---|---|---|
| `unit_tests/{second,third,fourth}_worstpsf.yaml` | UT2-UT4 | the worst PSF: one Abell 3411 exposure's PSFEx model |
| `unit_tests/fourth_gaussgal.yaml` | UT4 | Gaussian galaxies (`simulation.gal_model: gauss`), which ngmix's Gaussian fit models exactly |
| `unit_tests/fourth_gausspsf.yaml` | UT4 | UT1's ideal Gaussian PSF (`simulation.psf.mode: ideal`), with the PSF orbit penalty off as in UT1 |

The ngmix baseline fits the PSF with `em5`, a five-Gaussian mixture, as LITB
III does. A single Gaussian cannot represent the SuperBIT PSFEx profiles: ngmix's
measured R^PSF then stops describing its actual PSF leakage and the R^PSF
correction overcorrects.

Cross-evaluations measure an existing evaluation with another run's trained
network; nothing is trained, and each is submitted with `--training` pointing at
that network's run (the command is in each file's header):

| file | images of | network of | adds |
|---|---|---|---|
| `cross_eval/fourth_expnet_on_gaussgal.yaml` | `fourth_gaussgal` | `fourth` | `evaluation.allow_simulation_mismatch: [gal_model]` |
| `cross_eval/fourth_gaussnet_on_exp.yaml` | `fourth` | `fourth_gaussgal` | `evaluation.allow_simulation_mismatch: [gal_model]` |
| `cross_eval/fourth_psfrot45.yaml` | `fourth`, every PSF rotated by 45 degrees | `fourth` | `evaluation.psf_rotation_deg: 45` |

Each run directory is `runs/unit_tests/<name>` in the repository root (its
`run_options.outdir`, relative to the config file, so it follows the clone).

## Submitting

From the repository root:

```
for n in first second third fourth; do
    SHEARNET_TRAIN_ARGS=--overwrite bash scripts/shearnet.sbatch \
        configs/paper/unit_tests/$n.yaml --time 4-00:00:00
done
```

or one by hand:

```
bash scripts/shearnet.sbatch configs/paper/unit_tests/fourth.yaml --time 4-00:00:00
```

Each submission creates a generation beneath its run directory and submits
training, rendering, the metacal and ngmix preparation, ShearNet's measurement,
and the merge.
The dispatcher log prints the generation path. Its `merged.fits` is the input
for the plotting repository. `shearnet-pipeline status CONFIG` shows where each
stage is; after an interruption, `shearnet-pipeline resume CONFIG` (with e.g.
`--memory ngmix=96G`) continues it, keeping completed stages and measurements.

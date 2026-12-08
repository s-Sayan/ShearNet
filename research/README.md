# Research record

Utilities and notes from the development of ShearNet that are not part of the
package. **None of it is needed to install or use ShearNet.**

| Directory | Contents |
|---|---|
| `shear_bias/` | Catalog preparation: building the train/eval catalogs and cutting them. |
| `hyperparam_search/` | The hyperparameter sweep driver. |
| `slay_the_shear/` | Score-projected (RDSM) training targets after Lin, Li & Liu (2026): notes, run protocol and the Stage 1 scan. |

Configs live in `configs/`: the paper campaign in `configs/paper/`, the
exploratory runs in `configs/variations/`, the score-target runs in `configs/slay/`. Evaluation uses `shearnet-eval`.

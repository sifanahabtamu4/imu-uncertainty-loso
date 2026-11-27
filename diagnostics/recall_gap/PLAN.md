# Recall-gap diagnostic — plan fixed before any run (18 Nov 2026)

**Status:** post-hoc diagnostic, added after the main study had run. It is not part of the pre-set analysis plan and is reported separately as a diagnostic.

## Why

Step 0 reproduced 5 of 6 published values, but not degraded recall. The published Table III (244 true and 206 false alerts, 450 in total; recall 0.616) comes from a single unseeded run of `characterizing_proximal_fatigue.ipynb`. This was verified on 18 Nov:

- The repo notebook's saved outputs are identical to that run.
- The paper's Fig. 2 matches, cell for cell, the exercise confusion matrix the notebook drew from that run.

The five seeded study runs, using identical training code, raised 386–403 alerts. The 95% range for one more run is 376–419, so 450 lies well outside it. Recall alone could be chance; the total alert count is unlikely to be.

The known differences between the published run and the study runs are:

| | Published run | Study runs |
|---|---|---|
| Python | 3.12.10 | 3.11.9 |
| Keras | 3.14.1 | 3.15.1 |
| numba (DTW labels only) | 0.65.1 | 0.68.1 |
| Seeds | none | fixed |
| TensorFlow op determinism | off | on |
| Computer | another person's | this laptop |

TensorFlow, NumPy, SciPy, scikit-learn and tslearn versions are identical.

## What runs

`run_original.py` executes the published notebook's cells 2, 3, 4 and 6 (segmentation, features and augmentation, model, Phase 4 training) **verbatim**. The only change is the CSV path, which points to the study's own data copy. There are no seeds and op determinism stays off, with each repetition in a fresh Python process. Every repetition checks that there are 3,001 repetitions and 396 degraded labels.

| Arm | Interpreter | What differs from the seeded study |
|---|---|---|
| `current_env` | the study's `.venv` (Python 3.11.9, Keras 3.15.1) | no seeds, determinism off |
| `original_env` | new venv: Python 3.12.10 and the versions recorded in the published run (`requirements_original_env.txt`) | no seeds, determinism off, and the original package versions |

Each arm gets **5 repetitions**.

## Decision rule (fixed now)

For each arm, the 95% range for one more run is mean ± t(0.975, n−1) · sd · √(1 + 1/n), computed for total alerts and for recall from that arm's runs. An arm **reproduces the published run** if 450 alerts **and** recall 0.616 both lie inside its ranges.

| `current_env` | `original_env` | Conclusion |
|---|---|---|
| yes | — | Seeding or determinism settings explain the gap |
| no | yes | The software environment (Python, Keras or other package versions) explains it. It can't be narrowed to one package without more runs. |
| no | no | Unexplained by software or settings. The other computer's hardware remains possible but can't be tested here. Report it as unexplained. |

## Limits

- 5 runs per arm.
- The other computer can't be reproduced.
- The pandas version of the published run is unknown (it was 3.x).
- Whatever comes out, the main study's numbers stay as they are. This diagnostic only explains Step 0.

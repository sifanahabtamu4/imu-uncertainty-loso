# Do quantile intervals on a wearable-IMU quality score hold on a new person?

**Status: preliminary study, in progress.** This is not a publication. The numbers are reported as they came out, with no tuning after the results were seen.

This study builds on the model in *Characterizing Proximal Kinematic Fatigue Profiles Using a Standalone IoMT Wrist Sensor* (accepted at ASET 2026, not yet published; code: [imu-kinematic-fatigue-profiling](https://github.com/sifanahabtamu4/imu-kinematic-fatigue-profiling)). It keeps that paper's recordings, segmentation, pseudo-label rule and CNN–LSTM, and makes one change.

## The question

The original model gives each exercise repetition a binary label, "optimal" or "degraded". This study instead asks the model for a **90% range** around the underlying deviation score (5th, 50th and 95th percentiles). It then tests two things:

1. Does that range still contain the true score 90% of the time when the model meets **a person it has never seen**?
2. Does the range **widen** when the sensor slips on the wrist, as a trustworthy range should?

## Method

- **Data:** 15 participants and 3,001 repetitions from an Apple Watch Series 8 worn on the dominant wrist, sampled at 100 Hz. The data isn't public; see [Data](#data).
- **Target:** the original dynamic time warping (DTW) deviation score, z-scored with the training fold's statistics. A score of z > 1.5 reproduces the original "degraded" labels exactly in every fold, with 0 mismatches.
- **Validation:** leave-one-subject-out, 15 folds. Each person is held out once.
- **Models:** both models share the same layers and starting weights, and are trained on the same split and augmented data.
  - **Binary model:** the original model, unchanged.
  - **Quantile model:** the same network, with the quality output replaced by three outputs (lower bound, median, upper bound). The bounds are built so they can't cross, and the model is trained with pinball loss at 0.05, 0.50 and 0.95.
- **Seeds:** 5, so 5 × 15 × 2 = 150 training runs. Results are the mean across seeds, with the min–max range where it matters.
- **Seen people:** coverage on people the model was trained on is measured on the 20% validation split of each training fold.
- **Sensor slip:** applied to the held-out person only.
  - The watch's orientation is rotated through its quaternion, and the gyroscope and accelerometer are rotated consistently with it.
  - Two axes: about the watch face (z) and about the forearm (x).
  - Angles: fixed at 0, 5, 10, 20 and 30°, and random between 10 and 30°.
  - The range is still scored against the **clean** score. At 0° the predictions are identical to the unslipped ones.
- **Decision rule tested:** raise an alert only when the lower bound is above 1.5; call a repetition normal when the upper bound is below 1.5; otherwise abstain.
- **Fixed before the full run:** the headline metric, the decision rule and the slip conditions were set in writing before the full run on 16 Nov 2026. That plan was not publicly time-stamped.

## Results

### 1. The 90% range holds on seen people but not on a new person

| | Coverage of the nominal 90% range |
|---|---|
| Seen people (validation split) | **91.0%** (90.8–91.1%) |
| New person, mean of the 15 people | **78.4%** (77.9–79.0%) |
| New person, pooled over all repetitions | 76.3% |

- **Per person:** from 54.5% to 91.3%. 8 of the 15 people are below 80%, and 14 of 15 score lower as a new person than when seen.
- **Misses are one-sided:** 19.7% of a new person's repetitions fall above the upper bound and only 4.1% below the lower bound. The model underestimates how far a new person deviates.
- **The range doesn't widen for a new person:** mean width is 1.66 (new) against 1.70 (seen), in z units. The model gives no warning that it is less sure.

![Coverage per held-out person](results/figures/coverage_by_person.png)

*Exploratory, not part of the plan:* people with more high-deviation repetitions had lower coverage (Spearman ρ = −0.80, p = 0.0003, n = 15).

### 2. Sensor slip: coverage falls, the range widens only a little

| Slip | Coverage of the clean score | Range width vs. clean | Binary model's false alerts |
|---|---|---|---|
| None | 78.4% | 1.00× | 186 |
| Twist on the face (z), random 10–30° | 73.4% | 1.07× | 307 |
| Twist on the face (z), 20° | 73.8% | 1.06× | 291 |
| Twist on the face (z), 30° | **68.3%** | **1.14×** | 477 |
| Turn about the forearm (x), random 10–30° | 74.6% | 1.11× | 363 |
| Turn about the forearm (x), 30° | 69.4% | 1.19× | 482 |

- **Statistical tests:** Wilcoxon signed-rank across the 15 people. Each p-value range spans the 5 seeds.
  - **Coverage drop at a 30° twist:** p = 0.0004–0.0043, significant in every seed.
  - **Coverage drop at a random twist:** p = 0.0009–0.11, not significant in every seed.
  - **Widening at a 30° twist:** p = 0.0001–0.0012.
- Slips of 5–10° barely matter.

![Slip sweep](results/figures/slip_sweep.png)

### 3. The decision rule almost never alerts

- **Alerts:** 0–4 per seed, out of 3,001 repetitions.
- **Abstentions:** 17.6–23.3% of repetitions.
- **Confident misses:** 141–173 of the 396 degraded repetitions (36–44%) are called normal with confidence.
- **Ranking quality:** predicting the continuous score did not rank repetitions better than the binary output. Fold-mean ROC-AUC is 0.857 for the quantile median and 0.891 for the binary output.

### 4. Seed ensemble

- **New vs. seen people:** the spread of the median across the 5 seeds is 1.11× larger on new people (p = 0.14, not significant).
- **Under a 30° twist:** the spread is 1.71× the clean spread, against 1.14× for the quantile range. Disagreement between models reacts to slip more than the range does.

### 5. Step 0: reproducing the original model

| Metric | Accepted paper | 5 seeded runs | Inside the range? |
|---|---|---|---|
| Exercise accuracy | 0.8873 | 0.8853–0.9024 | yes |
| Exercise macro-F1 | 0.8287 | 0.8275–0.8461 | yes |
| Quality accuracy | 0.8899 | 0.8811–0.8983 | yes |
| Quality ROC-AUC | 0.9060 | 0.8627–0.9067 | yes |
| Degraded precision | 0.542 | 0.4974–0.5617 | yes |
| Degraded recall | 0.616 | 0.4848–0.5631 | **no** |

The seeded runs raise 386–403 "degraded" alerts, against 450 in the run reported in the accepted paper. The cause is not yet known. A diagnostic with its decision rule fixed in advance is in `diagnostics/recall_gap/PLAN.md`, but it has not been run yet. The study's own results do not depend on this gap.

## What this means

On people it has seen, the model's 90% range is about right. On a new person it is too narrow, misses mostly on the high side, and gives no sign that it is less sure. Under a realistic sensor slip it gets worse and barely widens. A range that is trustworthy on the training population is not trustworthy on the next user, and this study measures that gap directly.

## Limitations

- **Only 15 participants.** Several folds have fewer than 200 repetitions.
- **Angle wrap-around in the labels.** Roll and Yaw jump by 2π when the arm passes ±π. 484 of the 3,001 repetitions contain such a jump, and 160 of the 396 degraded labels fall on them. Unwrapping the angles would change 213 labels. This study keeps the original labels so it stays comparable.
- **The score mostly measures orientation.** About 67% of the DTW cost comes from Roll, Pitch and Yaw, 32% from the gyroscope and about 1% from the accelerometer.
- **A built-in shift between seen and new people.** Templates and thresholds come from the training people. So 7.7% of training repetitions are labelled degraded, against 13.2% of held-out repetitions. Part of the coverage drop is this shift, and it is also what a deployed system would face.
- **The seen-people coverage is slightly optimistic.** The validation split also drives early stopping and contributed to the templates.
- **The range bounds the network's error, not movement noise.** The target is a fixed score computed from each repetition, so the range is about how far the network's estimate is from that score.
- **The quantile models may be under-trained.** 42 of the 75 quantile runs reached the 30-epoch limit, which is the original setting, kept for a fair comparison. No binary run did. Coverage on seen people is on target (91%), but longer training has not been tested.
- **The simulated slip is a rotation of the whole watch.** The z-axis case is a twist on the watch face, not a band sliding round the wrist.
- **The Step 0 recall gap is unexplained** (see above).

## Repository contents

| Path | Contents |
|---|---|
| `uq_study.ipynb` | Runs the study and writes every result |
| `uq_core.py` | Pipeline, slip simulation, metrics and figures. Runs without TensorFlow |
| `requirements.txt` | Pinned package versions used for the run |
| `results/summary/` | Aggregate tables (`*.csv`, `summary.json`) |
| `results/figures/` | The two figures above |
| `results/run_log.txt` | Log of the full run |
| `diagnostics/recall_gap/` | Plan and script for the Step 0 diagnostic, not yet run |

## Reproducing

1. Use Python 3.11. Run `python -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements.txt`.
2. Put the data file at `data/Rehab_Data_Full_Rebuilt.csv`. It is available only under the data owner's terms.
3. Open `uq_study.ipynb`. Set `SMOKE_TEST = True` for a quick check, or `False` for the full run.

The full run took about 4.9 hours on a laptop CPU. Finished runs are skipped, so an interrupted run resumes where it stopped.

## Data

**The data is not in this repository and cannot be redistributed.** The recordings come from human participants under informed consent obtained in accordance with the Declaration of Helsinki and institutional ethics approval; that consent does not extend to public release. Only code, aggregate results and figures are published here.

## Author

Sifana Habtamu Eshetu: [ORCID 0009-0008-7537-3959](https://orcid.org/0009-0008-7537-3959) · [Google Scholar](https://scholar.google.com/citations?user=MTokPWMAAAAJ) · [GitHub](https://github.com/sifanahabtamu4)

## License

The code is released under the MIT License. The dataset is not released.

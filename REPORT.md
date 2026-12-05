# Time-Series Anomaly Detection

## 1. Title

**Time-Series Anomaly Detection on Real Telemetry: Machine Temperature and EC2 CPU Utilisation at 5-Minute Spacing**

## 2. Abstract

This project detects anomalies in two real 5-minute telemetry series — machine temperature with a known system failure and EC2 CPU utilisation — using labelled anomaly windows as ground truth. Nine trailing (past-only) rolling features are built from each series, and four detectors are compared on a chronological held-out test set: a supervised RandomForest, an unsupervised IsolationForest, a rolling z-score threshold detector, and a dummy classifier that always predicts "normal".

The honest headline is the **anomaly-class F1 score, not accuracy**. The best detector, RandomForest, scores **anomaly F1 0.3708** (precision 0.3218, recall 0.4375, average precision 0.2754) on 13,375 held-out test rows. That is a modest score, and it is reported as such. Accuracy is misleading on this data: the dummy classifier that detects nothing scores the **highest accuracy of all (0.9002)**, above the best detector's 0.8518, simply because 90.02% of test rows are normal. The detector's value is that it finds real anomalies — 584 of 1,335 labelled anomaly points, and 2 of the 3 anomaly windows present in the test set — while the dummy finds none.

## 3. Gap

Point-wise anomaly detection on real telemetry is hard in a specific, measurable way that this project documents:

- **Accuracy hides failure.** With ~90% of rows normal, a detector can score 0.9002 accuracy while detecting zero anomalies. Any evaluation that leads with accuracy on this kind of data is not measuring detection at all.
- **A simple threshold barely works.** A rolling z-score detector (99th-percentile threshold of 3.857 on a 1-day rolling window) reaches only F1 0.0316 and recall 0.0180 — it flags 24 of 1,335 anomaly points. Single-point deviations do not characterise these failures.
- **Window labels are noisy by construction.** The 6 labelled anomaly windows last 16 to 47 hours, and every point inside a window is labelled anomalous, including ordinary readings. A point-wise detector is therefore scored against labels that include many normal-looking points, which caps the F1 any point-wise method can reach on this labelling.
- **Detectors behave differently per series.** The best overall detector, RandomForest, scores F1 0.3961 on the machine-temperature test rows but F1 0.0 on the EC2 test rows — it flags no EC2 anomaly point at all. A single headline number hides that split.

## 4. Innovation

The contribution here is methodological discipline, not a breakthrough claim — the numbers (best F1 0.3708) do not support a breakthrough claim:

- **Leakage-free features.** All nine features are trailing (past-only) rolling windows — 1-hour and 1-day means, standard deviations, medians, ranges, and first differences — so no future information leaks into any row.
- **Chronological evaluation, not a random shuffle.** The train/test split cuts each series at its midpoint in time (train 13,374 rows, test 13,375 rows), so the test set is genuinely future data relative to training. Cross-validation uses `TimeSeriesSplit` (3 folds) for the same reason.
- **A dummy baseline that exposes the accuracy trap.** The always-normal dummy is scored alongside the real detectors, which is what makes the accuracy-vs-F1 gap visible instead of hidden.
- **Two levels of evaluation.** Detectors are scored both point-wise (precision, recall, F1 on the anomaly class) and event-wise (an anomaly window counts as detected if at least one point inside it is flagged). RandomForest detects 2 of 3 test windows; IsolationForest detects 3 of 3.
- **Supervised vs unsupervised vs threshold, head to head.** The same features and the same test set are used for RandomForest (supervised, `class_weight="balanced"`), IsolationForest (unsupervised, contamination set to the train anomaly rate 0.0998), and a rolling z-score threshold.

## 5. Methodology

1. **Load.** Two series are loaded from local CSV files — `machine_temperature_system_failure.csv` (22,695 rows) and `ec2_cpu_utilization_5f5533.csv` (4,032 rows) — plus `anomaly_windows.csv` (6 labelled windows). The notebook states the data source as the Numenta Anomaly Benchmark (NAB).
2. **Label.** Every timestamp inside a labelled window is marked `is_anomaly = 1`; all other rows are 0. This gives 2,670 labelled anomaly points, 9.99% of the 26,727 combined rows.
3. **Explore.** Per-series distributions, missing values (0), exact duplicates (0 in the combined frame), date ranges, 5-minute spacing, daily means, and first-difference statistics are checked before modelling.
4. **Feature engineering.** Nine trailing features per row: `value`, 1-hour rolling mean/std, 1-day rolling mean/std, first difference, absolute first difference, deviation from the 1-hour rolling median, and 1-hour rolling range. Rolling windows use 12 steps (1 hour) and 288 steps (1 day) at 5-minute spacing.
5. **Clean.** The feature frame has 26,751 rows with 24 exact duplicate rows and 2 rows with NaN features from the first-difference warm-up. The 2 NaN rows are dropped, leaving 26,749 rows with 0 missing values.
6. **Split.** Chronological split at the midpoint of each series: train 13,374 rows (1,335 anomaly points, 9.98%), test 13,375 rows (1,335 anomaly points, 9.98%).
7. **Baselines.** Dummy classifier (`most_frequent`, always normal) and rolling z-score (threshold = 99th percentile of |z| on train, 3.857; test z-scores use a 1-day rolling window carried over from train).
8. **Detectors.** IsolationForest (200 trees, contamination 0.0998, `random_state=42`) and RandomForest (300 trees, `class_weight="balanced"`, `random_state=42`).
9. **Validation.** `TimeSeriesSplit` with 3 folds on the training set, scored by F1, for the RandomForest only.
10. **Evaluation.** Accuracy, precision, recall, F1, and average precision on the anomaly class; confusion matrices; a per-series breakdown; event-level recall per anomaly window; feature importances; and a final 3-row prediction demo.

## 6. Dataset

| Series | Rows | Date range | Mean | Std | Min | Max |
|---|---|---|---|---|---|---|
| Machine temperature | 22,695 | 2013-12-02 21:15 to 2014-02-19 15:25 | 85.93 | 13.75 | 2.08 | 108.51 |
| EC2 CPU utilisation | 4,032 | 2014-02-14 14:27 to 2014-02-28 14:22 | 43.11 | 4.30 | 34.77 | 68.09 |
| **Combined** | **26,727** | — | — | — | — | — |

- **Spacing:** 5 minutes (median) in both series.
- **Missing values:** 0 in every column. **Exact duplicate rows:** 0 in the combined frame.
- **Labelled anomaly windows (6):**

| Series | Window start | Window end | Labelled points |
|---|---|---|---|
| Machine temperature | 2013-12-10 06:25 | 2013-12-12 05:35 | 567 |
| Machine temperature | 2013-12-15 17:50 | 2013-12-17 17:00 | 567 |
| Machine temperature | 2014-01-27 14:20 | 2014-01-29 13:30 | 567 |
| Machine temperature | 2014-02-07 14:55 | 2014-02-09 14:05 | 567 |
| EC2 CPU | 2014-02-18 16:02 | 2014-02-19 08:42 | 201 |
| EC2 CPU | 2014-02-24 10:17 | 2014-02-25 02:57 | 201 |

- **Label balance:** 2,670 anomaly points (9.99%) vs 24,057 normal points (90.01%). Per series: machine temperature 2,268 anomalies (9.99%), EC2 402 anomalies (9.97%).
- **First differences:** machine temperature mean 0.001, std 1.076, max abs 19.881; EC2 mean −0.004, std 5.078, max abs 30.276.
- **Daily mean, machine temperature:** the first anomaly window is visible in the daily means — 10 Dec 2013 drops to 56.95 after 72.46 on 9 Dec, then 93.55 on 11 Dec (first 10 days: 80.27, 82.44, 83.30, 71.99, 85.84, 86.55, 77.90, 72.46, 56.95, 93.55).
- **Files in this folder:** `ec2_cpu_utilization_5f5533.csv`, `machine_temperature_system_failure.csv`, `anomaly_windows.csv`.

![Machine temperature over time](figures/fig01_machine_temperature_over_time.png)

![EC2 CPU utilisation over time](figures/fig02_ec2_cpu_utilisation_over_time.png)

![Value distribution by series](figures/fig03_value_distribution_by_series.png)

![Machine temperature daily mean](figures/fig04_machine_temperature_daily_mean.png)

## 7. Results

Test set: 13,375 rows — 12,040 normal, 1,335 anomaly (9.98%). All metrics below are on the **anomaly class** unless stated otherwise.

### Detector comparison (test set)

| Model | Accuracy | Precision | Recall | Anomaly F1 | Avg precision |
|---|---:|---:|---:|---:|---:|
| **RandomForest** | 0.8518 | 0.3218 | 0.4375 | **0.3708** | 0.2754 |
| IsolationForest | 0.8076 | 0.2690 | 0.5401 | 0.3592 | 0.2394 |
| Rolling z-score | 0.8899 | 0.1297 | 0.0180 | 0.0316 | 0.1244 |
| Dummy (always normal) | 0.9002 | 0.0000 | 0.0000 | 0.0000 | 0.0998 |

Read the table in the right order: **F1 is the headline, accuracy is not.** The dummy has the highest accuracy (0.9002) and an F1 of 0.0 — it detects nothing. RandomForest is the best detector by anomaly F1 (0.3708), narrowly ahead of IsolationForest (0.3592), which has higher recall (0.5401) but lower precision (0.2690). The rolling z-score is effectively useless (F1 0.0316).

### Confusion matrices (test set, [[TN, FP], [FN, TP]])

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| RandomForest | 10,809 | 1,231 | 751 | 584 |
| IsolationForest | 10,081 | 1,959 | 614 | 721 |
| Rolling z-score | 11,879 | 161 | 1,311 | 24 |

RandomForest catches 584 of 1,335 anomaly points (43.75%) at the cost of 1,231 false alarms among 12,040 normal points. IsolationForest catches more (721) but raises 1,959 false alarms. The z-score detector is conservative to a fault: only 161 false alarms, but only 24 true detections.

### RandomForest classification report (test set)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 (normal) | 0.9350 | 0.8978 | 0.9160 | 12,040 |
| 1 (anomaly) | 0.3218 | 0.4375 | 0.3708 | 1,335 |
| Macro avg | 0.6284 | 0.6676 | 0.6434 | 13,375 |
| Weighted avg | 0.8738 | 0.8518 | 0.8616 | 13,375 |

### Per-series test results

| Series | Model | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Machine temperature | RandomForest | 0.3218 | 0.5150 | 0.3961 |
| Machine temperature | IsolationForest | 0.5447 | 0.4894 | 0.5156 |
| EC2 CPU | RandomForest | 0.0000 | 0.0000 | **0.0000** |
| EC2 CPU | IsolationForest | 0.0999 | 0.8259 | 0.1783 |

The headline F1 hides a split: RandomForest's anomaly detections come entirely from the machine-temperature series — on EC2 test rows it flags **no anomaly point at all** (F1 0.0). IsolationForest is the only detector that finds EC2 anomalies (recall 0.8259), though at low precision (0.0999).

### Event-level recall (windows in the test set)

A window counts as detected if at least one point inside it is flagged. Only 3 of the 6 windows fall in the test half (the split is chronological per series).

| Window | Points in test | RF flagged | ISO flagged | RF detected | ISO detected |
|---|---|---:|---:|---:|---|---|
| 2014-01-27 machine temperature | 567 | 234 | 48 | Yes | Yes |
| 2014-02-07 machine temperature | 567 | 350 | 507 | Yes | Yes |
| 2014-02-24 EC2 CPU | 201 | 0 | 166 | No | Yes |

**Event recall: RandomForest 2 / 3, IsolationForest 3 / 3.**

### Feature importance (RandomForest)

| Feature | Importance |
|---|---:|
| roll1d_std | 0.4207 |
| roll1d_mean | 0.3050 |
| roll1h_mean | 0.1144 |
| value | 0.0700 |
| roll1h_range | 0.0379 |
| roll1h_std | 0.0295 |
| dev_from_median | 0.0154 |
| abs_diff1 | 0.0042 |
| diff1 | 0.0029 |

The 1-day rolling statistics dominate (roll1d_std 0.4207 + roll1d_mean 0.3050 = 0.7257 of total importance): anomalies here show up as sustained level/volatility shifts over a day, not as single-point jumps — consistent with the z-score detector's failure.

![Precision-recall curves, test set](figures/fig05_precision_recall_curves.png)

![RandomForest feature importance](figures/fig06_randomforest_feature_importance.png)

## 8. Validation

- **Time-series cross-validation (RandomForest, train only):** `TimeSeriesSplit` with 3 folds, scored by F1: folds **[0.6393, 0.0, 0.1807]**, mean **0.2733**.
- **Train/test gap:** CV mean F1 0.2733 vs test anomaly F1 0.3708 — a gap of **+0.0975 in favour of the test set**. The model does **not** overfit in the usual sense (test beats the CV mean); the honest reading is the opposite problem — the CV folds are unstable, with one fold scoring F1 0.0 and another 0.6393. Which anomalies fall into a given fold dominates the score, because the labelled windows are few (6) and long.
- **Over/underfit verdict: underfit / ceiling-limited, not overfit.** No detector reaches high F1; the best test F1 is 0.3708 and the notebook's quality gate verdict is "ceiling-limited" (best F1 below 0.95). The ceiling comes from the labelling: windows last 16–47 hours and every point inside a window is labelled anomalous, including ordinary readings, so point-wise precision and recall stay modest for any detector. The model is limited by the label definition and by the small number of distinct anomaly events, not by memorising the training data.
- **The dummy comparison (accuracy trap, stated plainly):** Dummy (always normal) test accuracy **0.9002** > RandomForest test accuracy **0.8518**, while dummy anomaly F1 is 0.0 and dummy anomaly recall is 0.0. Accuracy rewards doing nothing on this data; F1 on the anomaly class is the only honest headline, and it is 0.3708 — modest.
- **Leakage check:** all features are trailing (past-only) windows; the split is chronological per series; the z-score threshold (3.857) is computed on train only. No future information leaks into any row.

## 9. Final Prediction Demo + Verdict

The final notebook cell runs the best detector (RandomForest, test anomaly F1 0.3708) on the first 3 held-out test rows, taken in order, with the true label next to each:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | normal | normal | CORRECT |
| 2 | normal | normal | CORRECT |
| 3 | normal | normal | CORRECT |

**Result: 3 / 3 correct.**

**Honest verdict on the demo:** all three sampled rows were normal, so the demo shows the detector correctly leaving normal rows alone — it does **not** demonstrate an anomaly catch. The detector's real anomaly performance is its test recall of 0.4375 (584 of 1,335 anomaly points) and its event recall of 2 of 3 test windows. A 3-row demo on a 90%-normal test set is expected to be all-normal; the demo is a smoke test of the prediction path, not evidence of detection quality.

## 10. Future Plan

1. **Fix the label definition before chasing a better model.** Score detectors against window-onset or event-level labels (first flagged point vs window start) instead of labelling every point in a 16–47 h window anomalous; the current labelling caps point-wise F1 for any method.
2. **Use the unsupervised detector where the supervised one fails.** IsolationForest is the only method that detects EC2 anomalies (recall 0.8259); an ensemble or a per-series detector choice would beat either model alone on this data.
3. **Tune the decision threshold.** RandomForest's 0.5 default threshold was never tuned; a precision-recall trade-off sweep on the validation folds could trade some of the 1,231 false alarms for recall, or vice versa, depending on the cost of a missed failure vs a false alarm.
4. **Add sequence models.** The 1-day rolling features dominate importance, which suggests the signal is sequential; an LSTM autoencoder or a forecasting-residual detector (predict the next value, flag large residuals) is the natural next step — but it must be judged on the same anomaly-F1 and event-recall metrics, not on accuracy.
5. **More anomaly events.** Six windows is a small evaluation base — one fold of the time-series CV scored F1 0.0. More labelled series, or labelled windows from additional NAB series, would stabilise validation.
6. **Per-series normalisation.** The two series live on different scales (temperature mean 85.93, CPU mean 43.11); standardising features per series before a single joint model may help the EC2 side, where RandomForest currently scores F1 0.0.

## 11. References

- Numenta Anomaly Benchmark (NAB) — stated in the notebook as the origin of the two series (machine temperature with a system failure; EC2 CPU utilisation) and their labelled anomaly windows.
- scikit-learn documentation — `RandomForestClassifier`, `IsolationForest`, `DummyClassifier`, `TimeSeriesSplit`, `cross_val_score`, and the precision/recall/F1 and average-precision metrics used throughout.
- Project notebook: `53-time-series-anomaly-detection-github.ipynb` (34 code cells, executed, outputs stored).
- Project data files: `ec2_cpu_utilization_5f5533.csv`, `machine_temperature_system_failure.csv`, `anomaly_windows.csv`.
- Results file: `results_summary.csv` (written by the notebook; all headline numbers in this report match it exactly).

## 12. Reproducibility

- **Environment:** Python 3 with pandas, numpy, matplotlib, seaborn, scikit-learn.
- **Notebook:** `53-time-series-anomaly-detection-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, 0 error outputs; run top to bottom in order. The last cell is the final prediction demo (3 / 3 correct, all rows normal).
- **Seeds:** `random_state=42` for both RandomForest (300 trees) and IsolationForest (200 trees); no other randomness.
- **Data:** place `ec2_cpu_utilization_5f5533.csv`, `machine_temperature_system_failure.csv`, and `anomaly_windows.csv` in the same folder as the notebook (the loader also checks `../input/`). No other inputs are needed.
- **Deterministic steps:** trailing rolling features only; chronological midpoint split per series; z-score threshold (3.857) from the 99th percentile of |z| on train; IsolationForest contamination set to the train anomaly rate (0.0998).
- **Outputs:** `results_summary.csv` is regenerated by the notebook (cell 31) and contains the four models' accuracy, precision, recall, F1, average precision, and the RandomForest CV score (0.2733). Figures in `figures/` are the PNG outputs stored in the executed notebook.
- **Headline numbers to check against:** RandomForest anomaly F1 0.3708, accuracy 0.8518, precision 0.3218, recall 0.4375, average precision 0.2754, CV F1 0.2733; Dummy accuracy 0.9002, anomaly F1 0.0.

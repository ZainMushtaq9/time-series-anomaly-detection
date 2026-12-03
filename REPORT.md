# Time-Series Anomaly Detection — Numenta Anomaly Benchmark (NAB)
## Complete Report
**Notebook:** `time-series-anomaly-detection.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**Method:** two real labelled series from the Numenta Anomaly Benchmark — a machine temperature series with a known system failure and an EC2 CPU utilisation series — with point-level labels built from the benchmark's labelled anomaly windows. Three detectors are compared on a chronological train/test split: IsolationForest on rolling features, a past-only rolling z-score detector, and a supervised RandomForest on the same features. No headline figure is stated beyond what the test set measured.
**No-markdown rebuild (user rule):** the notebook is 40 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the results below are the measured test-set numbers.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Numenta Anomaly Benchmark (NAB) — 2 real series: machine temperature with a system failure (22,695 rows, Dec 2013–Feb 2014) and EC2 CPU utilisation (4,032 rows, Feb 2014), both at 5-minute spacing |
| Labels | 6 labelled anomaly windows (4 machine-temperature, 2 EC2), 2,670 labelled anomaly points, 9.99% of all rows |
| Models | IsolationForest (n_estimators=200, contamination = train anomaly rate), rolling z-score (past-only 1-day window, threshold = 99th percentile of train |z|), RandomForest (n_estimators=300, class_weight=balanced) |
| Features (9) | value, 1-hour rolling mean/std, 1-day rolling mean/std, first difference, absolute first difference, deviation from 1-hour rolling median, 1-hour rolling range |
| Split | Chronological: first 50% of each series = train (13,352 rows), last 50% = test (13,353 rows, 1,335 anomaly points) |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports, loads both series and the labelled anomaly windows, builds point labels (1 = inside a labelled window), prints row and anomaly counts.
- **Cells 1–30:** EDA 1–30 (see §3).
- **Cell 31:** rolling feature engineering (9 features per point), warm-up rows dropped.
- **Cell 32:** chronological 50/50 split per series; majority baseline computed.
- **Cell 33:** IsolationForest fit on train only, scored on test.
- **Cell 34:** rolling z-score detector, past-only window, threshold from train.
- **Cell 35:** supervised RandomForest on the same features.
- **Cell 36:** model comparison table, confusion matrices, precision–recall curves.
- **Cell 37:** event-level recall per labelled window in the test half.
- **Cell 38:** RandomForest feature importance, anomaly-score distribution.
- **Cell 39:** run summary written to `outputs/models/run_summary.txt`.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Numenta Anomaly Benchmark (NAB), real series |
| Local copies in this repo | `data/machine_temperature_system_failure.csv` (22,695 rows, 732 KB), `data/ec2_cpu_utilization_5f5533.csv` (4,032 rows, 119 KB), `data/anomaly_windows.csv` (the 6 labelled windows) |
| Rows | **26,727** (22,695 + 4,032); **26,705** after the rolling warm-up drop |
| Columns | **timestamp, value** per series + `is_anomaly` (1 = inside a labelled window) |
| Sampling | 5-minute spacing (median interval 5 minutes in both series) |
| Labelled anomaly points | **2,670 (9.99%)** — machine temperature 2,268 (9.99%), EC2 CPU 402 (9.97%) |
| Labelled windows | 6 — machine temperature: 10–12 Dec 2013, 15–17 Dec 2013, 27–29 Jan 2014, 7–9 Feb 2014; EC2: 18–19 Feb 2014, 24–25 Feb 2014 |
| Missing values | **0** in every column |
| Duplicated rows | 0; 0 duplicated timestamps per series |
| Train / test split | Chronological 50/50 per series → train **13,352**, test **13,353** (test: 1,335 anomaly points, 12,018 normal) |
### Series behaviour
Machine temperature is a slow, smooth signal (lag-1 autocorrelation 0.997) that falls sharply during the failure windows: normal mean 88.36, anomaly mean 64.02, minimum 2.08 inside a window. EC2 CPU utilisation is noisy (lag-1 autocorrelation 0.304) and its anomalies are short upward spikes: normal mean 43.05, anomaly mean 43.69, maximum 68.09 inside a window vs 56.41 outside. The two series therefore test opposite failure shapes — a long level drop and brief spikes.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart).
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 26,727 rows × 4 columns (timestamp, value, series, is_anomaly) |
| 2 | First 10 rows | `head(10)` | Real 5-minute readings from Dec 2013 |
| 3 | Last 10 rows | `tail(10)` | Series end Feb 2014, no truncation artefacts |
| 4 | Value summary by series | Descriptive statistics | Machine temp mean 85.93, EC2 mean 43.11 |
| 5 | Anomaly share per series | Counts, % and bar chart | 9.99% and 9.97% labelled anomaly points |
| 6 | Missing values and duplicates | Literal NaNs and duplicate counts | 0 missing, 0 duplicates, 0 duplicate timestamps |
| 7 | Machine temperature histogram | Value distribution | Broad, roughly flat between 70 and 100 |
| 8 | EC2 CPU histogram | Value distribution | Tight bell around 43, right tail to 68 |
| 9 | Time coverage | Start, end, span, interval | Machine temp 79.7 days, EC2 14.0 days, both 5-minute spacing |
| 10 | Machine temperature daily mean | Daily line chart | Slow drift down from ~87 to ~84, then back up |
| 11 | EC2 CPU daily mean | Daily line chart | Flat around 43 every day, no trend |
| 12 | Rolling mean (1-day) | Line chart with rolling mean | Rolling mean tracks the slow drift, not the spikes |
| 13 | Labelled windows table | Window starts, ends, durations | 6 windows, 16.7–47.5 hours each |
| 14 | Value stats by flag | Mean/std/min/max, normal vs anomaly | Machine temp anomaly mean 64.02 vs normal 88.36; EC2 almost unchanged (43.69 vs 43.05) |
| 15 | Autocorrelation | Lags 1, 12, 288 | Machine temp lag-1 0.997 (very smooth); EC2 lag-1 0.304 (noisy) |
| 16 | Hour-of-day profile, machine temp | Mean by hour + bar chart | Gentle daily cycle, 83.6 at 11:00 to 87.6 at 00:00 |
| 17 | Hour-of-day profile, EC2 | Mean by hour + bar chart | Almost flat, 42.8–43.6 across the day |
| 18 | Day-of-week means | Table + bar chart | Machine temp highest Wednesday (89.5), lowest Monday (81.0); EC2 lowest Thursday (40.9) |
| 19 | Value distribution by flag | Overlaid histograms | Machine temp anomaly mass sits far below normal; EC2 anomaly mass overlaps normal almost fully |
| 20 | Correlation heatmap | Value, abs difference, rolling std, flag | Rolling std correlates most with the flag; raw value barely does |
| 21 | Gaps between windows | Days between consecutive windows | Machine temp gaps 3.5, 40.9, 9.1 days; EC2 gap 5.1 days |
| 22 | Monthly means | Table | Machine temp Dec 86.79, Jan 84.67, Feb 86.67; EC2 Feb 43.11 |
| 23 | Machine temperature daily max | Daily line chart | Daily max stays near 100 except inside failure windows |
| 24 | Absolute first-difference distribution | Histogram | EC2 jumps average 3.77 per step, machine temp only 0.84 |
| 25 | First-difference stats by flag | Mean/std/max by flag | Anomaly steps are only slightly larger than normal steps on both series |
| 26 | Rolling z-score by flag | Mean/std/max of |z| by flag | Mean |z| 1.34 (anomaly) vs 1.09 (normal) on machine temp — a weak separation |
| 27 | Anomaly points by month | Table + bar chart | Machine temp anomalies in Dec, Jan, Feb; EC2 only in Feb |
| 28 | Value quantiles | 1–99% quantiles per series | Machine temp 1% = 43.9, 99% = 103.6; EC2 1% = 35.6, 99% = 55.5 |
| 29 | Lag-1 scatter | Value vs next value (1,500 sampled points) | Machine temp hugs the diagonal; EC2 is a diffuse cloud |
| 30 | EDA summary table | Rows, anomaly share, mean, std per series | Both series ~10% labelled anomalies; machine temp std 13.75, EC2 std 4.30 |
**Main EDA conclusions:** the two series fail in opposite ways — machine temperature drops and stays low for 1–2 days, EC2 spikes briefly upward. Raw value alone separates the machine-temperature failure (EDA 14, 19) but not the EC2 spikes, so rolling features carry the detection. Consecutive readings are nearly identical for machine temperature (lag-1 autocorrelation 0.997) and nearly unrelated for EC2 (0.304), which is why the same detector behaves differently on the two series.
---
## 4. Models
| Step | Settings |
|---|---|
| Features | 9 rolling / difference features (§1), computed per series on 5-minute readings |
| Labels | 1 = timestamp inside a labelled anomaly window, 0 = outside |
| Train / test split | Chronological 50/50 per series, seed 42 → train 13,352, test 13,353 |
| IsolationForest | `n_estimators=200, contamination=train anomaly rate (0.0999), random_state=42`, fit on train features only |
| Rolling z-score | Past-only 1-day (288-step) rolling mean/std, threshold = 99th percentile of |z| on train |
| RandomForest | `n_estimators=300, random_state=42, class_weight=balanced`, trained on train labels |
---
## 5. Results — anomaly class, test set n=13,353 (1,335 anomaly points)
"Verified" is what this project measured by running the code (chronological test half, seed 42). **The verified result: the supervised RandomForest is the best detector (F1 0.3874), the unsupervised IsolationForest is close behind (F1 0.3357), and the rolling z-score detector fails (F1 0.0315).**
| Method | Accuracy | Precision (anomaly) | Recall (anomaly) | F1 (anomaly) | Avg precision |
|---|---|---|---|---|---|
| RandomForest | 0.8529 | **0.3319** | 0.4652 | **0.3874** | **0.2986** |
| IsolationForest | 0.8065 | 0.2556 | **0.4891** | 0.3357 | 0.2278 |
| Rolling z-score | 0.8895 | 0.1270 | 0.0180 | 0.0315 | 0.1247 |
| Majority baseline (always predict normal) | **0.9000** | 0.0000 | 0.0000 | 0.0000 | — |
Full table: `outputs/tables/model_comparison.csv`. Precision–recall table: `outputs/tables/pr_auc.csv`.
**Read plainly:** point-level accuracy is misleading here — the always-normal baseline scores the highest accuracy (0.9000) while detecting nothing, because 90% of test points are normal. Precision and recall on the anomaly class are the honest measures, and on those the best detector (RandomForest) still only reaches precision 0.3319 and recall 0.4652: about two of every three flagged points are false alarms, and over half of the labelled anomaly points are missed. The rolling z-score detector is a clear failure (recall 0.0180): its 1-day baseline adapts to the long failure windows, so the sustained level drop stops looking anomalous after the first hours. No detector here is good enough to trust on its own; the honest headline is a modest F1 of 0.39, not a high accuracy.
---
## 6. Model validation
### 6.1 Confusion matrices (test set, n=13,353; rows = true, columns = predicted)
| | Predicted normal | Predicted anomaly |
|---|---|---|
| **IsolationForest — true normal** | 10,116 | 1,902 |
| **IsolationForest — true anomaly** | 682 | 653 |
| **RandomForest — true normal** | 10,768 | 1,250 |
| **RandomForest — true anomaly** | 714 | 621 |
Chart: `outputs/figures/confusion_matrices.png`. Both detectors miss roughly half the anomaly points and raise 1,250–1,902 false alarms — the cost of flagging part of very long labelled windows.
### 6.2 Precision–recall curves
| Method | Average precision |
|---|---|
| RandomForest | **0.2986** |
| IsolationForest | 0.2278 |
| Rolling z-score | 0.1247 |
Chart: `outputs/figures/precision_recall_curves.png`. All three curves sit far below 1.0 at every recall level: there is no threshold that gives both high precision and high recall on these windows.
### 6.3 Event-level recall (labelled windows in the test half)
Full table: `outputs/tables/event_recall.csv`. A window counts as detected if at least one point inside it is flagged.
| Series / window | Points in test | IsolationForest flagged | RandomForest flagged |
|---|---|---|---|
| Machine temp, 27–29 Jan 2014 | 567 | 60 — detected | 255 — detected |
| Machine temp, 7–9 Feb 2014 | 567 | 452 — detected | 366 — detected |
| EC2 CPU, 24–25 Feb 2014 | 201 | 141 — detected | 0 — **missed** |
**IsolationForest event recall 3/3 (1.000); RandomForest event recall 2/3 (0.667).** Point-level scores understate the detectors: the unsupervised method finds every labelled event, including the EC2 spike window the supervised model misses entirely — the RandomForest learned mostly from the machine-temperature drop (the larger series) and does not transfer to short EC2 spikes.
### 6.4 Feature importance (RandomForest)
Full table: `outputs/tables/feature_importance.csv`. Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | 1-day rolling std | 0.4133 |
| 2 | 1-day rolling mean | 0.3101 |
| 3 | 1-hour rolling mean | 0.1204 |
| 4 | Raw value | 0.0679 |
| 5 | 1-hour rolling range | 0.0355 |
The 1-day rolling spread and level dominate — the detectors key on a sustained change in level and spread, not on single-point jumps (first-difference importance is under 0.01). Chart: `outputs/figures/iso_score_distribution.png` shows anomaly scores separate only partially by true label.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (19 files)
| File | Content |
|---|---|
| `eda05_anomaly_share.png` | Labelled anomaly share per series |
| `eda07_machine_temp_hist.png` | Machine temperature value distribution |
| `eda08_ec2_hist.png` | EC2 CPU value distribution |
| `eda10_machine_daily_mean.png` | Machine temperature daily mean |
| `eda11_ec2_daily_mean.png` | EC2 CPU daily mean |
| `eda12_machine_rolling.png` | Machine temperature with 1-day rolling mean |
| `eda16_machine_hourly.png` | Machine temperature mean by hour of day |
| `eda17_ec2_hourly.png` | EC2 CPU mean by hour of day |
| `eda18_weekday_means.png` | Mean value by day of week |
| `eda19_value_by_flag.png` | Value distribution by labelled flag |
| `eda20_correlation_heatmap.png` | Correlation of value, change, spread and flag |
| `eda23_machine_daily_max.png` | Machine temperature daily max |
| `eda24_abs_diff_hist.png` | Absolute first-difference distribution |
| `eda27_anomaly_by_month.png` | Labelled anomaly points per month |
| `eda29_lag_scatter.png` | Lag-1 scatter per series |
| `confusion_matrices.png` | Confusion matrices, IsolationForest and RandomForest |
| `feature_importance.png` | RandomForest feature importance |
| `iso_score_distribution.png` | IsolationForest score by true label |
| `precision_recall_curves.png` | Precision–recall curves for all three detectors |
### Tables — `outputs/tables/` (21 files)
| File | Content |
|---|---|
| `eda04_value_describe.csv` | Value summary by series |
| `eda05_anomaly_counts.csv` | Labelled anomaly counts and shares |
| `eda06_missing_values.csv` | Missing values per column |
| `eda09_time_coverage.csv` | Time coverage per series |
| `eda13_anomaly_windows.csv` | Labelled windows with durations |
| `eda14_value_by_anomaly.csv` | Value stats by labelled flag |
| `eda16_machine_hourly.csv` | Machine temperature mean by hour |
| `eda17_ec2_hourly.csv` | EC2 CPU mean by hour |
| `eda18_weekday_means.csv` | Mean value by day of week |
| `eda20_correlation_matrix.csv` | Correlation matrix |
| `eda22_monthly_means.csv` | Monthly mean values |
| `eda25_abs_diff_by_anomaly.csv` | First-difference stats by flag |
| `eda26_abs_z_by_anomaly.csv` | Rolling |z| stats by flag |
| `eda27_anomaly_by_month.csv` | Labelled anomaly points per month |
| `eda28_value_quantiles.csv` | Value quantiles per series |
| `eda30_summary.csv` | EDA summary table |
| `engineered_features.csv` | All 26,705 engineered rows with 9 features |
| `event_recall.csv` | Event-level detection per test-half window |
| `feature_importance.csv` | RandomForest feature importance |
| `model_comparison.csv` | Accuracy, precision, recall, F1 per method + baseline |
| `pr_auc.csv` | Average precision per method |
### Other files in this folder
| File | Content |
|---|---|
| `time-series-anomaly-detection.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/machine_temperature_system_failure.csv` | Machine temperature series (22,695 rows) |
| `data/ec2_cpu_utilization_5f5533.csv` | EC2 CPU utilisation series (4,032 rows) |
| `data/anomaly_windows.csv` | The 6 labelled anomaly windows |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Point accuracy misleads.** The always-normal baseline has the highest accuracy (0.9000) and detects nothing. Judge the detectors on anomaly precision/recall and event recall, not accuracy.
2. **Long labelled windows inflate the anomaly share.** Each window lasts 16–47 hours, so ~10% of all points are labelled anomalous; point-level recall mostly measures how much of each window a detector flags, not whether it found the event.
3. **Only two series, one split.** Results come from a single chronological 50/50 split of two series. A different split or a different series would give different numbers; no cross-validation across series is possible with two series.
4. **The z-score detector adapts to the fault.** Its 1-day baseline absorbs the sustained temperature drop, which is why its recall is 0.0180. A shorter window or a frozen baseline would behave differently.
5. **The supervised model does not transfer across series.** RandomForest misses the only EC2 window in the test half (0 of 201 points flagged) after learning mostly from the larger machine-temperature series.
6. **Labels are windows, not points.** Every point inside a window is labelled anomalous, including hours of ordinary readings at the window edges, so even a perfect detector scores imperfect point-level precision.
7. **Not a monitoring tool.** This is a learning / portfolio notebook. It must not be used to monitor real machines or cloud servers, or to make operational decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 53-time-series-anomaly-detection
# 2. Use the project Python environment (pandas, matplotlib, scikit-learn)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
time-series-anomaly-detection.ipynb \
--output time-series-anomaly-detection.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads the two CSVs and `data/anomaly_windows.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---

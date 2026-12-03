# Time-Series Anomaly Detection — Numenta Anomaly Benchmark (NAB)
An ML notebook, with a full 30-cell EDA,
anomaly detection on two real labelled series and honest point-level and event-level evaluation.
- **Dataset:** Numenta Anomaly Benchmark — machine temperature with a system failure (22,695 rows) + EC2 CPU utilisation (4,032 rows), 5-minute spacing, 6 labelled anomaly windows (2,670 points, 9.99%)
- **Notebook:** `time-series-anomaly-detection.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, chronological test set n=13,353, 1,335 anomaly points, seed 42)
The best detector is the supervised RandomForest (F1 0.3874); the unsupervised IsolationForest is close (F1 0.3357); the rolling z-score detector fails (F1 0.0315).
| Method | Accuracy | Precision (anomaly) | Recall (anomaly) | F1 (anomaly) | Avg precision |
|---|---|---|---|---|---|
| RandomForest | 0.8529 | 0.3319 | 0.4652 | **0.3874** | 0.2986 |
| IsolationForest | 0.8065 | 0.2556 | 0.4891 | 0.3357 | 0.2278 |
| Rolling z-score | 0.8895 | 0.1270 | 0.0180 | 0.0315 | 0.1247 |
| Majority baseline (always normal) | 0.9000 | 0.0000 | 0.0000 | 0.0000 | — |
Event recall on the 3 labelled windows in the test half: IsolationForest 3/3, RandomForest 2/3 (it misses the EC2 spike window entirely). Confusion matrix, test set: IsolationForest [[10116, 1902], [682, 653]]; RandomForest [[10768, 1250], [714, 621]].
**Read plainly:** accuracy misleads here — the always-normal baseline scores the highest accuracy (0.9000) while detecting nothing. The honest headline is a modest F1 of 0.39, and the z-score detector's 1-day baseline adapts to the long failure windows, which is why its recall is only 0.0180 — see `REPORT.md` §5 and §8.
## Graphs
![Anomaly share](outputs/figures/eda05_anomaly_share.png)
![Value by flag](outputs/figures/eda19_value_by_flag.png)
![Confusion matrices](outputs/figures/confusion_matrices.png)
![Feature importance](outputs/figures/feature_importance.png)
![Precision-recall curves](outputs/figures/precision_recall_curves.png)
![Anomaly score distribution](outputs/figures/iso_score_distribution.png)
## What's inside
- `time-series-anomaly-detection.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
rolling feature engineering, IsolationForest, rolling z-score and RandomForest detectors, point-level and event-level evaluation
- `data/machine_temperature_system_failure.csv` — machine temperature series (22,695 rows)
- `data/ec2_cpu_utilization_5f5533.csv` — EC2 CPU utilisation series (4,032 rows)
- `data/anomaly_windows.csv` — the 6 labelled anomaly windows
- `outputs/figures/` — 19 PNG charts
- `outputs/tables/` — 21 CSV tables (model comparison, event recall, feature importance, …)
## How to run
```bash
cd 53-time-series-anomaly-detection
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
time-series-anomaly-detection.ipynb \
--output time-series-anomaly-detection.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.

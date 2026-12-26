# Zenodo CPES preprocessing

The preprocessing scripts target the event-based dataset in
[Zenodo record 7934270](https://zenodo.org/records/7934270).

Place the extracted Zenodo CSV tree under
`data/raw/Data Anomaly Detection in Cyber-Physical Energy Systems/`, then run
from the repository root:

```powershell
py -3.11 -m preprocessing.process_cpes
```

Render the figures and linked CSV tables from the processed summary:

```powershell
py -3.11 -m preprocessing.eda.cpes
```

Run the full Zenodo CPES EDA checklist from the raw CSVs:

```powershell
py -3.11 -m preprocessing.eda.cpes_checklist
```

This writes `results/tables/cpes_eda_report.md`, the checklist status table,
the data dictionary, source samples, quality/statistics/domain/window tables,
and figures under `results/figures/eda/`. Physical-sensor-only checklist items
are explicitly marked not applicable because this dataset contains agent
message events rather than identified electrical sensor channels.

The loader preserves the source columns and adds a UTC `timestamp`, source
category/file, and normalized target. Zenodo's row labels use `1` for normal
and `-1` for anomalous; the processed `anomaly` column maps these to `0` and
`1`, respectively, while `anomaly_raw` retains the source value. The `date`
column remains unchanged. Values above `1e11` are interpreted as milliseconds
when constructing `timestamp`; this handles mixed-unit timestamps found in
`500_p.csv`.

The two topology-anomaly CSVs have no row-level target in the source. They are
preserved with a null `anomaly` field and placed under the separate
`unlabeled` output tree rather than assigned invented ground truth.

Outputs:

- `data/processed/cpes/cleaned/`: sorted rows with exact duplicate records
  removed and numeric model-feature gaps imputed from normal training rows.
- `data/processed/cpes/feature_engineered/`: cleaned rows plus elapsed and
  cyclical UTC time features.
- `data/windows/cpes/`: per-source CSV partitions using global chronological
  boundaries. `train/` contains only normal rows, while
  `train_excluded_anomalies/` retains labeled anomalies from the training time
  range without exposing them to model training. Validation and test preserve
  available labels. Unlabeled topology streams remain separate.
- `results/tables/cpes_processed_summary.md`: row counts, source-label counts,
  timestamp normalization, feature quality, split boundaries, and per-file
  results.
- `results/tables/cpes_eda_report.md`: checklist-oriented dataset overview,
  dictionary, quality checks, descriptive statistics, domain and outlier
  analyses, time-series diagnostics, window feasibility, and limitations.
- `results/tables/cpes_processed_file_stats.csv` and
  `results/tables/cpes_processed_split_stats.csv`: structured chart source data.
- `results/figures/eda/cpes_processed_*.png`: per-source labels, split counts,
  timestamp coverage, and feature quality.

The source contains irregular message events, not a regular fixed-rate signal;
therefore the pipeline makes chronological row partitions and does not invent a
fixed sliding-window duration. LEAD processing still requires its own raw CSV
under `data/raw/lead/`; no LEAD file is included in this Zenodo upload.

Raw, processed, and split data are intentionally ignored by Git because of
their size. Share those data artifacts separately from the code branch.

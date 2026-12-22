# Zenodo 7934270 preprocessing summary

Source: [Data Anomaly Detection in Cyber-Physical Energy Systems](https://zenodo.org/records/7934270).

- Raw CSV files processed: 15
- Labeled source files: 13
- Input rows before exact-duplicate removal: 3,723,676
- Source label mapping: `1 -> 0` (normal), `-1 -> 1` (anomaly).
- `Topology anomalies` has no row-level `anomaly` field in the source; those rows remain unlabeled and are written separately.
- Original `date` and identifiers are preserved. `timestamp` is UTC; epoch values above 1e11 are interpreted as milliseconds.
- Model features exclude the target, timestamps, IDs, and coded agent/message identifiers. Exact anomaly values are preserved; no clipping.
- Splits use global chronological boundaries over labeled rows. Training keeps only normal rows; validation and test retain both labels.
- Train cutoff (UTC): `2019-04-23T03:25:02.685884672+00:00`
- Validation cutoff (UTC): `2019-04-29T16:30:08.673731840+00:00`
- Event streams are irregular; outputs are row-level chronological partitions, not fabricated fixed-width windows.
- Rows written to train / train-period anomalies excluded from training / valid / test: 986,682 / 74,367 / 227,367 / 227,368
- Unlabeled topology rows written separately: 2,207,892
- Exact duplicates removed: 0
- Feature cells imputed from normal training rows: 11,481
- Missing values remaining in selected model features: 0
- LEAD was not processed: no LEAD CSV was present under `data/raw/lead`.

| File | Scenario | Rows | Columns | Features | Normal | Anomaly | Unlabeled | Duplicates removed | Imputed feature cells | ms dates normalized | Missing features | UTC time range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anomalies in communication behavior/15m_2012_50p.csv | communication_behavior | 119,478 | 126 | 117 | 104,635 | 14,843 | 0 | 0 | 6,121 | 0 | 0 | 2019-04-05T05:30:01.183340032+00:00 .. 2019-04-25T23:20:43.279165952+00:00 |
| Anomalies in communication behavior/1m_8996_50p.csv | communication_behavior | 160,887 | 126 | 117 | 120,004 | 40,883 | 0 | 0 | 5,360 | 0 | 0 | 2019-04-05T05:15:58.907939840+00:00 .. 2019-04-19T11:50:43.831080960+00:00 |
| Anomalies in the values/500_p.csv | value_anomalies | 193,089 | 91 | 82 | 163,049 | 30,040 | 0 | 0 | 0 | 165 | 0 | 2019-04-05T06:30:05.324107776+00:00 .. 2019-04-25T11:41:52.884367104+00:00 |
| Normal data/data_0.csv | normal | 101,008 | 133 | 123 | 101,008 | 0 | 0 | 0 | 0 | 0 | 0 | 2019-04-20T10:50:02.744119808+00:00 .. 2019-05-04T18:11:44.288851968+00:00 |
| Normal data/data_1.csv | normal | 60,400 | 133 | 123 | 60,400 | 0 | 0 | 0 | 0 | 0 | 0 | 2019-04-22T12:26:42.989094144+00:00 .. 2019-04-30T20:32:03.004591104+00:00 |
| Normal data/data_2.csv | normal | 98,116 | 133 | 123 | 97,215 | 901 | 0 | 0 | 0 | 0 | 0 | 2019-04-29T09:26:43.730804992+00:00 .. 2019-05-12T10:13:31.199693824+00:00 |
| Normal data/data_3.csv | normal | 113,757 | 133 | 123 | 113,757 | 0 | 0 | 0 | 0 | 0 | 0 | 2019-04-14T07:53:21.241906944+00:00 .. 2019-04-24T19:56:46.887942912+00:00 |
| Normal data/data_4.csv | normal | 175,503 | 133 | 123 | 175,495 | 8 | 0 | 0 | 0 | 0 | 0 | 2019-04-19T19:26:42.790988800+00:00 .. 2019-05-10T01:58:27.784573184+00:00 |
| Normal data/data_5.csv | normal | 135,888 | 133 | 123 | 135,795 | 93 | 0 | 0 | 0 | 0 | 0 | 2019-04-08T06:30:04.508701952+00:00 .. 2019-04-25T06:01:49.116309760+00:00 |
| Normal data/data_6.csv | normal | 83,320 | 133 | 123 | 83,320 | 0 | 0 | 0 | 0 | 0 | 0 | 2019-04-05T06:30:04.983994880+00:00 .. 2019-04-19T10:34:01.803083008+00:00 |
| Normal data/data_7.csv | normal | 97,656 | 133 | 123 | 97,656 | 0 | 0 | 0 | 0 | 0 | 0 | 2019-04-05T06:30:06.806571008+00:00 .. 2019-04-14T11:58:25.385958912+00:00 |
| Normal data/data_8.csv | normal | 35,513 | 133 | 123 | 35,471 | 42 | 0 | 0 | 0 | 0 | 0 | 2019-04-05T06:30:05.918704128+00:00 .. 2019-04-12T21:37:03.976762112+00:00 |
| Normal data/data_9.csv | normal | 141,169 | 133 | 123 | 141,169 | 0 | 0 | 0 | 0 | 0 | 0 | 2019-04-05T06:30:06.350672896+00:00 .. 2019-04-23T22:40:08.430381056+00:00 |
| Topology anomalies/agent_added.csv | topology_anomalies | 1,094,034 | 18 | 7 | 0 | 0 | 1,094,034 | 0 | 0 | 0 | 0 | 2019-04-29T09:26:44.264233216+00:00 .. 2019-05-12T10:13:31.181368832+00:00 |
| Topology anomalies/agent_removed.csv | topology_anomalies | 1,113,858 | 18 | 7 | 0 | 0 | 1,113,858 | 0 | 0 | 0 | 0 | 2019-04-29T09:26:43.774515200+00:00 .. 2019-05-12T10:13:31.172032+00:00 |

Outputs are written under `data/processed/cpes/` and `data/windows/cpes/`. Raw, processed, and split data are intentionally gitignored; share them separately or through a data artifact.

## Generated charts

- [Full EDA checklist report](./cpes_eda_report.md)
- [Per-file source table](./cpes_processed_file_stats.csv)
- [Split-count table](./cpes_processed_split_stats.csv)
- [Rows and labels by source file](../figures/eda/cpes_processed_rows_by_file.png)
- [Chronological split counts](../figures/eda/cpes_processed_splits.png)
- [Source time coverage](../figures/eda/cpes_processed_time_coverage.png)
- [Feature counts and imputations](../figures/eda/cpes_processed_feature_quality.png)

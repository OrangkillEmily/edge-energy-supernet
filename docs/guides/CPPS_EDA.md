# CPPS digital-substation dataset EDA

The uploaded archive is the **Cyber-Physical Power System Dataset for Cyber
Security of Digital Substations** (CPPS), not the CPES dataset named in
`configs/data_cpes_config.yaml`. It contains RTDS measurements, vIED resource
monitoring, PCAP files, and separate PCAP frame labels.
The archive accompanies N. Cibin et al., *IEEE Access* 14 (2026), DOI
`10.1109/ACCESS.2026.3699153`.

The extracted source CSVs and dataset documentation are kept under
`data/raw/cpps/`. The large PCAP captures are not extracted for this sensor EDA.
The original user-provided archive remains in `data/processed/`. The bundled
README cites the publication DOI above but does not include a separate public
download URL.

Run the loader and EDA from the repository root:

```powershell
python -m preprocessing.eda.cpps
```

The loader in `preprocessing/load_dataset.py` reads one RTDS
`*_rscad.csv` file or concatenates all such files below a directory. It also
provides a separate reader for PCAP frame-label CSVs. PCAP labels are not
time-aligned with RTDS rows and must not be interpreted as RTDS-sample anomaly
labels. `FLT_input` is summarized separately as the physical fault-command
signal.

The EDA writes the following tables and a summary report to `results/tables/`:

- `cpps_eda_overview.csv`: dataset/run counts, sampling, fault-command and
  aggregate PCAP label rates, and data-quality/noise-model caveats.
- `cpps_eda_stream_overview.csv`: file, row, column, and byte totals by source
  stream.
- `cpps_eda_file_inventory.csv`: per-file format, byte size, rows, columns, and
  column names for the extracted source tree.
- `cpps_eda_data_schema.csv`: definitions, units, observed storage types, and
  timestamp/target/identifier roles for every source column.
- `cpps_eda_structure_samples.csv`: first and last five rows from one
  representative file per available stream.
- `cpps_eda_column_quality.csv` and
  `cpps_eda_column_quality_summary.csv`: per-file and aggregate missing,
  non-finite, type-parse, dtype-mismatch, and invalid-value checks by column.
- `cpps_eda_duplicate_stats.csv`: per-file duplicate records, duplicate
  timestamps/frame sequences, and ordering issues.
- `cpps_eda_descriptive_stats.csv`: count, mean, median, standard deviation,
  variance, min/max, Q1/Q2/Q3, IQR, skewness, and Fisher excess kurtosis.
- `cpps_eda_sensor_stats.csv`: classifications and descriptive statistics for
  all six analog current/voltage channels and four digital status channels.
  Includes per-channel record counts, range, mean, standard deviation,
  quantiles, coverage, and candidate anomaly counts.
- `cpps_eda_sensor_run_stats.csv`: per-run channel statistics and data-quality
  flags.
- `cpps_eda_sensor_anomalies.csv`: per-run channels with candidate anomalies
  or quality issues. Analog candidates use a per-run robust z-score threshold
  of 8; digital statuses are checked against the `{0, 1}` domain. These are
  screening flags, not confirmed physical faults.
- `cpps_eda_sensor_synchronization.csv`: per-run cadence and alignment between
  relative `time` and UTC `formatted_datetime` (1 microsecond tolerance).
- `cpps_eda_sampling_stats.csv`: RTDS and vIED resource-monitor intervals.
- `cpps_eda_attack_label_stats.csv`: malicious-frame rate by labeled capture.
- `cpps_eda_summary.md`: ready-to-forward narrative summary and sensor table.

All channels in the wide-format RTDS files share the row timestamp, so they
have the same sampling cadence and are synchronized at the row level. The
separate relative and UTC time columns are also compared for each run. The EDA
does not claim synchronization between RTDS data, resource monitoring, and
PCAP frames.

It also writes twelve charts to `results/figures/eda/`: RTDS waveforms,
per-sensor distributions, RTDS/resource sampling intervals, attack-label
rates, digital-status rates, mean and standard deviation, observed ranges,
anomaly candidates, per-run sampling/synchronization, missing-value heatmap,
missing-value bar chart, and duplicate-record statistics.

The descriptive-statistics table covers numeric measurements and the binary
attack target. It excludes timestamps and identifiers such as `PID` and
`frame_number`. The PCAPNG files described by the source README are not
extracted in this workspace; network frame rates and packet timestamps are
therefore source-document context, not locally computed PCAP statistics.

The measurements are instantaneous EMT simulation outputs. The dataset
documentation does not specify a sensor-noise model or calibrated noise limits,
so sample-to-sample variation is reported as signal dynamics, not as measured
sensor noise. Missing values, non-finite values, repeated timestamps, and
off-cadence samples are reported separately as data-quality checks.

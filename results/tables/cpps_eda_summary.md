# CPPS digital-substation dataset: EDA summary

## 1. Dataset overview
- **Name:** Cyber-Physical Power System Dataset for Cyber Security of Digital Substations.
- **Source:** N. Cibin et al., *IEEE Access* 14 (2026), DOI: 10.1109/ACCESS.2026.3699153.
- **Purpose:** Evaluate cyber attacks and their impact on a digital-substation cyber-physical testbed, including reconnaissance, resource exhaustion, GOOSE injection, and Sampled Values injection.
- **Extracted data:** 209 files (206 CSV, 3 Markdown), 710,120,309 bytes (677.22 MiB). The source archive is `2026_10_19_CPPS_Dataset_CyberSec_DigitalSubstation_TUD.rar` (485,021,520 bytes)
- **Capture formats:** source files here are CSV/Markdown; the README describes 89 PCAPNG captures, but 0 PCAPNG files are currently extracted under the raw data directory.
- **Acquisition type:** RTDS bus measurements are EMT simulation outputs in a hardware-in-the-loop testbed. vIED host/process statistics are measured from the virtual machine; PCAPNG traffic was captured from the lab testbed and anonymized/sanitized in the published dataset.
- **RTDS period (UTC):** 2024-06-21 13:17:44.439400+00:00 to 2024-07-25 10:06:59.743400+00:00; nominal sample interval 1.6 ms (625 Hz).
- **vIED monitoring period (UTC):** 2024-06-21 13:17:08+00:00 to 2024-07-25 10:06:44+00:00; nominal interval 2 s (0.5 Hz).
- **PCAP timing:** no PCAPNG timestamps are analyzed here. The README describes SV traffic at 4,800 frames/s and approximately 9,600 frames/s during SV injection; this is a network frame rate, not RTDS sample frequency.

| Stream | Files | Total records | Columns/file | File size (MiB) |
|---|---:|---:|---:|---:|
| RTDS measurements | 80 | 3,600,000 | 12 | 474.78 |
| vIED resource monitor | 80 | 3,490 | 20 | 0.52 |
| PCAP frame labels | 46 | 21,681,923 | 2 | 201.90 |

The per-file byte size, record count, column count, and source columns are in [the file inventory](./cpps_eda_file_inventory.csv). The original archive is outside the extracted raw directory.

## 2. Data structure
- **RTDS timestamps:** `time` is relative seconds; `formatted_datetime` is UTC.
- **Target:** `label` in the PCAP frame-label CSV is the communication-attack target (0/1). RTDS samples have no direct target column; PCAP frame labels are not aligned to RTDS sample rows.
- **Identifiers:** raw RTDS CSVs have no sensor ID or device ID. Run/scenario identity is inferred from paths; `frame_number` identifies position in a PCAPNG, while `PID` identifies the vIED process.
- **Electrical measurements:** `I1_a/b/c` (kA) and `V1_a/b/c` (kV) are the bus-1 phase currents and voltages. The four remaining RTDS signals are binary fault/breaker/trip statuses.

### Column definitions and types
| Stream | Column | Meaning | Data type | Storage | Unit | Role |
|---|---|---|---|---|---|---|
| RTDS measurements | `time` | Elapsed time since first RTDS sample | numerical | float64 | s | timestamp |
| RTDS measurements | `formatted_datetime` | Absolute sample time in UTC | datetime | datetime64[ns, UTC] |  | timestamp |
| RTDS measurements | `I1_a` | Phase A current at bus 1 | numerical | float64 | kA | measurement |
| RTDS measurements | `I1_b` | Phase B current at bus 1 | numerical | float64 | kA | measurement |
| RTDS measurements | `I1_c` | Phase C current at bus 1 | numerical | float64 | kA | measurement |
| RTDS measurements | `V1_a` | Phase A voltage at bus 1 | numerical | float64 | kV | measurement |
| RTDS measurements | `V1_b` | Phase B voltage at bus 1 | numerical | float64 | kV | measurement |
| RTDS measurements | `V1_c` | Phase C voltage at bus 1 | numerical | float64 | kV | measurement |
| RTDS measurements | `FLT_input` | Fault command | categorical | float64; int64 |  | status |
| RTDS measurements | `CB1_state` | Circuit-breaker state | categorical | float64; int64 |  | status |
| RTDS measurements | `ied_trip_signal` | Physical IED circuit-breaker trip signal | categorical | float64; int64 |  | status |
| RTDS measurements | `vied_trip_signal` | Virtual IED circuit-breaker trip signal | categorical | float64; int64 |  | status |
| vIED resource monitor | `Timestamp` | Timestamp of resource sample | datetime | string/object |  | timestamp |
| vIED resource monitor | `CPU 1 Usage (%)` | CPU core 1 load | numerical | float64 | % | measurement |
| vIED resource monitor | `CPU 2 Usage (%)` | CPU core 2 load | numerical | float64 | % | measurement |
| vIED resource monitor | `CPU 3 Usage (%)` | CPU core 3 load | numerical | float64 | % | measurement |
| vIED resource monitor | `CPU 4 Usage (%)` | CPU core 4 load | numerical | float64 | % | measurement |
| vIED resource monitor | `RAM Usage (%)` | System RAM load | numerical | float64 | % | measurement |
| vIED resource monitor | `Network Sent (GiB)` | Cumulative system network sent | numerical | float64 | GiB | measurement |
| vIED resource monitor | `Network Received (GiB)` | Cumulative system network received | numerical | float64 | GiB | measurement |
| vIED resource monitor | `PID` | vIED process identifier | categorical | int64 |  | identifier |
| vIED resource monitor | `USER` | User running the vIED process | categorical | string/object |  | categorical |
| vIED resource monitor | `PR` | Process scheduling priority | numerical | int64 |  | process metric |
| vIED resource monitor | `NI` | Process nice value | numerical | int64 |  | process metric |
| vIED resource monitor | `VIRT` | Virtual memory used by process | numerical | int64 | KiB | measurement |
| vIED resource monitor | `RES` | Resident memory used by process | numerical | int64 | KiB | measurement |
| vIED resource monitor | `SHR` | Shared memory used by process | numerical | int64 | KiB | measurement |
| vIED resource monitor | `S` | Process state | categorical | string/object |  | categorical |
| vIED resource monitor | `%CPU` | vIED process CPU load (100% = one core) | numerical | float64 | % | measurement |
| vIED resource monitor | `%MEM` | vIED process share of physical memory | numerical | float64 | % | measurement |
| vIED resource monitor | `TIME+` | Cumulative process CPU time | duration | string/object | min:s | process metric |
| vIED resource monitor | `COMMAND` | Process name | categorical | string/object |  | categorical |
| PCAP frame labels | `frame_number` | 1-based frame position in matching PCAPNG | numerical | int64 |  | identifier |
| PCAP frame labels | `label` | Communication-based attack ground truth (1=malicious) | categorical | int64 |  | target |

### RTDS preview (first five and last five rows of one representative run)
| row_number | time | formatted_datetime | I1_a | I1_b | I1_c | V1_a | V1_b | V1_c | FLT_input | CB1_state | ied_trip_signal | vied_trip_signal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 2024-07-08 09:31:16.817000+00:00 | 0.225067 | -0.488281 | 0.259399 | 56.2563 | -267.168 | 210.912 | 0 | 1 | 0 | 0 |
| 2 | 0.0016 | 2024-07-08 09:31:16.818600+00:00 | 0.442505 | -0.427246 | -0.0152588 | 202.906 | -270.673 | 67.7672 | 0 | 1 | 0 | 0 |
| 3 | 0.0032 | 2024-07-08 09:31:16.820200+00:00 | 0.488281 | -0.198364 | -0.289917 | 277.944 | -178.649 | -99.295 | 0 | 1 | 0 | 0 |
| 4 | 0.0048 | 2024-07-08 09:31:16.821800+00:00 | 0.366211 | 0.0915527 | -0.473022 | 254.885 | -23.5725 | -231.312 | 0 | 1 | 0 | 0 |
| 5 | 0.0064 | 2024-07-08 09:31:16.823400+00:00 | 0.137329 | 0.366211 | -0.457764 | 141.869 | 139.823 | -281.692 | 0 | 1 | 0 | 0 |
| 37496 | 59.992 | 2024-07-08 09:32:16.809000+00:00 | -0.282288 | 0.488281 | -0.213623 | -90.4071 | 276.253 | -185.845 | 0 | 1 | 0 | 0 |
| 37497 | 59.9936 | 2024-07-08 09:32:16.810600+00:00 | -0.473022 | 0.396729 | 0.0762939 | -225.796 | 258.76 | -32.964 | 0 | 1 | 0 | 0 |
| 37498 | 59.9952 | 2024-07-08 09:32:16.812200+00:00 | -0.488281 | 0.152588 | 0.343323 | -281.494 | 149.942 | 131.552 | 0 | 1 | 0 | 0 |
| 37499 | 59.9968 | 2024-07-08 09:32:16.813800+00:00 | -0.335693 | -0.151634 | 0.488281 | -237.843 | -11.7952 | 249.638 | 0 | 1 | 0 | 0 |
| 37500 | 59.9984 | 2024-07-08 09:32:16.815400+00:00 | -0.0610352 | -0.396729 | 0.457764 | -110.249 | -169.37 | 279.619 | 0 | 1 | 0 | 0 |

First/last five rows for each available stream are also provided in [the structure sample CSV](./cpps_eda_structure_samples.csv).

## 3. Data quality
- **Missing values:** 0 across all extracted streams; 0 among RTDS measurement channels.
- **Non-finite values:** 0; **type parse errors:** 0; **inferred numeric dtype mismatches:** 0 file-column pairs.
- **Invalid values:** 0 under documented binary, identifier, and percentage-domain checks.
- **Per-sensor data loss:** see `missing_values`, `coverage_pct`, and `valid_samples` in the sensor statistics table.
- **Time order and sampling gaps:** 0 RTDS and 6 vIED intervals are off-cadence; missing timestamps: 0; RTDS timestamp-order issues: 0; PCAP frame-sequence issues: 0. Per-run RTDS timestamp synchronization is tabulated separately.

### Duplicate-record statistics
| Stream | Duplicate records | Duplicate timestamps/IDs | Ordering/sequence issues |
|---|---:|---:|---:|
| PCAP frame labels | 0 | 0 | 0 |
| RTDS measurements | 0 | 0 | 0 |
| vIED resource monitor | 0 | 0 | 0 |

Per-file duplicate and ordering counts are in [the duplicate statistics CSV](./cpps_eda_duplicate_stats.csv).

### Data-quality charts
- [Missing-value heatmap by file and column](../figures/eda/cpps_missing_value_heatmap.png)
- [Missing-value bar chart by column](../figures/eda/cpps_missing_value_by_column.png)
- [Duplicate-record statistics](../figures/eda/cpps_duplicate_statistics.png)

Detailed per-file/per-column checks are in [the column quality table](./cpps_eda_column_quality.csv) and [the aggregate column quality table](./cpps_eda_column_quality_summary.csv).

## 4. Descriptive statistics
The full table contains count, mean, median, sample standard deviation and variance, minimum, Q1/Q2/Q3, IQR, maximum, skewness, and Fisher excess kurtosis for RTDS channels, vIED numeric metrics, and the binary PCAP target. Identifiers and timestamps are excluded.

[Download descriptive statistics](./cpps_eda_descriptive_stats.csv).

## Additional results: sensor-wise analysis
- **Data identity:** CPPS cybersecurity dataset for digital substations; it is not the CPES dataset named in the project's original config.
- **RTDS:** 80 measurement CSVs, 3,600,000 samples, 6 analog channels and 4 digital status channels.
- **RTDS sampling:** nominal 1.6 ms (625 Hz); median observed interval 1.6 ms, with 0 off-cadence intervals and 0 repeated time values.
- **Time synchronization:** all RTDS channels share one timestamp per row; 80/80 runs match relative `time` and UTC timestamps within 1 us; maximum residual 0 us.
- **Data quality:** 0 missing and 0 non-finite values across all channels (0 and 0 in the analog channels); every channel has 3,600,000-3,600,000 records.
- **vIED monitoring:** 80 files and 3,490 samples; median interval 2 s (observed range 1-3 s).
- **Cyber labels:** 46 PCAP-label files, 21,681,923 frames, 1,162,660 malicious (5.3623%). This rate is over labeled PCAP frames only, not RTDS samples.
- **Fault signal:** `FLT_input` is positive for 48.0541% of RTDS samples; this is separate from the cyber-attack labels.
- **Potential abnormal channels:** I1_a (414,507), I1_b (491,801), I1_c (491,301). Candidates use per-run robust z > 8 for analog values and binary-domain checks for statuses; they require physical review and are not confirmed faults.
- **Physical noise:** the source describes simulated EMT outputs but gives no calibrated sensor-noise model/ground truth. Sample-to-sample differences are signal dynamics, not a measured noise estimate.

## Sensor-wise summary
| Channel | Kind | Unit | Records | Min | Max | Mean | Std | Candidates |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| I1_a | Phase current | kA | 3,600,000 | -5.59616 | 9.97543 | 0.00142679 | 0.295455 | 414,507 |
| I1_b | Phase current | kA | 3,600,000 | -0.915527 | 0.88501 | -5.90887e-05 | 0.263915 | 491,801 |
| I1_c | Phase current | kA | 3,600,000 | -0.869751 | 0.930786 | -2.5814e-05 | 0.264219 | 491,301 |
| V1_a | Phase voltage | kV | 3,600,000 | -292.035 | 311.433 | -0.00145796 | 198.443 | 0 |
| V1_b | Phase voltage | kV | 3,600,000 | -289.528 | 299.889 | 7.29891e-05 | 198.512 | 0 |
| V1_c | Phase voltage | kV | 3,600,000 | -296.655 | 302.701 | -9.16785e-05 | 198.538 | 0 |
| FLT_input | Fault command | binary | 3,600,000 | 0 | 1 | 0.480541 | 0.499621 | 0 |
| CB1_state | Circuit-breaker state | binary | 3,600,000 | 0 | 1 | 0.564103 | 0.495874 | 0 |
| ied_trip_signal | IED trip signal | binary | 3,600,000 | 0 | 1 | 0.0879256 | 0.283187 | 0 |
| vied_trip_signal | vIED trip signal | binary | 3,600,000 | 0 | 1 | 0.0277039 | 0.164123 | 0 |

## Dataset caveat
The archive README lists 81 runs, while this uploaded copy contains 80 `*_rscad.csv` files. The GOOSE `IEDSpoofingDuringFaultReclosure` group has runs 1, 3, 4 and 5; run 2 is absent from the measurement CSVs.

PCAP attack labels are per-frame and are not aligned to RTDS measurement timestamps. No PCAP files were extracted for this sensor EDA.

## Detailed tables
- [Overview](./cpps_eda_overview.csv)
- [Per-stream overview](./cpps_eda_stream_overview.csv)
- [Per-file inventory](./cpps_eda_file_inventory.csv)
- [Column schema](./cpps_eda_data_schema.csv)
- [Structure sample rows](./cpps_eda_structure_samples.csv)
- [Per-file/per-column quality](./cpps_eda_column_quality.csv)
- [Aggregate column quality](./cpps_eda_column_quality_summary.csv)
- [Duplicate statistics](./cpps_eda_duplicate_stats.csv)
- [Descriptive statistics](./cpps_eda_descriptive_stats.csv)
- [Per-channel statistics](./cpps_eda_sensor_stats.csv)
- [Per-run channel statistics](./cpps_eda_sensor_run_stats.csv)
- [Anomaly candidates](./cpps_eda_sensor_anomalies.csv)
- [Per-run synchronization](./cpps_eda_sensor_synchronization.csv)
- [Sampling statistics](./cpps_eda_sampling_stats.csv)
- [Per-capture attack-label rates](./cpps_eda_attack_label_stats.csv)

## Charts
- [RTDS waveforms](../figures/eda/cpps_rtds_waveforms.png)
- [Sensor distributions](../figures/eda/cpps_sensor_distributions.png)
- [Sampling intervals](../figures/eda/cpps_sampling_intervals.png)
- [Attack-label rates](../figures/eda/cpps_attack_label_rates.png)
- [Digital status rates](../figures/eda/cpps_digital_status_rates.png)
- [Mean and standard deviation](../figures/eda/cpps_sensor_mean_std.png)
- [Observed value ranges](../figures/eda/cpps_sensor_ranges.png)
- [Anomaly candidates](../figures/eda/cpps_sensor_anomaly_candidates.png)
- [Sampling and synchronization](../figures/eda/cpps_sensor_synchronization.png)
- [Missing-value heatmap](../figures/eda/cpps_missing_value_heatmap.png)
- [Missing-value bar chart](../figures/eda/cpps_missing_value_by_column.png)
- [Duplicate statistics](../figures/eda/cpps_duplicate_statistics.png)

Source: N. Cibin et al., *Cyber-Physical Power System Dataset for Cyber Security of Digital Substations*, IEEE Access 14 (2026), DOI: 10.1109/ACCESS.2026.3699153.

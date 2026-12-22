# Zenodo CPES EDA checklist report

## Dataset overview

- **Dataset:** Data Anomaly Detection in Cyber-Physical Energy Systems.
- **Source:** [Zenodo record 7934270](https://zenodo.org/records/7934270); DOI `10.5281/zenodo.7934270`.
- **Purpose:** generated software-agent traces for distributed-energy-system coordination, including injected value and communication-behavior anomalies.
- **Data nature:** agent-system event data, not verified live physical-sensor measurements. The two topology files are unlabeled.
- **Files / rows / total source size:** 15 / 3,723,676 / 751,024,739 bytes.
- **Labeled rows:** 1,515,784; **unlabeled rows:** 2,207,892.
- **UTC coverage:** 2019-04-05T05:15:58.907939840+00:00 to 2019-05-12T10:13:31.199693824+00:00.
- **Sampling:** event-driven and irregular; per-file median positive inter-arrival times are in `cpes_eda_file_inventory.csv`.
- **Sensors:** no physical sensor IDs or current/voltage channels are identified in the CSV schema.

## Checklist status

| # | Deliverable | Status | Evidence / limitation |
| --- | --- | --- | --- |
| 1 | Dataset Information | complete | Zenodo source, DOI, source purpose, file inventory, sizes, rows/columns, time coverage, and event cadence. |
| 2 | Data Dictionary | partial | All observed columns, types, roles, and scenario presence are listed; meanings absent from the source codebook are explicitly marked undocumented. |
| 3 | Data Quality Report | complete | Missingness, parse failures, infinities, exact duplicates, label-domain checks, timestamp order, and inter-event gaps. |
| 4 | Descriptive Statistics | complete | Per-file numeric feature summary includes mean, median, standard deviation, variance, min/max, quartiles, IQR, skewness, and kurtosis. |
| 5 | Sensor Distribution | not_applicable | This dataset contains agent/message event features, not identified physical sensor channels; proxy feature histograms and boxplots are supplied. |
| 6 | Time Series Visualization | partial | Hourly event-rate series, rolling statistics, ACF/PACF, and 24-hour event-count decomposition are included; change-point detection is not performed. |
| 7 | Correlation Heatmap | partial | Pearson and Spearman matrices cover sampled common numeric features; voltage/current correlation is not applicable because those channels are absent. |
| 8 | Outlier Analysis | partial | IQR and \|z\| > 3 candidates plus feature boxplots are supplied; physical limits and time-highlighted outlier attribution are unavailable. |
| 9 | Domain Comparison | partial | Sampled category statistics, KS tests, PSI, and distribution overlays are included; concept drift and causal domain effects are not established. |
| 10 | PCA/t-SNE/UMAP | complete | PCA visualization supplied for sampled labeled rows; no claim of causal domain separation. |
| 11 | Stationarity Analysis | partial | ADF is applied to regular hourly event counts only; event-value stationarity is not inferred from irregular timestamps. |
| 12 | Sliding Window Feasibility | partial | Event-count window feasibility is tabulated for illustrative sizes; fixed-duration windows, input length, and horizon are not prescribed. |
| 13 | Train/Val/Test Feasibility | complete | Chronological split counts are documented; feature-window leakage is flagged separately for review. |
| 14 | EDA Conclusion | complete | Dataset-specific findings and limitations are summarized below. |

## Data quality and modelling findings

- Missing non-label cells: 880,029; expected missing target cells in unlabeled topology files: 4,415,784; infinite numeric cells: 0; exact duplicate rows: 0.
- Source timestamp-order violations: 0; adjacent duplicate timestamps: 58; timestamps are sorted during preprocessing before chronological splitting.
- IQR candidate outlier flags across feature/file pairs: 5,026,020; these are statistical screens, not confirmed faults.
- Common numeric features across labeled source files: 61; domain statistics are based on up to 2,000 sampled rows per file.
- Domain comparison rows: 60; interpret cautiously because source scenario and anomaly labels are not independent.
- Hourly event-count ADF p-value: 4.78814e-23.
- Model feature list and chronological split counts are documented in the [preprocessing summary](./cpes_processed_summary.md).
- Input length and prediction horizon remain model-design choices; event-row windows are only feasibility examples, not recommendations.
- Feature, target, normalization, window, split, and leakage decisions are itemized in [cpes_eda_model_input_assessment.csv](./cpes_eda_model_input_assessment.csv).
- Potential leakage risk: precomputed agent/window features may encode overlapping or future information; their exact semantics require the upstream codebook and feature-generation audit.
- The source has no physical limits, sensor mapping, or full feature codebook; these items are not inferred.

## Tables

- [cpes_eda_file_inventory.csv](./cpes_eda_file_inventory.csv)
- [cpes_eda_data_dictionary.csv](./cpes_eda_data_dictionary.csv)
- [cpes_eda_samples.csv](./cpes_eda_samples.csv)
- [cpes_eda_data_quality.csv](./cpes_eda_data_quality.csv)
- [cpes_eda_descriptive_stats.csv](./cpes_eda_descriptive_stats.csv)
- [cpes_eda_outliers.csv](./cpes_eda_outliers.csv)
- [cpes_eda_domain_comparison.csv](./cpes_eda_domain_comparison.csv)
- [cpes_eda_window_feasibility.csv](./cpes_eda_window_feasibility.csv)
- [cpes_eda_model_input_assessment.csv](./cpes_eda_model_input_assessment.csv)
- [cpes_eda_time_series_tests.csv](./cpes_eda_time_series_tests.csv)
- [cpes_eda_checklist.csv](./cpes_eda_checklist.csv)
- [cpes_eda_pearson_correlation.csv](./cpes_eda_pearson_correlation.csv)
- [cpes_eda_spearman_correlation.csv](./cpes_eda_spearman_correlation.csv)

## Figures

- [Missing Bar](../figures/eda/cpes_eda_missing_value_bar.png)
- [Missing Heatmap](../figures/eda/cpes_eda_missing_value_heatmap.png)
- [Duplicates](../figures/eda/cpes_eda_duplicate_statistics.png)
- [Feature Distributions](../figures/eda/cpes_eda_feature_distributions.png)
- [Feature Boxplots](../figures/eda/cpes_eda_feature_boxplots.png)
- [Time Series](../figures/eda/cpes_eda_event_time_series.png)
- [Rolling Stats](../figures/eda/cpes_eda_rolling_statistics.png)
- [Acf Pacf](../figures/eda/cpes_eda_acf_pacf.png)
- [Seasonal Decomposition](../figures/eda/cpes_eda_seasonal_decomposition.png)
- [Outliers](../figures/eda/cpes_eda_outlier_analysis.png)
- [Correlation](../figures/eda/cpes_eda_correlation_heatmap.png)
- [Domain Distribution](../figures/eda/cpes_eda_domain_distributions.png)
- [Pca](../figures/eda/cpes_eda_pca_domains.png)

## EDA conclusion

The Zenodo files form an irregular stream of software-agent messages and precomputed agent/window features. They support event anomaly analysis and chronological evaluation, but they do not support claims about physical sensor types, calibrated electrical limits, or regular-rate sensor stationarity. Keep unlabeled topology records separate, use chronological splits, and audit upstream feature windows for temporal leakage before training.

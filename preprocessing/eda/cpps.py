"""Exploratory statistics for the CPPS digital-substation dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from preprocessing.load_dataset import (
    ATTACK_LABEL_COLUMNS,
    RTDS_SENSOR_COLUMNS,
    RTDS_STATUS_COLUMNS,
    RTDS_REQUIRED_COLUMNS,
    cpps_scenario_from_path,
    discover_cpps_rtds_files,
    load_cpps_rtds,
)

RTDS_INTERVAL_SECONDS = 0.0016
RESOURCE_INTERVAL_SECONDS = 2.0
LABEL_CHUNK_SIZE = 500_000
ROBUST_OUTLIER_Z = 8.0
SYNC_TOLERANCE_US = 1.0
MEASURED_CHANNELS = (*RTDS_SENSOR_COLUMNS, *RTDS_STATUS_COLUMNS)
CHANNEL_DETAILS = {
    "I1_a": ("Analog sensor", "Phase current", "A", "kA"),
    "I1_b": ("Analog sensor", "Phase current", "B", "kA"),
    "I1_c": ("Analog sensor", "Phase current", "C", "kA"),
    "V1_a": ("Analog sensor", "Phase voltage", "A", "kV"),
    "V1_b": ("Analog sensor", "Phase voltage", "B", "kV"),
    "V1_c": ("Analog sensor", "Phase voltage", "C", "kV"),
    "FLT_input": ("Digital status", "Fault command", "", "binary"),
    "CB1_state": ("Digital status", "Circuit-breaker state", "", "binary"),
    "ied_trip_signal": ("Digital status", "IED trip signal", "", "binary"),
    "vied_trip_signal": ("Digital status", "vIED trip signal", "", "binary"),
}
RESOURCE_COLUMN_DETAILS = {
    "Timestamp": ("Timestamp of resource sample", "", "datetime", "datetime", "timestamp"),
    "CPU 1 Usage (%)": ("CPU core 1 load", "%", "numerical", "numeric", "measurement"),
    "CPU 2 Usage (%)": ("CPU core 2 load", "%", "numerical", "numeric", "measurement"),
    "CPU 3 Usage (%)": ("CPU core 3 load", "%", "numerical", "numeric", "measurement"),
    "CPU 4 Usage (%)": ("CPU core 4 load", "%", "numerical", "numeric", "measurement"),
    "RAM Usage (%)": ("System RAM load", "%", "numerical", "numeric", "measurement"),
    "Network Sent (GiB)": ("Cumulative system network sent", "GiB", "numerical", "numeric", "measurement"),
    "Network Received (GiB)": ("Cumulative system network received", "GiB", "numerical", "numeric", "measurement"),
    "PID": ("vIED process identifier", "", "categorical", "numeric", "identifier"),
    "USER": ("User running the vIED process", "", "categorical", "string", "categorical"),
    "PR": ("Process scheduling priority", "", "numerical", "numeric", "process metric"),
    "NI": ("Process nice value", "", "numerical", "numeric", "process metric"),
    "VIRT": ("Virtual memory used by process", "KiB", "numerical", "numeric", "measurement"),
    "RES": ("Resident memory used by process", "KiB", "numerical", "numeric", "measurement"),
    "SHR": ("Shared memory used by process", "KiB", "numerical", "numeric", "measurement"),
    "S": ("Process state", "", "categorical", "string", "categorical"),
    "%CPU": ("vIED process CPU load (100% = one core)", "%", "numerical", "numeric", "measurement"),
    "%MEM": ("vIED process share of physical memory", "%", "numerical", "numeric", "measurement"),
    "TIME+": ("Cumulative process CPU time", "min:s", "duration", "string", "process metric"),
    "COMMAND": ("Process name", "", "categorical", "string", "categorical"),
}
LABEL_COLUMN_DETAILS = {
    "frame_number": ("1-based frame position in matching PCAPNG", "", "numerical", "numeric", "identifier"),
    "label": ("Communication-based attack ground truth (1=malicious)", "", "categorical", "numeric", "target"),
}
RTDS_COLUMN_DETAILS = {
    "time": ("Elapsed time since first RTDS sample", "s", "numerical", "numeric", "timestamp"),
    "formatted_datetime": ("Absolute sample time in UTC", "", "datetime", "datetime", "timestamp"),
    "I1_a": ("Phase A current at bus 1", "kA", "numerical", "numeric", "measurement"),
    "I1_b": ("Phase B current at bus 1", "kA", "numerical", "numeric", "measurement"),
    "I1_c": ("Phase C current at bus 1", "kA", "numerical", "numeric", "measurement"),
    "V1_a": ("Phase A voltage at bus 1", "kV", "numerical", "numeric", "measurement"),
    "V1_b": ("Phase B voltage at bus 1", "kV", "numerical", "numeric", "measurement"),
    "V1_c": ("Phase C voltage at bus 1", "kV", "numerical", "numeric", "measurement"),
    "FLT_input": ("Fault command", "", "categorical", "numeric", "status"),
    "CB1_state": ("Circuit-breaker state", "", "categorical", "numeric", "status"),
    "ied_trip_signal": ("Physical IED circuit-breaker trip signal", "", "categorical", "numeric", "status"),
    "vied_trip_signal": ("Virtual IED circuit-breaker trip signal", "", "categorical", "numeric", "status"),
}
STREAM_COLUMNS = {
    "RTDS measurements": RTDS_REQUIRED_COLUMNS,
    "vIED resource monitor": tuple(RESOURCE_COLUMN_DETAILS),
    "PCAP frame labels": ATTACK_LABEL_COLUMNS,
}
STREAM_COLUMN_DETAILS = {
    "RTDS measurements": RTDS_COLUMN_DETAILS,
    "vIED resource monitor": RESOURCE_COLUMN_DETAILS,
    "PCAP frame labels": LABEL_COLUMN_DETAILS,
}
DATASET_DOI = "10.1109/ACCESS.2026.3699153"
DATASET_NAME = (
    "Cyber-Physical Power System Dataset for Cyber Security of Digital Substations"
)
DATASET_PURPOSE = (
    "Evaluate cyber attacks and their impact on a digital-substation cyber-physical "
    "testbed, including reconnaissance, resource exhaustion, GOOSE injection, and "
    "Sampled Values injection."
)
RESOURCE_NUMERIC_COLUMNS = tuple(
    column
    for column, details in RESOURCE_COLUMN_DETAILS.items()
    if details[2] == "numerical" and details[4] != "identifier"
)


def _robust_outlier_count(values: np.ndarray) -> int:
    if not values.size:
        return 0
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    if mad == 0:
        return int(np.count_nonzero(values != center))
    robust_z = np.abs(values - center) / (1.4826 * mad)
    return int(np.count_nonzero(robust_z > ROBUST_OUTLIER_Z))


def _binary_quantile(zero_count: int, one_count: int, quantile: float) -> float:
    count = zero_count + one_count
    if count == 0:
        return float("nan")
    rank = quantile * (count - 1)
    lower = 0.0 if int(np.floor(rank)) < zero_count else 1.0
    upper = 0.0 if int(np.ceil(rank)) < zero_count else 1.0
    return lower + (rank - np.floor(rank)) * (upper - lower)


def _observed_data_type(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return str(series.dtype)
    if pd.api.types.is_bool_dtype(series.dtype):
        return "bool"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return str(series.dtype)
    return "string/object"


def _invalid_value_count(stream: str, column: str, values: pd.Series) -> int:
    valid_values = values.dropna()
    if stream == "RTDS measurements" and column == "time":
        numeric = pd.to_numeric(valid_values, errors="coerce")
        return int((numeric < 0).sum())
    if stream == "RTDS measurements" and column in RTDS_STATUS_COLUMNS:
        numeric = pd.to_numeric(valid_values, errors="coerce")
        return int((~numeric.isin((0, 1))).sum())
    if stream == "PCAP frame labels":
        numeric = pd.to_numeric(valid_values, errors="coerce")
        if column == "label":
            return int((~numeric.isin((0, 1))).sum())
        return int((numeric < 1).sum())
    if stream == "vIED resource monitor":
        if column in (
            "CPU 1 Usage (%)",
            "CPU 2 Usage (%)",
            "CPU 3 Usage (%)",
            "CPU 4 Usage (%)",
            "RAM Usage (%)",
            "%MEM",
        ):
            numeric = pd.to_numeric(valid_values, errors="coerce")
            return int((~numeric.between(0, 100)).sum())
        if column in (
            "Network Sent (GiB)",
            "Network Received (GiB)",
            "VIRT",
            "RES",
            "SHR",
            "%CPU",
        ):
            numeric = pd.to_numeric(valid_values, errors="coerce")
            return int((numeric < 0).sum())
    return 0


def _column_quality_rows(
    stream: str, relative_path: str, frame: pd.DataFrame
) -> list[dict]:
    rows = []
    details = STREAM_COLUMN_DETAILS[stream]
    for column in STREAM_COLUMNS[stream]:
        values = frame[column]
        missing_count = int(values.isna().sum())
        type_errors = 0
        dtype_mismatch = False
        storage_type = details[column][3]
        if storage_type == "numeric":
            converted = pd.to_numeric(values, errors="coerce")
            type_errors = int((values.notna() & converted.isna()).sum())
            dtype_mismatch = not pd.api.types.is_numeric_dtype(values.dtype)
            numeric = converted.dropna().to_numpy(dtype=float)
            nonfinite_count = int(np.count_nonzero(~np.isfinite(numeric)))
        elif storage_type == "datetime":
            converted = pd.to_datetime(values, utc=True, errors="coerce")
            type_errors = int((values.notna() & converted.isna()).sum())
            nonfinite_count = 0
        else:
            nonfinite_count = 0
            type_errors = int(
                sum(not isinstance(value, str) for value in values.dropna())
            )
        rows.append(
            {
                "stream": stream,
                "file": relative_path,
                "column": column,
                "observed_dtype": _observed_data_type(values),
                "record_count": len(frame),
                "missing_values": missing_count,
                "missing_pct": (
                    100.0 * missing_count / len(frame) if len(frame) else float("nan")
                ),
                "nonfinite_values": nonfinite_count,
                "type_error_values": type_errors,
                "dtype_mismatch": dtype_mismatch,
                "invalid_values": _invalid_value_count(stream, column, values),
            }
        )
    return rows


def _data_file_kind(path: Path) -> str:
    if path.name.endswith("_rscad.csv"):
        return "RTDS measurements"
    if path.name.startswith("resource_monitor_") and path.suffix.lower() == ".csv":
        return "vIED resource monitor"
    if path.name.endswith("_labels.csv"):
        return "PCAP frame labels"
    if path.suffix.lower() == ".pcapng":
        return "PCAPNG network capture"
    return "dataset documentation"


def _sample_records(
    stream: str,
    relative_path: str,
    frame: pd.DataFrame,
    window: str | None = None,
    first_row_number: int = 1,
) -> list[dict]:
    sample_rows = []
    samples = (
        (
            (window, frame.head(5), first_row_number),
        )
        if window is not None
        else (
            ("first_5", frame.head(5), first_row_number),
            (
                "last_5",
                frame.tail(5),
                first_row_number + max(0, len(frame) - min(5, len(frame))),
            ),
        )
    )
    for sample_window, rows, row_start in samples:
        for offset, (_, row) in enumerate(rows.iterrows()):
            sample_rows.append(
                {
                    "stream": stream,
                    "file": relative_path,
                    "sample_window": sample_window,
                    "row_number": row_start + offset,
                    **row.to_dict(),
                }
            )
    return sample_rows


def _display_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")


def _descriptive_stats(
    values: np.ndarray,
    stream: str,
    column: str,
    role: str,
    unit: str,
) -> dict:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {
            "stream": stream,
            "column": column,
            "role": role,
            "unit": unit,
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "variance": float("nan"),
            "min": float("nan"),
            "q1": float("nan"),
            "q2": float("nan"),
            "q3": float("nan"),
            "iqr": float("nan"),
            "max": float("nan"),
            "skewness": float("nan"),
            "kurtosis": float("nan"),
        }
    series = pd.Series(finite)
    q1, q2, q3 = (float(value) for value in series.quantile([0.25, 0.5, 0.75]))
    standard_deviation = float(series.std(ddof=1)) if len(series) > 1 else float("nan")
    return {
        "stream": stream,
        "column": column,
        "role": role,
        "unit": unit,
        "count": int(series.count()),
        "mean": float(series.mean()),
        "median": q2,
        "std": standard_deviation,
        "variance": float(series.var(ddof=1)) if len(series) > 1 else float("nan"),
        "min": float(series.min()),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "iqr": q3 - q1,
        "max": float(series.max()),
        "skewness": float(series.skew()) if len(series) > 2 else float("nan"),
        "kurtosis": float(series.kurtosis()) if len(series) > 3 else float("nan"),
    }


def _binary_descriptive_stats(
    zero_count: int,
    one_count: int,
    stream: str,
    column: str,
    role: str,
    unit: str,
) -> dict:
    count = zero_count + one_count
    proportion = one_count / count if count else float("nan")
    variance = (
        count * proportion * (1 - proportion) / (count - 1)
        if count > 1
        else float("nan")
    )
    skewness = float("nan")
    kurtosis = float("nan")
    if count > 2 and 0 < proportion < 1:
        skewness = (
            np.sqrt(count * (count - 1))
            / (count - 2)
            * (1 - 2 * proportion)
            / np.sqrt(proportion * (1 - proportion))
        )
    if count > 3 and 0 < proportion < 1:
        population_excess_kurtosis = (
            1 - 6 * proportion * (1 - proportion)
        ) / (proportion * (1 - proportion))
        kurtosis = (
            (count - 1)
            / ((count - 2) * (count - 3))
            * ((count + 1) * population_excess_kurtosis + 6)
        )
    q1 = _binary_quantile(zero_count, one_count, 0.25)
    q2 = _binary_quantile(zero_count, one_count, 0.5)
    q3 = _binary_quantile(zero_count, one_count, 0.75)
    return {
        "stream": stream,
        "column": column,
        "role": role,
        "unit": unit,
        "count": count,
        "mean": proportion,
        "median": q2,
        "std": float(np.sqrt(variance)) if np.isfinite(variance) else float("nan"),
        "variance": variance,
        "min": 0.0 if zero_count else (1.0 if one_count else float("nan")),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "iqr": q3 - q1,
        "max": 1.0 if one_count else (0.0 if zero_count else float("nan")),
        "skewness": float(skewness),
        "kurtosis": float(kurtosis),
    }


def _save_eda_plots(
    rtds_file: Path,
    sensor_values: dict[str, list[np.ndarray]],
    sensor_stats: pd.DataFrame,
    sync_stats: pd.DataFrame,
    column_quality: pd.DataFrame,
    duplicate_stats: pd.DataFrame,
    sampling_intervals: np.ndarray,
    resource_intervals: np.ndarray,
    attack_labels: pd.DataFrame,
    figure_dir: Path,
) -> dict[str, Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "waveforms": figure_dir / "cpps_rtds_waveforms.png",
        "distributions": figure_dir / "cpps_sensor_distributions.png",
        "sampling": figure_dir / "cpps_sampling_intervals.png",
        "labels": figure_dir / "cpps_attack_label_rates.png",
        "digital_status": figure_dir / "cpps_digital_status_rates.png",
        "mean_std": figure_dir / "cpps_sensor_mean_std.png",
        "ranges": figure_dir / "cpps_sensor_ranges.png",
        "anomalies": figure_dir / "cpps_sensor_anomaly_candidates.png",
        "synchronization": figure_dir / "cpps_sensor_synchronization.png",
        "missing_heatmap": figure_dir / "cpps_missing_value_heatmap.png",
        "missing_bar": figure_dir / "cpps_missing_value_by_column.png",
        "duplicates": figure_dir / "cpps_duplicate_statistics.png",
    }

    sample = load_cpps_rtds(rtds_file)
    sample_count = min(len(sample), int(round(1.0 / RTDS_INTERVAL_SECONDS)))
    elapsed_ms = (sample["time"].iloc[:sample_count] - sample["time"].iloc[0]) * 1000
    figure, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for axis, sensor in zip(axes.flat, RTDS_SENSOR_COLUMNS):
        axis.plot(elapsed_ms, sample[sensor].iloc[:sample_count], linewidth=0.8)
        axis.set_title(f"{sensor} ({'kA' if sensor.startswith('I') else 'kV'})")
        axis.set_ylabel("Value")
        axis.grid(True, alpha=0.25)
    axes[-1, 0].set_xlabel("Elapsed time (ms)")
    axes[-1, 1].set_xlabel("Elapsed time (ms)")
    figure.suptitle(f"First second of RTDS run: {sample['run_id'].iloc[0]}")
    figure.tight_layout()
    figure.savefig(paths["waveforms"], dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(3, 2, figsize=(13, 10))
    for axis, sensor in zip(axes.flat, RTDS_SENSOR_COLUMNS):
        values = (
            np.concatenate(sensor_values[sensor])
            if sensor_values[sensor]
            else np.array([], dtype=float)
        )
        if values.size:
            axis.hist(values[np.isfinite(values)], bins=80, color="#2878B5")
        axis.set_title(f"{sensor} ({'kA' if sensor.startswith('I') else 'kV'})")
        axis.set_xlabel("Value")
        axis.set_ylabel("Sample count")
        axis.grid(True, alpha=0.25)
    figure.suptitle("RTDS analog-channel distributions")
    figure.tight_layout()
    figure.savefig(paths["distributions"], dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    interval_array = np.asarray(sampling_intervals, dtype=float)
    if interval_array.size:
        axes[0].hist(
            (interval_array - RTDS_INTERVAL_SECONDS) * 1_000_000,
            bins=30,
            color="#2878B5",
        )
    axes[0].axvline(
        0,
        color="#D9534F",
        linestyle="--",
        label="Expected cadence",
    )
    axes[0].set_title("RTDS sample-interval deviation")
    axes[0].set_xlabel("Difference from 1.6 ms (microseconds)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    if resource_intervals.size:
        values, counts = np.unique(resource_intervals, return_counts=True)
        axes[1].bar(values, counts, width=0.7, color="#55A868")
    axes[1].axvline(
        RESOURCE_INTERVAL_SECONDS,
        color="#D9534F",
        linestyle="--",
        label="Expected 2 s",
    )
    axes[1].set_title("vIED resource-monitor intervals")
    axes[1].set_xlabel("Interval (s)")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(paths["sampling"], dpi=160)
    plt.close(figure)

    scenario_labels = attack_labels.groupby("scenario", as_index=False).agg(
        frames=("frames", "sum"), malicious_frames=("malicious_frames", "sum")
    )
    scenario_labels["malicious_rate_pct"] = (
        100 * scenario_labels["malicious_frames"] / scenario_labels["frames"]
    )
    scenario_labels = scenario_labels.sort_values("malicious_rate_pct")
    figure, axis = plt.subplots(
        figsize=(11, max(5, 0.45 * len(scenario_labels)))
    )
    axis.barh(
        scenario_labels["scenario"],
        scenario_labels["malicious_rate_pct"],
        color="#C44E52",
    )
    axis.set_title("Malicious-frame rate by labeled scenario")
    axis.set_xlabel("Malicious frames (%)")
    axis.set_ylabel("Scenario")
    axis.grid(True, axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(paths["labels"], dpi=160)
    plt.close(figure)

    status_stats = sensor_stats.loc[
        sensor_stats["channel_class"] == "Digital status"
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        status_stats["sensor"],
        status_stats["positive_rate_pct"],
        color="#55A868",
    )
    axis.set_title("Digital status channels: proportion of samples at 1")
    axis.set_ylabel("Samples at 1 (%)")
    axis.set_xlabel("Status channel")
    axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(paths["digital_status"], dpi=160)
    plt.close(figure)

    analog_stats = sensor_stats.loc[
        sensor_stats["channel_class"] == "Analog sensor"
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, measurement_type in zip(
        axes, ("Phase current", "Phase voltage")
    ):
        rows = analog_stats.loc[
            analog_stats["measurement_type"] == measurement_type
        ]
        axis.errorbar(
            rows["sensor"],
            rows["mean"],
            yerr=rows["std"],
            fmt="o",
            capsize=5,
            color="#2878B5",
        )
        axis.axhline(0, color="black", linewidth=0.7, alpha=0.5)
        axis.set_title(f"{measurement_type} mean +/- 1 SD ({rows['unit'].iloc[0]})")
        axis.set_ylabel(f"Value ({rows['unit'].iloc[0]})")
        axis.grid(True, axis="y", alpha=0.25)
    figure.suptitle("Analog sensor means and standard deviations")
    figure.tight_layout()
    figure.savefig(paths["mean_std"], dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    range_groups = (
        ("Phase current", "Analog sensor"),
        ("Phase voltage", "Analog sensor"),
        ("Digital status", "Digital status"),
    )
    for axis, (measurement_type, channel_class) in zip(axes, range_groups):
        rows = sensor_stats.loc[
            (sensor_stats["measurement_type"] == measurement_type)
            & (sensor_stats["channel_class"] == channel_class)
        ]
        for y, row in enumerate(rows.itertuples()):
            axis.hlines(y, row.min, row.max, color="#2878B5", linewidth=3)
            axis.plot(row.mean, y, "o", color="#D9534F")
        axis.set_yticks(range(len(rows)), rows["sensor"].tolist())
        axis.set_title(measurement_type)
        unit = rows["unit"].iloc[0] if not rows.empty else ""
        axis.set_xlabel(f"Value ({unit})")
        axis.grid(True, axis="x", alpha=0.25)
    figure.suptitle("Observed value ranges (dot = mean)")
    figure.tight_layout()
    figure.savefig(paths["ranges"], dpi=160)
    plt.close(figure)

    anomaly_stats = sensor_stats.sort_values("anomaly_candidate_count")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(
        anomaly_stats["sensor"],
        anomaly_stats["anomaly_candidate_count"],
        color="#C44E52",
    )
    axis.set_title("Candidate anomalous values by sensor channel")
    axis.set_xlabel("Candidate count")
    axis.set_ylabel("Channel")
    axis.grid(True, axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(paths["anomalies"], dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    run_indices = np.arange(len(sync_stats))
    axes[0].plot(
        run_indices,
        sync_stats["sample_frequency_hz"],
        "o",
        markersize=3,
    )
    axes[0].axhline(
        1 / RTDS_INTERVAL_SECONDS,
        color="#D9534F",
        linestyle="--",
        label="Expected 625 Hz",
    )
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_title("RTDS sampling rate and timestamp synchronization by run")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(
        run_indices,
        sync_stats["max_timebase_error_us"],
        "o",
        markersize=3,
        color="#55A868",
    )
    axes[1].axhline(
        SYNC_TOLERANCE_US,
        color="#D9534F",
        linestyle="--",
        label=f"Tolerance {SYNC_TOLERANCE_US:g} us",
    )
    axes[1].set_xlabel("RTDS run index")
    axes[1].set_ylabel("Max timebase error (us)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(paths["synchronization"], dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(15, 11))
    for axis, stream in zip(axes, STREAM_COLUMNS):
        stream_quality = column_quality.loc[
            column_quality["stream"] == stream
        ]
        matrix = stream_quality.pivot(
            index="file", columns="column", values="missing_pct"
        ).reindex(columns=STREAM_COLUMNS[stream])
        if matrix.empty:
            matrix = pd.DataFrame(
                np.zeros((1, len(STREAM_COLUMNS[stream]))),
                index=["No files found"],
                columns=STREAM_COLUMNS[stream],
            )
        image = axis.imshow(
            matrix.fillna(0).to_numpy(),
            aspect="auto",
            interpolation="nearest",
            cmap="Reds",
            vmin=0,
            vmax=100,
        )
        axis.set_title(f"{stream}: missing values by file and column")
        axis.set_xticks(
            np.arange(len(matrix.columns)),
            matrix.columns.tolist(),
            rotation=45,
            ha="right",
        )
        tick_step = max(1, len(matrix.index) // 10)
        row_ticks = np.arange(0, len(matrix.index), tick_step)
        axis.set_yticks(
            row_ticks,
            [Path(matrix.index[index]).stem for index in row_ticks],
        )
        axis.set_ylabel("File")
        figure.colorbar(image, ax=axis, label="Missing values (%)")
    figure.suptitle("Missing-value heatmap (one row per source CSV)")
    figure.tight_layout()
    figure.savefig(paths["missing_heatmap"], dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(15, 10))
    for axis, stream in zip(axes, STREAM_COLUMNS):
        stream_quality = column_quality.loc[
            column_quality["stream"] == stream
        ]
        missing_by_column = (
            stream_quality.groupby("column", sort=False)["missing_values"].sum()
            .reindex(STREAM_COLUMNS[stream], fill_value=0)
        )
        axis.bar(
            missing_by_column.index,
            missing_by_column.values,
            color="#C44E52",
        )
        axis.set_title(f"{stream}: missing count by column")
        axis.set_ylabel("Missing values")
        axis.tick_params(axis="x", labelrotation=45)
        axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(paths["missing_bar"], dpi=160)
    plt.close(figure)

    duplicate_summary = duplicate_stats.groupby("stream", as_index=False).agg(
        files=("file", "count"),
        records=("record_count", "sum"),
        duplicate_records=("duplicate_records", "sum"),
    )
    duplicate_summary["duplicate_rate_pct"] = (
        100
        * duplicate_summary["duplicate_records"]
        / duplicate_summary["records"].replace(0, np.nan)
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        duplicate_summary["stream"],
        duplicate_summary["duplicate_records"],
        color="#8172B2",
    )
    axis.set_title("Duplicate records by data stream")
    axis.set_ylabel("Duplicate rows")
    axis.tick_params(axis="x", labelrotation=20)
    axis.grid(True, axis="y", alpha=0.25)
    for index, row in enumerate(duplicate_summary.itertuples()):
        axis.text(
            index,
            row.duplicate_records,
            f"{row.duplicate_rate_pct:.4g}%",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(paths["duplicates"], dpi=160)
    plt.close(figure)

    return paths


def _count_attack_labels(
    path: Path, relative_path: str, include_samples: bool
) -> dict:
    total = 0
    positive = 0
    column_counts = {
        column: {
            "missing_values": 0,
            "nonfinite_values": 0,
            "type_error_values": 0,
            "dtype_mismatch": False,
            "invalid_values": 0,
            "observed_dtypes": set(),
        }
        for column in ATTACK_LABEL_COLUMNS
    }
    duplicate_records = 0
    sequence_issues = 0
    expected_frame_number = 1
    previous_frame_number = None
    sample_rows = []
    last_sample = pd.DataFrame()
    for chunk in pd.read_csv(
        path, usecols=list(ATTACK_LABEL_COLUMNS), chunksize=LABEL_CHUNK_SIZE
    ):
        original = chunk.copy()
        frame_numbers = pd.to_numeric(chunk["frame_number"], errors="coerce")
        labels = pd.to_numeric(chunk["label"], errors="coerce")
        for column, converted in (
            ("frame_number", frame_numbers),
            ("label", labels),
        ):
            original_values = original[column]
            counts = column_counts[column]
            counts["observed_dtypes"].add(str(original_values.dtype))
            counts["missing_values"] += int(original_values.isna().sum())
            counts["type_error_values"] += int(
                (original_values.notna() & converted.isna()).sum()
            )
            counts["dtype_mismatch"] = (
                counts["dtype_mismatch"]
                or not pd.api.types.is_numeric_dtype(original_values.dtype)
            )
            converted_values = converted.dropna().to_numpy(dtype=float)
            counts["nonfinite_values"] += int(
                np.count_nonzero(~np.isfinite(converted_values))
            )
            if column == "frame_number":
                counts["invalid_values"] += int(
                    (
                        converted.notna()
                        & (
                            (converted < 1)
                            | (converted % 1 != 0)
                        )
                    ).sum()
                )
            else:
                counts["invalid_values"] += int(
                    (converted.notna() & ~converted.isin((0, 1))).sum()
                )
        frame_numbers = frame_numbers[
            frame_numbers.notna() & np.isfinite(frame_numbers)
        ]
        if not frame_numbers.empty:
            numbers = frame_numbers.to_numpy(dtype=float)
            sequence_issues += int(np.count_nonzero(numbers != np.arange(
                expected_frame_number, expected_frame_number + len(numbers)
            )))
            duplicate_records += int(frame_numbers.duplicated().sum())
            if previous_frame_number is not None and numbers[0] == previous_frame_number:
                duplicate_records += 1
            previous_frame_number = numbers[-1]
            expected_frame_number += len(numbers)
        total += len(chunk)
        positive += int(labels.eq(1).sum())
        if include_samples:
            if not sample_rows:
                sample_rows = _sample_records(
                    "PCAP frame labels",
                    relative_path,
                    original.head(5),
                    window="first_5",
                )
            last_sample = original.tail(5)

    quality_rows = []
    for column, counts in column_counts.items():
        quality_rows.append(
            {
                "stream": "PCAP frame labels",
                "file": relative_path,
                "column": column,
                "observed_dtype": ", ".join(sorted(counts["observed_dtypes"])),
                "record_count": total,
                "missing_values": counts["missing_values"],
                "missing_pct": (
                    100.0 * counts["missing_values"] / total if total else float("nan")
                ),
                "nonfinite_values": counts["nonfinite_values"],
                "type_error_values": counts["type_error_values"],
                "dtype_mismatch": counts["dtype_mismatch"],
                "invalid_values": counts["invalid_values"],
            }
        )
    if include_samples and not last_sample.empty:
        sample_rows.extend(
            _sample_records(
                "PCAP frame labels",
                relative_path,
                last_sample,
                window="last_5",
                first_row_number=total - len(last_sample) + 1,
            )
        )
    return {
        "total": total,
        "positive": positive,
        "quality_rows": quality_rows,
        "duplicate_records": duplicate_records,
        "sequence_issues": sequence_issues,
        "sample_rows": sample_rows,
    }


def run_cpps_eda(
    data_dir: str | Path,
    output_dir: str | Path,
    figure_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Compute CPPS statistics, tables and plots."""
    root = Path(data_dir)
    rtds_files = discover_cpps_rtds_files(root)
    label_files = sorted(root.rglob("*_labels.csv"))
    resource_files = sorted(root.rglob("resource_monitor_*.csv"))
    if not label_files:
        raise FileNotFoundError(f"No *_labels.csv files found under {root}")

    column_quality_rows = []
    duplicate_rows = []
    structure_sample_rows = []
    file_metrics = {}
    resource_numeric_values = {
        column: [] for column in RESOURCE_NUMERIC_COLUMNS
    }
    sensor_values = {column: [] for column in RTDS_SENSOR_COLUMNS}
    sensor_steps = {
        column: {"absolute_step_sum": 0.0, "steps": 0, "run_medians": []}
        for column in RTDS_SENSOR_COLUMNS
    }
    channel_totals = {
        column: {
            "record_count": 0,
            "valid_count": 0,
            "missing_values": 0,
            "nonfinite_values": 0,
            "sum": 0.0,
            "sum_squares": 0.0,
            "min": float("inf"),
            "max": float("-inf"),
            "zero_count": 0,
            "one_count": 0,
            "invalid_boolean_count": 0,
            "distinct_status_values": set(),
            "anomaly_candidate_count": 0,
            "anomaly_candidate_runs": 0,
            "frozen_runs": 0,
        }
        for column in MEASURED_CHANNELS
    }
    sampling_intervals = []
    sampling_irregular_count = 0
    total_samples = 0
    min_timestamp = None
    max_timestamp = None
    fault_rows = 0
    duplicate_times = 0
    status_true_counts = {column: 0 for column in RTDS_STATUS_COLUMNS}
    sensor_run_rows = []
    synchronization_rows = []
    timestamp_mismatch_rows = 0

    for file_index, path in enumerate(rtds_files):
        frame = load_cpps_rtds(path)
        relative_path = path.relative_to(root).as_posix()
        source_frame = frame.loc[:, list(RTDS_REQUIRED_COLUMNS)]
        column_quality_rows.extend(
            _column_quality_rows("RTDS measurements", relative_path, source_frame)
        )
        duplicate_row = {
            "stream": "RTDS measurements",
            "file": relative_path,
            "record_count": len(source_frame),
            "duplicate_records": int(source_frame.duplicated().sum()),
            "duplicate_timestamp_values": 0,
            "non_monotonic_timestamp_steps": 0,
            "frame_sequence_issues": 0,
        }
        duplicate_rows.append(duplicate_row)
        source_columns = pd.read_csv(path, nrows=0).columns.tolist()
        file_metrics[path] = {
            "stream": "RTDS measurements",
            "record_count": len(source_frame),
            "column_count": len(source_columns),
            "columns": source_columns,
        }
        if file_index == 0:
            structure_sample_rows.extend(
                _sample_records("RTDS measurements", relative_path, source_frame)
            )
        total_samples += len(frame)
        run_id = str(frame["run_id"].iloc[0])
        scenario = str(frame["scenario"].iloc[0])
        times = frame["time"].to_numpy(dtype=float)
        differences = np.diff(times)
        if differences.size:
            sampling_intervals.append(differences)
            sampling_irregular_count += int(
                np.count_nonzero(
                    ~np.isclose(
                        differences, RTDS_INTERVAL_SECONDS, rtol=0.0, atol=1e-7
                    )
                )
            )
        duplicate_times += int(frame["time"].duplicated().sum())
        duplicate_row["duplicate_timestamp_values"] = int(
            frame["time"].duplicated().sum()
        )
        duplicate_row["non_monotonic_timestamp_steps"] = int(
            np.count_nonzero(differences <= 0)
        )
        frame_start = frame["formatted_datetime"].min()
        frame_end = frame["formatted_datetime"].max()
        min_timestamp = frame_start if min_timestamp is None else min(min_timestamp, frame_start)
        max_timestamp = frame_end if max_timestamp is None else max(max_timestamp, frame_end)

        timestamp_ns = frame["formatted_datetime"].astype("int64").to_numpy()
        utc_elapsed = (timestamp_ns - timestamp_ns[0]) / 1_000_000_000
        relative_time = times - times[0]
        sync_errors_us = np.abs(utc_elapsed - relative_time) * 1_000_000
        max_sync_error_us = float(np.max(sync_errors_us))
        time_mismatches = int(
            np.count_nonzero(sync_errors_us > SYNC_TOLERANCE_US)
        )
        timestamp_differences = np.diff(timestamp_ns)
        utc_intervals = timestamp_differences / 1_000_000_000
        median_interval = float(np.median(differences)) if differences.size else float("nan")
        synchronization_rows.append(
            {
                "run_id": run_id,
                "scenario": scenario,
                "record_count": len(frame),
                "first_timestamp_utc": frame_start,
                "last_timestamp_utc": frame_end,
                "median_relative_interval_s": median_interval,
                "median_utc_interval_s": (
                    float(np.median(utc_intervals))
                    if utc_intervals.size
                    else float("nan")
                ),
                "sample_frequency_hz": (
                    1 / median_interval
                    if np.isfinite(median_interval) and median_interval > 0
                    else float("nan")
                ),
                "duplicate_utc_timestamps": int(
                    len(timestamp_ns) - np.unique(timestamp_ns).size
                ),
                "non_monotonic_time_steps": int(
                    np.count_nonzero(differences <= 0)
                ),
                "max_timebase_error_us": max_sync_error_us,
                "timebase_mismatch_rows": time_mismatches,
                "all_channels_share_row_timestamp": True,
                "synchronized_within_tolerance": (
                    max_sync_error_us <= SYNC_TOLERANCE_US
                    and np.all(timestamp_differences > 0)
                    and np.all(differences > 0)
                ),
            }
        )
        timestamp_mismatch_rows += time_mismatches

        fault_rows += int(frame["FLT_input"].fillna(0).gt(0.5).sum())
        for column in RTDS_STATUS_COLUMNS:
            status_true_counts[column] += int(frame[column].fillna(0).gt(0.5).sum())

        for column in MEASURED_CHANNELS:
            values = frame[column].to_numpy(dtype=float)
            finite = np.isfinite(values)
            valid_values = values[finite]
            missing_count = int(frame[column].isna().sum())
            nonfinite_count = int((~finite & ~frame[column].isna().to_numpy()).sum())
            is_analog = column in RTDS_SENSOR_COLUMNS
            outlier_count = (
                _robust_outlier_count(valid_values) if is_analog else 0
            )
            invalid_boolean_count = (
                int(np.count_nonzero(~np.isin(valid_values, (0, 1))))
                if not is_analog
                else 0
            )
            frozen = bool(
                is_analog and valid_values.size and np.min(valid_values) == np.max(valid_values)
            )

            totals = channel_totals[column]
            totals["record_count"] += len(frame)
            totals["valid_count"] += int(finite.sum())
            totals["missing_values"] += missing_count
            totals["nonfinite_values"] += nonfinite_count
            totals["anomaly_candidate_count"] += outlier_count + invalid_boolean_count
            totals["anomaly_candidate_runs"] += int(
                outlier_count > 0 or invalid_boolean_count > 0
            )
            totals["frozen_runs"] += int(frozen)
            if valid_values.size:
                totals["sum"] += float(valid_values.sum())
                totals["sum_squares"] += float(np.square(valid_values).sum())
                totals["min"] = min(totals["min"], float(np.min(valid_values)))
                totals["max"] = max(totals["max"], float(np.max(valid_values)))
                if is_analog:
                    sensor_values[column].append(valid_values)
                else:
                    totals["zero_count"] += int(np.count_nonzero(valid_values == 0))
                    totals["one_count"] += int(np.count_nonzero(valid_values == 1))
                    totals["invalid_boolean_count"] += invalid_boolean_count
                    totals["distinct_status_values"].update(
                        np.unique(valid_values).tolist()
                    )

            run_mean = (
                float(np.mean(valid_values)) if valid_values.size else float("nan")
            )
            sensor_run_rows.append(
                {
                    "run_id": run_id,
                    "scenario": scenario,
                    "sensor": column,
                    "channel_class": CHANNEL_DETAILS[column][0],
                    "measurement_type": CHANNEL_DETAILS[column][1],
                    "phase": CHANNEL_DETAILS[column][2],
                    "unit": CHANNEL_DETAILS[column][3],
                    "record_count": len(frame),
                    "valid_samples": int(finite.sum()),
                    "missing_values": missing_count,
                    "nonfinite_values": nonfinite_count,
                    "min": (
                        float(np.min(valid_values))
                        if valid_values.size
                        else float("nan")
                    ),
                    "mean": run_mean,
                    "std": (
                        float(np.std(valid_values, ddof=1))
                        if valid_values.size > 1
                        else float("nan")
                    ),
                    "max": (
                        float(np.max(valid_values))
                        if valid_values.size
                        else float("nan")
                    ),
                    "anomaly_candidate_count": outlier_count
                    + invalid_boolean_count,
                    "invalid_boolean_count": invalid_boolean_count,
                    "frozen_analog_signal": frozen,
                    "anomaly_candidate": bool(
                        outlier_count > 0
                        or invalid_boolean_count > 0
                        or missing_count > 0
                        or nonfinite_count > 0
                        or frozen
                    ),
                    "sample_frequency_hz": synchronization_rows[-1][
                        "sample_frequency_hz"
                    ],
                }
            )

            if is_analog:
                differences = np.diff(values)
                differences = differences[np.isfinite(differences)]
                sensor_steps[column]["absolute_step_sum"] += float(
                    np.abs(differences).sum()
                )
                sensor_steps[column]["steps"] += differences.size
                if differences.size:
                    sensor_steps[column]["run_medians"].append(
                        float(np.median(np.abs(differences)))
                    )

    sensor_rows = []
    for column in MEASURED_CHANNELS:
        totals = channel_totals[column]
        channel_class, measurement_type, phase, unit = CHANNEL_DETAILS[column]
        valid_count = totals["valid_count"]
        is_analog = column in RTDS_SENSOR_COLUMNS
        if is_analog:
            step_info = sensor_steps[column]
            median_run_step = (
                float(np.median(step_info["run_medians"]))
                if step_info["run_medians"]
                else float("nan")
            )
            mean_absolute_step = (
                step_info["absolute_step_sum"] / step_info["steps"]
                if step_info["steps"]
                else float("nan")
            )
            if valid_count:
                finite_values = np.concatenate(sensor_values[column])
                channel_min = float(np.min(finite_values))
                channel_max = float(np.max(finite_values))
                channel_mean = float(np.mean(finite_values))
                channel_std = (
                    float(np.std(finite_values, ddof=1))
                    if valid_count > 1
                    else float("nan")
                )
                q05 = float(np.quantile(finite_values, 0.05))
                median = float(np.median(finite_values))
                q95 = float(np.quantile(finite_values, 0.95))
                unique_values = int(np.unique(finite_values).size)
            else:
                channel_min = channel_max = channel_mean = float("nan")
                channel_std = q05 = median = q95 = float("nan")
                unique_values = 0
            positive_rate_pct = float("nan")
        else:
            channel_mean = totals["sum"] / valid_count if valid_count else float("nan")
            channel_std = (
                float(
                    np.sqrt(
                        max(
                            0.0,
                            (
                                totals["sum_squares"]
                                - totals["sum"] ** 2 / valid_count
                            )
                            / (valid_count - 1),
                        )
                    )
                )
                if valid_count > 1
                else float("nan")
            )
            channel_min = totals["min"] if valid_count else float("nan")
            channel_max = totals["max"] if valid_count else float("nan")
            if totals["invalid_boolean_count"] == 0:
                q05 = _binary_quantile(
                    totals["zero_count"], totals["one_count"], 0.05
                )
                median = _binary_quantile(
                    totals["zero_count"], totals["one_count"], 0.5
                )
                q95 = _binary_quantile(
                    totals["zero_count"], totals["one_count"], 0.95
                )
            else:
                q05 = median = q95 = float("nan")
            unique_values = len(totals["distinct_status_values"])
            positive_rate_pct = (
                100.0 * totals["one_count"] / valid_count
                if valid_count
                else float("nan")
            )
            median_run_step = mean_absolute_step = float("nan")

        anomaly_flag = bool(
            totals["anomaly_candidate_count"] > 0
            or totals["missing_values"] > 0
            or totals["nonfinite_values"] > 0
            or totals["frozen_runs"] > 0
        )
        sensor_rows.append(
            {
                "sensor": column,
                "channel_class": channel_class,
                "measurement_type": measurement_type,
                "phase": phase,
                "unit": unit,
                "run_count": len(rtds_files),
                "record_count": totals["record_count"],
                "valid_samples": valid_count,
                "coverage_pct": (
                    100.0 * valid_count / totals["record_count"]
                    if totals["record_count"]
                    else float("nan")
                ),
                "missing_values": totals["missing_values"],
                "nonfinite_values": totals["nonfinite_values"],
                "unique_values": unique_values,
                "min": channel_min,
                "q05": q05,
                "median": median,
                "mean": channel_mean,
                "std": channel_std,
                "q95": q95,
                "max": channel_max,
                "positive_rate_pct": positive_rate_pct,
                "median_run_median_absolute_step": median_run_step,
                "mean_absolute_step": mean_absolute_step,
                "anomaly_candidate_count": totals["anomaly_candidate_count"],
                "anomaly_candidate_runs": totals["anomaly_candidate_runs"],
                "frozen_analog_runs": totals["frozen_runs"],
                "anomaly_flag": anomaly_flag,
                "anomaly_method": (
                    f"per-run robust z > {ROBUST_OUTLIER_Z:g}; missing/non-finite/frozen checks"
                    if is_analog
                    else "binary domain {0,1}; missing/non-finite checks"
                ),
            }
        )
    sensor_stats = pd.DataFrame(sensor_rows)
    sensor_run_stats = pd.DataFrame(sensor_run_rows)
    synchronization_stats = pd.DataFrame(synchronization_rows)
    interval_array = (
        np.concatenate(sampling_intervals)
        if sampling_intervals
        else np.array([], dtype=float)
    )

    if interval_array.size:
        rtds_sampling = {
            "stream": "RTDS physical measurements",
            "files": len(rtds_files),
            "samples": total_samples,
            "expected_interval_seconds": RTDS_INTERVAL_SECONDS,
            "median_interval_seconds": float(np.median(interval_array)),
            "min_interval_seconds": float(np.min(interval_array)),
            "max_interval_seconds": float(np.max(interval_array)),
            "median_frequency_hz": float(1 / np.median(interval_array)),
            "min_run_frequency_hz": float(
                synchronization_stats["sample_frequency_hz"].min()
            ),
            "max_run_frequency_hz": float(
                synchronization_stats["sample_frequency_hz"].max()
            ),
            "irregular_intervals": sampling_irregular_count,
            "duplicate_time_values": duplicate_times,
        }
    else:
        rtds_sampling = {
            "stream": "RTDS physical measurements",
            "files": len(rtds_files),
            "samples": total_samples,
            "expected_interval_seconds": RTDS_INTERVAL_SECONDS,
            "median_interval_seconds": float("nan"),
            "min_interval_seconds": float("nan"),
            "max_interval_seconds": float("nan"),
            "median_frequency_hz": float("nan"),
            "min_run_frequency_hz": float("nan"),
            "max_run_frequency_hz": float("nan"),
            "irregular_intervals": 0,
            "duplicate_time_values": duplicate_times,
        }

    resource_intervals = []
    resource_samples = 0
    resource_duplicate_times = 0
    resource_non_monotonic_steps = 0
    resource_min_timestamp = None
    resource_max_timestamp = None
    for file_index, path in enumerate(resource_files):
        frame = pd.read_csv(path)
        relative_path = path.relative_to(root).as_posix()
        column_quality_rows.extend(
            _column_quality_rows("vIED resource monitor", relative_path, frame)
        )
        duplicate_row = {
            "stream": "vIED resource monitor",
            "file": relative_path,
            "record_count": len(frame),
            "duplicate_records": int(frame.duplicated().sum()),
            "duplicate_timestamp_values": 0,
            "non_monotonic_timestamp_steps": 0,
            "frame_sequence_issues": 0,
        }
        duplicate_rows.append(duplicate_row)
        file_metrics[path] = {
            "stream": "vIED resource monitor",
            "record_count": len(frame),
            "column_count": len(frame.columns),
            "columns": frame.columns.tolist(),
        }
        if file_index == 0:
            structure_sample_rows.extend(
                _sample_records("vIED resource monitor", relative_path, frame)
            )
        for column in RESOURCE_NUMERIC_COLUMNS:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
                dtype=float
            )
            resource_numeric_values[column].append(values[np.isfinite(values)])
        timestamps = pd.to_datetime(
            frame["Timestamp"], utc=True, errors="coerce"
        )
        valid_timestamps = timestamps.dropna()
        if not valid_timestamps.empty:
            file_min_timestamp = valid_timestamps.min()
            file_max_timestamp = valid_timestamps.max()
            resource_min_timestamp = (
                file_min_timestamp
                if resource_min_timestamp is None
                else min(resource_min_timestamp, file_min_timestamp)
            )
            resource_max_timestamp = (
                file_max_timestamp
                if resource_max_timestamp is None
                else max(resource_max_timestamp, file_max_timestamp)
            )
        timestamp_differences = timestamps.diff().dt.total_seconds().dropna()
        file_duplicate_times = int(valid_timestamps.duplicated().sum())
        resource_duplicate_times += file_duplicate_times
        non_monotonic_steps = int((timestamp_differences <= 0).sum())
        resource_non_monotonic_steps += non_monotonic_steps
        duplicate_row["duplicate_timestamp_values"] = int(
            file_duplicate_times
        )
        duplicate_row["non_monotonic_timestamp_steps"] = non_monotonic_steps
        resource_samples += len(timestamps)
        diffs = timestamp_differences.to_numpy(dtype=float)
        if diffs.size:
            resource_intervals.extend(diffs.tolist())
    resource_array = np.asarray(resource_intervals, dtype=float)
    resource_sampling = {
        "stream": "vIED resource monitor",
        "files": len(resource_files),
        "samples": resource_samples,
        "expected_interval_seconds": RESOURCE_INTERVAL_SECONDS,
        "median_interval_seconds": (
            float(np.median(resource_array)) if resource_array.size else float("nan")
        ),
        "min_interval_seconds": (
            float(np.min(resource_array)) if resource_array.size else float("nan")
        ),
        "max_interval_seconds": (
            float(np.max(resource_array)) if resource_array.size else float("nan")
        ),
        "irregular_intervals": (
            int(
                np.count_nonzero(
                    ~np.isclose(
                        resource_array,
                        RESOURCE_INTERVAL_SECONDS,
                        rtol=0.0,
                        atol=0.5,
                    )
                )
            )
            if resource_array.size
            else 0
        ),
        "duplicate_time_values": resource_duplicate_times,
    }
    resource_sampling["median_frequency_hz"] = (
        1 / resource_sampling["median_interval_seconds"]
        if np.isfinite(resource_sampling["median_interval_seconds"])
        and resource_sampling["median_interval_seconds"] > 0
        else float("nan")
    )
    resource_sampling["min_run_frequency_hz"] = float("nan")
    resource_sampling["max_run_frequency_hz"] = float("nan")
    sampling_stats = pd.DataFrame([rtds_sampling, resource_sampling])

    label_rows = []
    total_labeled_frames = 0
    total_malicious_frames = 0
    for label_index, path in enumerate(label_files):
        relative_path = path.relative_to(root).as_posix()
        label_file_stats = _count_attack_labels(
            path, relative_path, include_samples=label_index == 0
        )
        total = label_file_stats["total"]
        malicious = label_file_stats["positive"]
        column_quality_rows.extend(label_file_stats["quality_rows"])
        duplicate_rows.append(
            {
                "stream": "PCAP frame labels",
                "file": relative_path,
                "record_count": total,
                "duplicate_records": label_file_stats["duplicate_records"],
                "duplicate_timestamp_values": label_file_stats["duplicate_records"],
                "non_monotonic_timestamp_steps": 0,
                "frame_sequence_issues": label_file_stats["sequence_issues"],
            }
        )
        if label_index == 0:
            structure_sample_rows.extend(label_file_stats["sample_rows"])
        file_metrics[path] = {
            "stream": "PCAP frame labels",
            "record_count": total,
            "column_count": len(ATTACK_LABEL_COLUMNS),
            "columns": list(ATTACK_LABEL_COLUMNS),
        }
        total_labeled_frames += total
        total_malicious_frames += malicious
        label_rows.append(
            {
                "scenario": cpps_scenario_from_path(path),
                "capture": path.stem.removesuffix("_labels"),
                "frames": total,
                "malicious_frames": malicious,
                "malicious_rate_pct": 100.0 * malicious / total if total else float("nan"),
            }
        )
    attack_labels = pd.DataFrame(label_rows)
    attack_labels = pd.concat(
        [
            attack_labels,
            pd.DataFrame(
                [
                    {
                        "scenario": "ALL LABELED PCAP CAPTURES",
                        "capture": "aggregate",
                        "frames": total_labeled_frames,
                        "malicious_frames": total_malicious_frames,
                        "malicious_rate_pct": (
                            100.0 * total_malicious_frames / total_labeled_frames
                            if total_labeled_frames
                            else float("nan")
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    column_quality = pd.DataFrame(column_quality_rows)
    duplicate_stats = pd.DataFrame(duplicate_rows)
    quality_summary = (
        column_quality.groupby(["stream", "column"], as_index=False, sort=False)
        .agg(
            observed_dtype=("observed_dtype", lambda values: ", ".join(sorted(set(values)))),
            record_count=("record_count", "sum"),
            missing_values=("missing_values", "sum"),
            nonfinite_values=("nonfinite_values", "sum"),
            type_error_values=("type_error_values", "sum"),
            files_with_dtype_mismatch=("dtype_mismatch", "sum"),
            invalid_values=("invalid_values", "sum"),
        )
    )
    quality_summary["missing_pct"] = (
        100
        * quality_summary["missing_values"]
        / quality_summary["record_count"].replace(0, np.nan)
    )

    schema_rows = []
    for stream, columns in STREAM_COLUMNS.items():
        for column in columns:
            description, unit, data_type, storage_type, role = (
                STREAM_COLUMN_DETAILS[stream][column]
            )
            matching_quality = column_quality.loc[
                (column_quality["stream"] == stream)
                & (column_quality["column"] == column)
            ]
            observed_dtypes = sorted(
                set(matching_quality["observed_dtype"].astype(str))
            )
            schema_rows.append(
                {
                    "stream": stream,
                    "column": column,
                    "meaning": description,
                    "unit": unit,
                    "data_type": data_type,
                    "storage_type": storage_type,
                    "observed_dtype": "; ".join(observed_dtypes) or "not present",
                    "role": role,
                    "is_timestamp": role == "timestamp",
                    "is_target": role == "target",
                    "is_identifier": role == "identifier",
                }
            )
    schema_stats = pd.DataFrame(schema_rows)

    sample_stats = pd.DataFrame(structure_sample_rows)
    descriptive_rows = []
    for column in RTDS_SENSOR_COLUMNS:
        values = (
            np.concatenate(sensor_values[column])
            if sensor_values[column]
            else np.array([], dtype=float)
        )
        details = RTDS_COLUMN_DETAILS[column]
        descriptive_rows.append(
            _descriptive_stats(
                values, "RTDS measurements", column, details[4], details[1]
            )
        )
    for column in RTDS_STATUS_COLUMNS:
        counts = channel_totals[column]
        if counts["invalid_boolean_count"] == 0:
            descriptive_rows.append(
                _binary_descriptive_stats(
                    counts["zero_count"],
                    counts["one_count"],
                    "RTDS measurements",
                    column,
                    RTDS_COLUMN_DETAILS[column][4],
                    RTDS_COLUMN_DETAILS[column][1],
                )
            )
        else:
            descriptive_rows.append(
                {
                    "stream": "RTDS measurements",
                    "column": column,
                    "role": RTDS_COLUMN_DETAILS[column][4],
                    "unit": RTDS_COLUMN_DETAILS[column][1],
                    "count": counts["valid_count"],
                    "mean": float("nan"),
                    "median": float("nan"),
                    "std": float("nan"),
                    "variance": float("nan"),
                    "min": float("nan"),
                    "q1": float("nan"),
                    "q2": float("nan"),
                    "q3": float("nan"),
                    "iqr": float("nan"),
                    "max": float("nan"),
                    "skewness": float("nan"),
                    "kurtosis": float("nan"),
                }
            )
    for column in RESOURCE_NUMERIC_COLUMNS:
        values = (
            np.concatenate(resource_numeric_values[column])
            if resource_numeric_values[column]
            else np.array([], dtype=float)
        )
        details = RESOURCE_COLUMN_DETAILS[column]
        descriptive_rows.append(
            _descriptive_stats(
                values, "vIED resource monitor", column, details[4], details[1]
            )
        )
    descriptive_rows.append(
        _binary_descriptive_stats(
            total_labeled_frames - total_malicious_frames,
            total_malicious_frames,
            "PCAP frame labels",
            "label",
            LABEL_COLUMN_DETAILS["label"][4],
            LABEL_COLUMN_DETAILS["label"][1],
        )
    )
    descriptive_stats = pd.DataFrame(descriptive_rows)

    inventory_rows = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        metrics = file_metrics.get(path, {})
        inventory_rows.append(
            {
                "file": path.relative_to(root).as_posix(),
                "stream": metrics.get("stream", _data_file_kind(path)),
                "format": path.suffix.lower().lstrip(".") or "no extension",
                "size_bytes": path.stat().st_size,
                "size_mib": path.stat().st_size / (1024 ** 2),
                "record_count": metrics.get("record_count", np.nan),
                "column_count": metrics.get("column_count", np.nan),
                "columns": "; ".join(metrics.get("columns", [])),
            }
        )
    file_inventory = pd.DataFrame(inventory_rows)
    stream_rows = []
    for stream, columns in STREAM_COLUMNS.items():
        stream_paths = [
            path
            for path, metrics in file_metrics.items()
            if metrics["stream"] == stream
        ]
        stream_metadata = [file_metrics[path] for path in stream_paths]
        row_counts = [metrics["record_count"] for metrics in stream_metadata]
        stream_rows.append(
            {
                "stream": stream,
                "files": len(stream_paths),
                "total_records": sum(row_counts),
                "columns_per_file": len(columns),
                "min_records_per_file": min(row_counts) if row_counts else 0,
                "max_records_per_file": max(row_counts) if row_counts else 0,
                "total_size_bytes": sum(path.stat().st_size for path in stream_paths),
            }
        )
    stream_overview = pd.DataFrame(stream_rows)
    archive_dir = root.parent.parent / "processed"
    archive_files = (
        sorted(path for path in archive_dir.glob("*.rar") if path.is_file())
        if archive_dir.is_dir()
        else []
    )
    archive_size_bytes = sum(path.stat().st_size for path in archive_files)

    figure_output = (
        Path(figure_dir)
        if figure_dir is not None
        else Path(output_dir).parent.parent / "figures" / "eda"
    )
    plot_files = _save_eda_plots(
        rtds_files[0],
        sensor_values,
        sensor_stats,
        synchronization_stats,
        column_quality,
        duplicate_stats,
        interval_array,
        resource_array,
        attack_labels.iloc[:-1],
        figure_output,
    )

    analog_sensor_count = int(
        (sensor_stats["channel_class"] == "Analog sensor").sum()
    )
    digital_status_count = int(
        (sensor_stats["channel_class"] == "Digital status").sum()
    )
    missing_analog_values = int(
        sensor_stats.loc[
            sensor_stats["channel_class"] == "Analog sensor", "missing_values"
        ].sum()
    )
    nonfinite_analog_values = int(
        sensor_stats.loc[
            sensor_stats["channel_class"] == "Analog sensor", "nonfinite_values"
        ].sum()
    )
    missing_channel_values = int(sensor_stats["missing_values"].sum())
    nonfinite_channel_values = int(sensor_stats["nonfinite_values"].sum())
    flagged_sensors = sensor_stats.loc[sensor_stats["anomaly_flag"]]
    anomaly_run_rows = sensor_run_stats.loc[
        sensor_run_stats["anomaly_candidate"]
    ].copy()
    synchronized_runs = int(
        synchronization_stats["synchronized_within_tolerance"].sum()
    )
    max_timebase_error_us = float(
        synchronization_stats["max_timebase_error_us"].max()
    )
    min_records_per_channel = int(sensor_stats["record_count"].min())
    max_records_per_channel = int(sensor_stats["record_count"].max())
    total_missing_values = int(column_quality["missing_values"].sum())
    total_nonfinite_values = int(column_quality["nonfinite_values"].sum())
    total_type_errors = int(column_quality["type_error_values"].sum())
    dtype_mismatch_count = int(column_quality["dtype_mismatch"].sum())
    total_invalid_values = int(column_quality["invalid_values"].sum())
    total_duplicate_records = int(duplicate_stats["duplicate_records"].sum())
    total_timestamp_order_issues = int(
        duplicate_stats["non_monotonic_timestamp_steps"].sum()
        + duplicate_stats["frame_sequence_issues"].sum()
    )
    timestamp_columns = {"time", "formatted_datetime", "Timestamp"}
    total_missing_timestamps = int(
        column_quality.loc[
            column_quality["column"].isin(timestamp_columns), "missing_values"
        ].sum()
    )
    rtds_order_issues = int(
        duplicate_stats.loc[
            duplicate_stats["stream"] == "RTDS measurements",
            "non_monotonic_timestamp_steps",
        ].sum()
    )
    label_sequence_issues = int(
        duplicate_stats.loc[
            duplicate_stats["stream"] == "PCAP frame labels",
            "frame_sequence_issues",
        ].sum()
    )
    extracted_file_count = len(file_inventory)
    extracted_size_bytes = int(file_inventory["size_bytes"].sum())
    csv_file_count = int((file_inventory["format"] == "csv").sum())
    markdown_file_count = int((file_inventory["format"] == "md").sum())
    pcapng_file_count = int((file_inventory["format"] == "pcapng").sum())

    overview = [
        ("dataset", DATASET_NAME, "This uploaded dataset is CPPS, not the CPES dataset in the original config."),
        ("dataset source DOI", DATASET_DOI, "N. Cibin et al., IEEE Access 14 (2026)."),
        ("dataset purpose", DATASET_PURPOSE, "As described in the source README."),
        ("extracted files", extracted_file_count, "All files below the selected raw data directory."),
        ("extracted CSV files", csv_file_count, "RTDS, vIED resource-monitor, and PCAP frame-label tables."),
        ("extracted Markdown documentation files", markdown_file_count, "README, data dictionary, and changelog."),
        ("extracted PCAPNG files", pcapng_file_count, "PCAPNG captures are listed in the source README but are not extracted in this workspace."),
        ("extracted file bytes", extracted_size_bytes, "Sum of file sizes below the raw data directory."),
        ("extracted file size (MiB)", extracted_size_bytes / (1024 ** 2), "Binary MiB."),
        ("original archive size bytes", archive_size_bytes, "Sum of matching RAR archive sizes under data/processed, when present."),
        ("RTDS measurement files", len(rtds_files), "Runs available as *_rscad.csv."),
        ("RTDS columns per file", len(RTDS_REQUIRED_COLUMNS), "Twelve source columns in each RTDS CSV."),
        ("RTDS runs stated in dataset README", 81, "Published README lists 81 runs."),
        ("RTDS run-file shortfall vs README", max(0, 81 - len(rtds_files)), "Available *_rscad.csv count is compared with README."),
        ("RTDS samples", total_samples, "Rows across all RTDS measurement files."),
        ("RTDS extracted measurement type", "EMT simulation exported by RTDS in hardware-in-the-loop", "Simulated power-system quantities; the IED/vIED and network testbed are physical/virtual testbed components."),
        ("measurement channels", len(MEASURED_CHANNELS), "Time columns are not counted as sensors."),
        ("analog sensor channels", analog_sensor_count, "Three phase currents and three phase voltages."),
        ("digital status channels", digital_status_count, "Fault, breaker, and trip signals."),
        ("records per measured channel min", min_records_per_channel, "RTDS is wide-format: each row contains all measured channels."),
        ("records per measured channel max", max_records_per_channel, "Equal counts indicate complete channel row coverage in this wide-format export."),
        ("RTDS nominal sample interval (ms)", RTDS_INTERVAL_SECONDS * 1000, "Dataset dictionary specifies 1.6 ms (625 Hz)."),
        ("RTDS measured median frequency (Hz)", rtds_sampling["median_frequency_hz"], "Common timestamp axis for all RTDS channels."),
        ("RTDS timestamp range (UTC)", f"{min_timestamp} to {max_timestamp}", "From formatted_datetime."),
        ("RTDS FLT_input positive rate (%)", 100.0 * fault_rows / total_samples if total_samples else float("nan"), "Fault-command samples; distinct from cyber-attack frame labels."),
        ("vIED resource files", len(resource_files), "Resource monitor CSVs."),
        ("vIED resource samples", resource_samples, "Rows across resource monitor files."),
        ("vIED columns per file", len(RESOURCE_COLUMN_DETAILS), "Resource-monitor process and host columns."),
        ("vIED resource time range (UTC)", f"{resource_min_timestamp} to {resource_max_timestamp}", "Timestamp range across resource-monitor CSVs."),
        ("resource nominal interval (s)", RESOURCE_INTERVAL_SECONDS, "Dataset dictionary specifies 2 s."),
        ("resource irregular intervals", resource_sampling["irregular_intervals"], "Compared against the 2 s nominal interval with 0.5 s tolerance."),
        ("resource duplicate timestamps", resource_duplicate_times, "Within individual resource-monitor files."),
        ("resource non-monotonic timestamp steps", resource_non_monotonic_steps, "Within individual resource-monitor files."),
        ("PCAP label columns per file", len(ATTACK_LABEL_COLUMNS), "frame_number and label; PCAPNG frame bytes are not present in the extracted raw directory."),
        ("published PCAPNG capture count", 89, "Source README lists 89 network captures; no PCAPNG files were extracted for this EDA."),
        ("RTDS source column count", len(RTDS_REQUIRED_COLUMNS), "Per source measurement CSV."),
        ("vIED source column count", len(RESOURCE_COLUMN_DETAILS), "Per source resource-monitor CSV."),
        ("PCAP label source column count", len(ATTACK_LABEL_COLUMNS), "Per frame-label CSV."),
        ("RTDS runs synchronized within tolerance", synchronized_runs, f"Tolerance: {SYNC_TOLERANCE_US:g} microseconds between relative time and formatted_datetime."),
        ("RTDS maximum relative/UTC timebase error (us)", max_timebase_error_us, "Computed per run after subtracting the first timestamp."),
        ("RTDS timebase mismatch rows", timestamp_mismatch_rows, f"Rows over {SYNC_TOLERANCE_US:g} microsecond tolerance."),
        ("PCAP label files", len(label_files), "Ground truth applies to PCAP frames, not RTDS samples."),
        ("labeled PCAP frames", total_labeled_frames, "Across provided *_labels.csv files only."),
        ("malicious PCAP frames", total_malicious_frames, "label == 1."),
        ("malicious PCAP frame rate (%)", 100.0 * total_malicious_frames / total_labeled_frames if total_labeled_frames else float("nan"), "Not an RTDS-sample anomaly rate."),
        ("RTDS duplicate time values", duplicate_times, "Within individual run files."),
        ("RTDS irregular intervals", sampling_irregular_count, "Intervals not within 0.1 microseconds of 1.6 ms."),
        ("missing timestamp values", total_missing_timestamps, "RTDS time/UTC and vIED Timestamp columns."),
        ("RTDS non-monotonic timestamp steps", rtds_order_issues, "Within individual RTDS runs."),
        ("PCAP label frame-sequence issues", label_sequence_issues, "Expected frame_number sequence starts at 1 and increments by one in each label file."),
        ("RTDS missing analog values", missing_analog_values, "Missing values across the six analog channels."),
        ("RTDS non-finite analog values", nonfinite_analog_values, "NaN/Inf check across the six analog channels."),
        ("RTDS missing values across all channels", missing_channel_values, "Includes six analog channels and four digital status channels."),
        ("RTDS non-finite values across all channels", nonfinite_channel_values, "Includes six analog channels and four digital status channels."),
        ("missing values across all data streams", total_missing_values, "Aggregated from RTDS, resource-monitor, and PCAP frame-label columns."),
        ("non-finite values across all data streams", total_nonfinite_values, "NaN/Inf values in numeric source columns."),
        ("type parse errors across all data streams", total_type_errors, "Non-missing source values that cannot be parsed to the documented storage type."),
        ("source file dtype mismatches", dtype_mismatch_count, "Per-file columns whose inferred dtype is not numeric where the dictionary expects numeric."),
        ("invalid values across all data streams", total_invalid_values, "Binary-domain, positive frame-number, and documented resource-percentage/range checks."),
        ("duplicate full records across all data files", total_duplicate_records, "Counted per CSV, not across unrelated runs or captures."),
        ("timestamp/frame sequence ordering issues", total_timestamp_order_issues, "Non-monotonic timestamp steps plus frame-number sequence mismatches."),
        ("sensor channels with anomaly candidates", len(flagged_sensors), "Statistical/data-quality candidates; not ground-truth physical faults."),
        ("anomaly candidate values", int(sensor_stats["anomaly_candidate_count"].sum()), "Analog robust z > 8; digital status outside {0,1}."),
        ("sensor-noise ground truth", "Not specified", "RTDS data are simulated EMT outputs; sample differences describe signal dynamics, not calibrated sensor noise."),
    ]
    for row in stream_overview.itertuples():
        overview.extend(
            [
                (f"{row.stream} file count", row.files, "Source CSV files."),
                (f"{row.stream} total records", row.total_records, "Total source rows; stream counts are separate schemas and should not be combined as one time series."),
                (f"{row.stream} columns per file", row.columns_per_file, "Source CSV fields."),
                (f"{row.stream} aggregate file bytes", row.total_size_bytes, "Sum of source CSV file sizes."),
            ]
        )
    for column, count in status_true_counts.items():
        overview.append(
            (
                f"{column} positive rate (%)",
                100.0 * count / total_samples if total_samples else float("nan"),
                "Proportion of RTDS samples with signal value > 0.5.",
            )
        )
    overview_stats = pd.DataFrame(overview, columns=["metric", "value", "notes"])

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    files = {
        "overview": output / "cpps_eda_overview.csv",
        "stream_overview": output / "cpps_eda_stream_overview.csv",
        "file_inventory": output / "cpps_eda_file_inventory.csv",
        "schema": output / "cpps_eda_data_schema.csv",
        "structure_samples": output / "cpps_eda_structure_samples.csv",
        "column_quality": output / "cpps_eda_column_quality.csv",
        "column_quality_summary": output / "cpps_eda_column_quality_summary.csv",
        "duplicates": output / "cpps_eda_duplicate_stats.csv",
        "descriptive": output / "cpps_eda_descriptive_stats.csv",
        "sensors": output / "cpps_eda_sensor_stats.csv",
        "sensor_runs": output / "cpps_eda_sensor_run_stats.csv",
        "sensor_anomalies": output / "cpps_eda_sensor_anomalies.csv",
        "synchronization": output / "cpps_eda_sensor_synchronization.csv",
        "sampling": output / "cpps_eda_sampling_stats.csv",
        "labels": output / "cpps_eda_attack_label_stats.csv",
        "report": output / "cpps_eda_summary.md",
    }
    files.update({f"plot_{name}": path for name, path in plot_files.items()})
    overview_stats.to_csv(files["overview"], index=False)
    stream_overview.to_csv(files["stream_overview"], index=False)
    file_inventory.to_csv(files["file_inventory"], index=False)
    schema_stats.to_csv(files["schema"], index=False)
    sample_stats.to_csv(files["structure_samples"], index=False)
    column_quality.to_csv(files["column_quality"], index=False)
    quality_summary.to_csv(files["column_quality_summary"], index=False)
    duplicate_stats.to_csv(files["duplicates"], index=False)
    descriptive_stats.to_csv(files["descriptive"], index=False)
    sensor_stats.to_csv(files["sensors"], index=False)
    sensor_run_stats.to_csv(files["sensor_runs"], index=False)
    anomaly_run_rows.to_csv(files["sensor_anomalies"], index=False)
    synchronization_stats.to_csv(files["synchronization"], index=False)
    sampling_stats.to_csv(files["sampling"], index=False)
    attack_labels.to_csv(files["labels"], index=False)
    sensor_table = [
        "| Channel | Kind | Unit | Records | Min | Max | Mean | Std | Candidates |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sensor_rows:
        sensor_table.append(
            "| {sensor} | {measurement_type} | {unit} | {record_count:,} | {min:.6g} | {max:.6g} | {mean:.6g} | {std:.6g} | {anomaly_candidate_count:,} |".format(
                **row
            )
        )
    flagged_summary = (
        ", ".join(
            f"{row.sensor} ({int(row.anomaly_candidate_count):,})"
            for row in flagged_sensors.itertuples()
        )
        or "None"
    )
    stream_table = [
        "| Stream | Files | Total records | Columns/file | File size (MiB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in stream_overview.itertuples():
        stream_table.append(
            f"| {row.stream} | {row.files:,} | {row.total_records:,} | "
            f"{row.columns_per_file} | {row.total_size_bytes / (1024 ** 2):.2f} |"
        )
    schema_table = [
        "| Stream | Column | Meaning | Data type | Storage | Unit | Role |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in schema_stats.itertuples():
        schema_table.append(
            f"| {row.stream} | `{row.column}` | {row.meaning} | {row.data_type} | "
            f"{row.observed_dtype} | {row.unit} | {row.role} |"
        )
    rtds_samples = sample_stats.loc[
        (sample_stats["stream"] == "RTDS measurements")
        & sample_stats["sample_window"].isin(("first_5", "last_5"))
    ]
    rtds_sample_columns = [
        "row_number",
        *RTDS_REQUIRED_COLUMNS,
    ]
    sample_table = [
        "| " + " | ".join(rtds_sample_columns) + " |",
        "| " + " | ".join("---" for _ in rtds_sample_columns) + " |",
    ]
    for row in rtds_samples.loc[:, rtds_sample_columns].itertuples(
        index=False, name=None
    ):
        sample_table.append(
            "| " + " | ".join(_display_value(value) for value in row) + " |"
        )
    duplicates_by_stream = duplicate_stats.groupby("stream", as_index=False).agg(
        duplicate_records=("duplicate_records", "sum"),
        timestamp_duplicates=("duplicate_timestamp_values", "sum"),
        timestamp_order_issues=("non_monotonic_timestamp_steps", "sum"),
        frame_sequence_issues=("frame_sequence_issues", "sum"),
    )
    duplicate_table = [
        "| Stream | Duplicate records | Duplicate timestamps/IDs | Ordering/sequence issues |",
        "|---|---:|---:|---:|",
    ]
    for row in duplicates_by_stream.itertuples():
        duplicate_table.append(
            f"| {row.stream} | {row.duplicate_records:,} | "
            f"{row.timestamp_duplicates:,} | "
            f"{row.timestamp_order_issues + row.frame_sequence_issues:,} |"
        )
    archive_description = (
        ", ".join(
            f"`{path.name}` ({path.stat().st_size:,} bytes)"
            for path in archive_files
        )
        or "No source RAR archive found beside the raw directory."
    )
    report_lines = [
        "# CPPS digital-substation dataset: EDA summary",
        "",
        "## 1. Dataset overview",
        f"- **Name:** {DATASET_NAME}.",
        f"- **Source:** N. Cibin et al., *IEEE Access* 14 (2026), DOI: {DATASET_DOI}.",
        f"- **Purpose:** {DATASET_PURPOSE}",
        f"- **Extracted data:** {extracted_file_count} files ({csv_file_count} CSV, {markdown_file_count} Markdown), "
        f"{extracted_size_bytes:,} bytes ({extracted_size_bytes / (1024 ** 2):.2f} MiB). "
        f"The source archive is {archive_description}",
        f"- **Capture formats:** source files here are CSV/Markdown; the README describes 89 PCAPNG captures, "
        f"but {pcapng_file_count} PCAPNG files are currently extracted under the raw data directory.",
        "- **Acquisition type:** RTDS bus measurements are EMT simulation outputs in a hardware-in-the-loop testbed. "
        "vIED host/process statistics are measured from the virtual machine; PCAPNG traffic was captured from the lab "
        "testbed and anonymized/sanitized in the published dataset.",
        f"- **RTDS period (UTC):** {min_timestamp} to {max_timestamp}; nominal sample interval "
        f"{RTDS_INTERVAL_SECONDS * 1000:g} ms ({1 / RTDS_INTERVAL_SECONDS:g} Hz).",
        f"- **vIED monitoring period (UTC):** {resource_min_timestamp} to {resource_max_timestamp}; "
        f"nominal interval {RESOURCE_INTERVAL_SECONDS:g} s ({1 / RESOURCE_INTERVAL_SECONDS:g} Hz).",
        "- **PCAP timing:** no PCAPNG timestamps are analyzed here. The README describes SV traffic at 4,800 frames/s "
        "and approximately 9,600 frames/s during SV injection; this is a network frame rate, not RTDS sample frequency.",
        "",
        "| Stream | Files | Total records | Columns/file | File size (MiB) |",
        "|---|---:|---:|---:|---:|",
        *stream_table[2:],
        "",
        "The per-file byte size, record count, column count, and source columns are in "
        "[the file inventory](./cpps_eda_file_inventory.csv). The original archive is outside the extracted raw directory.",
        "",
        "## 2. Data structure",
        "- **RTDS timestamps:** `time` is relative seconds; `formatted_datetime` is UTC.",
        "- **Target:** `label` in the PCAP frame-label CSV is the communication-attack target (0/1). RTDS samples have no "
        "direct target column; PCAP frame labels are not aligned to RTDS sample rows.",
        "- **Identifiers:** raw RTDS CSVs have no sensor ID or device ID. Run/scenario identity is inferred from paths; "
        "`frame_number` identifies position in a PCAPNG, while `PID` identifies the vIED process.",
        "- **Electrical measurements:** `I1_a/b/c` (kA) and `V1_a/b/c` (kV) are the bus-1 phase currents and voltages. "
        "The four remaining RTDS signals are binary fault/breaker/trip statuses.",
        "",
        "### Column definitions and types",
        *schema_table,
        "",
        "### RTDS preview (first five and last five rows of one representative run)",
        *sample_table,
        "",
        "First/last five rows for each available stream are also provided in "
        "[the structure sample CSV](./cpps_eda_structure_samples.csv).",
        "",
        "## 3. Data quality",
        f"- **Missing values:** {total_missing_values:,} across all extracted streams; "
        f"{missing_channel_values:,} among RTDS measurement channels.",
        f"- **Non-finite values:** {total_nonfinite_values:,}; **type parse errors:** {total_type_errors:,}; "
        f"**inferred numeric dtype mismatches:** {dtype_mismatch_count:,} file-column pairs.",
        f"- **Invalid values:** {total_invalid_values:,} under documented binary, identifier, and percentage-domain checks.",
        "- **Per-sensor data loss:** see `missing_values`, `coverage_pct`, and `valid_samples` in the sensor statistics table.",
        "- **Time order and sampling gaps:** "
        f"{sampling_irregular_count:,} RTDS and {resource_sampling['irregular_intervals']:,} vIED "
        f"intervals are off-cadence; missing timestamps: {total_missing_timestamps:,}; "
        f"RTDS timestamp-order issues: {rtds_order_issues:,}; "
        f"PCAP frame-sequence issues: {label_sequence_issues:,}. "
        "Per-run RTDS timestamp synchronization is tabulated separately.",
        "",
        "### Duplicate-record statistics",
        *duplicate_table,
        "",
        "Per-file duplicate and ordering counts are in [the duplicate statistics CSV](./cpps_eda_duplicate_stats.csv).",
        "",
        "### Data-quality charts",
        "- [Missing-value heatmap by file and column](../figures/eda/cpps_missing_value_heatmap.png)",
        "- [Missing-value bar chart by column](../figures/eda/cpps_missing_value_by_column.png)",
        "- [Duplicate-record statistics](../figures/eda/cpps_duplicate_statistics.png)",
        "",
        "Detailed per-file/per-column checks are in [the column quality table](./cpps_eda_column_quality.csv) "
        "and [the aggregate column quality table](./cpps_eda_column_quality_summary.csv).",
        "",
        "## 4. Descriptive statistics",
        "The full table contains count, mean, median, sample standard deviation and variance, minimum, Q1/Q2/Q3, "
        "IQR, maximum, skewness, and Fisher excess kurtosis for RTDS channels, vIED numeric metrics, "
        "and the binary PCAP target. Identifiers and timestamps are excluded.",
        "",
        "[Download descriptive statistics](./cpps_eda_descriptive_stats.csv).",
        "",
        "## Additional results: sensor-wise analysis",
        f"- **Data identity:** CPPS cybersecurity dataset for digital substations; it is not the CPES dataset named in the project's original config.",
        f"- **RTDS:** {len(rtds_files):,} measurement CSVs, {total_samples:,} samples, {analog_sensor_count} analog channels and {digital_status_count} digital status channels.",
        f"- **RTDS sampling:** nominal {RTDS_INTERVAL_SECONDS * 1000:g} ms (625 Hz); median observed interval {rtds_sampling['median_interval_seconds'] * 1000:.6g} ms, with {sampling_irregular_count:,} off-cadence intervals and {duplicate_times:,} repeated time values.",
        f"- **Time synchronization:** all RTDS channels share one timestamp per row; {synchronized_runs}/{len(rtds_files)} runs match relative `time` and UTC timestamps within {SYNC_TOLERANCE_US:g} us; maximum residual {max_timebase_error_us:.6g} us.",
        f"- **Data quality:** {missing_channel_values:,} missing and {nonfinite_channel_values:,} non-finite values across all channels ({missing_analog_values:,} and {nonfinite_analog_values:,} in the analog channels); every channel has {min_records_per_channel:,}-{max_records_per_channel:,} records.",
        f"- **vIED monitoring:** {len(resource_files):,} files and {resource_samples:,} samples; median interval {resource_sampling['median_interval_seconds']:.6g} s (observed range {resource_sampling['min_interval_seconds']:g}-{resource_sampling['max_interval_seconds']:g} s).",
        f"- **Cyber labels:** {len(label_files):,} PCAP-label files, {total_labeled_frames:,} frames, {total_malicious_frames:,} malicious ({100.0 * total_malicious_frames / total_labeled_frames:.4f}%). This rate is over labeled PCAP frames only, not RTDS samples.",
        f"- **Fault signal:** `FLT_input` is positive for {100.0 * fault_rows / total_samples:.4f}% of RTDS samples; this is separate from the cyber-attack labels.",
        f"- **Potential abnormal channels:** {flagged_summary}. Candidates use per-run robust z > {ROBUST_OUTLIER_Z:g} for analog values and binary-domain checks for statuses; they require physical review and are not confirmed faults.",
        "- **Physical noise:** the source describes simulated EMT outputs but gives no calibrated sensor-noise model/ground truth. Sample-to-sample differences are signal dynamics, not a measured noise estimate.",
        "",
        "## Sensor-wise summary",
        *sensor_table,
        "",
        "## Dataset caveat",
        "The archive README lists 81 runs, while this uploaded copy contains 80 `*_rscad.csv` files. The GOOSE `IEDSpoofingDuringFaultReclosure` group has runs 1, 3, 4 and 5; run 2 is absent from the measurement CSVs.",
        "",
        "PCAP attack labels are per-frame and are not aligned to RTDS measurement timestamps. No PCAP files were extracted for this sensor EDA.",
        "",
        "## Detailed tables",
        "- [Overview](./cpps_eda_overview.csv)",
        "- [Per-stream overview](./cpps_eda_stream_overview.csv)",
        "- [Per-file inventory](./cpps_eda_file_inventory.csv)",
        "- [Column schema](./cpps_eda_data_schema.csv)",
        "- [Structure sample rows](./cpps_eda_structure_samples.csv)",
        "- [Per-file/per-column quality](./cpps_eda_column_quality.csv)",
        "- [Aggregate column quality](./cpps_eda_column_quality_summary.csv)",
        "- [Duplicate statistics](./cpps_eda_duplicate_stats.csv)",
        "- [Descriptive statistics](./cpps_eda_descriptive_stats.csv)",
        "- [Per-channel statistics](./cpps_eda_sensor_stats.csv)",
        "- [Per-run channel statistics](./cpps_eda_sensor_run_stats.csv)",
        "- [Anomaly candidates](./cpps_eda_sensor_anomalies.csv)",
        "- [Per-run synchronization](./cpps_eda_sensor_synchronization.csv)",
        "- [Sampling statistics](./cpps_eda_sampling_stats.csv)",
        "- [Per-capture attack-label rates](./cpps_eda_attack_label_stats.csv)",
        "",
        "## Charts",
        "- [RTDS waveforms](../figures/eda/cpps_rtds_waveforms.png)",
        "- [Sensor distributions](../figures/eda/cpps_sensor_distributions.png)",
        "- [Sampling intervals](../figures/eda/cpps_sampling_intervals.png)",
        "- [Attack-label rates](../figures/eda/cpps_attack_label_rates.png)",
        "- [Digital status rates](../figures/eda/cpps_digital_status_rates.png)",
        "- [Mean and standard deviation](../figures/eda/cpps_sensor_mean_std.png)",
        "- [Observed value ranges](../figures/eda/cpps_sensor_ranges.png)",
        "- [Anomaly candidates](../figures/eda/cpps_sensor_anomaly_candidates.png)",
        "- [Sampling and synchronization](../figures/eda/cpps_sensor_synchronization.png)",
        "- [Missing-value heatmap](../figures/eda/cpps_missing_value_heatmap.png)",
        "- [Missing-value bar chart](../figures/eda/cpps_missing_value_by_column.png)",
        "- [Duplicate statistics](../figures/eda/cpps_duplicate_statistics.png)",
        "",
        f"Source: N. Cibin et al., *Cyber-Physical Power System Dataset for Cyber Security of Digital Substations*, IEEE Access 14 (2026), DOI: {DATASET_DOI}.",
    ]
    files["report"].write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return files


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw" / "cpps"
    output_dir = project_root / "results" / "tables"
    figure_dir = project_root / "results" / "figures" / "eda"
    outputs = run_cpps_eda(raw_dir, output_dir, figure_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")

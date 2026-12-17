"""
Exploratory Data Analysis (EDA) for the LEAD dataset.

Expected columns:
    building_id, timestamp, meter_reading, anomaly

Outputs:
    results/figures/eda/lead/
        dataset_overview.txt
        data_quality.txt
        univariate_analysis.txt
        detailed_analysis.txt
        figure/
            *.png

Run from the project environment:
    python path/to/eda_lead.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a GUI.

import matplotlib.pyplot as plt
import pandas as pd

from load_dataset import load_lead_dataset


# ============================================================
# 0. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures" / "eda" / "lead"
FIGURE_DIR = OUTPUT_DIR / "figure"

EXPECTED_BUILDINGS = 200
EXPECTED_INTERVAL = "1h"
TOP_N = 20
FIGURE_DPI = 300

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. COMMON HELPERS
# ============================================================

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized copy; do not modify the input DataFrame."""
    required = {"building_id", "timestamp", "meter_reading", "anomaly"}
    missing_columns = required.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    result = df.copy()
    result["timestamp"] = pd.to_datetime(
        result["timestamp"], errors="coerce"
    )
    result["meter_reading"] = pd.to_numeric(
        result["meter_reading"], errors="coerce"
    )
    result["anomaly"] = pd.to_numeric(
        result["anomaly"], errors="coerce"
    )
    return result


def save_report(filename: str, sections: list[str]) -> None:
    """Save text analysis to OUTPUT_DIR."""
    path = OUTPUT_DIR / filename
    path.write_text("\n\n".join(sections).rstrip() + "\n", encoding="utf-8")


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save and close a matplotlib figure."""
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / filename,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close(fig)


def format_percentage(numerator: int, denominator: int) -> float:
    return numerator / denominator * 100 if denominator else 0.0


def valid_binary_anomaly(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with valid binary anomaly labels (0 or 1)."""
    return df[df["anomaly"].isin([0, 1])].copy()


# ============================================================
# 2. DATASET OVERVIEW
# ============================================================

def dataset_overview(df: pd.DataFrame) -> None:
    report = [
        "========== DATASET OVERVIEW ==========",
        f"Number of rows: {len(df):,}",
        f"Number of columns: {df.shape[1]}",
        f"Columns: {df.columns.tolist()}",
        "\n========== FIRST 10 ROWS ==========",
        df.head(10).to_string(index=False),
        "\n========== DATA TYPES ==========",
        df.dtypes.to_string(),
        "\n========== MEMORY USAGE ==========",
        f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
        "\n========== STATISTICAL SUMMARY ==========",
        df.describe(include="all").to_string()
    ]

    if df["timestamp"].notna().any():
        report.extend([
            "\n========== DATASET TIME COVERAGE ==========",
            f"Earliest timestamp: {df['timestamp'].min()}",
            f"Latest timestamp: {df['timestamp'].max()}",
            f"Unique timestamps: {df['timestamp'].nunique():,}"
        ])

    save_report("dataset_overview.txt", report)


# ============================================================
# 3. DATA QUALITY
# ============================================================

def analyze_missing_values(df: pd.DataFrame) -> str:
    missing_count = df.isna().sum()
    result = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percentage": (
            missing_count / len(df) * 100 if len(df) else 0
        )
    }).sort_values("Missing_Count", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_data = result[result["Missing_Count"] > 0]

    if plot_data.empty:
        ax.text(
            0.5, 0.5, "No missing values",
            ha="center", va="center", transform=ax.transAxes
        )
        ax.set_axis_off()
    else:
        plot_data["Missing_Count"].sort_values().plot(
            kind="barh", ax=ax
        )

        # Display missing counts at the end of each bar
        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.0f",
                padding=4,
                fontsize=9
            )

        ax.set_title("Missing Values by Column")
        ax.set_xlabel("Number of missing records")
        ax.set_ylabel("Column")
        ax.margins(x=0.12)

    save_figure(fig, "missing_values_by_column.png")
    return result.to_string()


def analyze_duplicate_keys(df: pd.DataFrame) -> str:
    duplicate_rows = int(df.duplicated().sum())
    duplicate_keys_mask = df.duplicated(
        subset=["building_id", "timestamp"], keep=False
    )
    duplicate_key_rows = df.loc[duplicate_keys_mask]

    duplicate_groups = (
        duplicate_key_rows.groupby(
            ["building_id", "timestamp"], dropna=False
        ).size().sort_values(ascending=False)
    )

    report = [
        "========== DUPLICATE ROWS ==========",
        f"Fully duplicated rows: {duplicate_rows:,}",
        f"Duplicate row percentage: "
        f"{format_percentage(duplicate_rows, len(df)):.4f}%",
        "\n========== DUPLICATE BUILDING-TIMESTAMP KEYS ==========",
        f"Rows involved in duplicated keys: {len(duplicate_key_rows):,}",
        f"Number of duplicated key combinations: {len(duplicate_groups):,}",
        (
            "Extra rows beyond one row per duplicated key: "
            f"{len(duplicate_key_rows) - len(duplicate_groups):,}"
        ),
        "\nTop duplicated building_id/timestamp combinations:",
        duplicate_groups.head(TOP_N).to_string()
        if not duplicate_groups.empty else "No duplicated keys found."
    ]

    if not duplicate_groups.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        duplicate_groups.head(TOP_N).sort_values().plot(
            kind="barh", ax=ax
        )
        ax.set_title("Top Duplicated Building-Timestamp Keys")
        ax.set_xlabel("Number of rows")
        ax.set_ylabel("(building_id, timestamp)")
        save_figure(fig, "duplicate_keys_top20.png")

    return "\n".join(report)


def analyze_invalid_values(df: pd.DataFrame) -> str:
    negative_readings = int((df["meter_reading"] < 0).sum())
    infinite_readings = int(
        df["meter_reading"].isin([float("inf"), float("-inf")]).sum()
    )
    invalid_anomaly = int(
        (df["anomaly"].notna() & ~df["anomaly"].isin([0, 1])).sum()
    )
    invalid_timestamps = int(
        (df["timestamp"].isna() & df.index.to_series().notna()).sum()
    )

    # Distinguish originally missing readings from non-numeric values by
    # checking the source values before numeric conversion in run_eda.
    counts = pd.Series({
        "Negative meter_reading": negative_readings,
        "Infinite meter_reading": infinite_readings,
        "Invalid anomaly labels": invalid_anomaly,
        "Invalid/missing timestamps": invalid_timestamps
    })

    report = [
        "========== INVALID VALUES ==========",
        counts.to_string(),
        (
            "\nNote: meter_reading values that cannot be converted to numeric "
            "are represented as NaN after parsing. Check the missing-value "
            "report and the original source column to distinguish malformed "
            "values from genuinely missing values."
        )
    ]

    # Only plot when at least one invalid value exists
    if (counts > 0).any():
        fig, ax = plt.subplots(figsize=(9, 5))

        counts[counts > 0].sort_values().plot(
            kind="barh",
            ax=ax
        )

        # Display values at the end of each bar
        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.0f",
                padding=4,
                fontsize=9
            )

        ax.set_title("Invalid Values by Type")
        ax.set_xlabel("Number of records")
        ax.set_ylabel("Issue")
        ax.margins(x=0.12)

        fig.tight_layout()
        save_figure(fig, "invalid_values_by_type.png")

    return "\n".join(report)


def analyze_missing_meter_reading(df: pd.DataFrame) -> str:
    missing_df = df[df["meter_reading"].isna()].copy()
    total_missing = len(missing_df)
    total_records = len(df)

    report = [
        "========== MISSING METER READING ==========",
        f"Total missing records: {total_missing:,}",
        f"Missing percentage: "
        f"{format_percentage(total_missing, total_records):.4f}%"
    ]

    if missing_df.empty:
        report.append("No missing meter_reading values.")
        return "\n".join(report)

    building_stats = (
        df.groupby("building_id", dropna=False)
        .agg(
            Total_Records=("meter_reading", "size"),
            Missing_Count=("meter_reading", "size")
        )
    )
    actual_missing = (
        missing_df.groupby("building_id", dropna=False)
        .size().rename("Missing_Count")
    )
    building_stats = building_stats.drop(columns="Missing_Count").join(
        actual_missing, how="left"
    ).fillna({"Missing_Count": 0})
    building_stats["Missing_Count"] = (
        building_stats["Missing_Count"].astype(int)
    )
    building_stats["Missing_Percentage"] = (
        building_stats["Missing_Count"]
        / building_stats["Total_Records"] * 100
    )
    building_stats = building_stats[
        building_stats["Missing_Count"] > 0
    ].sort_values("Missing_Count", ascending=False)

    anomaly_stats = (
        df.assign(is_missing=df["meter_reading"].isna())
        .groupby("anomaly", dropna=False)
        .agg(
            Total_Records=("is_missing", "size"),
            Missing_Count=("is_missing", "sum")
        )
    )
    anomaly_stats["Missing_Percentage"] = (
        anomaly_stats["Missing_Count"]
        / anomaly_stats["Total_Records"] * 100
    )

    report.extend([
        "\n========== MISSING BY BUILDING ==========",
        building_stats.to_string(),
        "\n========== MISSING BY ANOMALY LABEL ==========",
        anomaly_stats.to_string()
    ])

    if missing_df["timestamp"].notna().any():
        daily = (
            missing_df.dropna(subset=["timestamp"])
            .set_index("timestamp")
            .resample("D").size()
        )
        hourly = (
            missing_df.dropna(subset=["timestamp"])["timestamp"]
            .dt.hour.value_counts().sort_index()
        )

        report.extend([
            "\n========== MISSING BY DATE (DAILY) ==========",
            daily[daily > 0].to_string(),
            "\n========== MISSING BY HOUR OF DAY ==========",
            hourly.to_string()
        ])

        fig, ax = plt.subplots(figsize=(13, 5))
        daily.plot(ax=ax)
        ax.set_title("Missing Meter Readings Over Time")
        ax.set_xlabel("Date")
        ax.set_ylabel("Missing records")
        save_figure(fig, "missing_meter_reading_by_date.png")

        fig, ax = plt.subplots(figsize=(9, 5))
        hourly.reindex(range(24), fill_value=0).plot(
            kind="bar", ax=ax
        )
        ax.set_title("Missing Meter Readings by Hour of Day")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Missing records")
        save_figure(fig, "missing_meter_reading_by_hour.png")

    if not building_stats.empty:
        fig, ax = plt.subplots(figsize=(10, 7))

        building_stats.head(TOP_N)["Missing_Count"].sort_values().plot(
            kind="barh", ax=ax
        )

        # Display values at the end of each bar
        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.0f",
                padding=4,
                fontsize=9
            )

        ax.set_title("Buildings with the Most Missing Meter Readings")
        ax.set_xlabel("Missing records")
        ax.set_ylabel("Building ID")
        ax.margins(x=0.12)

        fig.tight_layout()
        save_figure(fig, "missing_meter_reading_top_buildings.png")

    return "\n".join(report)


def analyze_building_records_by_timestamp(df: pd.DataFrame) -> str:
    building_counts = (
        df.dropna(subset=["timestamp", "building_id"])
        .groupby("timestamp")["building_id"].nunique().sort_index()
    )
    incomplete = building_counts[building_counts < EXPECTED_BUILDINGS]

    report = [
        "========== BUILDING RECORDS BY TIMESTAMP ==========",
        f"Expected buildings per timestamp: {EXPECTED_BUILDINGS}",
        f"Number of unique timestamps: {len(building_counts):,}",
        f"Timestamps with fewer than {EXPECTED_BUILDINGS} buildings: "
        f"{len(incomplete):,}",
        f"Timestamps with exactly {EXPECTED_BUILDINGS} buildings: "
        f"{int((building_counts == EXPECTED_BUILDINGS).sum()):,}",
        f"Timestamps with more than {EXPECTED_BUILDINGS} buildings: "
        f"{int((building_counts > EXPECTED_BUILDINGS).sum()):,}",
        "\nTimestamps with the fewest recorded buildings:",
        building_counts.nsmallest(TOP_N).to_string()
    ]

    if not building_counts.empty:
        # Daily minimum makes long hourly series easier to inspect while
        # retaining the worst coverage observed each day.
        daily_min = building_counts.resample("D").min()

        fig, ax = plt.subplots(figsize=(13, 5))
        daily_min.plot(ax=ax, label="Daily minimum")
        ax.axhline(
            EXPECTED_BUILDINGS, linestyle="--",
            label=f"Expected ({EXPECTED_BUILDINGS})"
        )
        ax.set_title("Daily Minimum Number of Recorded Buildings")
        ax.set_xlabel("Date")
        ax.set_ylabel("Number of buildings")
        ax.legend()
        save_figure(fig, "building_records_by_timestamp.png")

    return "\n".join(report)


def data_quality_analysis(df: pd.DataFrame, original_df: pd.DataFrame) -> None:
    report = [
        "========== MISSING VALUES BY COLUMN ==========",
        analyze_missing_values(df),
        "\n========== DUPLICATE ANALYSIS ==========",
        analyze_duplicate_keys(df),
        "\n========== INVALID VALUES ==========",
        analyze_invalid_values(df),
        "\n========== MISSING METER READING DETAILS ==========",
        analyze_missing_meter_reading(df),
        "\n========== BUILDING COVERAGE BY TIMESTAMP ==========",
        analyze_building_records_by_timestamp(df)
    ]

    # Preserve a check for values that failed numeric conversion in source.
    if "meter_reading" in original_df.columns:
        source_nonmissing = original_df["meter_reading"].notna()
        parsed_missing = df["meter_reading"].isna()
        malformed_count = int((source_nonmissing & parsed_missing).sum())
        report.append(
            "\n========== NON-NUMERIC SOURCE METER READINGS ==========\n"
            f"Non-missing source values that failed numeric conversion: "
            f"{malformed_count:,}"
        )

    save_report("data_quality.txt", report)


# ============================================================
# 4. UNIVARIATE ANALYSIS
# ============================================================

def analyze_numerical_features(df: pd.DataFrame) -> str:
    values = df["meter_reading"].replace(
        [float("inf"), float("-inf")], pd.NA
    ).dropna()

    if values.empty:
        return "No valid numerical meter_reading values found."

    report = [
        "========== METER READING DESCRIPTIVE STATISTICS ==========",
        f"Count: {values.count():,}",
        f"Mean: {values.mean():.6f}",
        f"Median: {values.median():.6f}",
        f"Mode (up to 5): {values.mode().head(5).tolist()}",
        f"Standard deviation: {values.std():.6f}",
        f"Variance: {values.var():.6f}",
        f"Minimum: {values.min():.6f}",
        f"Q1 (25%): {values.quantile(0.25):.6f}",
        f"Q2 (50%): {values.quantile(0.50):.6f}",
        f"Q3 (75%): {values.quantile(0.75):.6f}",
        f"Maximum: {values.max():.6f}",
        f"Skewness: {values.skew():.6f}",
        f"Kurtosis: {values.kurtosis():.6f}"
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(values, bins=50)
    axes[0].set_title("Meter Reading Distribution")
    axes[0].set_xlabel("Meter reading")
    axes[0].set_ylabel("Frequency")

    axes[1].boxplot(values, vert=True)
    axes[1].set_title("Meter Reading Boxplot")
    axes[1].set_ylabel("Meter reading")
    save_figure(fig, "meter_reading_distribution.png")

    return "\n".join(report)


def analyze_datetime_features(df: pd.DataFrame) -> str:
    timestamp = df["timestamp"].dropna()

    if timestamp.empty:
        return "No valid timestamp values found."

    monthly_counts = (
        timestamp.dt.to_period("M").value_counts().sort_index()
    )

    report = [
        "========== DATETIME FEATURES ==========",
        f"Total records: {len(df):,}",
        f"Valid timestamps: {len(timestamp):,}",
        f"Invalid/missing timestamps: {df['timestamp'].isna().sum():,}",
        f"Unique timestamps: {timestamp.nunique():,}",
        f"Earliest timestamp: {timestamp.min()}",
        f"Latest timestamp: {timestamp.max()}",
        f"Time range: {timestamp.max() - timestamp.min()}",
        "\nRecord counts by month:",
        monthly_counts.to_string()
    ]

    fig, ax = plt.subplots(figsize=(13, 5))

    monthly_counts.index = monthly_counts.index.astype(str)
    monthly_counts.plot(kind="bar", ax=ax)

    # Display record counts above each bar
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=3,
            fontsize=9
        )

    ax.set_title("Record Count by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of records")
    ax.tick_params(axis="x", rotation=60)

    # Create space above bars for labels
    ax.margins(y=0.12)

    fig.tight_layout()
    save_figure(fig, "records_by_month.png")

    return "\n".join(report)


def univariate_analysis(df: pd.DataFrame) -> None:
    report = [
        "========== NUMERICAL FEATURES ==========",
        analyze_numerical_features(df),
        "\n========== DATETIME FEATURES ==========",
        analyze_datetime_features(df)
    ]
    save_report("univariate_analysis.txt", report)


# ============================================================
# 5. DETAILED ANALYSIS
# ============================================================

def analyze_temporal_gaps(df: pd.DataFrame) -> str:
    valid_df = df.dropna(subset=["building_id", "timestamp"])[
        ["building_id", "timestamp"]
    ].drop_duplicates()

    gap_results = []
    for building_id, group in valid_df.groupby("building_id"):
        timestamps = group["timestamp"].sort_values()

        if len(timestamps) < 2:
            continue

        expected = pd.date_range(
            start=timestamps.min(),
            end=timestamps.max(),
            freq=EXPECTED_INTERVAL
        )
        missing = expected.difference(pd.DatetimeIndex(timestamps))

        if len(missing):
            gap_results.append({
                "building_id": building_id,
                "Missing_Timestamps": len(missing),
                "First_Missing": missing.min(),
                "Last_Missing": missing.max()
            })

    if not gap_results:
        return (
            "========== TEMPORAL GAPS ==========\n"
            "No missing hourly timestamps found within each building's "
            "observed time range."
        )

    gap_df = pd.DataFrame(gap_results).sort_values(
        "Missing_Timestamps", ascending=False
    )

    report = [
        "========== TEMPORAL GAPS ==========",
        f"Buildings with missing hourly timestamps: {len(gap_df):,}",
        f"Total missing hourly timestamps: "
        f"{gap_df['Missing_Timestamps'].sum():,}",
        "\nAll affected buildings:",
        gap_df.to_string(index=False)
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    gap_df.head(TOP_N).sort_values("Missing_Timestamps")[
        ["building_id", "Missing_Timestamps"]
    ].set_index("building_id")["Missing_Timestamps"].plot(
        kind="barh", ax=ax
    )

    # Hiển thị số ở cuối mỗi thanh
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=4, fontsize=9)
    
    ax.set_title(f"Top {min(TOP_N, len(gap_df))} Buildings with Temporal Gaps")
    ax.set_xlabel("Missing hourly timestamps")
    ax.set_ylabel("Building ID")

    # Tạo khoảng trống bên phải để số không bị cắt
    ax.margins(x=0.1)  

    save_figure(fig, "temporal_gaps_top_buildings.png")

    return "\n".join(report)


def analyze_building_statistics(df: pd.DataFrame) -> str:
    statistics = (
        df.groupby("building_id")["meter_reading"]
        .agg(
            Record_Count="count",
            Mean="mean",
            Median="median",
            Std="std",
            Min="min",
            Max="max"
        )
        .sort_values("Mean", ascending=False)
    )

    report = [
        "========== BUILDING STATISTICS ==========",
        f"Total buildings: {len(statistics):,}",
        "\nStatistics for all buildings:",
        statistics.to_string()
    ]

    valid_means = statistics["Mean"].dropna()
    if not valid_means.empty:
        top = valid_means.head(TOP_N).sort_values()
        bottom = valid_means.tail(TOP_N).sort_values()

        fig, axes = plt.subplots(1, 2, figsize=(15, 8))

        # --------------------------------------------------
        # 1. Top Mean Meter Readings
        # --------------------------------------------------
        top.plot(kind="barh", ax=axes[0])

        for container in axes[0].containers:
            axes[0].bar_label(
                container,
                fmt="%.2f",
                padding=4,
                fontsize=9
            )

        axes[0].set_title(
            f"Top {min(TOP_N, len(top))} Mean Meter Readings"
        )
        axes[0].set_xlabel("Mean meter_reading")
        axes[0].set_ylabel("Building ID")
        axes[0].margins(x=0.15)

        # --------------------------------------------------
        # 2. Bottom Mean Meter Readings
        # --------------------------------------------------
        bottom.plot(kind="barh", ax=axes[1])

        for container in axes[1].containers:
            axes[1].bar_label(
                container,
                fmt="%.2f",
                padding=4,
                fontsize=9
            )

        axes[1].set_title(
            f"Bottom {min(TOP_N, len(bottom))} Mean Meter Readings"
        )
        axes[1].set_xlabel("Mean meter_reading")
        axes[1].set_ylabel("Building ID")
        axes[1].margins(x=0.15)

        fig.tight_layout()
        save_figure(fig, "building_mean_meter_reading.png")

    return "\n".join(report)


def analyze_anomaly_distribution(df: pd.DataFrame) -> str:
    counts = df["anomaly"].value_counts(dropna=False).sort_index()
    total = len(df)

    labels = []
    for label, count in counts.items():
        if pd.isna(label):
            name = "Missing"
        elif label == 0:
            name = "Normal (0)"
        elif label == 1:
            name = "Anomaly (1)"
        else:
            name = f"Other ({label})"
        labels.append((name, int(count), format_percentage(int(count), total)))

    report = [
        "========== ANOMALY DISTRIBUTION ==========",
        f"Total records: {total:,}",
        "Class distribution (including missing/other labels):",
        pd.DataFrame(
            labels,
            columns=["Class", "Count", "Percentage"]
        ).to_string(index=False)
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_counts = counts.copy()
    plot_counts.index = [
        "Missing" if pd.isna(x) else (
            "Normal (0)" if x == 0 else (
                "Anomaly (1)" if x == 1 else f"Other ({x})"
            )
        )
        for x in plot_counts.index
    ]
    plot_counts.plot(kind="bar", ax=ax)

    # Hiển thị số lượng bản ghi trên đầu mỗi cột
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=4,
            fontsize=10
        )

    ax.set_title("Anomaly Label Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of records")
    ax.tick_params(axis="x", rotation=0)

    # Tạo khoảng trống phía trên để nhãn không bị cắt
    ax.margins(y=0.12)

    save_figure(fig, "anomaly_distribution.png")

    return "\n".join(report)


def analyze_anomaly_by_timestamp(df: pd.DataFrame) -> str:
    valid_df = valid_binary_anomaly(df).dropna(subset=["timestamp"])

    if valid_df.empty:
        return "No valid timestamp/anomaly records for this analysis."

    statistics = (
        valid_df.set_index("timestamp")["anomaly"]
        .resample("D")
        .agg(Total_Records="count", Anomaly_Count="sum")
    )
    statistics["Normal_Count"] = (
        statistics["Total_Records"] - statistics["Anomaly_Count"]
    )
    statistics["Anomaly_Percentage"] = (
        statistics["Anomaly_Count"]
        / statistics["Total_Records"].replace(0, pd.NA) * 100
    )
    statistics = statistics[statistics["Total_Records"] > 0]

    top_timestamps = statistics.sort_values(
        "Anomaly_Count", ascending=False
    ).head(TOP_N)

    report = [
        "========== ANOMALY BY TIMESTAMP (DAILY) ==========",
        f"Number of days: {len(statistics):,}",
        f"Total anomaly records: {int(statistics['Anomaly_Count'].sum()):,}",
        "\nTop days by anomaly count:",
        top_timestamps.to_string()
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    statistics["Anomaly_Count"].plot(ax=axes[0])
    axes[0].set_title("Daily Anomaly Count")
    axes[0].set_ylabel("Anomaly records")

    statistics["Anomaly_Percentage"].plot(ax=axes[1])
    axes[1].set_title("Daily Anomaly Percentage")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Anomaly (%)")
    save_figure(fig, "anomaly_by_timestamp_daily.png")

    return "\n".join(report)


def analyze_anomaly_by_building(df: pd.DataFrame) -> str:
    valid_df = valid_binary_anomaly(df).dropna(subset=["building_id"])

    if valid_df.empty:
        return "No valid building/anomaly records for this analysis."

    statistics = (
        valid_df.groupby("building_id")
        .agg(
            Total_Records=("anomaly", "count"),
            Anomaly_Count=("anomaly", "sum")
        )
    )
    statistics["Normal_Count"] = (
        statistics["Total_Records"] - statistics["Anomaly_Count"]
    )
    statistics["Anomaly_Percentage"] = (
        statistics["Anomaly_Count"]
        / statistics["Total_Records"] * 100
    )
    statistics = statistics.sort_values(
        "Anomaly_Count", ascending=False
    )

    report = [
        "========== ANOMALY BY BUILDING ==========",
        f"Total buildings: {len(statistics):,}",
        "\nStatistics for all buildings:",
        statistics.to_string()
    ]

    # Top buildings by anomaly count
    top_counts = (
        statistics.head(TOP_N)
        .sort_values("Anomaly_Count")
    )

    # Top buildings by anomaly rate
    top_rates = (
        statistics.sort_values(
            "Anomaly_Percentage", ascending=False
        )
        .head(TOP_N)
        .sort_values("Anomaly_Percentage")
    )

    # Tạo một figure gồm hai biểu đồ
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # --------------------------------------------------
    # 1. Anomaly Count
    # --------------------------------------------------
    ax = axes[0]

    top_counts["Anomaly_Count"].plot(
        kind="barh",
        ax=ax
    )

    # Hiển thị số lượng anomaly ở cuối mỗi thanh
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=4,
            fontsize=9
        )

    ax.set_title(
        f"Top {min(TOP_N, len(top_counts))} Buildings by Anomaly Count"
    )
    ax.set_xlabel("Anomaly records")
    ax.set_ylabel("Building ID")
    ax.margins(x=0.12)

    # --------------------------------------------------
    # 2. Anomaly Rate
    # --------------------------------------------------
    ax = axes[1]

    top_rates["Anomaly_Percentage"].plot(
        kind="barh",
        ax=ax
    )

    # Hiển thị tỷ lệ anomaly ở cuối mỗi thanh
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=4,
            fontsize=9
        )

    ax.set_title(
        f"Top {min(TOP_N, len(top_rates))} Buildings by Anomaly Rate"
    )
    ax.set_xlabel("Anomaly percentage (%)")
    ax.set_ylabel("Building ID")
    ax.margins(x=0.15)

    # --------------------------------------------------
    # Save figure
    # --------------------------------------------------
    fig.tight_layout()
    save_figure(fig, "anomaly_by_building.png")

    return "\n".join(report)


def analyze_meter_reading_by_anomaly(df: pd.DataFrame) -> str:
    valid_df = valid_binary_anomaly(df).dropna(
        subset=["meter_reading"]
    )
    valid_df = valid_df[
        valid_df["meter_reading"].replace(
            [float("inf"), float("-inf")], pd.NA
        ).notna()
    ]

    if valid_df.empty:
        return "No valid meter_reading/anomaly records for this analysis."

    grouped = {
        "Normal": valid_df.loc[
            valid_df["anomaly"] == 0, "meter_reading"
        ],
        "Anomaly": valid_df.loc[
            valid_df["anomaly"] == 1, "meter_reading"
        ]
    }

    stats = valid_df.groupby("anomaly")["meter_reading"].agg(
        Count="count",
        Mean="mean",
        Median="median",
        Std="std",
        Min="min",
        Q1=lambda x: x.quantile(0.25),
        Q3=lambda x: x.quantile(0.75),
        Max="max"
    )
    stats.index = stats.index.map({0: "Normal", 1: "Anomaly"})

    report = [
        "========== METER READING BY ANOMALY ==========",
        "Descriptive statistics:",
        stats.to_string()
    ]

    available_groups = [
        values for values in grouped.values() if not values.empty
    ]
    available_labels = [
        label for label, values in grouped.items() if not values.empty
    ]

    if available_groups:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].boxplot(
            available_groups, label=available_labels,
            showfliers=False
        )
        axes[0].set_title("Meter Reading by Anomaly Class")
        axes[0].set_ylabel("Meter reading")

        for label, values in grouped.items():
            if not values.empty:
                axes[1].hist(
                    values, bins=50, alpha=0.5,
                    density=True, label=label
                )
        axes[1].set_title("Meter Reading Distribution by Class")
        axes[1].set_xlabel("Meter reading")
        axes[1].set_ylabel("Density")
        axes[1].legend()
        save_figure(fig, "meter_reading_by_anomaly.png")

    return "\n".join(report)


def detailed_analysis(df: pd.DataFrame) -> None:
    analyses = [
        ("DUPLICATE KEYS", analyze_duplicate_keys(df)),
        ("INVALID VALUES", analyze_invalid_values(df)),
        ("NUMERICAL FEATURES", analyze_numerical_features(df)),
        ("DATETIME FEATURES", analyze_datetime_features(df)),
        ("BUILDING RECORDS BY TIMESTAMP",
         analyze_building_records_by_timestamp(df)),
        ("TEMPORAL GAPS", analyze_temporal_gaps(df)),
        ("BUILDING STATISTICS", analyze_building_statistics(df)),
        ("ANOMALY DISTRIBUTION", analyze_anomaly_distribution(df)),
        ("ANOMALY BY TIMESTAMP", analyze_anomaly_by_timestamp(df)),
        ("ANOMALY BY BUILDING", analyze_anomaly_by_building(df)),
        ("METER READING BY ANOMALY",
         analyze_meter_reading_by_anomaly(df))
    ]

    sections = []
    for title, result in analyses:
        sections.append(f"========== {title} ==========\n{result}")

    save_report("detailed_analysis.txt", sections)


# ============================================================
# 6. EDA PIPELINE
# ============================================================

def run_eda(df: pd.DataFrame) -> None:
    """Run all EDA analyses and save text reports and figures."""
    print("Starting EDA for LEAD dataset...")

    original_df = df.copy()
    prepared_df = prepare_dataframe(df)

    print("1/4 - Dataset overview")
    dataset_overview(prepared_df)

    print("2/4 - Data quality")
    data_quality_analysis(prepared_df, original_df)

    print("3/4 - Univariate analysis")
    univariate_analysis(prepared_df)

    print("4/4 - Detailed analysis and figures")
    detailed_analysis(prepared_df)

    print("\nEDA completed successfully.")
    print(f"Text reports: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    run_eda(load_lead_dataset())

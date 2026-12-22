"""Run checklist-oriented EDA for the Zenodo CPES event dataset."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

from preprocessing.feature_engineering import cpes_model_feature_columns
from preprocessing.load_dataset import (
    CPES_LABEL_COLUMN,
    discover_cpes_files,
    load_cpes_dataset_file,
)


SAMPLE_ROWS_PER_FILE = 2_000
WINDOW_CANDIDATES = (10, 30, 50)
ID_COLUMNS = {"id", "agent", "sender", "receiver", "neighbor", "order"}
KNOWN_MEANINGS = {
    "date": "Source Unix timestamp; values may be seconds or milliseconds.",
    "datetime": "Source-provided datetime text, where present.",
    "timestamp": "Normalized UTC timestamp derived from date.",
    "anomaly": "Normalized target: 0 normal, 1 anomaly; null when unlabeled.",
    "anomaly_raw": "Original source target: 1 normal, -1 anomaly.",
    "agent": "Agent identifier.",
    "msg_type": "Message-type code; the local data does not include its codebook.",
    "msg_size": "Message-size field; units are not specified in the local data.",
    "value": "Message or process value; interpretation depends on scenario.",
    "sender": "Sender/agent identifier.",
    "receiver": "Receiver/agent identifier.",
    "neighbor": "Neighbor/agent identifier.",
    "id": "Record identifier.",
    "timespan": "Source aggregation/window field; exact semantics are undocumented locally.",
    "actual_flex": "Flexibility-related source field; units/definition are not documented locally.",
    "max": "Source-provided upper bound; units/definition are not documented locally.",
    "min": "Source-provided lower bound; units/definition are not documented locally.",
    "is_below_flex": "Source-provided indicator; valid domain is not documented locally.",
    "is_below_max": "Source-provided indicator; valid domain is not documented locally.",
    "corret_timespan": "Source field as spelled in the CSV; definition is not documented locally.",
}


def _column_meaning(column: str) -> str:
    if column in KNOWN_MEANINGS:
        return KNOWN_MEANINGS[column]
    if column.startswith("agent"):
        return (
            "Precomputed agent/window feature. Exact calculation and units "
            "require the dataset codebook."
        )
    return "Definition is not included in the local CSV documentation."


def _column_role(column: str) -> str:
    if column in ("date", "datetime", "timestamp"):
        return "timestamp"
    if column in (CPES_LABEL_COLUMN, "anomaly_raw"):
        return "target"
    if column in ID_COLUMNS or column in ("source_file", "source_category", "label_source"):
        return "identifier_or_metadata"
    return "candidate_feature"


def _type_group(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    return "categorical_or_text"


def _safe_number(value: float) -> float:
    return float(value) if np.isfinite(value) else np.nan


def _make_file_inventory(
    raw_root: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, pd.Series],
    pd.Series | None,
    str | None,
    list[str],
]:
    files = discover_cpes_files(raw_root)
    inventory_rows = []
    quality_rows = []
    dictionary_types: dict[str, set[str]] = {}
    dictionary_categories: dict[str, set[str]] = {}
    sample_frames = []
    descriptive_rows = []
    outlier_rows = []
    sampled_frames = []
    file_feature_sets = []
    hourly_by_category: dict[str, pd.Series] = {}
    selected_hourly = None
    selected_hourly_name = None

    for path in files:
        frame = load_cpes_dataset_file(path, raw_root)
        relative = path.resolve().relative_to(raw_root.resolve()).as_posix()
        category = str(frame["source_category"].iloc[0])
        timestamp = frame["timestamp"]
        valid_timestamp = timestamp.dropna()
        timestamp_gaps = valid_timestamp.diff().dt.total_seconds().dropna()
        positive_gaps = timestamp_gaps[timestamp_gaps > 0]
        labeled = frame[CPES_LABEL_COLUMN].dropna()
        model_features = cpes_model_feature_columns(frame)
        file_feature_sets.append(set(model_features) if not labeled.empty else None)

        source_column_count = len(pd.read_csv(path, nrows=0).columns)
        inventory_rows.append(
            {
                "file": relative,
                "scenario": category,
                "format": path.suffix.lstrip(".").upper(),
                "size_bytes": path.stat().st_size,
                "rows": len(frame),
                "columns": source_column_count,
                "first_timestamp_utc": (
                    valid_timestamp.min().isoformat() if not valid_timestamp.empty else ""
                ),
                "last_timestamp_utc": (
                    valid_timestamp.max().isoformat() if not valid_timestamp.empty else ""
                ),
                "timestamp_order_violations": int((timestamp_gaps < 0).sum()),
                "duplicate_timestamps": int((timestamp_gaps == 0).sum()),
                "median_positive_interval_seconds": (
                    float(positive_gaps.median()) if not positive_gaps.empty else np.nan
                ),
                "minimum_positive_interval_seconds": (
                    float(positive_gaps.min()) if not positive_gaps.empty else np.nan
                ),
                "maximum_positive_interval_seconds": (
                    float(positive_gaps.max()) if not positive_gaps.empty else np.nan
                ),
                "normal_rows": int((labeled == 0).sum()),
                "anomaly_rows": int((labeled == 1).sum()),
                "unlabeled_rows": int(frame[CPES_LABEL_COLUMN].isna().sum()),
                "exact_duplicate_rows": int(frame.duplicated().sum()),
            }
        )

        head = frame.head(5).copy()
        head["sample_position"] = "first_5"
        tail = frame.tail(5).copy()
        tail["sample_position"] = "last_5"
        samples = pd.concat((head, tail), ignore_index=True)
        samples["source_file"] = relative
        sample_frames.append(samples)

        for column in frame.columns:
            series = frame[column]
            dtype_name = str(series.dtype)
            dictionary_types.setdefault(column, set()).add(dtype_name)
            dictionary_categories.setdefault(column, set()).add(category)
            if column in {"source_file", "source_category", "label_source"}:
                continue

            expected_numeric = column not in ID_COLUMNS | {"timespan"} | {
                "date",
                "datetime",
                "timestamp",
            }
            numeric = pd.to_numeric(series, errors="coerce")
            parse_failures = (
                int((series.notna() & numeric.isna()).sum())
                if expected_numeric
                else 0
            )
            numeric_values = numeric.to_numpy(dtype=float, na_value=np.nan)
            quality_rows.append(
                {
                    "file": relative,
                    "column": column,
                    "dtype": dtype_name,
                    "type_group": (
                        "datetime_or_epoch_timestamp"
                        if column in {"date", "datetime", "timestamp"}
                        else _type_group(series)
                    ),
                    "missing_values": int(series.isna().sum()),
                    "missing_percent": float(series.isna().mean() * 100),
                    "parse_failures_if_numeric": parse_failures,
                    "infinite_values": (
                        int(np.isinf(numeric_values).sum())
                        if pd.api.types.is_numeric_dtype(series)
                        else 0
                    ),
                    "invalid_source_labels": (
                        int((~series.isin((-1, 1)) & series.notna()).sum())
                        if column == "anomaly_raw"
                        else 0
                    ),
                }
            )

        for column in model_features:
            values = pd.to_numeric(frame[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            if values.empty:
                continue
            quantiles = values.quantile([0.25, 0.5, 0.75])
            q1, median, q3 = (float(quantiles.loc[q]) for q in (0.25, 0.5, 0.75))
            std = float(values.std())
            mean = float(values.mean())
            iqr = q3 - q1
            z_outliers = int(
                ((values - mean).abs() > 3 * std).sum()
            ) if std > 0 else 0
            descriptive_rows.append(
                {
                    "file": relative,
                    "scenario": category,
                    "feature": column,
                    "count": int(values.size),
                    "mean": mean,
                    "median": median,
                    "standard_deviation": std,
                    "variance": float(values.var()),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "q1": q1,
                    "q2": median,
                    "q3": q3,
                    "iqr": iqr,
                    "skewness": _safe_number(float(values.skew())),
                    "kurtosis_fisher": _safe_number(float(values.kurt())),
                }
            )
            outlier_rows.append(
                {
                    "file": relative,
                    "scenario": category,
                    "feature": column,
                    "count": int(values.size),
                    "iqr_outliers": int(
                        ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
                    ),
                    "z_score_abs_gt_3": z_outliers,
                    "physical_limit_check": "not available; source thresholds/codebook absent",
                }
            )

        if not labeled.empty and model_features:
            sample_size = min(SAMPLE_ROWS_PER_FILE, len(frame))
            sampled = frame.sample(n=sample_size, random_state=42)
            feature_values = sampled[model_features].apply(
                pd.to_numeric, errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
            feature_values["source_category"] = category
            feature_values["anomaly"] = sampled[CPES_LABEL_COLUMN].astype("Int64")
            feature_values["source_file"] = relative
            sampled_frames.append(feature_values)

        if not valid_timestamp.empty:
            hourly = pd.Series(
                1, index=pd.DatetimeIndex(valid_timestamp)
            ).resample("1h").sum()
            hourly_by_category[category] = (
                hourly_by_category.get(category, pd.Series(dtype=float))
                .add(hourly, fill_value=0)
            )
            if category == "communication_behavior" and (
                selected_hourly is None or len(hourly) > len(selected_hourly)
            ):
                selected_hourly = hourly
                selected_hourly_name = relative

        del frame

    feature_files = [features for features in file_feature_sets if features is not None]
    common_features = (
        sorted(set.intersection(*feature_files)) if feature_files else []
    )
    analysis_frame = (
        pd.concat(sampled_frames, ignore_index=True) if sampled_frames else pd.DataFrame()
    )
    if common_features and not analysis_frame.empty:
        available = [column for column in common_features if column in analysis_frame]
        analysis_frame = analysis_frame[
            available + ["source_category", "anomaly", "source_file"]
        ]
    return (
        pd.DataFrame(inventory_rows),
        pd.DataFrame(quality_rows),
        pd.DataFrame(
            [
                {
                    "column": column,
                    "meaning": _column_meaning(column),
                    "observed_dtypes": "; ".join(sorted(types)),
                    "type_group": (
                        "datetime_or_epoch_timestamp" if column in {"date", "datetime", "timestamp"}
                        else
                        "datetime" if column == "timestamp"
                        else "target" if column in (CPES_LABEL_COLUMN, "anomaly_raw")
                        else "identifier_or_metadata" if _column_role(column) == "identifier_or_metadata"
                        else "mixed_or_source_dependent" if len(types) > 1
                        else "numerical" if any(
                            dtype.startswith(("int", "float", "uint")) for dtype in types
                        )
                        else "categorical_or_text"
                    ),
                    "role": _column_role(column),
                    "present_in_scenarios": "; ".join(sorted(dictionary_categories[column])),
                }
                for column, types in sorted(dictionary_types.items())
            ]
        ),
        pd.concat(sample_frames, ignore_index=True) if sample_frames else pd.DataFrame(),
        pd.DataFrame(descriptive_rows),
        pd.DataFrame(outlier_rows),
        analysis_frame,
        hourly_by_category,
        selected_hourly,
        selected_hourly_name,
        common_features,
    )


def _domain_comparison(analysis: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    if analysis.empty or not features:
        return pd.DataFrame()
    reference = analysis.loc[
        (analysis["source_category"] == "normal") & (analysis["anomaly"] == 0)
    ]
    if reference.empty:
        return pd.DataFrame()
    rows = []
    groups = sorted(analysis["source_category"].dropna().unique())
    for feature in features[:20]:
        reference_values = pd.to_numeric(reference[feature], errors="coerce").dropna()
        if reference_values.empty:
            continue
        bins = np.unique(np.quantile(reference_values, np.linspace(0, 1, 11)))
        for group in groups:
            target = analysis.loc[analysis["source_category"] == group]
            values = pd.to_numeric(target[feature], errors="coerce").dropna()
            if values.empty:
                continue
            ks = ks_2samp(reference_values, values) if len(values) > 1 else None
            psi = np.nan
            if len(bins) > 1:
                ref_hist = np.histogram(reference_values, bins=bins)[0].astype(float)
                target_hist = np.histogram(values, bins=bins)[0].astype(float)
                ref_share = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-6, None)
                target_share = np.clip(target_hist / max(target_hist.sum(), 1), 1e-6, None)
                psi = float(np.sum((target_share - ref_share) * np.log(target_share / ref_share)))
            rows.append(
                {
                    "feature": feature,
                    "reference_domain": "normal",
                    "comparison_domain": group,
                    "reference_sample_rows": len(reference_values),
                    "comparison_sample_rows": len(values),
                    "reference_mean": float(reference_values.mean()),
                    "comparison_mean": float(values.mean()),
                    "reference_variance": float(reference_values.var()),
                    "comparison_variance": float(values.var()),
                    "ks_statistic": float(ks.statistic) if ks is not None else np.nan,
                    "ks_p_value": float(ks.pvalue) if ks is not None else np.nan,
                    "psi": psi,
                    "interpretation_note": (
                        "Exploratory sampled comparison; domain and target are confounded."
                    ),
                }
            )
    return pd.DataFrame(rows)


def _model_input_assessment(
    common_features: list[str],
    summary_path: Path,
    split_stats_path: Path,
) -> pd.DataFrame:
    split_details = "Preprocessing split statistics are unavailable."
    if split_stats_path.is_file():
        splits = pd.read_csv(split_stats_path)
        split_details = "; ".join(
            f"{row.split}={int(row.rows):,}" for row in splits.itertuples(index=False)
        )
    return pd.DataFrame(
        [
            {
                "item": "Features",
                "status": "defined",
                "assessment": (
                    "Numeric model features exclude target, timestamps, identifiers, "
                    f"and coded fields; {len(common_features)} numeric columns are common "
                    "to all labeled source files. See processed summary for per-file counts."
                ),
            },
            {
                "item": "Target",
                "status": "defined",
                "assessment": (
                    "anomaly: source 1 maps to normal 0; source -1 maps to anomaly 1. "
                    "Topology files have no target and remain unlabeled."
                ),
            },
            {
                "item": "Time and event length",
                "status": "defined",
                "assessment": (
                    "Rows are irregular message events; use event-order sequences unless "
                    "the model explicitly resamples to a regular time grid."
                ),
            },
            {
                "item": "Input length",
                "status": "not_prescribed",
                "assessment": (
                    "Candidate row windows of 10, 30, and 50 events are tabulated only "
                    "for feasibility; select the final input length using validation."
                ),
            },
            {
                "item": "Prediction horizon",
                "status": "not_defined",
                "assessment": (
                    "The dataset defines event labels, not a future prediction horizon; "
                    "choose and document one as a modeling objective."
                ),
            },
            {
                "item": "Train/validation/test",
                "status": "defined" if summary_path.is_file() else "missing",
                "assessment": f"Global chronological split; {split_details}.",
            },
            {
                "item": "Normalization",
                "status": "not_applied",
                "assessment": (
                    "EDA reports raw scales; if a scaler is used, fit it on training data "
                    "only and reuse it for validation/test."
                ),
            },
            {
                "item": "Source/target domains",
                "status": "exploratory",
                "assessment": (
                    "Source categories are available for comparison, but scenario and "
                    "label distributions are confounded."
                ),
            },
            {
                "item": "Data leakage",
                "status": "review_required",
                "assessment": (
                    "Chronological splitting and target/ID exclusion are in place. "
                    "Audit precomputed agent/window features for overlapping or future "
                    "information before training."
                ),
            },
        ]
    )


def _save_placeholder(axis: plt.Axes, message: str) -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()


def _write_plots(
    output_dir: Path,
    inventory: pd.DataFrame,
    quality: pd.DataFrame,
    descriptive: pd.DataFrame,
    outliers: pd.DataFrame,
    analysis: pd.DataFrame,
    common_features: list[str],
    hourly_by_category: dict[str, pd.Series],
    selected_hourly: pd.Series | None,
    selected_hourly_name: str | None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    missing = quality.groupby("column", as_index=False)["missing_percent"].mean()
    missing = missing.loc[missing["missing_percent"] > 0].sort_values(
        "missing_percent", ascending=False
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    if missing.empty:
        _save_placeholder(ax, "No missing values found in source columns")
    else:
        ax.barh(missing["column"].head(30), missing["missing_percent"].head(30))
        ax.invert_yaxis()
        ax.set_xlabel("Mean missing (%) across files")
        ax.set_title("Missing values by column")
        ax.grid(axis="x", alpha=0.25)
    outputs["missing_bar"] = output_dir / "cpes_eda_missing_value_bar.png"
    fig.tight_layout()
    fig.savefig(outputs["missing_bar"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = quality.pivot_table(
        index="column", columns="file", values="missing_percent", aggfunc="mean"
    )
    missing_columns = pivot.index[pivot.max(axis=1) > 0] if not pivot.empty else []
    if len(missing_columns) == 0:
        _save_placeholder(ax, "No missing values found in source columns")
    else:
        view = pivot.loc[missing_columns].head(50)
        image = ax.imshow(view.to_numpy(), aspect="auto", interpolation="nearest", cmap="magma")
        ax.set_yticks(np.arange(len(view.index)), view.index)
        ax.set_xticks(np.arange(len(view.columns)), [Path(p).name for p in view.columns], rotation=75, ha="right")
        ax.set_title("Missing-value heatmap (columns with missingness)")
        fig.colorbar(image, ax=ax, label="Missing (%)")
    outputs["missing_heatmap"] = output_dir / "cpes_eda_missing_value_heatmap.png"
    fig.tight_layout()
    fig.savefig(outputs["missing_heatmap"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(inventory["file"].map(lambda p: Path(p).name), inventory["exact_duplicate_rows"])
    ax.set_xlabel("Exact duplicate rows")
    ax.set_title("Duplicate records by source file")
    ax.grid(axis="x", alpha=0.25)
    outputs["duplicates"] = output_dir / "cpes_eda_duplicate_statistics.png"
    fig.tight_layout()
    fig.savefig(outputs["duplicates"], dpi=160)
    plt.close(fig)

    feature_variance = (
        descriptive.groupby("feature")["variance"].mean().sort_values(ascending=False)
        if not descriptive.empty else pd.Series(dtype=float)
    )
    chosen_features = [name for name in feature_variance.index if name in analysis.columns][:6]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, feature in zip(axes.flat, chosen_features):
        values = pd.to_numeric(analysis[feature], errors="coerce").dropna()
        if values.empty:
            _save_placeholder(axis, f"{feature}: no numeric sample")
            continue
        axis.hist(values, bins=40, density=True, alpha=0.7, color="#4C78A8")
        axis.set_title(feature)
        axis.set_ylabel("Density")
    for axis in axes.flat[len(chosen_features):]:
        _save_placeholder(axis, "No common numeric feature")
    fig.suptitle("Distribution of sampled CPES features (not physical sensors)")
    outputs["feature_distributions"] = output_dir / "cpes_eda_feature_distributions.png"
    fig.tight_layout()
    fig.savefig(outputs["feature_distributions"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    if chosen_features:
        values = [
            pd.to_numeric(analysis[feature], errors="coerce").dropna().to_numpy()
            for feature in chosen_features
        ]
        ax.boxplot(values, showfliers=False)
        ax.set_xticks(np.arange(1, len(chosen_features) + 1), chosen_features)
        ax.set_ylabel("Observed value (feature-specific scale)")
        ax.set_title("Feature boxplots (fliers hidden for readability)")
        ax.tick_params(axis="x", rotation=45)
    else:
        _save_placeholder(ax, "No common numeric features")
    outputs["feature_boxplots"] = output_dir / "cpes_eda_feature_boxplots.png"
    fig.tight_layout()
    fig.savefig(outputs["feature_boxplots"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    for category, series in hourly_by_category.items():
        ax.plot(series.index, series.values, label=category, linewidth=1)
    ax.set_xlabel("UTC time")
    ax.set_ylabel("Events per hour")
    ax.set_title("Event activity by source category")
    ax.legend()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d", tz=mdates.UTC))
    fig.autofmt_xdate(rotation=30, ha="right")
    ax.grid(alpha=0.25)
    outputs["time_series"] = output_dir / "cpes_eda_event_time_series.png"
    fig.tight_layout()
    fig.savefig(outputs["time_series"], dpi=160)
    plt.close(fig)

    if selected_hourly is not None:
        selected = selected_hourly.asfreq("h", fill_value=0).astype(float)
        rolling_mean = selected.rolling(24, min_periods=1).mean()
        rolling_std = selected.rolling(24, min_periods=1).std()
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(selected.index, selected.values, alpha=0.45, label="Hourly events")
        ax.plot(rolling_mean.index, rolling_mean.values, label="24-hour rolling mean")
        ax.plot(rolling_std.index, rolling_std.values, label="24-hour rolling std")
        ax.set_title(f"Rolling event-rate statistics: {selected_hourly_name}")
        ax.set_ylabel("Events/hour")
        ax.legend()
        ax.grid(alpha=0.25)
        outputs["rolling_stats"] = output_dir / "cpes_eda_rolling_statistics.png"
        fig.tight_layout()
        fig.savefig(outputs["rolling_stats"], dpi=160)
        plt.close(fig)

        if len(selected) >= 48 and selected.nunique() > 1:
            nlags = min(24, max(1, len(selected) // 5))
            acf_values = acf(selected, nlags=nlags, fft=True)
            pacf_values = pacf(selected, nlags=nlags, method="burg")
            fig, axes = plt.subplots(2, 1, figsize=(12, 7))
            axes[0].stem(np.arange(len(acf_values)), acf_values)
            axes[0].set_title("ACF of hourly event counts")
            axes[1].stem(np.arange(len(pacf_values)), pacf_values)
            axes[1].set_title("PACF of hourly event counts")
            for axis in axes:
                axis.set_xlabel("Lag (hours)")
                axis.grid(alpha=0.25)
            outputs["acf_pacf"] = output_dir / "cpes_eda_acf_pacf.png"
            fig.tight_layout()
            fig.savefig(outputs["acf_pacf"], dpi=160)
            plt.close(fig)

            try:
                decomposition = seasonal_decompose(
                    selected, model="additive", period=24, extrapolate_trend="period"
                )
                fig = decomposition.plot()
                fig.set_size_inches(13, 9)
                fig.suptitle("Hourly event-count decomposition (24-hour period)", y=1.01)
                outputs["seasonal_decomposition"] = (
                    output_dir / "cpes_eda_seasonal_decomposition.png"
                )
                fig.savefig(outputs["seasonal_decomposition"], dpi=160, bbox_inches="tight")
                plt.close(fig)
            except ValueError:
                pass

    if not feature_variance.empty:
        top_outliers = (
            outliers.groupby("feature", as_index=False)[["iqr_outliers", "z_score_abs_gt_3"]]
            .sum()
            .sort_values("iqr_outliers", ascending=False)
            .head(20)
        )
    else:
        top_outliers = pd.DataFrame()
    fig, ax = plt.subplots(figsize=(12, 6))
    if top_outliers.empty:
        _save_placeholder(ax, "No numeric outlier candidates available")
    else:
        ax.barh(top_outliers["feature"], top_outliers["iqr_outliers"], label="IQR")
        ax.barh(top_outliers["feature"], top_outliers["z_score_abs_gt_3"], alpha=0.55, label="|z| > 3")
        ax.invert_yaxis()
        ax.set_xlabel("Candidate outlier rows")
        ax.set_title("Statistical outlier screening (not physical fault labels)")
        ax.legend()
        ax.grid(axis="x", alpha=0.25)
    outputs["outliers"] = output_dir / "cpes_eda_outlier_analysis.png"
    fig.tight_layout()
    fig.savefig(outputs["outliers"], dpi=160)
    plt.close(fig)

    corr_features = [
        feature for feature in feature_variance.index
        if feature in analysis.columns
    ][:20]
    fig, ax = plt.subplots(figsize=(10, 8))
    if len(corr_features) >= 2:
        corr = analysis[corr_features].corr(method="pearson")
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr_features)), corr_features, rotation=90)
        ax.set_yticks(range(len(corr_features)), corr_features)
        ax.set_title("Pearson correlation of sampled common numeric features")
        fig.colorbar(image, ax=ax)
    else:
        _save_placeholder(ax, "Fewer than two common numeric features")
    outputs["correlation"] = output_dir / "cpes_eda_correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(outputs["correlation"], dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, feature in zip(axes.flat, corr_features[:4]):
        for category, group in analysis.groupby("source_category"):
            values = pd.to_numeric(group[feature], errors="coerce").dropna()
            if not values.empty:
                axis.hist(
                    values, bins=30, density=True, histtype="step",
                    linewidth=1.5, label=category,
                )
        axis.set_title(feature)
        axis.legend(fontsize=8)
    for axis in axes.flat[min(4, len(corr_features)):]:
        _save_placeholder(axis, "No feature selected")
    fig.suptitle("Sampled feature distributions by source category")
    outputs["domain_distribution"] = output_dir / "cpes_eda_domain_distributions.png"
    fig.tight_layout()
    fig.savefig(outputs["domain_distribution"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    pca_features = [
        feature for feature in common_features if feature in analysis.columns
    ]
    if len(pca_features) >= 2 and len(analysis) >= 3:
        matrix = analysis[pca_features].replace([np.inf, -np.inf], np.nan)
        matrix = matrix.loc[:, matrix.notna().any()]
        matrix = matrix.fillna(matrix.median()).fillna(0)
        if matrix.shape[1] >= 2:
            matrix = StandardScaler().fit_transform(matrix)
            components = PCA(n_components=2, random_state=42).fit_transform(matrix)
            for category in sorted(analysis["source_category"].dropna().unique()):
                mask = analysis["source_category"].to_numpy() == category
                ax.scatter(components[mask, 0], components[mask, 1], s=8, alpha=0.4, label=category)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title("PCA of sampled labeled rows (exploratory)")
            ax.legend()
        else:
            _save_placeholder(ax, "Fewer than two usable numeric features for PCA")
    else:
        _save_placeholder(ax, "Insufficient common features for PCA")
    outputs["pca"] = output_dir / "cpes_eda_pca_domains.png"
    fig.tight_layout()
    fig.savefig(outputs["pca"], dpi=160)
    plt.close(fig)
    return outputs


def _write_report(
    path: Path,
    inventory: pd.DataFrame,
    quality: pd.DataFrame,
    outliers: pd.DataFrame,
    domain: pd.DataFrame,
    common_features: list[str],
    plot_paths: dict[str, Path],
    adf_result: tuple[float, float] | None,
    summary_path: Path,
) -> pd.DataFrame:
    if inventory.empty:
        raise ValueError("EDA inventory has no source files")
    total_rows = int(inventory["rows"].sum())
    total_bytes = int(inventory["size_bytes"].sum())
    total_labeled = int(inventory["normal_rows"].sum() + inventory["anomaly_rows"].sum())
    min_time = pd.to_datetime(inventory["first_timestamp_utc"], utc=True).min()
    max_time = pd.to_datetime(inventory["last_timestamp_utc"], utc=True).max()
    expected_unlabeled_cells = int(
        quality.loc[quality["column"].isin((CPES_LABEL_COLUMN, "anomaly_raw")), "missing_values"].sum()
    )
    unexpected_missing_cells = int(
        quality.loc[
            ~quality["column"].isin((CPES_LABEL_COLUMN, "anomaly_raw")),
            "missing_values",
        ].sum()
    )
    inf_cells = int(quality["infinite_values"].sum())
    duplicate_rows = int(inventory["exact_duplicate_rows"].sum())
    outlier_rows = int(outliers["iqr_outliers"].sum()) if not outliers.empty else 0
    order_violations = int(inventory["timestamp_order_violations"].sum())
    duplicate_timestamps = int(inventory["duplicate_timestamps"].sum())

    checklist_rows = [
        ("1", "Dataset Information", "complete", "Zenodo source, DOI, source purpose, file inventory, sizes, rows/columns, time coverage, and event cadence."),
        ("2", "Data Dictionary", "partial", "All observed columns, types, roles, and scenario presence are listed; meanings absent from the source codebook are explicitly marked undocumented."),
        ("3", "Data Quality Report", "complete", "Missingness, parse failures, infinities, exact duplicates, label-domain checks, timestamp order, and inter-event gaps."),
        ("4", "Descriptive Statistics", "complete", "Per-file numeric feature summary includes mean, median, standard deviation, variance, min/max, quartiles, IQR, skewness, and kurtosis."),
        ("5", "Sensor Distribution", "not_applicable", "This dataset contains agent/message event features, not identified physical sensor channels; proxy feature histograms and boxplots are supplied."),
        ("6", "Time Series Visualization", "partial", "Hourly event-rate series, rolling statistics, ACF/PACF, and 24-hour event-count decomposition are included; change-point detection is not performed."),
        ("7", "Correlation Heatmap", "partial", "Pearson and Spearman matrices cover sampled common numeric features; voltage/current correlation is not applicable because those channels are absent."),
        ("8", "Outlier Analysis", "partial", "IQR and |z| > 3 candidates plus feature boxplots are supplied; physical limits and time-highlighted outlier attribution are unavailable."),
        ("9", "Domain Comparison", "partial", "Sampled category statistics, KS tests, PSI, and distribution overlays are included; concept drift and causal domain effects are not established."),
        ("10", "PCA/t-SNE/UMAP", "complete", "PCA visualization supplied for sampled labeled rows; no claim of causal domain separation."),
        ("11", "Stationarity Analysis", "partial", "ADF is applied to regular hourly event counts only; event-value stationarity is not inferred from irregular timestamps."),
        ("12", "Sliding Window Feasibility", "partial", "Event-count window feasibility is tabulated for illustrative sizes; fixed-duration windows, input length, and horizon are not prescribed."),
        ("13", "Train/Val/Test Feasibility", "complete" if summary_path.exists() else "missing", "Chronological split counts are documented; feature-window leakage is flagged separately for review."),
        ("14", "EDA Conclusion", "complete", "Dataset-specific findings and limitations are summarized below."),
    ]
    checklist = pd.DataFrame(
        checklist_rows, columns=["item", "deliverable", "status", "evidence_or_limitation"]
    )

    table_dir = path.parent
    checklist.to_csv(table_dir / "cpes_eda_checklist.csv", index=False)
    lines = [
        "# Zenodo CPES EDA checklist report",
        "",
        "## Dataset overview",
        "",
        "- **Dataset:** Data Anomaly Detection in Cyber-Physical Energy Systems.",
        "- **Source:** [Zenodo record 7934270](https://zenodo.org/records/7934270); DOI `10.5281/zenodo.7934270`.",
        "- **Purpose:** generated software-agent traces for distributed-energy-system coordination, including injected value and communication-behavior anomalies.",
        "- **Data nature:** agent-system event data, not verified live physical-sensor measurements. The two topology files are unlabeled.",
        f"- **Files / rows / total source size:** {len(inventory)} / {total_rows:,} / {total_bytes:,} bytes.",
        f"- **Labeled rows:** {total_labeled:,}; **unlabeled rows:** {int(inventory['unlabeled_rows'].sum()):,}.",
        f"- **UTC coverage:** {min_time.isoformat()} to {max_time.isoformat()}.",
        "- **Sampling:** event-driven and irregular; per-file median positive inter-arrival times are in `cpes_eda_file_inventory.csv`.",
        "- **Sensors:** no physical sensor IDs or current/voltage channels are identified in the CSV schema.",
        "",
        "## Checklist status",
        "",
        "| # | Deliverable | Status | Evidence / limitation |",
        "| --- | --- | --- | --- |",
    ]
    for row in checklist.itertuples(index=False):
        evidence = row.evidence_or_limitation.replace("|", "\\|")
        lines.append(f"| {row.item} | {row.deliverable} | {row.status} | {evidence} |")

    lines.extend(
        [
            "",
            "## Data quality and modelling findings",
            "",
            f"- Missing non-label cells: {unexpected_missing_cells:,}; expected missing target cells in unlabeled topology files: {expected_unlabeled_cells:,}; infinite numeric cells: {inf_cells:,}; exact duplicate rows: {duplicate_rows:,}.",
            f"- Source timestamp-order violations: {order_violations:,}; adjacent duplicate timestamps: {duplicate_timestamps:,}; timestamps are sorted during preprocessing before chronological splitting.",
            f"- IQR candidate outlier flags across feature/file pairs: {outlier_rows:,}; these are statistical screens, not confirmed faults.",
            f"- Common numeric features across labeled source files: {len(common_features)}; domain statistics are based on up to {SAMPLE_ROWS_PER_FILE:,} sampled rows per file.",
            f"- Domain comparison rows: {len(domain):,}; interpret cautiously because source scenario and anomaly labels are not independent.",
            f"- Hourly event-count ADF p-value: {adf_result[1]:.6g}." if adf_result else "- Hourly event-count ADF: unavailable (insufficient non-constant hourly observations).",
            "- Model feature list and chronological split counts are documented in the [preprocessing summary](./cpes_processed_summary.md).",
            "- Input length and prediction horizon remain model-design choices; event-row windows are only feasibility examples, not recommendations.",
            "- Feature, target, normalization, window, split, and leakage decisions are itemized in [cpes_eda_model_input_assessment.csv](./cpes_eda_model_input_assessment.csv).",
            "- Potential leakage risk: precomputed agent/window features may encode overlapping or future information; their exact semantics require the upstream codebook and feature-generation audit.",
            "- The source has no physical limits, sensor mapping, or full feature codebook; these items are not inferred.",
            "",
            "## Tables",
            "",
        ]
    )
    for table_name in (
        "cpes_eda_file_inventory.csv",
        "cpes_eda_data_dictionary.csv",
        "cpes_eda_samples.csv",
        "cpes_eda_data_quality.csv",
        "cpes_eda_descriptive_stats.csv",
        "cpes_eda_outliers.csv",
        "cpes_eda_domain_comparison.csv",
        "cpes_eda_window_feasibility.csv",
        "cpes_eda_model_input_assessment.csv",
        "cpes_eda_time_series_tests.csv",
        "cpes_eda_checklist.csv",
        "cpes_eda_pearson_correlation.csv",
        "cpes_eda_spearman_correlation.csv",
    ):
        lines.append(f"- [{table_name}](./{table_name})")
    lines.extend(["", "## Figures", ""])
    for name, figure_path in plot_paths.items():
        lines.append(f"- [{name.replace('_', ' ').title()}](../figures/eda/{figure_path.name})")
    lines.extend(["", "## EDA conclusion", ""])
    lines.append(
        "The Zenodo files form an irregular stream of software-agent messages and "
        "precomputed agent/window features. They support event anomaly analysis and "
        "chronological evaluation, but they do not support claims about physical "
        "sensor types, calibrated electrical limits, or regular-rate sensor "
        "stationarity. Keep unlabeled topology records separate, use chronological "
        "splits, and audit upstream feature windows for temporal leakage before "
        "training."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checklist


def run_cpes_checklist_eda(
    raw_root: str | Path,
    tables_dir: str | Path,
    figures_dir: str | Path,
    report_path: str | Path,
    processed_summary: str | Path,
) -> dict[str, Path]:
    """Generate EDA tables, plots, and checklist report from raw CPES CSVs."""
    raw = Path(raw_root)
    tables = Path(tables_dir)
    figures = Path(figures_dir)
    report = Path(report_path)
    tables.mkdir(parents=True, exist_ok=True)
    (
        inventory,
        quality,
        dictionary,
        samples,
        descriptive,
        outliers,
        analysis,
        hourly_by_category,
        selected_hourly,
        selected_hourly_name,
        common_features,
    ) = _make_file_inventory(raw)
    domain = _domain_comparison(analysis, common_features)
    summary = Path(processed_summary)

    table_outputs = {
        "inventory": tables / "cpes_eda_file_inventory.csv",
        "quality": tables / "cpes_eda_data_quality.csv",
        "dictionary": tables / "cpes_eda_data_dictionary.csv",
        "samples": tables / "cpes_eda_samples.csv",
        "descriptive": tables / "cpes_eda_descriptive_stats.csv",
        "outliers": tables / "cpes_eda_outliers.csv",
        "domain": tables / "cpes_eda_domain_comparison.csv",
        "window_feasibility": tables / "cpes_eda_window_feasibility.csv",
        "model_input_assessment": tables / "cpes_eda_model_input_assessment.csv",
        "time_series_tests": tables / "cpes_eda_time_series_tests.csv",
        "pearson": tables / "cpes_eda_pearson_correlation.csv",
        "spearman": tables / "cpes_eda_spearman_correlation.csv",
    }
    inventory.to_csv(table_outputs["inventory"], index=False)
    quality.to_csv(table_outputs["quality"], index=False)
    dictionary.to_csv(table_outputs["dictionary"], index=False)
    samples.to_csv(table_outputs["samples"], index=False)
    descriptive.to_csv(table_outputs["descriptive"], index=False)
    outliers.to_csv(table_outputs["outliers"], index=False)
    domain.to_csv(table_outputs["domain"], index=False)

    window_rows = []
    for row in inventory.itertuples(index=False):
        for window_size in WINDOW_CANDIDATES:
            window_rows.append(
                {
                    "file": row.file,
                    "rows": row.rows,
                    "window_events": window_size,
                    "candidate_stride_1_windows": max(0, row.rows - window_size + 1),
                    "assumption": "illustrative row-based windows; no duration or horizon implied",
                }
            )
    pd.DataFrame(window_rows).to_csv(table_outputs["window_feasibility"], index=False)
    _model_input_assessment(
        common_features,
        summary,
        tables / "cpes_processed_split_stats.csv",
    ).to_csv(table_outputs["model_input_assessment"], index=False)

    if not analysis.empty and common_features:
        correlation_features = [
            feature for feature in common_features if feature in analysis.columns
        ]
        numeric = analysis[correlation_features].replace([np.inf, -np.inf], np.nan)
        numeric = numeric.loc[:, numeric.notna().any()]
        numeric = numeric.fillna(numeric.median())
        numeric.corr(method="pearson").to_csv(table_outputs["pearson"])
        numeric.corr(method="spearman").to_csv(table_outputs["spearman"])
    else:
        pd.DataFrame().to_csv(table_outputs["pearson"])
        pd.DataFrame().to_csv(table_outputs["spearman"])

    adf_result = None
    test_rows = []
    if selected_hourly is not None:
        regular_hourly = selected_hourly.asfreq("h", fill_value=0).astype(float)
        if len(regular_hourly) >= 48 and regular_hourly.nunique() > 1:
            try:
                adf = adfuller(
                    regular_hourly,
                    maxlag=1,
                    autolag=None,
                    result_object=False,
                )
                adf_result = (float(adf[0]), float(adf[1]))
                test_rows.append(
                    {
                        "series": selected_hourly_name,
                        "frequency": "hourly event counts",
                        "adf_statistic": float(adf[0]),
                        "adf_p_value": float(adf[1]),
                        "interpretation": (
                            "reject unit-root null at 0.05"
                            if adf[1] < 0.05
                            else "fail to reject unit-root null at 0.05"
                        ),
                        "note": "One-hour lag; tests hourly activity counts, not irregular event values.",
                    }
                )
            except (ValueError, np.linalg.LinAlgError):
                adf_result = None
    if not test_rows:
        test_rows.append(
            {
                "series": selected_hourly_name or "",
                "frequency": "hourly event counts",
                "adf_statistic": np.nan,
                "adf_p_value": np.nan,
                "interpretation": "not available",
                "note": "Insufficient non-constant regular hourly observations.",
            }
        )
    pd.DataFrame(test_rows).to_csv(table_outputs["time_series_tests"], index=False)

    plots = _write_plots(
        figures,
        inventory,
        quality,
        descriptive,
        outliers,
        analysis,
        common_features,
        hourly_by_category,
        selected_hourly,
        selected_hourly_name,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    checklist = _write_report(
        report,
        inventory,
        quality,
        outliers,
        domain,
        common_features,
        plots,
        adf_result,
        summary,
    )
    checklist.to_csv(tables / "cpes_eda_checklist.csv", index=False)
    outputs = {**table_outputs, **plots, "report": report, "checklist": tables / "cpes_eda_checklist.csv"}
    return outputs


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=project_root
        / "data/raw/Data Anomaly Detection in Cyber-Physical Energy Systems",
    )
    parser.add_argument("--tables-dir", type=Path, default=project_root / "results/tables")
    parser.add_argument("--figures-dir", type=Path, default=project_root / "results/figures/eda")
    parser.add_argument(
        "--report",
        type=Path,
        default=project_root / "results/tables/cpes_eda_report.md",
    )
    parser.add_argument(
        "--processed-summary",
        type=Path,
        default=project_root / "results/tables/cpes_processed_summary.md",
    )
    args = parser.parse_args()
    outputs = run_cpes_checklist_eda(
        args.raw_root,
        args.tables_dir,
        args.figures_dir,
        args.report,
        args.processed_summary,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

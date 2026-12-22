"""Run cleaning, feature engineering, and temporal splitting for Zenodo CPES."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.clean_data import clean_cpes_frame
from preprocessing.feature_engineering import (
    CPES_TIME_FEATURE_COLUMNS,
    cpes_model_feature_columns,
    engineer_cpes_features,
)
from preprocessing.load_dataset import (
    CPES_ANOMALY_LABELS,
    CPES_LABEL_COLUMN,
    CPES_TIMESTAMP_COLUMN,
    cpes_epoch_seconds,
    discover_cpes_files,
    load_cpes_dataset_file,
)
from preprocessing.split_data import split_cpes_frame, temporal_cutoffs


def _profile_timestamps(path: Path) -> tuple[np.ndarray, bool, int]:
    header = pd.read_csv(path, nrows=0).columns
    usecols = [CPES_TIMESTAMP_COLUMN]
    has_labels = CPES_LABEL_COLUMN in header
    if has_labels:
        usecols.append(CPES_LABEL_COLUMN)
    profile = pd.read_csv(path, usecols=usecols)
    epoch_seconds = cpes_epoch_seconds(profile[CPES_TIMESTAMP_COLUMN])
    timestamps = pd.to_datetime(
        epoch_seconds, unit="s", utc=True, errors="raise"
    )
    if has_labels:
        labels = pd.to_numeric(profile[CPES_LABEL_COLUMN], errors="raise")
        invalid = sorted(set(labels.dropna().unique()) - set(CPES_ANOMALY_LABELS))
        if labels.isna().any() or invalid:
            raise ValueError(f"{path} contains invalid source labels: {invalid}")
    return timestamps.to_numpy(dtype="datetime64[ns]"), has_labels, len(profile)


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _relative_output_path(frame: pd.DataFrame, suffix: str) -> Path:
    source_file = Path(str(frame["source_file"].iloc[0]))
    return Path(str(frame["source_category"].iloc[0])) / (
        f"{source_file.stem}{suffix}.csv"
    )


def run_cpes_preprocessing(
    raw_dir: str | Path,
    processed_dir: str | Path,
    windows_dir: str | Path,
    summary_path: str | Path,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> dict[str, object]:
    """Create cleaned, feature-engineered, and chronological CPES CSV outputs."""
    raw_root = Path(raw_dir)
    processed_root = Path(processed_dir)
    windows_root = Path(windows_dir)
    summary_file = Path(summary_path)
    files = discover_cpes_files(raw_root)

    time_profiles = []
    labeled_file_count = 0
    input_rows = 0
    for path in files:
        timestamps, has_labels, rows = _profile_timestamps(path)
        input_rows += rows
        if has_labels:
            time_profiles.append(timestamps)
            labeled_file_count += 1
    if not time_profiles:
        raise ValueError("No row-labeled CPES CSV files were found")

    train_cutoff, validation_cutoff = temporal_cutoffs(
        np.concatenate(time_profiles), train_ratio, validation_ratio
    )

    file_summaries = []
    total_duplicates = 0
    total_imputed = 0
    total_feature_missing = 0
    total_split_rows = {
        "train": 0,
        "train_excluded_anomalies": 0,
        "valid": 0,
        "test": 0,
        "unlabeled": 0,
    }
    for path in files:
        frame = load_cpes_dataset_file(path, raw_root)
        raw_dates = pd.to_numeric(frame[CPES_TIMESTAMP_COLUMN], errors="raise")
        millisecond_rows = int((raw_dates.abs() > 100_000_000_000).sum())

        cleaned, clean_stats = clean_cpes_frame(frame, train_cutoff)
        engineered = engineer_cpes_features(cleaned)
        feature_columns = cpes_model_feature_columns(engineered)
        feature_missing = int(engineered[feature_columns].isna().sum().sum())
        if feature_missing:
            raise ValueError(
                f"{path} has {feature_missing} missing values in model features "
                "after cleaning"
            )

        category = str(engineered["source_category"].iloc[0])
        relative_clean = _relative_output_path(engineered, "")
        relative_fe = _relative_output_path(engineered, "_fe")
        _write_frame(cleaned, processed_root / "cleaned" / relative_clean)
        _write_frame(engineered, processed_root / "feature_engineered" / relative_fe)

        split_frames = split_cpes_frame(
            engineered, train_cutoff, validation_cutoff
        )
        has_row_labels = bool(engineered["anomaly"].notna().any())
        label_counts = (
            engineered["anomaly"].value_counts(dropna=True).sort_index().to_dict()
        )
        for split_name, split_frame in split_frames.items():
            if has_row_labels:
                target_dir = windows_root / split_name
                total_split_rows[split_name] += len(split_frame)
            else:
                target_dir = windows_root / "unlabeled" / split_name
                total_split_rows["unlabeled"] += len(split_frame)
            output_path = target_dir / _relative_output_path(engineered, "")
            _write_frame(split_frame, output_path)

        total_duplicates += clean_stats["duplicate_rows_removed"]
        total_imputed += clean_stats["imputed_feature_cells"]
        total_feature_missing += feature_missing
        file_summaries.append(
            {
                "file": str(path.resolve().relative_to(raw_root.resolve())).replace(
                    "\\", "/"
                ),
                "scenario": category,
                "rows": clean_stats["output_rows"],
                "columns": len(cleaned.columns),
                "model_features": len(feature_columns),
                "normal_rows": int((engineered["anomaly"] == 0).sum()),
                "anomaly_rows": int((engineered["anomaly"] == 1).sum()),
                "unlabeled_rows": int(engineered["anomaly"].isna().sum()),
                "duplicates_removed": clean_stats["duplicate_rows_removed"],
                "imputed_feature_cells": clean_stats["imputed_feature_cells"],
                "millisecond_timestamps_normalized": millisecond_rows,
                "feature_missing_after_cleaning": feature_missing,
                "timestamp_min": engineered["timestamp"].min().isoformat(),
                "timestamp_max": engineered["timestamp"].max().isoformat(),
                "source_label_counts": label_counts,
            }
        )

    summary_file.parent.mkdir(parents=True, exist_ok=True)
    _write_summary(
        summary_file,
        files,
        input_rows,
        labeled_file_count,
        train_cutoff,
        validation_cutoff,
        total_duplicates,
        total_imputed,
        total_feature_missing,
        total_split_rows,
        file_summaries,
    )
    return {
        "files": len(files),
        "input_rows": input_rows,
        "labeled_files": labeled_file_count,
        "train_cutoff": train_cutoff,
        "validation_cutoff": validation_cutoff,
        "split_rows": total_split_rows,
        "summary": summary_file,
    }


def _write_summary(
    summary_path: Path,
    files: list[Path],
    input_rows: int,
    labeled_file_count: int,
    train_cutoff: pd.Timestamp,
    validation_cutoff: pd.Timestamp,
    duplicate_rows: int,
    imputed_cells: int,
    missing_features: int,
    split_rows: dict[str, int],
    file_summaries: list[dict[str, object]],
) -> None:
    headers = (
        "File",
        "Scenario",
        "Rows",
        "Columns",
        "Features",
        "Normal",
        "Anomaly",
        "Unlabeled",
        "Duplicates removed",
        "Imputed feature cells",
        "ms dates normalized",
        "Missing features",
        "UTC time range",
    )
    lines = [
        "# Zenodo 7934270 preprocessing summary",
        "",
        "Source: [Data Anomaly Detection in Cyber-Physical Energy Systems]"
        "(https://zenodo.org/records/7934270).",
        "",
        f"- Raw CSV files processed: {len(files)}",
        f"- Labeled source files: {labeled_file_count}",
        f"- Input rows before exact-duplicate removal: {input_rows:,}",
        f"- Source label mapping: `1 -> 0` (normal), `-1 -> 1` (anomaly).",
        "- `Topology anomalies` has no row-level `anomaly` field in the source; "
        "those rows remain unlabeled and are written separately.",
        "- Original `date` and identifiers are preserved. `timestamp` is UTC; "
        "epoch values above 1e11 are interpreted as milliseconds.",
        "- Model features exclude the target, timestamps, IDs, and coded agent/"
        "message identifiers. Exact anomaly values are preserved; no clipping.",
        "- Splits use global chronological boundaries over labeled rows. Training "
        "keeps only normal rows; validation and test retain both labels.",
        f"- Train cutoff (UTC): `{train_cutoff.isoformat()}`",
        f"- Validation cutoff (UTC): `{validation_cutoff.isoformat()}`",
        "- Event streams are irregular; outputs are row-level chronological "
        "partitions, not fabricated fixed-width windows.",
        f"- Rows written to train / train-period anomalies excluded from "
        f"training / valid / test: {split_rows['train']:,} / "
        f"{split_rows['train_excluded_anomalies']:,} / "
        f"{split_rows['valid']:,} / {split_rows['test']:,}",
        f"- Unlabeled topology rows written separately: {split_rows['unlabeled']:,}",
        f"- Exact duplicates removed: {duplicate_rows:,}",
        f"- Feature cells imputed from normal training rows: {imputed_cells:,}",
        f"- Missing values remaining in selected model features: {missing_features:,}",
        "- LEAD was not processed: no LEAD CSV was present under `data/raw/lead`.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for item in file_summaries:
        time_range = f"{item['timestamp_min']} .. {item['timestamp_max']}"
        values = (
            item["file"],
            item["scenario"],
            f"{item['rows']:,}",
            str(item["columns"]),
            str(item["model_features"]),
            f"{item['normal_rows']:,}",
            f"{item['anomaly_rows']:,}",
            f"{item['unlabeled_rows']:,}",
            f"{item['duplicates_removed']:,}",
            f"{item['imputed_feature_cells']:,}",
            f"{item['millisecond_timestamps_normalized']:,}",
            f"{item['feature_missing_after_cleaning']:,}",
            time_range,
        )
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Outputs are written under `data/processed/cpes/` and "
            "`data/windows/cpes/`. Raw, processed, and split data are intentionally "
            "gitignored; share them separately or through a data artifact.",
            "",
        ]
    )
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root
        / "data"
        / "raw"
        / "Data Anomaly Detection in Cyber-Physical Energy Systems",
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=project_root / "data/processed/cpes"
    )
    parser.add_argument(
        "--windows-dir", type=Path, default=project_root / "data/windows/cpes"
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=project_root / "results/tables/cpes_processed_summary.md",
    )
    args = parser.parse_args()
    result = run_cpes_preprocessing(
        args.raw_dir,
        args.processed_dir,
        args.windows_dir,
        args.summary_path,
    )
    print(
        f"Processed {result['files']} files ({result['input_rows']:,} rows). "
        f"Summary: {result['summary']}"
    )


if __name__ == "__main__":
    main()

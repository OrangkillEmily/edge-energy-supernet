"""Load raw CSV files from the Zenodo CPES dataset."""

from pathlib import Path

import pandas as pd


CPES_ANOMALY_LABELS = {-1: 1, 1: 0}
CPES_TIMESTAMP_COLUMN = "date"
CPES_LABEL_COLUMN = "anomaly"


def discover_cpes_files(data_dir: str | Path) -> list[Path]:
    """Find CSV files in the Zenodo CPES dataset directory."""
    root = Path(data_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"CPES data directory does not exist: {root}")

    files = sorted(root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root}")
    return files


def cpes_scenario_from_path(path: str | Path, data_dir: str | Path) -> str:
    """Classify a CPES file from its source directory."""
    relative = Path(path).resolve().relative_to(Path(data_dir).resolve())
    parts = {part.casefold() for part in relative.parts[:-1]}
    if "normal data" in parts:
        return "normal"
    if "anomalies in communication behavior" in parts:
        return "communication_behavior"
    if "anomalies in the values" in parts:
        return "value_anomalies"
    if "topology anomalies" in parts:
        return "topology_anomalies"
    raise ValueError(f"Unrecognized CPES source directory for {path}")


def cpes_epoch_seconds(values: pd.Series) -> pd.Series:
    """Normalize the dataset's epoch timestamps, including millisecond outliers."""
    epoch = pd.to_numeric(values, errors="raise")
    if epoch.isna().any():
        raise ValueError("CPES date column contains missing timestamps")
    milliseconds = epoch.abs() > 100_000_000_000
    return epoch.where(~milliseconds, epoch / 1000.0)


def load_cpes_dataset_file(
    path: str | Path, data_dir: str | Path
) -> pd.DataFrame:
    """Load one Zenodo CPES CSV while preserving its raw columns and labels."""
    source = Path(path)
    frame = pd.read_csv(source, low_memory=False)
    if frame.empty:
        raise ValueError(f"{source} contains no data rows")
    if CPES_TIMESTAMP_COLUMN not in frame.columns:
        raise ValueError(f"{source} is missing required column {CPES_TIMESTAMP_COLUMN!r}")

    epoch_seconds = cpes_epoch_seconds(frame[CPES_TIMESTAMP_COLUMN])
    frame["timestamp"] = pd.to_datetime(
        epoch_seconds, unit="s", utc=True, errors="raise"
    )
    if CPES_LABEL_COLUMN in frame.columns:
        raw_labels = pd.to_numeric(frame[CPES_LABEL_COLUMN], errors="raise")
        if raw_labels.isna().any():
            raise ValueError(f"{source} contains missing anomaly labels")
        invalid_labels = sorted(set(raw_labels.unique()) - set(CPES_ANOMALY_LABELS))
        if invalid_labels:
            raise ValueError(f"{source} contains unsupported anomaly labels: {invalid_labels}")
        frame["anomaly_raw"] = raw_labels
        frame[CPES_LABEL_COLUMN] = raw_labels.map(CPES_ANOMALY_LABELS).astype("Int8")
        frame["label_source"] = "row_label"
    else:
        frame["anomaly_raw"] = pd.Series(pd.NA, index=frame.index, dtype="Int8")
        frame[CPES_LABEL_COLUMN] = pd.Series(pd.NA, index=frame.index, dtype="Int8")
        frame["label_source"] = "not_provided"

    frame["source_category"] = cpes_scenario_from_path(source, data_dir)
    frame["source_file"] = source.resolve().relative_to(
        Path(data_dir).resolve()
    ).as_posix()
    return frame
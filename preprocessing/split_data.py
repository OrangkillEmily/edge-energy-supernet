"""Chronological splitting for the irregular event-based Zenodo CPES data."""

import numpy as np
import pandas as pd


def temporal_cutoffs(
    timestamps: np.ndarray,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return global timestamp boundaries, keeping equal timestamps together."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be less than 1")

    values = np.asarray(timestamps, dtype="datetime64[ns]")
    if values.size == 0 or np.isnat(values).any():
        raise ValueError("timestamps must contain at least one valid value")
    boundaries = np.quantile(
        values.astype("int64"),
        [train_ratio, train_ratio + validation_ratio],
    ).astype("int64")
    return tuple(
        pd.Timestamp(value, unit="ns", tz="UTC") for value in boundaries
    )


def split_cpes_frame(
    frame: pd.DataFrame,
    train_cutoff: pd.Timestamp,
    validation_cutoff: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """Split by global time and keep training-period anomalies out of train."""
    timestamp = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    train_period = timestamp <= train_cutoff
    validation_period = (timestamp > train_cutoff) & (
        timestamp <= validation_cutoff
    )
    test_period = timestamp > validation_cutoff

    if "anomaly" not in frame.columns or not frame["anomaly"].notna().any():
        return {
            "train": frame.loc[train_period],
            "valid": frame.loc[validation_period],
            "test": frame.loc[test_period],
        }

    labels = frame["anomaly"]
    labeled = labels.notna()
    normal = labels.eq(0).fillna(False)
    anomaly = labels.eq(1).fillna(False)
    return {
        "train": frame.loc[train_period & normal],
        "train_excluded_anomalies": frame.loc[train_period & anomaly],
        "valid": frame.loc[validation_period & labeled],
        "test": frame.loc[test_period & labeled],
    }
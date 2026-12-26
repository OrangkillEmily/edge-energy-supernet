"""Feature derivation for the event-based Zenodo CPES dataset."""

import numpy as np
import pandas as pd


CPES_NON_FEATURE_COLUMNS = {
    "date",
    "datetime",
    "timestamp",
    "anomaly",
    "anomaly_raw",
    "id",
    "agent",
    "msg_type",
    "sender",
    "receiver",
    "neighbor",
    "timespan",
    "order",
    "Unnamed: 0",
    "label_source",
    "source_category",
    "source_file",
}
CPES_TIME_FEATURE_COLUMNS = (
    "elapsed_seconds",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
)


def cpes_model_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Select numeric measurements, excluding labels, identifiers, and timestamps."""
    return [
        column
        for column in frame.select_dtypes(include="number").columns
        if column not in CPES_NON_FEATURE_COLUMNS
    ]


def engineer_cpes_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add elapsed and cyclical UTC-time features without using target labels."""
    if "timestamp" not in frame.columns:
        raise ValueError("CPES frame is missing the normalized timestamp column")

    engineered = frame.copy()
    timestamp = pd.to_datetime(engineered["timestamp"], utc=True, errors="raise")
    if timestamp.isna().any():
        raise ValueError("CPES frame contains missing normalized timestamps")

    hour = (
        timestamp.dt.hour
        + timestamp.dt.minute / 60.0
        + timestamp.dt.second / 3600.0
        + timestamp.dt.microsecond / 3_600_000_000.0
    )
    day_fraction = (
        timestamp.dt.dayofweek + hour / 24.0
    ) / 7.0

    engineered["elapsed_seconds"] = (
        timestamp - timestamp.min()
    ).dt.total_seconds()
    engineered["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    engineered["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    engineered["day_of_week_sin"] = np.sin(2.0 * np.pi * day_fraction)
    engineered["day_of_week_cos"] = np.cos(2.0 * np.pi * day_fraction)
    return engineered
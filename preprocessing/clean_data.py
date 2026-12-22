"""Cleaning routines for the event-based Zenodo CPES dataset."""

import pandas as pd

from preprocessing.feature_engineering import cpes_model_feature_columns


def clean_cpes_frame(
    frame: pd.DataFrame, train_cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Sort events, remove exact duplicate rows, and impute from normal train rows.

    Anomaly-valued measurements are retained because they are part of the target
    dataset. Identifier and label fields are not treated as model features.
    """
    if "timestamp" not in frame.columns or "anomaly" not in frame.columns:
        raise ValueError("CPES frame must contain timestamp and anomaly columns")

    original_rows = len(frame)
    duplicates = int(frame.duplicated().sum())
    cleaned = frame.drop_duplicates(keep="first").sort_values(
        "timestamp", kind="mergesort"
    )
    train_mask = (cleaned["timestamp"] <= pd.Timestamp(train_cutoff)) & (
        cleaned["anomaly"].eq(0).fillna(False)
    )

    feature_columns = cpes_model_feature_columns(cleaned)
    imputed_cells = 0
    for column in feature_columns:
        values = pd.to_numeric(cleaned[column], errors="coerce")
        missing = values.isna()
        if not missing.any():
            continue

        train_values = values.loc[train_mask].dropna()
        if train_values.empty:
            raise ValueError(
                f"Cannot impute feature {column!r}: no normal training values "
                "are available in this source file"
            )
        median = train_values.median()
        cleaned[column] = values.fillna(median)
        imputed_cells += int(missing.sum())

    remaining = cleaned[feature_columns].isna().sum()
    remaining = remaining[remaining > 0]
    if not remaining.empty:
        raise ValueError(
            "Missing values remain in CPES model features: "
            f"{remaining.to_dict()}"
        )

    return cleaned.reset_index(drop=True), {
        "input_rows": original_rows,
        "duplicate_rows_removed": duplicates,
        "output_rows": len(cleaned),
        "imputed_feature_cells": imputed_cells,
        "model_feature_count": len(feature_columns),
    }
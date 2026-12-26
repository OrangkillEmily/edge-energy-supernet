"""Leakage-free chronological and Expanding Window CV splitting utilities.

Designed as a shared core module supporting both:
- Regular grouped/univariate time series (LEAD 1.0 ``expanding_window`` CV), and
- Irregular event-based CPES data (Zenodo 7934270 ``global_chronological`` splits),
preserving full compatibility with ``preprocessing/process_cpes.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SplitIndices:
    """Positional integer indices for a single expanding-window fold."""

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    group_boundaries: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class FoldSplit:
    """Materialized DataFrames and metadata for a single CV or chronological split."""

    fold: int
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)
    train_excluded_anomalies: pd.DataFrame | None = None


def temporal_cutoffs(
    timestamps: np.ndarray,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return global UTC timestamp boundaries, keeping equal timestamps together.

    Preserved for full compatibility with ``preprocessing/process_cpes.py`` and
    ``configs/data_cpes_config.yaml`` (Zenodo 7934270 ``global_chronological``).
    """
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
    timestamp_col: str = "timestamp",
    label_col: str = "anomaly",
) -> dict[str, pd.DataFrame]:
    """Split an event-based CPES DataFrame by global UTC timestamp cutoffs.

    Keeps equal timestamps together (``<= cutoff`` vs ``> cutoff``), filters
    ``train`` to normal rows (``anomaly == 0``), preserves labeled anomalies from
    the training period under ``train_excluded_anomalies``, and retains only
    labeled rows in ``valid`` / ``test`` when labels are present.
    """
    timestamp = pd.to_datetime(frame[timestamp_col], utc=True, errors="raise")
    train_cutoff_ts = pd.Timestamp(train_cutoff)
    val_cutoff_ts = pd.Timestamp(validation_cutoff)
    if train_cutoff_ts.tzinfo is None:
        train_cutoff_ts = train_cutoff_ts.tz_localize("UTC")
    if val_cutoff_ts.tzinfo is None:
        val_cutoff_ts = val_cutoff_ts.tz_localize("UTC")

    train_period = timestamp <= train_cutoff_ts
    validation_period = (timestamp > train_cutoff_ts) & (
        timestamp <= val_cutoff_ts
    )
    test_period = timestamp > val_cutoff_ts

    if label_col not in frame.columns or not frame[label_col].notna().any():
        return {
            "train": frame.loc[train_period],
            "valid": frame.loc[validation_period],
            "test": frame.loc[test_period],
        }

    labels = frame[label_col]
    labeled = labels.notna()
    normal = labels.eq(0).fillna(False)
    anomaly = labels.eq(1).fillna(False)
    return {
        "train": frame.loc[train_period & normal],
        "train_excluded_anomalies": frame.loc[train_period & anomaly],
        "valid": frame.loc[validation_period & labeled],
        "test": frame.loc[test_period & labeled],
    }


def compute_expanding_window_boundaries(
    n_samples: int,
    n_folds: int = 3,
    min_train_ratio: float = 0.40,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    gap: int = 0,
) -> list[dict[str, int]]:
    """Compute expanding-window ``(train, gap, val, gap, test)`` positional ranges.

    Each fold ``k`` (1-indexed) uses half-open intervals ``[start, end)``:
    - ``train``: ``[0, train_end)``
    - purge gap: ``[train_end, val_start)`` of length ``gap``
    - ``val``:   ``[val_start, val_end)``
    - purge gap: ``[val_end, test_start)`` of length ``gap``
    - ``test``:  ``[test_start, test_end)``

    With the LEAD 1.0 default ratios (``0.40 / 0.15 / 0.15``), ``0.30`` of the
    timeline remains for expanding the training window. Choosing ``n_folds=3``
    gives an expansion step of roughly ``0.15 * n_samples``, so validation and
    test windows across folds shift forward cleanly with minimal overlap.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}")
    if not (0 < min_train_ratio < 1 and 0 < val_ratio < 1 and 0 < test_ratio < 1):
        raise ValueError(
            "min_train_ratio, val_ratio, and test_ratio must each lie in (0, 1)"
        )
    if min_train_ratio + val_ratio + test_ratio > 1.0 + 1e-9:
        raise ValueError(
            "Sum of min_train_ratio + val_ratio + test_ratio must be <= 1.0"
        )

    min_train_size = int(np.floor(n_samples * min_train_ratio))
    val_size = int(np.floor(n_samples * val_ratio))
    test_size = int(np.floor(n_samples * test_ratio))

    if min_train_size < 1 or val_size < 1 or test_size < 1:
        raise ValueError(
            f"Sequence length {n_samples} is too short for ratios "
            f"({min_train_ratio}, {val_ratio}, {test_ratio})"
        )

    total_required = min_train_size + gap + val_size + gap + test_size
    if total_required > n_samples:
        raise ValueError(
            f"Sequence length {n_samples} cannot accommodate "
            f"min_train({min_train_size}) + 2*gap({2 * gap}) + "
            f"val({val_size}) + test({test_size}) = {total_required}"
        )

    expandable = n_samples - total_required
    if n_folds == 1:
        step = 0
    else:
        step = expandable // (n_folds - 1)
        if step == 0:
            raise ValueError(
                f"Expandable slack ({expandable}) is too small to create "
                f"{n_folds} distinct expanding folds for n_samples={n_samples}"
            )

    boundaries: list[dict[str, int]] = []
    for k in range(n_folds):
        train_end = min_train_size + k * step
        val_start = train_end + gap
        val_end = val_start + val_size
        test_start = val_end + gap
        test_end = test_start + test_size

        boundaries.append(
            {
                "fold": k + 1,
                "train_start": 0,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
                "test_start": test_start,
                "test_end": test_end,
            }
        )

    return boundaries


def _validate_and_sort_df(
    df: pd.DataFrame,
    timestamp_col: str | None,
    group_by_col: str | None,
    sort_by_time: bool,
    shuffle: bool,
) -> pd.DataFrame:
    if shuffle:
        raise ValueError(
            "shuffle=True is forbidden for time-series splitting to prevent future data leakage."
        )
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if timestamp_col is not None and timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col '{timestamp_col}' not found in DataFrame.")
    if group_by_col is not None and group_by_col not in df.columns:
        raise ValueError(f"group_by_col '{group_by_col}' not found in DataFrame.")

    out = df.copy()
    if sort_by_time and timestamp_col is not None:
        if not pd.api.types.is_datetime64_any_dtype(out[timestamp_col]) and not pd.api.types.is_numeric_dtype(out[timestamp_col]):
            out[timestamp_col] = pd.to_datetime(out[timestamp_col], errors="raise")
        sort_cols = [group_by_col, timestamp_col] if group_by_col is not None else [timestamp_col]
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)
    return out


def _filter_normal_only(
    train_df: pd.DataFrame,
    label_col: str | None,
    normal_label: int | float,
) -> tuple[pd.DataFrame, int]:
    """Keep only normal records (``label_col == normal_label``) in the training split."""
    if label_col is None or label_col not in train_df.columns:
        logger.warning(
            "label_col=%r not present in DataFrame; skipping normal-only filtering on train split.",
            label_col,
        )
        return train_df, 0

    normal_mask = train_df[label_col] == normal_label
    dropped = int((~normal_mask).sum())
    filtered = train_df.loc[normal_mask].reset_index(drop=True)
    return filtered, dropped


def split_time_series(
    df: pd.DataFrame,
    timestamp_col: str | None = "timestamp",
    label_col: str | None = "anomaly",
    group_by_col: str | None = None,
    n_folds: int = 3,
    min_train_ratio: float = 0.40,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    gap: int = 0,
    shuffle: bool = False,
    sort_by_time: bool = True,
    split_within_group: bool = True,
    train_on_normal_only: bool = True,
    normal_label: int | float = 0,
) -> list[FoldSplit]:
    """Split a regular time-series DataFrame into expanding-window CV folds."""
    ordered = _validate_and_sort_df(
        df=df,
        timestamp_col=timestamp_col,
        group_by_col=group_by_col,
        sort_by_time=sort_by_time,
        shuffle=shuffle,
    )

    fold_train_idx: list[list[np.ndarray]] = [[] for _ in range(n_folds)]
    fold_val_idx: list[list[np.ndarray]] = [[] for _ in range(n_folds)]
    fold_test_idx: list[list[np.ndarray]] = [[] for _ in range(n_folds)]
    skipped_groups: list[str] = []

    use_groups = group_by_col is not None and split_within_group
    if use_groups:
        grouped = ordered.groupby(group_by_col, sort=False, observed=True)
        for group_key, group_df in grouped:
            positions = group_df.index.to_numpy(dtype=np.int64)
            try:
                boundaries = compute_expanding_window_boundaries(
                    n_samples=len(positions),
                    n_folds=n_folds,
                    min_train_ratio=min_train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    gap=gap,
                )
            except ValueError:
                skipped_groups.append(str(group_key))
                continue

            for idx, b in enumerate(boundaries):
                fold_train_idx[idx].append(positions[b["train_start"] : b["train_end"]])
                fold_val_idx[idx].append(positions[b["val_start"] : b["val_end"]])
                fold_test_idx[idx].append(positions[b["test_start"] : b["test_end"]])

        if skipped_groups:
            logger.warning(
                "Skipped %d group(s) too short for n_folds=%d with gap=%d: %s",
                len(skipped_groups),
                n_folds,
                gap,
                skipped_groups[:10],
            )
    else:
        positions = ordered.index.to_numpy(dtype=np.int64)
        boundaries = compute_expanding_window_boundaries(
            n_samples=len(positions),
            n_folds=n_folds,
            min_train_ratio=min_train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            gap=gap,
        )
        for idx, b in enumerate(boundaries):
            fold_train_idx[idx].append(positions[b["train_start"] : b["train_end"]])
            fold_val_idx[idx].append(positions[b["val_start"] : b["val_end"]])
            fold_test_idx[idx].append(positions[b["test_start"] : b["test_end"]])

    if not fold_train_idx[0]:
        raise ValueError(
            "No groups had enough samples to construct expanding-window folds."
        )

    folds: list[FoldSplit] = []
    for k in range(n_folds):
        tr_pos = np.concatenate(fold_train_idx[k])
        va_pos = np.concatenate(fold_val_idx[k])
        te_pos = np.concatenate(fold_test_idx[k])

        train_df = ordered.iloc[tr_pos].reset_index(drop=True)
        val_df = ordered.iloc[va_pos].reset_index(drop=True)
        test_df = ordered.iloc[te_pos].reset_index(drop=True)

        train_rows_before_filter = len(train_df)
        dropped_anomalies = 0
        if train_on_normal_only:
            train_df, dropped_anomalies = _filter_normal_only(
                train_df, label_col=label_col, normal_label=normal_label
            )
            if train_df.empty:
                logger.warning(
                    "Fold %d/%d train split is empty after normal-only filtering!",
                    k + 1,
                    n_folds,
                )

        summary: dict[str, Any] = {
            "fold": k + 1,
            "method": "expanding_window",
            "train_rows_raw": train_rows_before_filter,
            "train_rows": len(train_df),
            "train_anomalies_dropped": dropped_anomalies,
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "gap": gap,
            "skipped_groups_count": len(skipped_groups),
        }

        if label_col is not None and label_col in ordered.columns:
            summary["val_anomaly_rate"] = float((val_df[label_col] != normal_label).mean()) if len(val_df) else 0.0
            summary["test_anomaly_rate"] = float((test_df[label_col] != normal_label).mean()) if len(test_df) else 0.0

        if timestamp_col is not None and not use_groups:
            summary["train_time_range"] = (
                str(ordered.iloc[tr_pos[0]][timestamp_col]),
                str(ordered.iloc[tr_pos[-1]][timestamp_col]),
            )
            summary["val_time_range"] = (
                str(ordered.iloc[va_pos[0]][timestamp_col]),
                str(ordered.iloc[va_pos[-1]][timestamp_col]),
            )
            summary["test_time_range"] = (
                str(ordered.iloc[te_pos[0]][timestamp_col]),
                str(ordered.iloc[te_pos[-1]][timestamp_col]),
            )

        folds.append(
            FoldSplit(
                fold=k + 1,
                train=train_df,
                val=val_df,
                test=test_df,
                summary=summary,
            )
        )
        logger.info(
            "Fold %d/%d ready | train=%d (dropped %d non-normal) | val=%d | test=%d | gap=%d",
            k + 1,
            n_folds,
            len(train_df),
            dropped_anomalies,
            len(val_df),
            len(test_df),
            gap,
        )

    return folds


def _resolve_normalized_timestamp_col(df: pd.DataFrame, config_col: str | None) -> str:
    """Prefer normalized UTC ``timestamp`` column (Zenodo CPES) when available."""
    if "timestamp" in df.columns:
        return "timestamp"
    if config_col is not None and config_col in df.columns:
        return config_col
    raise ValueError(
        f"Neither 'timestamp' nor configured timestamp_col={config_col!r} found in DataFrame."
    )


def split_from_config(
    df: pd.DataFrame,
    config: dict[str, Any],
    n_folds_override: int | None = None,
    train_on_normal_only_override: bool | None = None,
) -> list[FoldSplit]:
    """Split a DataFrame according to either LEAD or Zenodo CPES YAML configs.

    Supports:
    - ``splitting.method == "expanding_window"`` (LEAD 1.0)
    - ``splitting.method == "global_chronological"`` (Zenodo 7934270 CPES)
    """
    dataset_cfg = config.get("dataset", {})
    split_cfg = config.get("splitting", {})

    if split_cfg.get("shuffle", False):
        raise ValueError(
            "shuffle=True is forbidden for time-series splitting to prevent future data leakage."
        )

    method = str(split_cfg.get("method", "expanding_window"))
    if method == "global_chronological":
        ts_col = _resolve_normalized_timestamp_col(df, dataset_cfg.get("timestamp_col"))
        label_col = str(dataset_cfg.get("label_col", "anomaly") or "anomaly")
        train_ratio = float(split_cfg.get("train_ratio", 0.70))
        val_ratio = float(split_cfg.get("validation_ratio", split_cfg.get("val_ratio", 0.15)))

        ts_utc = pd.to_datetime(df[ts_col], utc=True, errors="raise")
        train_cutoff, validation_cutoff = temporal_cutoffs(
            ts_utc.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
            train_ratio=train_ratio,
            validation_ratio=val_ratio,
        )
        train_on_normal_only = (
            bool(train_on_normal_only_override)
            if train_on_normal_only_override is not None
            else bool(dataset_cfg.get("train_on_normal_only", True))
        )

        if train_on_normal_only:
            parts = split_cpes_frame(
                df,
                train_cutoff=train_cutoff,
                validation_cutoff=validation_cutoff,
                timestamp_col=ts_col,
                label_col=label_col,
            )
            excluded = parts.get("train_excluded_anomalies")
        else:
            ts_series = pd.to_datetime(df[ts_col], utc=True, errors="raise")
            parts = {
                "train": df.loc[ts_series <= train_cutoff],
                "valid": df.loc[(ts_series > train_cutoff) & (ts_series <= validation_cutoff)],
                "test": df.loc[ts_series > validation_cutoff],
            }
            excluded = None

        train_df = parts["train"].reset_index(drop=True)
        val_df = parts["valid"].reset_index(drop=True)
        test_df = parts["test"].reset_index(drop=True)
        excluded_df = excluded.reset_index(drop=True) if excluded is not None else None
        dropped = len(excluded_df) if excluded_df is not None else 0

        summary: dict[str, Any] = {
            "fold": 1,
            "method": "global_chronological",
            "train_cutoff": train_cutoff.isoformat(),
            "validation_cutoff": validation_cutoff.isoformat(),
            "train_rows": len(train_df),
            "train_anomalies_dropped": dropped,
            "val_rows": len(val_df),
            "test_rows": len(test_df),
        }
        if train_df.empty:
            logger.warning("Global chronological train split is empty (cutoff=%s).", train_cutoff.isoformat())
        logger.info(
            "Global chronological split ready | train=%d (excluded %d anomalies) | valid=%d | test=%d",
            len(train_df),
            dropped,
            len(val_df),
            len(test_df),
        )
        return [
            FoldSplit(
                fold=1,
                train=train_df,
                val=val_df,
                test=test_df,
                summary=summary,
                train_excluded_anomalies=excluded_df,
            )
        ]

    if method != "expanding_window":
        raise ValueError(
            f"Unsupported splitting.method={method!r}; expected 'expanding_window' or 'global_chronological'."
        )

    n_folds = int(n_folds_override if n_folds_override is not None else split_cfg.get("n_folds", 3))
    train_on_normal_only = (
        bool(train_on_normal_only_override)
        if train_on_normal_only_override is not None
        else bool(dataset_cfg.get("train_on_normal_only", True))
    )
    normal_label = dataset_cfg.get("normal_label", 0)
    return split_time_series(
        df=df,
        timestamp_col=dataset_cfg.get("timestamp_col", "timestamp"),
        label_col=dataset_cfg.get("label_col"),
        group_by_col=dataset_cfg.get("group_by_col"),
        n_folds=n_folds,
        min_train_ratio=float(split_cfg.get("min_train_ratio", 0.40)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
        gap=int(split_cfg.get("gap", 0)),
        shuffle=bool(split_cfg.get("shuffle", False)),
        sort_by_time=bool(dataset_cfg.get("sort_by_time", True)),
        split_within_group=bool(split_cfg.get("split_within_group", True)),
        train_on_normal_only=train_on_normal_only,
        normal_label=normal_label,
    )

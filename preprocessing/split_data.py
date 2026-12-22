"""Leakage-free Time-Series Expanding Window Cross-Validation splitting utilities.

Designed as a shared core module for both univariate grouped datasets (LEAD 1.0)
and multivariate datasets (CPES / CPPS), aligned with ``configs/data_*_config.yaml``.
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
    """Materialized DataFrames and metadata for a single CV fold."""

    fold: int
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)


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

    With the project default ratios (``0.40 / 0.15 / 0.15``), ``0.30`` of the timeline
    remains for expanding the training window. Choosing ``n_folds=3`` gives an
    expansion step of roughly ``0.15 * n_samples``, so validation and test windows
    across folds shift forward cleanly with minimal overlap.

    Args:
        n_samples: Total length of the time-ordered sequence.
        n_folds: Number of expanding folds (must be >= 1).
        min_train_ratio: Fraction of samples in fold 1's training segment.
        val_ratio: Fraction of samples in each fold's validation segment.
        test_ratio: Fraction of samples in each fold's test segment.
        gap: Number of purge samples inserted between train/val and val/test
            (typically equal to ``window_size``) to prevent window overlap leakage.

    Returns:
        List of dicts with keys ``fold``, ``train_start``, ``train_end``,
        ``val_start``, ``val_end``, ``test_start``, ``test_end``.

    Raises:
        ValueError: If parameters are invalid or ``n_samples`` is too short to fit
            even one fold with the requested ratios and gaps.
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
    """Split a time-series DataFrame into expanding-window CV folds.

    Handles both:
    - Grouped datasets (e.g., LEAD 1.0 by ``building_id``, CPPS by ``run_id``) when
      ``group_by_col`` is set and ``split_within_group=True``.
    - Single continuous multivariate series when ``group_by_col`` is ``None`` or
      ``split_within_group=False``.

    Args:
        df: Input DataFrame.
        timestamp_col: Column used to order samples chronologically.
        label_col: Binary anomaly label column (``0`` = normal, ``1`` = anomaly).
            May be ``None`` when no aligned sample labels exist (e.g., raw CPPS RTDS).
        group_by_col: Optional entity/run identifier column.
        n_folds: Number of expanding-window folds.
        min_train_ratio: Minimum training fraction in fold 1.
        val_ratio: Validation fraction per fold.
        test_ratio: Test fraction per fold.
        gap: Purge gap (in rows) between train/val and val/test.
        shuffle: Must stay ``False``.
        sort_by_time: Whether to stably sort rows by ``(group_by_col, timestamp_col)``.
        split_within_group: Split independently inside each group if ``group_by_col``
            is provided.
        train_on_normal_only: If ``True``, keep only normal samples in ``train``
            while preserving anomalies in ``val`` and ``test``.
        normal_label: Value indicating normal operation in ``label_col``.

    Returns:
        List of ``FoldSplit`` objects ordered from ``fold=1`` to ``fold=n_folds``.
    """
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
            "train_rows_raw": train_rows_before_filter,
            "train_rows": len(train_df),
            "train_anomalies_dropped": dropped_anomalies,
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "gap": gap,
            "skipped_groups_count": len(skipped_groups),
        }

        if label_col is not None and label_col in ordered.columns:
            summary["val_anomaly_rate"] = float((val_df[label_col] != normal_label).mean())
            summary["test_anomaly_rate"] = float((test_df[label_col] != normal_label).mean())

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


def split_from_config(
    df: pd.DataFrame,
    config: dict[str, Any],
    n_folds_override: int | None = None,
    train_on_normal_only_override: bool | None = None,
) -> list[FoldSplit]:
    """Run ``split_time_series`` using a unified ``data_*_config.yaml`` dictionary.

    Args:
        df: Input DataFrame (cleaned and feature-engineered).
        config: Parsed YAML dictionary with ``dataset`` and ``splitting`` sections.
        n_folds_override: Optional override for ``splitting.n_folds``.
        train_on_normal_only_override: Optional override for
            ``dataset.train_on_normal_only`` (e.g., set ``False`` when callers
            prefer to preserve contiguous timestamps and filter anomalous
            windows after sliding-window creation).

    Returns:
        List of ``FoldSplit`` objects.
    """
    dataset_cfg = config.get("dataset", {})
    split_cfg = config.get("splitting", {})

    method = split_cfg.get("method", "expanding_window")
    if method != "expanding_window":
        raise ValueError(
            f"Unsupported splitting.method={method!r}; expected 'expanding_window'."
        )

    n_folds = int(n_folds_override if n_folds_override is not None else split_cfg.get("n_folds", 3))
    train_on_normal_only = (
        bool(train_on_normal_only_override)
        if train_on_normal_only_override is not None
        else bool(dataset_cfg.get("train_on_normal_only", True))
    )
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
    )

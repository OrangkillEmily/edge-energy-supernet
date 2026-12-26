"""Leakage-free feature normalization for univariate grouped and multivariate series.

Supports ``standard`` (z-score) and ``robust`` (median / IQR) scalers with optional
per-group fitting (e.g., per ``building_id`` in LEAD 1.0) and global fallback for
unseen groups. Always fit strictly on each fold's training split.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_SCALERS = ("robust", "standard")


def _compute_stats(
    values: np.ndarray,
    method: str,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Compute per-column ``(center, scale)`` with safe handling of constant columns.

    Args:
        values: 2D array of shape ``[N, F]``.
        method: Either ``"robust"`` (median/IQR) or ``"standard"`` (mean/std).
        eps: Threshold below which a column is treated as constant and given
            ``scale = 1.0`` to avoid exploding normalized values.

    Returns:
        Tuple ``(center, scale, constant_col_indices)``.
    """
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array, got shape {values.shape}")

    arr = values.astype(np.float64, copy=False)
    all_nan = np.all(np.isnan(arr), axis=0)
    if np.any(all_nan):
        bad_idx = np.flatnonzero(all_nan).tolist()
        raise ValueError(
            f"Cannot fit scaler: column index(es) {bad_idx} contain only NaN values."
        )

    if method == "robust":
        center = np.nanmedian(arr, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        scale = q75 - q25
    elif method == "standard":
        center = np.nanmean(arr, axis=0)
        scale = np.nanstd(arr, axis=0)
    else:
        raise ValueError(
            f"Unsupported scaler method {method!r}; expected one of {SUPPORTED_SCALERS}."
        )

    constant_mask = (~np.isfinite(scale)) | (scale < eps)
    constant_indices = np.flatnonzero(constant_mask).tolist()
    safe_scale = np.where(constant_mask, 1.0, scale)
    return center, safe_scale, constant_indices


class TimeSeriesScaler:
    """Train-only scaler supporting global or per-group normalization.

    Args:
        method: ``"robust"`` (default for LEAD 1.0) or ``"standard"`` (default for CPES/CPPS).
        per_group: Fit separate ``(center, scale)`` statistics per ``group_by_col``.
        group_by_col: Optional column identifying groups (e.g., ``building_id`` or ``run_id``).
        eps: Minimum spread threshold below which scale falls back to ``1.0``.
    """

    def __init__(
        self,
        method: str = "robust",
        per_group: bool = False,
        group_by_col: str | None = None,
        eps: float = 1e-8,
    ) -> None:
        if method not in SUPPORTED_SCALERS:
            raise ValueError(
                f"Unsupported scaler method {method!r}; expected one of {SUPPORTED_SCALERS}."
            )
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if per_group and group_by_col is None:
            raise ValueError("group_by_col must be provided when per_group=True.")

        self.method = method
        self.per_group = per_group
        self.group_by_col = group_by_col
        self.eps = eps

        self.feature_cols_: list[str] | None = None
        self.global_stats_: tuple[np.ndarray, np.ndarray] | None = None
        self.group_stats_: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
        self.fitted_: bool = False

    def fit(self, train_df: pd.DataFrame, feature_cols: list[str]) -> "TimeSeriesScaler":
        """Fit scaling statistics strictly on the training split.

        Args:
            train_df: Training DataFrame.
            feature_cols: Numeric columns to normalize.

        Returns:
            Self.
        """
        if train_df.empty:
            raise ValueError("Cannot fit scaler on empty train_df.")
        if not feature_cols:
            raise ValueError("feature_cols must not be empty.")
        missing = [c for c in feature_cols if c not in train_df.columns]
        if missing:
            raise ValueError(f"Missing feature column(s) in train_df: {missing}")
        if self.per_group and self.group_by_col not in train_df.columns:
            raise ValueError(
                f"group_by_col '{self.group_by_col}' not found in train_df."
            )

        self.feature_cols_ = list(feature_cols)
        global_vals = train_df[self.feature_cols_].to_numpy(dtype=np.float64)
        g_center, g_scale, g_const = _compute_stats(global_vals, self.method, self.eps)
        self.global_stats_ = (g_center, g_scale)
        if g_const:
            const_names = [self.feature_cols_[i] for i in g_const]
            logger.warning(
                "Constant/near-constant column(s) in global train fit (scale set to 1.0): %s",
                const_names,
            )

        self.group_stats_ = {}
        if self.per_group:
            grouped = train_df.groupby(self.group_by_col, sort=False, observed=True)
            constant_groups = 0
            for group_key, group_df in grouped:
                vals = group_df[self.feature_cols_].to_numpy(dtype=np.float64)
                try:
                    c, s, const_cols = _compute_stats(vals, self.method, self.eps)
                except ValueError:
                    # Group had all-NaN column in train; fall back to global stats.
                    self.group_stats_[group_key] = self.global_stats_
                    continue
                if const_cols:
                    constant_groups += 1
                self.group_stats_[group_key] = (c, s)
            if constant_groups:
                logger.warning(
                    "%d/%d group(s) had at least one constant feature in train (scale set to 1.0).",
                    constant_groups,
                    len(self.group_stats_),
                )

        self.fitted_ = True
        return self

    def _check_fitted(self, df: pd.DataFrame) -> None:
        if not self.fitted_ or self.feature_cols_ is None or self.global_stats_ is None:
            raise RuntimeError("TimeSeriesScaler must be fitted before transform.")
        missing = [c for c in self.feature_cols_ if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature column(s) in DataFrame: {missing}")
        if self.per_group and self.group_by_col not in df.columns:
            raise ValueError(
                f"group_by_col '{self.group_by_col}' not found in DataFrame."
            )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted train-only scaling to a DataFrame without mutating it.

        Empty DataFrames (e.g., per-file splits falling outside a global cutoff)
        are returned cleanly as empty copies without error.
        """
        self._check_fitted(df)
        assert self.feature_cols_ is not None and self.global_stats_ is not None

        out = df.copy()
        if out.empty:
            for col_name in self.feature_cols_:
                out[col_name] = out[col_name].astype(np.float32)
            return out

        scaled = out[self.feature_cols_].to_numpy(dtype=np.float64, copy=True)

        if self.per_group:
            unseen_groups: list[str] = []
            # Reset index when mapping positions so duplicate input indices never misalign.
            group_codes = out[self.group_by_col].reset_index(drop=True)
            pos_series_all = pd.Series(np.arange(len(out), dtype=np.int64))
            for group_key, pos_series in pos_series_all.groupby(
                group_codes, sort=False, observed=True
            ):
                pos = pos_series.to_numpy(dtype=np.int64)
                if group_key in self.group_stats_:
                    center, scale = self.group_stats_[group_key]
                else:
                    center, scale = self.global_stats_
                    unseen_groups.append(str(group_key))
                scaled[pos] = (scaled[pos] - center) / scale
            if unseen_groups:
                logger.warning(
                    "Fell back to global train stats for %d unseen group(s): %s",
                    len(unseen_groups),
                    unseen_groups[:10],
                )
        else:
            center, scale = self.global_stats_
            scaled = (scaled - center) / scale

        for col_idx, col_name in enumerate(self.feature_cols_):
            out[col_name] = scaled[:, col_idx].astype(np.float32)

        return out

    def fit_transform(
        self, train_df: pd.DataFrame, feature_cols: list[str]
    ) -> pd.DataFrame:
        """Fit on ``train_df`` and return its normalized copy."""
        return self.fit(train_df, feature_cols).transform(train_df)

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Invert normalization back to the original measurement units."""
        self._check_fitted(df)
        assert self.feature_cols_ is not None and self.global_stats_ is not None

        out = df.copy()
        if out.empty:
            return out
        arr = out[self.feature_cols_].to_numpy(dtype=np.float64, copy=True)

        if self.per_group:
            # Reset index when mapping positions so duplicate input indices never misalign.
            group_codes = out[self.group_by_col].reset_index(drop=True)
            pos_series_all = pd.Series(np.arange(len(out), dtype=np.int64))
            for group_key, pos_series in pos_series_all.groupby(
                group_codes, sort=False, observed=True
            ):
                pos = pos_series.to_numpy(dtype=np.int64)
                center, scale = self.group_stats_.get(group_key, self.global_stats_)
                arr[pos] = arr[pos] * scale + center
        else:
            center, scale = self.global_stats_
            arr = arr * scale + center

        for col_idx, col_name in enumerate(self.feature_cols_):
            out[col_name] = arr[:, col_idx]

        return out

    def save(self, path: str | Path) -> Path:
        """Persist the fitted scaler state with pickle."""
        if not self.fitted_:
            raise RuntimeError("Cannot save an unfitted TimeSeriesScaler.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(self, f)
        logger.info("Saved scaler (%s, per_group=%s) to %s", self.method, self.per_group, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TimeSeriesScaler":
        """Load a previously saved ``TimeSeriesScaler`` from disk."""
        target = Path(path)
        with target.open("rb") as f:
            scaler = pickle.load(f)
        if not isinstance(scaler, cls):
            raise TypeError(f"Expected TimeSeriesScaler in {target}, got {type(scaler)}")
        return scaler


def normalize_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    method: str = "robust",
    per_group: bool = False,
    group_by_col: str | None = None,
    eps: float = 1e-8,
    scaler_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TimeSeriesScaler]:
    """Fit scaler on ``train_df`` only and transform ``train_df``, ``val_df``, ``test_df``."""
    scaler = TimeSeriesScaler(
        method=method,
        per_group=per_group,
        group_by_col=group_by_col,
        eps=eps,
    )
    train_norm = scaler.fit_transform(train_df, feature_cols)
    val_norm = scaler.transform(val_df)
    test_norm = scaler.transform(test_df)

    if scaler_path is not None:
        scaler.save(scaler_path)

    return train_norm, val_norm, test_norm, scaler


_DEFAULT_EXCLUDED_META_COLS = {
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


def _resolve_normalization_cols_from_config(
    train_df: pd.DataFrame,
    config: dict[str, Any],
) -> list[str]:
    """Select numeric feature columns to normalize for LEAD or Zenodo CPES configs.

    - LEAD schema: returns ``features.raw_features`` (cyclical ``sin/cos`` untouched).
    - Zenodo CPES schema (no ``raw_features``): returns all numeric measurement
      columns not in ``features.excluded_columns`` and not cyclical ``*_sin``/``*_cos``.
    """
    features_cfg = config.get("features", {})
    raw_features = features_cfg.get("raw_features")
    if raw_features:
        return list(raw_features)

    excluded = set(_DEFAULT_EXCLUDED_META_COLS) | set(features_cfg.get("excluded_columns", []))
    label_col = config.get("dataset", {}).get("label_col")
    if label_col:
        excluded.add(label_col)

    cols: list[str] = []
    for col in train_df.select_dtypes(include="number").columns:
        if col in excluded:
            continue
        if col.endswith(("_sin", "_cos")):
            continue
        cols.append(col)
    return cols


def normalize_from_config(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
    feature_cols: list[str] | None = None,
    scaler_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TimeSeriesScaler]:
    """Run ``normalize_fold`` using either LEAD or Zenodo CPES YAML configs.

    When ``normalization`` is omitted (e.g., Zenodo CPES config), defaults to
    train-only ``standard`` scaling with ``per_group=False`` and ``eps=1e-8``.
    """
    dataset_cfg = config.get("dataset", {})
    norm_cfg = config.get("normalization", {})

    if not norm_cfg.get("fit_on_train_only", True):
        raise ValueError(
            "normalization.fit_on_train_only must be True to prevent data leakage."
        )

    cols = (
        list(feature_cols)
        if feature_cols is not None
        else _resolve_normalization_cols_from_config(train_df, config)
    )
    if not cols:
        raise ValueError("No numeric feature columns provided or resolved from config.")

    return normalize_fold(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=cols,
        method=str(norm_cfg.get("scaler", "standard")),
        per_group=bool(norm_cfg.get("per_group", False)),
        group_by_col=dataset_cfg.get("group_by_col"),
        eps=float(norm_cfg.get("eps", 1e-8)),
        scaler_path=scaler_path,
    )

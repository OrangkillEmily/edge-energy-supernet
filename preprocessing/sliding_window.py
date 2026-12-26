"""Sliding-window tensor builder producing 3D arrays ``[Samples, Window, Features]``.

Supports both univariate grouped series (LEAD 1.0) and multivariate series (CPES / CPPS),
strictly respects entity/run boundaries and optional timestamp contiguity (preventing
fake stitched windows after dropping missing/anomalous timestamps), never zero-pads
incomplete windows, and stores pickle-free ``.npz`` archives compatible with
timezone-aware UTC timestamps (e.g., CPPS ``formatted_datetime``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_LABEL_STRATEGIES = ("last", "any", "majority")


@dataclass
class WindowedData:
    """Container for windowed 3D tensors and aligned metadata."""

    X: np.ndarray
    targets: np.ndarray | None
    y: np.ndarray | None
    timestamps: np.ndarray | None
    groups: np.ndarray | None
    feature_cols: list[str]
    target_cols: list[str]

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def window_size(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[2])


def _aggregate_labels(
    label_windows: np.ndarray,
    strategy: str,
) -> np.ndarray:
    """Reduce 2D label windows ``[N, W]`` to 1D window labels ``[N]``."""
    if strategy == "last":
        return label_windows[:, -1]
    if strategy == "any":
        return (np.any(label_windows != 0, axis=1)).astype(np.int64)
    if strategy == "majority":
        return (np.mean(label_windows != 0, axis=1) >= 0.5).astype(np.int64)
    raise ValueError(
        f"Unsupported label_strategy {strategy!r}; expected one of {SUPPORTED_LABEL_STRATEGIES}."
    )


def _to_pickle_free_timestamps(series: pd.Series) -> np.ndarray:
    """Convert a timestamp Series to a NumPy primitive array (no Python objects).

    Timezone-aware pandas datetimes (such as CPPS ``datetime64[ns, UTC]``) are
    normalized to UTC and converted to naive ``datetime64[ns]`` so ``np.load``
    works cleanly with ``allow_pickle=False``.
    """
    dtype = series.dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return series.to_numpy(dtype="datetime64[ns]")
    if pd.api.types.is_numeric_dtype(dtype):
        return series.to_numpy()
    parsed = pd.to_datetime(series, utc=True, errors="raise")
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def _split_contiguous_segments(
    df: pd.DataFrame,
    timestamp_col: str | None,
    max_time_gap: pd.Timedelta | float | int | None,
) -> list[pd.DataFrame]:
    """Break a sorted DataFrame into contiguous chunks wherever ``dt > max_time_gap``."""
    if max_time_gap is None or timestamp_col is None or timestamp_col not in df.columns or len(df) <= 1:
        return [df]

    ts = df[timestamp_col]
    if pd.api.types.is_datetime64_any_dtype(ts):
        gap_td = pd.to_timedelta(max_time_gap)
        diffs = ts.diff()
        break_mask = (diffs > gap_td).to_numpy(dtype=bool)
    elif pd.api.types.is_numeric_dtype(ts):
        gap_num = float(max_time_gap)
        diffs = ts.diff()
        break_mask = (diffs > gap_num).to_numpy(dtype=bool)
    else:
        parsed = pd.to_datetime(ts, utc=True, errors="raise")
        gap_td = pd.to_timedelta(max_time_gap)
        diffs = parsed.diff()
        break_mask = (diffs > gap_td).to_numpy(dtype=bool)

    break_idx = np.flatnonzero(break_mask)
    if len(break_idx) == 0:
        return [df]

    starts = np.concatenate(([0], break_idx))
    ends = np.concatenate((break_idx, [len(df)]))
    return [df.iloc[s:e] for s, e in zip(starts, ends)]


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


def resolve_feature_cols_from_config(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Resolve ordered input feature columns for LEAD or Zenodo CPES YAML configs.

    - LEAD schema: ``features.raw_features`` followed by generated cyclical/raw
      ``time_features`` present in ``df``.
    - Zenodo CPES schema (no ``raw_features``): numeric columns excluding
      ``features.excluded_columns`` and metadata/label fields, preserving
      ``engineered_time_features`` at the end when present.
    """
    features_cfg = config.get("features", {})
    raw_features = features_cfg.get("raw_features")
    if raw_features:
        cols: list[str] = list(raw_features)
        time_cfg = features_cfg.get("time_features", {})
        if time_cfg.get("enabled", False):
            components = list(time_cfg.get("components", []))
            if time_cfg.get("include_raw_components", False):
                for comp in components:
                    if comp in df.columns and comp not in cols:
                        cols.append(comp)
            if time_cfg.get("cyclical_encoding", True):
                for comp in components:
                    for suffix in ("_sin", "_cos"):
                        candidate = f"{comp}{suffix}"
                        if candidate in df.columns and candidate not in cols:
                            cols.append(candidate)
        return cols

    excluded = set(_DEFAULT_EXCLUDED_META_COLS) | set(features_cfg.get("excluded_columns", []))
    label_col = config.get("dataset", {}).get("label_col")
    if label_col:
        excluded.add(label_col)

    eng_time = list(features_cfg.get("engineered_time_features", []))
    eng_time_set = set(eng_time)
    cols = [
        col
        for col in df.select_dtypes(include="number").columns
        if col not in excluded and col not in eng_time_set
    ]
    for col in eng_time:
        if col in df.columns and col not in cols:
            cols.append(col)
    return cols


def _window_single_segment(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str] | None,
    label_col: str | None,
    timestamp_col: str | None,
    group_value: Any | None,
    window_size: int,
    stride: int,
    label_strategy: str,
    drop_incomplete: bool,
    drop_non_finite: bool,
    normal_only_windows: bool,
    normal_label: int | float,
    include_timestamps: bool,
    include_groups: bool,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    int,
    int,
]:
    """Slice one contiguous time-ordered segment into 3D windows."""
    n_rows = len(df)
    if n_rows < window_size:
        if drop_incomplete:
            return None, None, None, None, None, 0, 0
        raise ValueError(
            f"Segment length {n_rows} is shorter than window_size={window_size} "
            "and drop_incomplete=False."
        )

    feat_arr = df[feature_cols].to_numpy(dtype=np.float32, copy=False)
    # sliding_window_view over axis=0 gives [N - W + 1, F, W]; transpose -> [N - W + 1, W, F]
    x_win = sliding_window_view(feat_arr, window_shape=window_size, axis=0)
    x_win = np.transpose(x_win, (0, 2, 1))[::stride]

    tgt_win: np.ndarray | None = None
    if target_cols:
        tgt_arr = df[target_cols].to_numpy(dtype=np.float32, copy=False)
        tgt_view = sliding_window_view(tgt_arr, window_shape=window_size, axis=0)
        tgt_win = np.transpose(tgt_view, (0, 2, 1))[::stride]

    y_win: np.ndarray | None = None
    label_valid_mask: np.ndarray | None = None
    window_normal_mask: np.ndarray | None = None
    if label_col is not None and label_col in df.columns:
        lbl_series = df[label_col]
        if lbl_series.isna().any():
            if not drop_non_finite:
                raise ValueError(
                    f"label_col '{label_col}' contains NaN values and drop_non_finite=False."
                )
            lbl_float = lbl_series.to_numpy(dtype=np.float64, copy=False)
            lbl_view_f = sliding_window_view(lbl_float, window_shape=window_size, axis=0)[::stride]
            label_valid_mask = np.all(np.isfinite(lbl_view_f), axis=1)
            safe_lbl = np.where(np.isfinite(lbl_view_f), lbl_view_f, 0.0).astype(np.int64)
            y_win = _aggregate_labels(safe_lbl, strategy=label_strategy)
            if normal_only_windows:
                window_normal_mask = np.all(safe_lbl == normal_label, axis=1)
        else:
            lbl_arr = lbl_series.to_numpy(dtype=np.int64, copy=False)
            lbl_view = sliding_window_view(lbl_arr, window_shape=window_size, axis=0)[::stride]
            y_win = _aggregate_labels(lbl_view, strategy=label_strategy)
            if normal_only_windows:
                window_normal_mask = np.all(lbl_view == normal_label, axis=1)

    ts_win: np.ndarray | None = None
    if include_timestamps and timestamp_col is not None and timestamp_col in df.columns:
        ts_arr = _to_pickle_free_timestamps(df[timestamp_col])
        end_indices = np.arange(window_size - 1, n_rows, stride)
        ts_win = ts_arr[end_indices]

    valid = np.ones(len(x_win), dtype=bool)
    dropped_non_finite = 0
    if drop_non_finite:
        finite_mask = np.all(np.isfinite(x_win), axis=(1, 2))
        if tgt_win is not None:
            finite_mask &= np.all(np.isfinite(tgt_win), axis=(1, 2))
        if label_valid_mask is not None:
            finite_mask &= label_valid_mask
        dropped_non_finite = int((~finite_mask).sum())
        valid &= finite_mask

    dropped_anomalous = 0
    if normal_only_windows and window_normal_mask is not None:
        anom_drop_mask = valid & (~window_normal_mask)
        dropped_anomalous = int(anom_drop_mask.sum())
        valid &= window_normal_mask

    if not np.all(valid):
        x_win = x_win[valid]
        if tgt_win is not None:
            tgt_win = tgt_win[valid]
        if y_win is not None:
            y_win = y_win[valid]
        if ts_win is not None:
            ts_win = ts_win[valid]

    if len(x_win) == 0:
        return None, None, None, None, None, dropped_non_finite, dropped_anomalous

    grp_win: np.ndarray | None = None
    if include_groups and group_value is not None:
        grp_win = np.full(len(x_win), str(group_value), dtype=str)

    return (
        np.ascontiguousarray(x_win, dtype=np.float32),
        np.ascontiguousarray(tgt_win, dtype=np.float32) if tgt_win is not None else None,
        np.ascontiguousarray(y_win, dtype=np.int64) if y_win is not None else None,
        ts_win,
        grp_win,
        dropped_non_finite,
        dropped_anomalous,
    )


def _concat_or_single(parts: list[np.ndarray]) -> np.ndarray:
    """Return the single array directly without an extra copy when ``len(parts) == 1``."""
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def create_sliding_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
    stride: int = 1,
    target_cols: list[str] | None = None,
    label_col: str | None = "anomaly",
    timestamp_col: str | None = "timestamp",
    group_by_col: str | None = None,
    respect_group_boundary: bool = True,
    max_time_gap: pd.Timedelta | float | int | None = None,
    label_strategy: str = "last",
    drop_incomplete: bool = True,
    drop_non_finite: bool = True,
    normal_only_windows: bool = False,
    normal_label: int | float = 0,
    include_timestamps: bool = True,
    include_groups: bool = True,
    sort_by_time: bool = True,
) -> WindowedData:
    """Convert a tabular time-series DataFrame into 3D sliding-window tensors.

    Output ``X`` always has shape ``[Samples, Window, Features]`` (``float32``).

    Args:
        df: Input DataFrame (typically already normalized).
        feature_cols: Ordered list of input feature column names.
        window_size: Number of consecutive time steps per window.
        stride: Step size between consecutive windows.
        target_cols: Optional subset of columns to reconstruct (for AE loss).
            Defaults to ``feature_cols`` when ``None``.
        label_col: Optional binary label column. Ignored if ``None`` or absent.
        timestamp_col: Optional timestamp column (anchor = window end time).
        group_by_col: Optional group identifier column (e.g., ``building_id`` / ``run_id``).
        respect_group_boundary: Never create windows spanning across two groups.
        max_time_gap: Optional maximum allowed timestamp jump between consecutive
            rows (e.g., ``"1h"`` for LEAD 1.0 or ``"1600us"`` for CPPS). When
            exceeded, the segment is split so windows never bridge missing/dropped
            intervals.
        label_strategy: ``"last"`` (default, online Edge setting), ``"any"``, or ``"majority"``.
        drop_incomplete: Discard segments shorter than ``window_size`` and trailing partials.
        drop_non_finite: Drop any window containing ``NaN`` or ``inf`` (including NaN labels).
        normal_only_windows: If ``True`` and ``label_col`` is present, keep only windows
            where every time step equals ``normal_label``. Ideal when splitting with
            ``train_on_normal_only=False`` to preserve strict temporal continuity.
        normal_label: Label value representing normal operation (default ``0``).
        include_timestamps: Attach anchor timestamps (converted to pickle-free UTC ``datetime64[ns]``).
        include_groups: Attach group identifiers per window (as strings).
        sort_by_time: Stably sort rows chronologically before slicing windows.

    Returns:
        ``WindowedData`` containing contiguous 3D numpy arrays.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if label_strategy not in SUPPORTED_LABEL_STRATEGIES:
        raise ValueError(
            f"Unsupported label_strategy {label_strategy!r}; "
            f"expected one of {SUPPORTED_LABEL_STRATEGIES}."
        )
    if not feature_cols:
        raise ValueError("feature_cols must not be empty.")

    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing feature column(s): {missing_feats}")

    resolved_targets = list(target_cols) if target_cols is not None else list(feature_cols)
    missing_targets = [c for c in resolved_targets if c not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target column(s): {missing_targets}")

    if group_by_col is not None and group_by_col not in df.columns:
        raise ValueError(f"group_by_col '{group_by_col}' not found in DataFrame.")

    ordered = df
    if sort_by_time and timestamp_col is not None and timestamp_col in df.columns:
        sort_cols = (
            [group_by_col, timestamp_col]
            if group_by_col is not None and respect_group_boundary
            else [timestamp_col]
        )
        ordered = df.sort_values(sort_cols, kind="mergesort")

    xs: list[np.ndarray] = []
    tgts: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    tss: list[np.ndarray] = []
    grps: list[np.ndarray] = []
    total_dropped_non_finite = 0
    total_dropped_anomalous = 0
    skipped_short_segments = 0

    use_groups = group_by_col is not None and respect_group_boundary
    if ordered.empty:
        return WindowedData(
            X=np.empty((0, window_size, len(feature_cols)), dtype=np.float32),
            targets=np.empty((0, window_size, len(resolved_targets)), dtype=np.float32),
            y=(
                np.empty((0,), dtype=np.int64)
                if label_col is not None and label_col in ordered.columns
                else None
            ),
            timestamps=(
                np.empty((0,), dtype="datetime64[ns]")
                if include_timestamps and timestamp_col is not None and timestamp_col in ordered.columns
                else None
            ),
            groups=np.empty((0,), dtype=str) if (include_groups and use_groups) else None,
            feature_cols=list(feature_cols),
            target_cols=resolved_targets,
        )

    group_iter: list[tuple[Any | None, pd.DataFrame]]
    if use_groups:
        group_iter = [
            (k, g) for k, g in ordered.groupby(group_by_col, sort=False, observed=True)
        ]
    else:
        group_iter = [(None, ordered)]

    for group_key, group_df in group_iter:
        segments = _split_contiguous_segments(
            group_df, timestamp_col=timestamp_col, max_time_gap=max_time_gap
        )
        for seg_df in segments:
            if len(seg_df) < window_size and drop_incomplete:
                skipped_short_segments += 1
                continue
            xw, tw, yw, tsw, gw, d_nf, d_an = _window_single_segment(
                df=seg_df,
                feature_cols=feature_cols,
                target_cols=resolved_targets,
                label_col=label_col,
                timestamp_col=timestamp_col,
                group_value=group_key,
                window_size=window_size,
                stride=stride,
                label_strategy=label_strategy,
                drop_incomplete=drop_incomplete,
                drop_non_finite=drop_non_finite,
                normal_only_windows=normal_only_windows,
                normal_label=normal_label,
                include_timestamps=include_timestamps,
                include_groups=include_groups,
            )
            total_dropped_non_finite += d_nf
            total_dropped_anomalous += d_an
            if xw is not None:
                xs.append(xw)
                if tw is not None:
                    tgts.append(tw)
                if yw is not None:
                    ys.append(yw)
                if tsw is not None:
                    tss.append(tsw)
                if gw is not None:
                    grps.append(gw)

    if xs:
        X_all = _concat_or_single(xs)
        targets_all = _concat_or_single(tgts) if tgts else None
        y_all = _concat_or_single(ys) if ys else None
        ts_all = _concat_or_single(tss) if tss else None
        grp_all = _concat_or_single(grps) if grps else None
    else:
        X_all = np.empty((0, window_size, len(feature_cols)), dtype=np.float32)
        targets_all = np.empty((0, window_size, len(resolved_targets)), dtype=np.float32)
        y_all = (
            np.empty((0,), dtype=np.int64)
            if label_col is not None and label_col in ordered.columns
            else None
        )
        ts_all = (
            np.empty((0,), dtype="datetime64[ns]")
            if include_timestamps and timestamp_col is not None and timestamp_col in ordered.columns
            else None
        )
        grp_all = np.empty((0,), dtype=str) if (include_groups and use_groups) else None

    logger.info(
        "Created windows | X=%s | dropped_non_finite=%d | dropped_anomalous=%d | skipped_short_segments=%d",
        tuple(X_all.shape),
        total_dropped_non_finite,
        total_dropped_anomalous,
        skipped_short_segments,
    )

    return WindowedData(
        X=X_all,
        targets=targets_all,
        y=y_all,
        timestamps=ts_all,
        groups=grp_all,
        feature_cols=list(feature_cols),
        target_cols=resolved_targets,
    )


def window_fold_from_config(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
    feature_cols: list[str] | None = None,
    target_cols: list[str] | None = None,
    window_size_override: int | None = None,
    max_time_gap: pd.Timedelta | float | int | None = None,
    normal_only_train_windows: bool = False,
) -> tuple[WindowedData, WindowedData, WindowedData]:
    """Create ``(train, val, test)`` 3D sliding windows for LEAD or Zenodo CPES configs.

    - When ``feature_cols`` is omitted, resolves raw + engineered time features
      automatically for both config schemas.
    - When ``windowing.fixed_window_size`` is ``null`` (e.g., Zenodo CPES irregular
      event streams), ``window_size_override`` must be passed explicitly so the
      module never invents a window duration silently.
    - When ``features.target_features`` only names the binary ``label_col``
      (Zenodo CPES), reconstruction targets default to ``feature_cols``.
    """
    dataset_cfg = config.get("dataset", {})
    features_cfg = config.get("features", {})
    win_cfg = config.get("windowing", {})

    raw_win_size = window_size_override
    if raw_win_size is None:
        raw_win_size = win_cfg.get("window_size", win_cfg.get("fixed_window_size"))
    if raw_win_size is None:
        raise ValueError(
            "Config defines no fixed window size (windowing.fixed_window_size is null); "
            "pass window_size_override explicitly when building 3D tensors for event-driven data."
        )
    window_size = int(raw_win_size)

    label_col = dataset_cfg.get("label_col")
    f_cols = (
        list(feature_cols)
        if feature_cols is not None
        else resolve_feature_cols_from_config(train_df if not train_df.empty else val_df, config)
    )
    if target_cols is not None:
        t_cols = list(target_cols)
    else:
        cfg_targets = list(features_cfg.get("target_features", f_cols))
        if label_col and cfg_targets == [label_col]:
            logger.warning(
                "features.target_features=%r matches label_col; using input feature_cols (%d cols) as Autoencoder reconstruction targets.",
                cfg_targets,
                len(f_cols),
            )
            t_cols = list(f_cols)
        else:
            t_cols = cfg_targets

    ts_col = "timestamp" if ("timestamp" in train_df.columns or "timestamp" in val_df.columns) else dataset_cfg.get("timestamp_col", "timestamp")

    common = dict(
        feature_cols=f_cols,
        target_cols=t_cols,
        window_size=window_size,
        label_col=label_col,
        timestamp_col=ts_col,
        group_by_col=dataset_cfg.get("group_by_col"),
        respect_group_boundary=bool(win_cfg.get("respect_group_boundary", True)),
        max_time_gap=max_time_gap,
        label_strategy=str(win_cfg.get("label_strategy", "last")),
        drop_incomplete=bool(win_cfg.get("drop_incomplete", True)),
        sort_by_time=bool(dataset_cfg.get("sort_by_time", True)),
    )

    stride_train = int(win_cfg.get("stride_train", 1))
    stride_eval = int(win_cfg.get("stride_eval", 1))

    train_win = create_sliding_windows(
        train_df,
        stride=stride_train,
        normal_only_windows=normal_only_train_windows,
        **common,
    )
    val_win = create_sliding_windows(val_df, stride=stride_eval, **common)
    test_win = create_sliding_windows(test_df, stride=stride_eval, **common)
    return train_win, val_win, test_win


def save_windows_npz(path: str | Path, data: WindowedData) -> Path:
    """Save a ``WindowedData`` bundle to a compressed, pickle-free ``.npz`` archive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "X": data.X,
        "feature_cols": np.asarray(data.feature_cols, dtype=str),
        "target_cols": np.asarray(data.target_cols, dtype=str),
    }
    if data.targets is not None:
        payload["targets"] = data.targets
    if data.y is not None:
        payload["y"] = data.y
    if data.timestamps is not None:
        payload["timestamps"] = data.timestamps
    if data.groups is not None:
        payload["groups"] = data.groups.astype(str)

    np.savez_compressed(target, **payload)
    logger.info("Saved windows archive %s (X=%s)", target, tuple(data.X.shape))
    return target


def load_windows_npz(path: str | Path) -> WindowedData:
    """Load a ``WindowedData`` bundle saved by ``save_windows_npz`` (``allow_pickle=False``)."""
    target = Path(path)
    with np.load(target, allow_pickle=False) as archive:
        return WindowedData(
            X=archive["X"],
            targets=archive["targets"] if "targets" in archive else None,
            y=archive["y"] if "y" in archive else None,
            timestamps=archive["timestamps"] if "timestamps" in archive else None,
            groups=archive["groups"] if "groups" in archive else None,
            feature_cols=archive["feature_cols"].tolist(),
            target_cols=archive["target_cols"].tolist(),
        )

"""Unit and integration tests for preprocessing core modules (W1.08 & W2.07).

Covers:
- preprocessing/split_data.py (Expanding Window CV, gap purging, normal-only train)
- preprocessing/normalization.py (train-only fit, robust/standard, per-group, eps)
- preprocessing/sliding_window.py (3D tensors [Samples, Window, Features], group boundaries)
- End-to-end split -> normalize -> window pipeline against real YAML configs
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from preprocessing.normalization import (
    TimeSeriesScaler,
    normalize_fold,
    normalize_from_config,
)
from preprocessing.sliding_window import (
    create_sliding_windows,
    load_windows_npz,
    resolve_feature_cols_from_config,
    save_windows_npz,
    window_fold_from_config,
)
from preprocessing.split_data import (
    compute_expanding_window_boundaries,
    split_cpes_frame,
    split_from_config,
    split_time_series,
    temporal_cutoffs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_lead_like_df(
    n_buildings: int = 3,
    hours_per_building: int = 600,
    seed: int = 42,
    include_short_building: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for b_idx in range(n_buildings):
        ts = pd.date_range("2016-01-01", periods=hours_per_building, freq="1h")
        base = 50.0 * (b_idx + 1)
        reading = base + rng.normal(0.0, 5.0 * (b_idx + 1), size=hours_per_building)
        reading = np.clip(reading, 0.0, None)
        anomaly = np.zeros(hours_per_building, dtype=np.int64)
        # Inject anomalies across timeline (train, val, and test regions)
        anomaly[rng.choice(hours_per_building, size=max(10, hours_per_building // 20), replace=False)] = 1
        hour = ts.hour.to_numpy()
        dow = ts.dayofweek.to_numpy()
        frames.append(
            pd.DataFrame(
                {
                    "building_id": b_idx + 1,
                    "timestamp": ts,
                    "meter_reading": reading,
                    "hour_sin": np.sin(2 * np.pi * hour / 24.0),
                    "hour_cos": np.cos(2 * np.pi * hour / 24.0),
                    "dow_sin": np.sin(2 * np.pi * dow / 7.0),
                    "dow_cos": np.cos(2 * np.pi * dow / 7.0),
                    "anomaly": anomaly,
                }
            )
        )
    if include_short_building:
        ts_short = pd.date_range("2016-01-01", periods=40, freq="1h")
        frames.append(
            pd.DataFrame(
                {
                    "building_id": 999,
                    "timestamp": ts_short,
                    "meter_reading": np.full(40, 10.0),
                    "hour_sin": 0.0,
                    "hour_cos": 1.0,
                    "dow_sin": 0.0,
                    "dow_cos": 1.0,
                    "anomaly": 0,
                }
            )
        )
    # Shuffle rows intentionally to confirm splitter sorts chronologically
    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _make_multivariate_df(
    n_rows: int = 800,
    seed: int = 7,
    feature_cols: list[str] | None = None,
    with_labels: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = feature_cols or [
        "voltage_v",
        "current_a",
        "active_power_kw",
        "reactive_power_kvar",
        "power_factor",
        "frequency_hz",
        "bus_temperature_c",
    ]
    ts = pd.date_range("2024-06-21", periods=n_rows, freq="1min")
    data: dict[str, object] = {"timestamp": ts}
    for i, col in enumerate(cols):
        data[col] = rng.normal(loc=10.0 * (i + 1), scale=1.0 + i * 0.5, size=n_rows)
    if with_labels:
        lbl = np.zeros(n_rows, dtype=np.int64)
        lbl[rng.choice(n_rows, size=max(10, n_rows // 15), replace=False)] = 1
        data["anomaly"] = lbl
    return pd.DataFrame(data)


class TestSplitData(unittest.TestCase):
    def test_boundaries_ordering_and_gap(self) -> None:
        n_samples = 8784
        gap = 48
        bounds = compute_expanding_window_boundaries(
            n_samples=n_samples,
            n_folds=3,
            min_train_ratio=0.40,
            val_ratio=0.15,
            test_ratio=0.15,
            gap=gap,
        )
        self.assertEqual(len(bounds), 3)
        prev_train_end = -1
        for b in bounds:
            self.assertGreater(b["train_end"], prev_train_end)
            self.assertEqual(b["val_start"] - b["train_end"], gap)
            self.assertEqual(b["test_start"] - b["val_end"], gap)
            self.assertLessEqual(b["test_end"], n_samples)
            prev_train_end = b["train_end"]

    def test_three_folds_less_overlap_than_five_folds(self) -> None:
        n_samples = 8784
        b3 = compute_expanding_window_boundaries(n_samples, n_folds=3, gap=48)
        b5 = compute_expanding_window_boundaries(n_samples, n_folds=5, gap=48)
        step3 = b3[1]["train_end"] - b3[0]["train_end"]
        step5 = b5[1]["train_end"] - b5[0]["train_end"]
        val_size = b3[0]["val_end"] - b3[0]["val_start"]
        self.assertGreater(step3, step5)
        # 3-fold step is close to val_size (~15% timeline), yielding minimal overlap
        self.assertLess(abs(step3 - val_size), 100)

    def test_shuffle_forbidden(self) -> None:
        df = _make_multivariate_df(n_rows=400)
        with self.assertRaises(ValueError):
            split_time_series(df, shuffle=True)

    def test_grouped_split_preserves_order_and_filters_train_normal(self) -> None:
        df = _make_lead_like_df(n_buildings=2, hours_per_building=600, include_short_building=True)
        gap = 48
        folds = split_time_series(
            df,
            timestamp_col="timestamp",
            label_col="anomaly",
            group_by_col="building_id",
            n_folds=3,
            gap=gap,
            split_within_group=True,
            train_on_normal_only=True,
        )
        self.assertEqual(len(folds), 3)
        for fold in folds:
            self.assertEqual(fold.summary["skipped_groups_count"], 1)
            # Training set must contain strictly normal rows
            self.assertTrue((fold.train["anomaly"] == 0).all())
            self.assertGreater(fold.summary["train_anomalies_dropped"], 0)
            # Short building 999 must not appear in splits
            self.assertNotIn(999, set(fold.train["building_id"]))
            # Per-building strict chronological ordering and gap >= 48 hours
            for bid in (1, 2):
                tr_ts = fold.train.loc[fold.train["building_id"] == bid, "timestamp"]
                va_ts = fold.val.loc[fold.val["building_id"] == bid, "timestamp"]
                te_ts = fold.test.loc[fold.test["building_id"] == bid, "timestamp"]
                self.assertTrue(tr_ts.is_monotonic_increasing)
                self.assertTrue(va_ts.is_monotonic_increasing)
                self.assertTrue(te_ts.is_monotonic_increasing)
                self.assertGreater(va_ts.min() - tr_ts.max(), pd.Timedelta(hours=gap))
                self.assertGreater(te_ts.min() - va_ts.max(), pd.Timedelta(hours=gap))

    def test_cpps_style_categorical_group_and_missing_label(self) -> None:
        rng = np.random.default_rng(1)
        frames = []
        for run in ("run_1", "run_2"):
            ts = pd.date_range("2024-06-21", periods=500, freq="1600us", tz="UTC")
            frames.append(
                pd.DataFrame(
                    {
                        "formatted_datetime": ts,
                        "run_id": run,
                        "I1_a": rng.normal(0.0, 0.3, size=500),
                        "V1_a": rng.normal(0.0, 198.0, size=500),
                    }
                )
            )
        df = pd.concat(frames, ignore_index=True)
        df["run_id"] = df["run_id"].astype("category")

        folds = split_time_series(
            df,
            timestamp_col="formatted_datetime",
            label_col=None,
            group_by_col="run_id",
            n_folds=3,
            gap=20,
            split_within_group=True,
            train_on_normal_only=True,
        )
        self.assertEqual(len(folds), 3)
        self.assertEqual(folds[0].summary["train_anomalies_dropped"], 0)
        self.assertGreater(len(folds[2].train), len(folds[0].train))


class TestNormalization(unittest.TestCase):
    def test_fit_on_train_only_prevents_leakage(self) -> None:
        train_df = _make_multivariate_df(n_rows=200, seed=1)
        val_df = _make_multivariate_df(n_rows=100, seed=2)
        test_df = _make_multivariate_df(n_rows=100, seed=3)
        cols = ["voltage_v", "current_a"]

        # Inject extreme spike into val and test
        val_spiked = val_df.copy()
        test_spiked = test_df.copy()
        val_spiked["voltage_v"] = 1e6
        test_spiked["current_a"] = -1e6

        tr_clean, _, _, scaler_clean = normalize_fold(
            train_df, val_df, test_df, cols, method="standard"
        )
        tr_spike, va_spike, te_spike, scaler_spike = normalize_fold(
            train_df, val_spiked, test_spiked, cols, method="standard"
        )
        np.testing.assert_allclose(
            scaler_clean.global_stats_[0], scaler_spike.global_stats_[0]
        )
        np.testing.assert_allclose(
            tr_clean[cols].to_numpy(), tr_spike[cols].to_numpy()
        )
        self.assertGreater(va_spike["voltage_v"].abs().max(), 1e3)
        self.assertLess(te_spike["current_a"].min(), -1e3)

    def test_per_group_robust_and_unseen_group_fallback(self) -> None:
        df = _make_lead_like_df(n_buildings=2, hours_per_building=200)
        train_df = df[df["building_id"].isin([1, 2])].copy()
        unseen_df = pd.DataFrame(
            {
                "building_id": [999, 999],
                "meter_reading": [100.0, 120.0],
            }
        )
        scaler = TimeSeriesScaler(method="robust", per_group=True, group_by_col="building_id")
        tr_norm = scaler.fit_transform(train_df, ["meter_reading"])
        unseen_norm = scaler.transform(unseen_df)
        self.assertTrue(np.isfinite(tr_norm["meter_reading"]).all())
        self.assertTrue(np.isfinite(unseen_norm["meter_reading"]).all())

        # Inverse transform round-trip
        recovered = scaler.inverse_transform(tr_norm)
        np.testing.assert_allclose(
            recovered["meter_reading"].to_numpy(),
            train_df["meter_reading"].to_numpy(),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_constant_column_uses_safe_scale(self) -> None:
        df = pd.DataFrame({"const_col": [5.0] * 50, "var_col": np.linspace(0, 10, 50)})
        for method in ("robust", "standard"):
            scaler = TimeSeriesScaler(method=method, eps=1e-8)
            norm = scaler.fit_transform(df, ["const_col", "var_col"])
            self.assertTrue(np.isfinite(norm["const_col"]).all())
            np.testing.assert_allclose(norm["const_col"].to_numpy(), 0.0)

    def test_save_and_load_pickle(self) -> None:
        df = _make_multivariate_df(n_rows=100)
        scaler = TimeSeriesScaler(method="standard").fit(df, ["voltage_v", "current_a"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scaler.pkl"
            scaler.save(path)
            loaded = TimeSeriesScaler.load(path)
            np.testing.assert_allclose(
                scaler.transform(df)[["voltage_v", "current_a"]].to_numpy(),
                loaded.transform(df)[["voltage_v", "current_a"]].to_numpy(),
            )

    def test_all_nan_column_raises(self) -> None:
        df = pd.DataFrame({"x": [np.nan] * 10})
        with self.assertRaises(ValueError):
            TimeSeriesScaler(method="standard").fit(df, ["x"])


class TestSlidingWindow(unittest.TestCase):
    def test_shape_group_boundary_and_label_strategies(self) -> None:
        df = pd.DataFrame(
            {
                "building_id": [1] * 6 + [2] * 6 + [3] * 3,  # group 3 too short for W=4
                "timestamp": list(pd.date_range("2026-01-01", periods=6, freq="1h"))
                + list(pd.date_range("2026-01-01", periods=6, freq="1h"))
                + list(pd.date_range("2026-01-01", periods=3, freq="1h")),
                "f1": [1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105, 999, 999, 999],
                "f2": np.arange(15, dtype=np.float32),
                "anomaly": [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
            }
        )
        # Expected windows per valid group with W=4, stride=1: 6 - 4 + 1 = 3 -> total 6
        win_last = create_sliding_windows(
            df,
            feature_cols=["f1", "f2"],
            target_cols=["f1"],
            window_size=4,
            stride=1,
            group_by_col="building_id",
            respect_group_boundary=True,
            label_strategy="last",
        )
        self.assertEqual(win_last.X.shape, (6, 4, 2))
        self.assertEqual(win_last.targets.shape, (6, 4, 1))
        self.assertEqual(win_last.X.dtype, np.float32)
        self.assertEqual(win_last.y.tolist(), [1, 0, 0, 1, 0, 0])
        # Verify no window crosses building 1 (<=6) and building 2 (>=100)
        for sample in win_last.X[:, :, 0]:
            self.assertTrue(np.all(sample < 10) or np.all(sample >= 100))

        win_any = create_sliding_windows(
            df,
            feature_cols=["f1", "f2"],
            window_size=4,
            stride=1,
            group_by_col="building_id",
            label_strategy="any",
        )
        self.assertEqual(win_any.y.tolist(), [1, 1, 1, 1, 1, 1])

        win_maj = create_sliding_windows(
            df,
            feature_cols=["f1", "f2"],
            window_size=4,
            stride=1,
            group_by_col="building_id",
            label_strategy="majority",
        )
        self.assertEqual(win_maj.y.tolist(), [0, 0, 0, 1, 1, 1])

    def test_drops_windows_with_nan_and_saves_npz(self) -> None:
        df = _make_multivariate_df(n_rows=20, feature_cols=["a", "b"], with_labels=False)
        df.loc[5, "a"] = np.nan
        win = create_sliding_windows(
            df,
            feature_cols=["a", "b"],
            window_size=4,
            stride=1,
            label_col=None,
            drop_non_finite=True,
        )
        # Rows with window covering index 5 are dropped (indices 2..5 -> 4 windows dropped)
        self.assertEqual(win.X.shape, (13, 4, 2))
        self.assertIsNone(win.y)
        self.assertTrue(np.all(np.isfinite(win.X)))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold_1_train.npz"
            save_windows_npz(path, win)
            loaded = load_windows_npz(path)
            np.testing.assert_array_equal(win.X, loaded.X)
            np.testing.assert_array_equal(win.targets, loaded.targets)
            self.assertEqual(win.feature_cols, loaded.feature_cols)


class TestEndToEndConfigs(unittest.TestCase):
    def test_lead_config_end_to_end(self) -> None:
        with (REPO_ROOT / "configs" / "data_lead_config.yaml").open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        df = _make_lead_like_df(n_buildings=2, hours_per_building=1000)
        folds = split_from_config(df, cfg, n_folds_override=3)
        self.assertEqual(len(folds), 3)

        feat_cols = ["meter_reading", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
        for fold in folds:
            tr_n, va_n, te_n, _ = normalize_from_config(fold.train, fold.val, fold.test, cfg)
            tr_w, va_w, te_w = window_fold_from_config(
                tr_n, va_n, te_n, cfg, feature_cols=feat_cols, target_cols=["meter_reading"]
            )
            for w in (tr_w, va_w, te_w):
                self.assertEqual(w.X.ndim, 3)
                self.assertEqual(w.X.shape[1], cfg["windowing"]["window_size"])
                self.assertEqual(w.X.shape[2], len(feat_cols))
                self.assertEqual(w.targets.shape[2], 1)
                self.assertTrue(np.all(np.isfinite(w.X)))
                self.assertFalse(np.isnan(w.X).any())

    def test_cpes_config_end_to_end(self) -> None:
        with (REPO_ROOT / "configs" / "data_cpes_config.yaml").open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        raw_feats = list(cfg["features"]["raw_features"])
        df = _make_multivariate_df(n_rows=1200, feature_cols=raw_feats, with_labels=True)
        # Verify default n_folds=5 in config also runs cleanly
        folds = split_from_config(df, cfg)
        self.assertEqual(len(folds), cfg["splitting"]["n_folds"])

        tr_n, va_n, te_n, _ = normalize_from_config(folds[0].train, folds[0].val, folds[0].test, cfg)
        tr_w, va_w, te_w = window_fold_from_config(tr_n, va_n, te_n, cfg)
        for w in (tr_w, va_w, te_w):
            self.assertEqual(w.X.ndim, 3)
            self.assertEqual(w.X.shape[1], cfg["windowing"]["window_size"])
            self.assertEqual(w.X.shape[2], len(raw_feats))
            self.assertTrue(np.all(np.isfinite(w.X)))
            self.assertFalse(np.isnan(w.X).any())

    def test_duplicate_index_per_group_transform_and_inverse(self) -> None:
        df = pd.DataFrame(
            {
                "building_id": [1, 1, 2, 2, 1, 2],
                "meter_reading": [10.0, 20.0, 100.0, 200.0, 30.0, 300.0],
            },
            index=[0, 0, 1, 1, 0, 1],  # intentionally duplicated index labels
        )
        scaler = TimeSeriesScaler(method="robust", per_group=True, group_by_col="building_id")
        norm = scaler.fit_transform(df, ["meter_reading"])
        recovered = scaler.inverse_transform(norm)
        np.testing.assert_allclose(
            recovered["meter_reading"].to_numpy(),
            df["meter_reading"].to_numpy(),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_max_time_gap_prevents_stitched_windows(self) -> None:
        ts_part1 = pd.date_range("2016-01-01 00:00", periods=5, freq="1h")
        ts_part2 = pd.date_range("2016-01-01 08:00", periods=5, freq="1h")  # 4h jump
        df = pd.DataFrame(
            {
                "timestamp": ts_part1.append(ts_part2),
                "x": np.arange(10, dtype=np.float32),
                "anomaly": 0,
            }
        )
        # Without max_time_gap: 10 - 4 + 1 = 7 windows (includes fake bridged windows)
        w_bridged = create_sliding_windows(df, feature_cols=["x"], window_size=4, stride=1)
        self.assertEqual(w_bridged.X.shape[0], 7)
        # With max_time_gap="1h": each 5-row contiguous chunk yields 2 windows -> total 4
        w_contig = create_sliding_windows(
            df, feature_cols=["x"], window_size=4, stride=1, max_time_gap="1h"
        )
        self.assertEqual(w_contig.X.shape[0], 4)
        for sample in w_contig.X[:, :, 0]:
            self.assertTrue(np.all(sample < 5) or np.all(sample >= 5))

    def test_normal_only_windows_after_contiguous_split(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2016-01-01", periods=10, freq="1h"),
                "x": np.arange(10, dtype=np.float32),
                "anomaly": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            }
        )
        w = create_sliding_windows(
            df,
            feature_cols=["x"],
            window_size=4,
            stride=1,
            normal_only_windows=True,
            max_time_gap="1h",
        )
        # Total 7 windows; index 4 appears in windows starting at 1,2,3,4 -> 4 dropped -> 3 remain
        self.assertEqual(w.X.shape[0], 3)
        self.assertTrue((w.y == 0).all())

    def test_nan_label_dropped_cleanly(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2016-01-01", periods=10, freq="1h"),
                "x": np.arange(10, dtype=np.float32),
                "anomaly": [0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        w = create_sliding_windows(
            df,
            feature_cols=["x"],
            window_size=4,
            stride=1,
            drop_non_finite=True,
        )
        # Windows containing index 2 (starts 0, 1, 2) dropped -> 7 - 3 = 4 remain
        self.assertEqual(w.X.shape[0], 4)
        self.assertTrue(np.all(np.isfinite(w.X)))
        with self.assertRaises(ValueError):
            create_sliding_windows(
                df,
                feature_cols=["x"],
                window_size=4,
                stride=1,
                drop_non_finite=False,
            )

    def test_auto_resolve_time_features_matches_supernet_config(self) -> None:
        with (REPO_ROOT / "configs" / "data_lead_config.yaml").open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        df = _make_lead_like_df(n_buildings=1, hours_per_building=600)
        # Add month_sin / month_cos to match all 3 components in data_lead_config.yaml (hour, day_of_week, month)
        month = df["timestamp"].dt.month.to_numpy()
        df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        df["day_of_week_sin"] = df["dow_sin"]
        df["day_of_week_cos"] = df["dow_cos"]

        cols = resolve_feature_cols_from_config(df, cfg)
        self.assertEqual(len(cols), 7)  # 1 raw + 6 cyclical time features = 7 in_channels
        folds = split_from_config(df, cfg, n_folds_override=3, train_on_normal_only_override=False)
        tr_n, va_n, te_n, _ = normalize_from_config(folds[0].train, folds[0].val, folds[0].test, cfg)
        tr_w, va_w, te_w = window_fold_from_config(
            tr_n, va_n, te_n, cfg, max_time_gap="1h", normal_only_train_windows=True
        )
        self.assertEqual(tr_w.X.shape[2], 7)
        self.assertEqual(tr_w.targets.shape[2], 1)
        self.assertTrue((tr_w.y == 0).all())
        self.assertTrue(np.all(np.isfinite(va_w.X)))
        self.assertTrue(np.all(np.isfinite(te_w.X)))

    def test_cpps_utc_timestamps_and_npz_no_pickle(self) -> None:
        rng = np.random.default_rng(123)
        analog = ["I1_a", "I1_b", "I1_c", "V1_a", "V1_b", "V1_c"]
        status = ["FLT_input", "CB1_state", "ied_trip_signal", "vied_trip_signal"]
        frames = []
        for run in ("scenarioA/run_1", "scenarioA/run_2"):
            n = 500
            ts = pd.date_range("2024-06-21 13:17:44", periods=n, freq="1600us", tz="UTC")
            data: dict[str, object] = {
                "formatted_datetime": ts,
                "run_id": run,
            }
            for ch in analog:
                data[ch] = rng.normal(0.0, 1.0, size=n)
            for st in status:
                data[st] = rng.integers(0, 2, size=n)
            frames.append(pd.DataFrame(data))
        df = pd.concat(frames, ignore_index=True)
        df["run_id"] = df["run_id"].astype("category")

        folds = split_time_series(
            df,
            timestamp_col="formatted_datetime",
            label_col=None,
            group_by_col="run_id",
            n_folds=3,
            gap=60,
            split_within_group=True,
        )
        tr_n, va_n, te_n, _ = normalize_fold(
            folds[0].train, folds[0].val, folds[0].test, analog, method="standard"
        )
        win = create_sliding_windows(
            te_n,
            feature_cols=analog + status,
            target_cols=analog,
            window_size=60,
            stride=1,
            label_col=None,
            timestamp_col="formatted_datetime",
            group_by_col="run_id",
            max_time_gap="1600us",
        )
        self.assertEqual(win.X.shape[1:], (60, 10))
        self.assertEqual(win.targets.shape[1:], (60, 6))
        self.assertIsNone(win.y)
        self.assertEqual(win.timestamps.dtype, np.dtype("datetime64[ns]"))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cpps_test.npz"
            save_windows_npz(p, win)
            loaded = load_windows_npz(p)
            np.testing.assert_array_equal(win.X, loaded.X)
            np.testing.assert_array_equal(win.timestamps, loaded.timestamps)
            np.testing.assert_array_equal(win.groups, loaded.groups)

    def test_realistic_lead_full_year_scale(self) -> None:
        with (REPO_ROOT / "configs" / "data_lead_config.yaml").open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        # 2 full leap-year buildings (8,784 hours each)
        df = _make_lead_like_df(n_buildings=2, hours_per_building=8784, seed=99)
        folds = split_from_config(df, cfg, n_folds_override=3, train_on_normal_only_override=False)
        self.assertEqual(len(folds), 3)
        for fold in folds:
            tr_n, va_n, te_n, _ = normalize_from_config(fold.train, fold.val, fold.test, cfg)
            tr_w, va_w, te_w = window_fold_from_config(
                tr_n,
                va_n,
                te_n,
                cfg,
                feature_cols=["meter_reading", "hour_sin", "hour_cos"],
                target_cols=["meter_reading"],
                max_time_gap="1h",
                normal_only_train_windows=True,
            )
            self.assertGreater(tr_w.n_samples, 0)
            self.assertTrue(np.all(np.isfinite(tr_w.X)))
            self.assertTrue((tr_w.y == 0).all())
            # Strict per-building timestamp separation between train/val/test
            for bid in ("1", "2"):
                tr_max = tr_w.timestamps[tr_w.groups == bid].max()
                va_min = va_w.timestamps[va_w.groups == bid].min()
                va_max = va_w.timestamps[va_w.groups == bid].max()
                te_min = te_w.timestamps[te_w.groups == bid].min()
                self.assertGreater(va_min - tr_max, np.timedelta64(48, "h"))
                self.assertGreater(te_min - va_max, np.timedelta64(48, "h"))

    def test_cpes_temporal_cutoffs_and_split_cpes_frame_contract(self) -> None:
        ts = pd.date_range("2019-04-05", periods=10, freq="1h", tz="UTC")
        # Duplicate timestamp right across boundary to verify equal timestamps stay together
        ts_dup = ts.insert(7, ts[6])
        frame = pd.DataFrame(
            {
                "timestamp": ts_dup,
                "value": np.arange(len(ts_dup), dtype=np.float64),
                "anomaly": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0],
            }
        )
        tr_cut, va_cut = temporal_cutoffs(
            ts_dup.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]"),
            train_ratio=0.70,
            validation_ratio=0.15,
        )
        parts = split_cpes_frame(frame, tr_cut, va_cut)
        self.assertEqual(
            set(parts.keys()),
            {"train", "train_excluded_anomalies", "valid", "test"},
        )
        self.assertTrue(parts["train"]["anomaly"].eq(0).all())
        self.assertTrue(parts["train_excluded_anomalies"]["anomaly"].eq(1).all())
        self.assertLessEqual(parts["train"]["timestamp"].max(), tr_cut)
        self.assertLessEqual(parts["train_excluded_anomalies"]["timestamp"].max(), tr_cut)
        self.assertGreater(parts["valid"]["timestamp"].min(), tr_cut)
        self.assertGreater(parts["test"]["timestamp"].min(), va_cut)

        # Unlabeled topology file case (all-NaN anomaly)
        unlabeled = frame.copy()
        unlabeled["anomaly"] = np.nan
        unlabeled_parts = split_cpes_frame(unlabeled, tr_cut, va_cut)
        self.assertEqual(set(unlabeled_parts.keys()), {"train", "valid", "test"})
        self.assertTrue(unlabeled_parts["test"]["anomaly"].isna().all())

    def test_zenodo_cpes_config_from_origin_main_end_to_end(self) -> None:
        raw_yaml = subprocess.check_output(
            ["git", "show", "origin/main:configs/data_cpes_config.yaml"],
            cwd=REPO_ROOT,
            text=True,
        )
        cfg = yaml.safe_load(raw_yaml)
        self.assertEqual(cfg["splitting"]["method"], "global_chronological")

        rng = np.random.default_rng(7934270)
        n = 300
        ts = pd.date_range("2019-04-05", periods=n, freq="5min", tz="UTC")
        df = pd.DataFrame(
            {
                "date": ts.astype("int64") // 10**9,
                "timestamp": ts,
                "agent": 1,
                "msg_type": 5,
                "id": [f"evt-{i}" for i in range(n)],
                "msg_size": rng.normal(78.0, 5.0, size=n),
                "power_flow": rng.normal(120.0, 20.0, size=n),
                "elapsed_seconds": np.arange(n, dtype=np.float64) * 300.0,
                "hour_sin": np.sin(2 * np.pi * ts.hour / 24.0),
                "hour_cos": np.cos(2 * np.pi * ts.hour / 24.0),
                "day_of_week_sin": np.sin(2 * np.pi * ts.dayofweek / 7.0),
                "day_of_week_cos": np.cos(2 * np.pi * ts.dayofweek / 7.0),
                "anomaly": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
                "anomaly_raw": 1,
                "source_category": "normal",
                "source_file": "Normal data/data_0.csv",
            }
        )

        folds = split_from_config(df, cfg)
        self.assertEqual(len(folds), 1)
        fold = folds[0]
        self.assertEqual(fold.summary["method"], "global_chronological")
        self.assertTrue((fold.train["anomaly"] == 0).all())
        self.assertIsNotNone(fold.train_excluded_anomalies)
        self.assertTrue((fold.train_excluded_anomalies["anomaly"] == 1).all())

        tr_n, va_n, te_n, scaler = normalize_from_config(fold.train, fold.val, fold.test, cfg)
        # Ensure IDs, coded agent fields, label, and cyclical sin/cos were NOT scaled
        self.assertEqual(scaler.feature_cols_, ["msg_size", "power_flow", "elapsed_seconds"])
        np.testing.assert_allclose(tr_n["hour_sin"].to_numpy(), fold.train["hour_sin"].to_numpy())
        self.assertTrue(tr_n["agent"].eq(1).all())

        # Must require explicit window_size_override because fixed_window_size is null
        with self.assertRaises(ValueError):
            window_fold_from_config(tr_n, va_n, te_n, cfg)

        tr_w, va_w, te_w = window_fold_from_config(
            tr_n, va_n, te_n, cfg, window_size_override=16
        )
        # Expected inputs: 2 raw numeric + 5 engineered time = 7 features; target excludes label 'anomaly'
        self.assertEqual(tr_w.X.shape[1:], (16, 7))
        self.assertEqual(tr_w.targets.shape[1:], (16, 7))
        self.assertNotIn("anomaly", tr_w.feature_cols)
        self.assertNotIn("agent", tr_w.feature_cols)
        self.assertNotIn("anomaly", tr_w.target_cols)
        self.assertTrue(np.all(np.isfinite(tr_w.X)))
        self.assertTrue(np.all(np.isfinite(va_w.X)))
        self.assertTrue(np.all(np.isfinite(te_w.X)))

    def test_empty_val_test_passthrough(self) -> None:
        raw_yaml = subprocess.check_output(
            ["git", "show", "origin/main:configs/data_cpes_config.yaml"],
            cwd=REPO_ROOT,
            text=True,
        )
        cfg = yaml.safe_load(raw_yaml)
        ts = pd.date_range("2019-04-05", periods=50, freq="1min", tz="UTC")
        train_df = pd.DataFrame(
            {
                "timestamp": ts,
                "msg_size": np.linspace(1.0, 50.0, 50),
                "elapsed_seconds": np.arange(50, dtype=np.float64),
                "hour_sin": 0.0,
                "anomaly": 0,
            }
        )
        empty_df = train_df.iloc[0:0].copy()

        tr_n, va_n, te_n, _ = normalize_from_config(train_df, empty_df, empty_df, cfg)
        self.assertEqual(len(tr_n), 50)
        self.assertTrue(va_n.empty)
        self.assertTrue(te_n.empty)

        tr_w, va_w, te_w = window_fold_from_config(
            tr_n, va_n, te_n, cfg, window_size_override=8
        )
        self.assertEqual(tr_w.X.shape, (43, 8, 3))
        self.assertEqual(va_w.X.shape, (0, 8, 3))
        self.assertEqual(te_w.X.shape, (0, 8, 3))


if __name__ == "__main__":
    unittest.main()

import pandas as pd

from preprocessing.clean_data import clean_cpes_frame
from preprocessing.feature_engineering import (
    cpes_model_feature_columns,
    engineer_cpes_features,
)
from preprocessing.load_dataset import load_cpes_dataset_file
from preprocessing.process_cpes import run_cpes_preprocessing
from preprocessing.split_data import split_cpes_frame


def _write_labeled_csv(path, dates, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": dates,
            "agent": [1] * len(dates),
            "msg_type": [5] * len(dates),
            "value": [float(index) for index in range(len(dates))],
            "id": [f"id-{index}" for index in range(len(dates))],
            "anomaly": labels,
        }
    ).to_csv(path, index=False)
    return path


def test_zenodo_loader_maps_labels_and_mixed_epoch_units(tmp_path):
    root = tmp_path / "raw"
    path = _write_labeled_csv(
        root / "Normal data" / "data_0.csv",
        [1_700_000_000, 1_700_000_001_000],
        [1, -1],
    )

    frame = load_cpes_dataset_file(path, root)

    assert frame["anomaly"].tolist() == [0, 1]
    assert frame["anomaly_raw"].tolist() == [1, -1]
    assert (
        frame["timestamp"].iloc[1] - frame["timestamp"].iloc[0]
    ).total_seconds() == 1
    assert frame["source_category"].eq("normal").all()
    assert frame["date"].tolist() == [1_700_000_000, 1_700_000_001_000]


def test_topology_source_remains_unlabeled(tmp_path):
    root = tmp_path / "raw"
    path = root / "Topology anomalies" / "agent_added.csv"
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": [1_700_000_000],
            "datetime": ["2023-11-14 22:13:20"],
            "agent": [1],
            "msg_type": [5],
            "msg_size": [78],
            "value": [-100],
            "sender": [1],
            "receiver": [2],
            "neighbor": [3],
            "id": ["id-1"],
            "timespan": [1_700_000_000],
        }
    ).to_csv(path, index=False)

    frame = load_cpes_dataset_file(path, root)

    assert frame["anomaly"].isna().all()
    assert frame["label_source"].eq("not_provided").all()


def test_cleaning_and_feature_engineering_exclude_target_from_features(tmp_path):
    root = tmp_path / "raw"
    path = _write_labeled_csv(
        root / "Normal data" / "data_0.csv",
        [1_700_000_000, 1_700_000_001, 1_700_000_002],
        [1, -1, 1],
    )
    frame = load_cpes_dataset_file(path, root)
    frame.loc[1, "value"] = float("nan")

    cleaned, stats = clean_cpes_frame(
        frame, pd.Timestamp("2023-11-14 22:13:21", tz="UTC")
    )
    engineered = engineer_cpes_features(cleaned)
    features = cpes_model_feature_columns(engineered)

    assert stats["imputed_feature_cells"] == 1
    assert engineered[features].isna().sum().sum() == 0
    assert "anomaly" not in features
    assert "id" not in features
    assert {"elapsed_seconds", "hour_sin", "day_of_week_cos"} <= set(features)


def test_temporal_split_keeps_training_normal_and_unlabeled_separate(tmp_path):
    root = tmp_path / "raw"
    normal_path = _write_labeled_csv(
        root / "Normal data" / "data_0.csv",
        list(range(1_700_000_000, 1_700_000_020)),
        [1, -1] * 10,
    )
    topology_path = root / "Topology anomalies" / "agent_added.csv"
    topology_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": list(range(1_700_000_000, 1_700_000_020)),
            "datetime": ["2023-11-14 22:13:20"] * 20,
            "agent": [1] * 20,
            "msg_type": [5] * 20,
            "msg_size": [78] * 20,
            "value": list(range(20)),
            "sender": [1] * 20,
            "receiver": [2] * 20,
            "neighbor": [3] * 20,
            "id": [f"topology-{i}" for i in range(20)],
            "timespan": [1_700_000_000] * 20,
        }
    ).to_csv(topology_path, index=False)
    _write_labeled_csv(
        root / "Anomalies in the values" / "500_p.csv",
        list(range(1_700_000_000, 1_700_000_020)),
        [-1, 1] * 10,
    )

    result = run_cpes_preprocessing(
        root,
        tmp_path / "processed",
        tmp_path / "windows",
        tmp_path / "summary.md",
    )

    train_files = list((tmp_path / "windows" / "train").rglob("*.csv"))
    excluded_anomaly_files = list(
        (tmp_path / "windows" / "train_excluded_anomalies").rglob("*.csv")
    )
    valid_files = list((tmp_path / "windows" / "valid").rglob("*.csv"))
    test_files = list((tmp_path / "windows" / "test").rglob("*.csv"))
    assert result["files"] == 3
    assert result["split_rows"]["train"] > 0
    assert (
        train_files
        and excluded_anomaly_files
        and valid_files
        and test_files
    )
    train_timestamps = pd.concat(
        [pd.read_csv(path, usecols=["timestamp"]) for path in train_files]
    )["timestamp"]
    valid_timestamps = pd.concat(
        [pd.read_csv(path, usecols=["timestamp"]) for path in valid_files]
    )["timestamp"]
    test_timestamps = pd.concat(
        [pd.read_csv(path, usecols=["timestamp"]) for path in test_files]
    )["timestamp"]
    assert train_timestamps.max() < valid_timestamps.min()
    assert valid_timestamps.max() < test_timestamps.min()
    for path in train_files:
        train = pd.read_csv(path)
        assert train["anomaly"].eq(0).all()
    for path in excluded_anomaly_files:
        excluded = pd.read_csv(path)
        assert excluded["anomaly"].eq(1).all()

    unlabeled_test = list(
        (tmp_path / "windows" / "unlabeled" / "test").rglob("*.csv")
    )
    assert unlabeled_test
    assert pd.read_csv(unlabeled_test[0])["anomaly"].isna().all()
    assert "Source label mapping" in (tmp_path / "summary.md").read_text(
        encoding="utf-8"
    )

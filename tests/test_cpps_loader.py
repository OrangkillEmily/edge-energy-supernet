import pandas as pd
import pytest

from preprocessing.eda.cpps import (
    _count_attack_labels,
    _robust_outlier_count,
    run_cpps_eda,
)
from preprocessing.load_dataset import load_cpps_attack_labels, load_cpps_rtds


def _write_rtds_csv(path):
    pd.DataFrame(
        [
            {
                "time": 0.0,
                "I1_a": 1.0,
                "I1_b": 2.0,
                "I1_c": 3.0,
                "FLT_input": 0.0,
                "CB1_state": 1.0,
                "ied_trip_signal": 0.0,
                "vied_trip_signal": 0.0,
                "V1_a": 4.0,
                "V1_b": 5.0,
                "V1_c": 6.0,
                "formatted_datetime": "2024-07-08T09:31:16.817000+00:00",
            },
            {
                "time": 0.0016,
                "I1_a": 1.1,
                "I1_b": 2.1,
                "I1_c": 3.1,
                "FLT_input": 0.0,
                "CB1_state": 1.0,
                "ied_trip_signal": 0.0,
                "vied_trip_signal": 0.0,
                "V1_a": 4.1,
                "V1_b": 5.1,
                "V1_c": 6.1,
                "formatted_datetime": "2024-07-08T09:31:16.818600+00:00",
            },
        ]
    ).to_csv(path, index=False)


def test_load_cpps_rtds_parses_measurements_and_utc_timestamp(tmp_path):
    path = tmp_path / "baseline1_rscad.csv"
    _write_rtds_csv(path)

    frame = load_cpps_rtds(path)

    assert frame.loc[0, "I1_a"] == 1.0
    assert frame.loc[0, "scenario"] == tmp_path.name
    assert frame.loc[0, "run_id"] == f"{tmp_path.name}/baseline1"
    assert str(frame["formatted_datetime"].dtype) == "datetime64[ns, UTC]"


def test_load_cpps_rtds_rejects_missing_schema_columns(tmp_path):
    path = tmp_path / "invalid_rscad.csv"
    pd.DataFrame({"time": [0.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_cpps_rtds(path)


def test_load_cpps_rtds_rejects_missing_timestamps(tmp_path):
    path = tmp_path / "missing_time_rscad.csv"
    _write_rtds_csv(path)
    frame = pd.read_csv(path)
    frame.loc[0, "time"] = float("nan")
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing relative timestamps"):
        load_cpps_rtds(path)


def test_robust_outlier_count_flags_an_extreme_sample():
    assert _robust_outlier_count(
        pd.Series([1.0, 1.1, 1.2, 1.3, 100.0]).to_numpy()
    ) == 1


def test_load_cpps_attack_labels_requires_binary_unique_frames(tmp_path):
    path = tmp_path / "capture_labels.csv"
    pd.DataFrame({"frame_number": [1, 2], "label": [0, 1]}).to_csv(
        path, index=False
    )

    frame = load_cpps_attack_labels(path)

    assert frame["label"].tolist() == [0, 1]
    assert frame["capture"].tolist() == ["capture", "capture"]

    pd.DataFrame({"frame_number": [1, 1], "label": [0, 1]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="duplicate frame numbers"):
        load_cpps_attack_labels(path)


def test_eda_attack_label_quality_counts_duplicate_and_invalid_values(tmp_path):
    path = tmp_path / "capture_labels.csv"
    pd.DataFrame(
        {"frame_number": [1, 2, 2], "label": [0, 1, 2]}
    ).to_csv(path, index=False)

    stats = _count_attack_labels(path, "capture_labels.csv", include_samples=False)

    assert stats["total"] == 3
    assert stats["positive"] == 1
    assert stats["duplicate_records"] == 1
    assert stats["sequence_issues"] == 1
    label_quality = next(
        row for row in stats["quality_rows"] if row["column"] == "label"
    )
    assert label_quality["invalid_values"] == 1


def test_run_cpps_eda_reports_sensor_sampling_and_separate_attack_labels(tmp_path):
    root = tmp_path / "raw"
    rtds_dir = root / "Scenarios" / "Baseline" / "baseline1"
    rtds_dir.mkdir(parents=True)
    _write_rtds_csv(rtds_dir / "baseline1_rscad.csv")

    label_dir = (
        root
        / "Scenarios"
        / "GOOSE Injection"
        / "IEDSpoofingBaseline"
        / "attack1"
    )
    label_dir.mkdir(parents=True)
    pd.DataFrame({"frame_number": [1, 2, 3], "label": [0, 1, 0]}).to_csv(
        label_dir / "attack1_anon_labels.csv", index=False
    )

    outputs = run_cpps_eda(root, tmp_path / "tables")
    assert outputs["report"].is_file()
    assert all(
        outputs[f"plot_{name}"].is_file()
        for name in (
            "waveforms",
            "distributions",
            "sampling",
            "labels",
            "digital_status",
            "mean_std",
            "ranges",
            "anomalies",
            "synchronization",
            "missing_heatmap",
            "missing_bar",
            "duplicates",
        )
    )
    overview = pd.read_csv(outputs["overview"]).set_index("metric")
    sensors = pd.read_csv(outputs["sensors"]).set_index("sensor")
    streams = pd.read_csv(outputs["stream_overview"]).set_index("stream")
    schema = pd.read_csv(outputs["schema"])
    samples = pd.read_csv(outputs["structure_samples"])
    quality = pd.read_csv(outputs["column_quality_summary"])
    duplicates = pd.read_csv(outputs["duplicates"])
    descriptive = pd.read_csv(outputs["descriptive"]).set_index(
        ["stream", "column"]
    )
    sampling = pd.read_csv(outputs["sampling"]).set_index("stream")
    synchronization = pd.read_csv(outputs["synchronization"])
    labels = pd.read_csv(outputs["labels"])

    assert int(overview.loc["analog sensor channels", "value"]) == 6
    assert int(overview.loc["digital status channels", "value"]) == 4
    assert len(sensors) == 10
    assert sensors.loc["I1_a", "measurement_type"] == "Phase current"
    assert sensors.loc["FLT_input", "channel_class"] == "Digital status"
    assert sensors["record_count"].eq(2).all()
    assert streams.loc["RTDS measurements", "total_records"] == 2
    assert streams.loc["PCAP frame labels", "columns_per_file"] == 2
    assert len(schema) == 12 + 20 + 2
    assert schema.loc[
        (schema["stream"] == "RTDS measurements")
        & (schema["column"] == "formatted_datetime"),
        "observed_dtype",
    ].iloc[0] == "datetime64[ns, UTC]"
    assert set(samples["sample_window"]) == {"first_5", "last_5"}
    assert quality["missing_values"].sum() == 0
    assert duplicates["duplicate_records"].sum() == 0
    assert descriptive.loc[
        ("RTDS measurements", "I1_a"), "mean"
    ] == pytest.approx(1.05)
    assert descriptive.loc[
        ("RTDS measurements", "I1_a"), "variance"
    ] == pytest.approx(0.005)
    assert sampling.loc["RTDS physical measurements", "median_interval_seconds"] == pytest.approx(
        0.0016
    )
    assert synchronization.loc[0, "synchronized_within_tolerance"]
    assert synchronization.loc[0, "max_timebase_error_us"] == pytest.approx(0)
    attack_summary = labels.loc[labels["capture"] == "aggregate"].iloc[0]
    assert attack_summary["frames"] == 3
    assert attack_summary["malicious_frames"] == 1
    assert attack_summary["malicious_rate_pct"] == pytest.approx(100 / 3)

import pandas as pd

from preprocessing.eda.cpes_checklist import run_cpes_checklist_eda


def _write_events(path, label_offset):
    rows = []
    start = pd.Timestamp("2024-01-01", tz="UTC")
    for hour in range(72):
        for event in range(1 + hour % 3):
            rows.append(
                {
                    "date": (start + pd.Timedelta(hours=hour, minutes=event)).timestamp(),
                    "agent": event % 2,
                    "msg_type": 5 + event % 2,
                    "msg_size": 64 + event,
                    "value": float(hour + event + label_offset),
                    "sender": event % 2,
                    "receiver": (event + 1) % 2,
                    "neighbor": event,
                    "anomaly": 1 if hour % 5 else -1,
                    "id": f"{label_offset}-{hour}-{event}",
                    "feature_a": float(hour * 2 + event),
                    "feature_b": float((hour % 7) + event + label_offset),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_checklist_eda_writes_inventory_dictionary_quality_and_figures(tmp_path):
    raw_root = tmp_path / "raw"
    normal_dir = raw_root / "Normal data"
    behavior_dir = raw_root / "Anomalies in communication behavior"
    topology_dir = raw_root / "Topology anomalies"
    normal_dir.mkdir(parents=True)
    behavior_dir.mkdir(parents=True)
    topology_dir.mkdir(parents=True)
    _write_events(normal_dir / "normal.csv", 0)
    _write_events(behavior_dir / "behavior.csv", 5)
    pd.DataFrame(
        {
            "date": [1704067200, 1704070800],
            "agent": [0, 1],
            "topology_state": [1, 0],
        }
    ).to_csv(topology_dir / "topology.csv", index=False)

    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    report_path = tables_dir / "cpes_eda_report.md"
    outputs = run_cpes_checklist_eda(
        raw_root,
        tables_dir,
        figures_dir,
        report_path,
        tables_dir / "missing_preprocessing_summary.md",
    )

    inventory = pd.read_csv(outputs["inventory"])
    dictionary = pd.read_csv(outputs["dictionary"])
    samples = pd.read_csv(outputs["samples"])
    checklist = pd.read_csv(outputs["checklist"])

    assert len(inventory) == 3
    assert inventory["rows"].sum() == 72 * 2 + 72 * 2 + 2
    assert {"date", "feature_a", "anomaly"}.issubset(set(dictionary["column"]))
    assert {"first_5", "last_5"}.issubset(set(samples["sample_position"]))
    assert len(checklist) == 14
    assert checklist.loc[checklist["item"] == 5, "status"].iloc[0] == "not_applicable"
    assert report_path.is_file()
    assert all(path.is_file() for name, path in outputs.items() if name not in {"report"})

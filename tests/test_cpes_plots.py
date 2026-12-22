import pandas as pd

from preprocessing.eda.cpes import run_cpes_plots


def test_cpes_plots_match_processed_summary_counts(tmp_path):
    summary = tmp_path / "summary.md"
    summary.write_text(
        "\n".join(
            [
                "# CPES summary",
                "- Rows written to train / train-period anomalies excluded from training / valid / test: 2 / 1 / 1 / 1",
                "- Unlabeled topology rows written separately: 4",
                "",
                "| File | Scenario | Rows | Columns | Features | Normal | Anomaly | Unlabeled | Duplicates removed | Imputed feature cells | ms dates normalized | Missing features | UTC time range |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| Normal data.csv | normal | 3 | 10 | 4 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 2019-04-01T00:00:00+00:00 .. 2019-04-02T00:00:00+00:00 |",
                "| agent_added.csv | topology_anomalies | 4 | 8 | 3 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 2019-04-02T00:00:00+00:00 .. 2019-04-03T00:00:00+00:00 |",
            ]
        ),
        encoding="utf-8",
    )

    outputs = run_cpes_plots(
        summary,
        tmp_path / "tables",
        tmp_path / "figures",
    )

    assert pd.read_csv(outputs["file_stats_table"])["rows"].tolist() == [3, 4]
    split_stats = pd.read_csv(outputs["split_stats_table"])
    assert split_stats["rows"].tolist() == [2, 1, 1, 1, 4]
    report = outputs["summary"].read_text(encoding="utf-8")
    assert "./cpes_processed_file_stats.csv" in report
    assert "../figures/eda/cpes_processed_splits.png" in report
    for name in ("rows_by_file", "splits", "time_coverage", "feature_quality"):
        assert outputs[name].is_file()
        assert outputs[name].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

"""Generate charts from the processed Zenodo CPES summary table."""

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TABLE_COLUMNS = (
    "File",
    "Scenario",
    "Rows",
    "Columns",
    "Features",
    "Normal",
    "Anomaly",
    "Unlabeled",
    "Duplicates removed",
    "Imputed feature cells",
    "ms dates normalized",
    "Missing features",
    "UTC time range",
)
SPLIT_LABELS = (
    ("train", "Train (normal only)"),
    ("train_excluded_anomalies", "Train-period anomalies (excluded)"),
    ("valid", "Validation"),
    ("test", "Test"),
    ("unlabeled", "Topology (unlabeled)"),
)


def _count(value: str) -> int:
    return int(value.replace(",", "").strip())


def _parse_summary(summary_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    lines = summary_path.read_text(encoding="utf-8").splitlines()
    file_rows = []
    expected_header = list(TABLE_COLUMNS)
    table_started = False

    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells == expected_header:
            table_started = True
            continue
        if not table_started or not cells or cells[0].startswith("---"):
            continue
        if len(cells) != len(TABLE_COLUMNS):
            raise ValueError(f"Unexpected CPES summary table row: {line}")

        time_range = cells[12].split(" .. ", maxsplit=1)
        if len(time_range) != 2:
            raise ValueError(f"Invalid UTC time range in summary row: {line}")
        file_rows.append(
            {
                "file": cells[0],
                "scenario": cells[1],
                "rows": _count(cells[2]),
                "columns": _count(cells[3]),
                "model_features": _count(cells[4]),
                "normal_rows": _count(cells[5]),
                "anomaly_rows": _count(cells[6]),
                "unlabeled_rows": _count(cells[7]),
                "duplicates_removed": _count(cells[8]),
                "imputed_feature_cells": _count(cells[9]),
                "millisecond_timestamps_normalized": _count(cells[10]),
                "missing_model_features": _count(cells[11]),
                "timestamp_min_utc": time_range[0],
                "timestamp_max_utc": time_range[1],
            }
        )

    if not file_rows:
        raise ValueError(f"No processed file table found in {summary_path}")

    split_line = next(
        (
            line
            for line in lines
            if line.startswith("- Rows written to train / train-period anomalies")
        ),
        None,
    )
    unlabeled_line = next(
        (
            line
            for line in lines
            if line.startswith("- Unlabeled topology rows written separately:")
        ),
        None,
    )
    if split_line is None or unlabeled_line is None:
        raise ValueError(f"Split counts are missing from {summary_path}")

    split_values = re.findall(r"\d[\d,]*", split_line.split(":", maxsplit=1)[1])
    if len(split_values) != 4:
        raise ValueError(f"Expected four split counts in {summary_path}")
    counts = dict(
        zip(
            ("train", "train_excluded_anomalies", "valid", "test"),
            (_count(value) for value in split_values),
        )
    )
    counts["unlabeled"] = _count(unlabeled_line.split(":", maxsplit=1)[1])
    split_rows = pd.DataFrame(
        [
            {"split": name, "label": label, "rows": counts[name]}
            for name, label in SPLIT_LABELS
        ]
    )
    return pd.DataFrame(file_rows), split_rows


def _short_labels(file_stats: pd.DataFrame) -> list[str]:
    return [
        f"{row.scenario}: {Path(row.file).name}"
        for row in file_stats.itertuples()
    ]


def _plot_rows_by_file(file_stats: pd.DataFrame, output_path: Path) -> None:
    labels = _short_labels(file_stats)
    y = np.arange(len(file_stats))
    left = np.zeros(len(file_stats), dtype=float)
    colors = {
        "normal_rows": "#4C78A8",
        "anomaly_rows": "#E45756",
        "unlabeled_rows": "#72B7B2",
    }
    names = {
        "normal_rows": "Normal",
        "anomaly_rows": "Anomaly",
        "unlabeled_rows": "Unlabeled",
    }
    figure, axis = plt.subplots(figsize=(13, 8))
    for column in colors:
        values = file_stats[column].to_numpy(dtype=float)
        axis.barh(
            y,
            values,
            left=left,
            color=colors[column],
            label=names[column],
        )
        left += values
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Rows")
    axis.set_title("Zenodo CPES rows and labels by source file")
    axis.legend(loc="lower right")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_splits(split_stats: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(11, 5))
    bars = axis.barh(
        split_stats["label"],
        split_stats["rows"],
        color=("#4C78A8", "#E45756", "#F2CF5B", "#54A24B", "#72B7B2"),
    )
    axis.invert_yaxis()
    axis.set_xlabel("Rows")
    axis.set_title("Chronological partitions (unlabeled topology shown separately)")
    axis.grid(axis="x", alpha=0.25)
    for bar, count in zip(bars, split_stats["rows"]):
        axis.annotate(
            f"{count:,}",
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_time_coverage(file_stats: pd.DataFrame, output_path: Path) -> None:
    labels = _short_labels(file_stats)
    starts = pd.to_datetime(file_stats["timestamp_min_utc"], utc=True)
    ends = pd.to_datetime(file_stats["timestamp_max_utc"], utc=True)
    left = mdates.date2num(starts.tolist())
    widths = (ends - starts).dt.total_seconds().to_numpy() / 86_400.0
    y = np.arange(len(file_stats))

    figure, axis = plt.subplots(figsize=(13, 8))
    axis.barh(y, widths, left=left, color="#4C78A8")
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.xaxis_date()
    axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axis.set_xlabel("UTC date")
    axis.set_title("Time coverage per Zenodo CPES source file")
    axis.grid(axis="x", alpha=0.25)
    figure.autofmt_xdate(rotation=25, ha="right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_feature_quality(file_stats: pd.DataFrame, output_path: Path) -> None:
    labels = _short_labels(file_stats)
    y = np.arange(len(file_stats))
    figure, axes = plt.subplots(nrows=2, ncols=1, figsize=(13, 10))
    axes[0].barh(y, file_stats["model_features"], color="#4C78A8")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Model features")
    axes[0].set_title("Feature count")
    axes[0].grid(axis="x", alpha=0.25)

    imputed = file_stats.loc[file_stats["imputed_feature_cells"] > 0]
    if imputed.empty:
        axes[1].text(
            0.5,
            0.5,
            "No feature imputations required",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
        axes[1].set_yticks([])
    else:
        imputed_y = np.arange(len(imputed))
        axes[1].barh(
            imputed_y, imputed["imputed_feature_cells"], color="#F2CF5B"
        )
        axes[1].set_yticks(imputed_y, _short_labels(imputed))
        axes[1].invert_yaxis()
    axes[1].set_xlabel("Cells")
    axes[1].set_title("Feature imputations")
    axes[1].grid(axis="x", alpha=0.25)
    figure.suptitle("CPES feature shape and train-only imputation")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_cpes_plots(
    summary_path: str | Path,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict[str, Path]:
    """Render charts and CSV tables from the processed CPES Markdown summary."""
    summary = Path(summary_path)
    table_output = Path(tables_dir)
    figure_output = Path(figures_dir)
    table_output.mkdir(parents=True, exist_ok=True)
    figure_output.mkdir(parents=True, exist_ok=True)
    file_stats, split_stats = _parse_summary(summary)

    file_table = table_output / "cpes_processed_file_stats.csv"
    split_table = table_output / "cpes_processed_split_stats.csv"
    file_stats.to_csv(file_table, index=False)
    split_stats.to_csv(split_table, index=False)

    plotters = {
        "rows_by_file": _plot_rows_by_file,
        "time_coverage": _plot_time_coverage,
        "feature_quality": _plot_feature_quality,
    }
    plots = {}
    for name, plotter in plotters.items():
        path = figure_output / f"cpes_processed_{name}.png"
        plotter(file_stats, path)
        plots[name] = path
    split_plot = figure_output / "cpes_processed_splits.png"
    _plot_splits(split_stats, split_plot)
    plots["splits"] = split_plot

    report_text = summary.read_text(encoding="utf-8")
    chart_heading = "\n## Generated charts\n"
    if chart_heading in report_text:
        report_text = report_text.split(chart_heading, maxsplit=1)[0].rstrip()
    chart_links = [
        "",
        "## Generated charts",
        "",
        "- [Full EDA checklist report](./cpes_eda_report.md)",
        "- [Per-file source table](./cpes_processed_file_stats.csv)",
        "- [Split-count table](./cpes_processed_split_stats.csv)",
        "- [Rows and labels by source file](../figures/eda/cpes_processed_rows_by_file.png)",
        "- [Chronological split counts](../figures/eda/cpes_processed_splits.png)",
        "- [Source time coverage](../figures/eda/cpes_processed_time_coverage.png)",
        "- [Feature counts and imputations](../figures/eda/cpes_processed_feature_quality.png)",
        "",
    ]
    summary.write_text(
        report_text.rstrip() + "\n" + "\n".join(chart_links),
        encoding="utf-8",
    )
    plots["file_stats_table"] = file_table
    plots["split_stats_table"] = split_table
    plots["summary"] = summary
    return plots


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=project_root / "results/tables/cpes_processed_summary.md",
    )
    parser.add_argument(
        "--tables-dir", type=Path, default=project_root / "results/tables"
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=project_root / "results/figures/eda"
    )
    args = parser.parse_args()
    outputs = run_cpes_plots(args.summary, args.tables_dir, args.figures_dir)
    for name, path in outputs.items():
        if name not in ("summary",):
            print(f"{name}: {path}")


if __name__ == "__main__":
    main()

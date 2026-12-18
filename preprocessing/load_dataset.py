"""Load measurement and label files from the CPPS digital-substation dataset."""

from pathlib import Path

import pandas as pd


RTDS_SENSOR_COLUMNS = (
    "I1_a",
    "I1_b",
    "I1_c",
    "V1_a",
    "V1_b",
    "V1_c",
)
RTDS_STATUS_COLUMNS = (
    "FLT_input",
    "CB1_state",
    "ied_trip_signal",
    "vied_trip_signal",
)
RTDS_TIME_COLUMNS = ("time", "formatted_datetime")
RTDS_REQUIRED_COLUMNS = (
    *RTDS_TIME_COLUMNS,
    *RTDS_SENSOR_COLUMNS,
    *RTDS_STATUS_COLUMNS,
)
ATTACK_LABEL_COLUMNS = ("frame_number", "label")


def discover_cpps_rtds_files(data_dir: str | Path) -> list[Path]:
    """Find all RTDS measurement CSVs below a dataset directory."""
    root = Path(data_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"CPPS data directory does not exist: {root}")

    files = sorted(root.rglob("*_rscad.csv"))
    if not files:
        raise FileNotFoundError(f"No *_rscad.csv files found under {root}")
    return files


def cpps_scenario_from_path(path: str | Path) -> str:
    """Return the dataset scenario path for a run or label file."""
    path = Path(path)
    parts = path.parts
    try:
        scenarios_index = parts.index("Scenarios")
    except ValueError:
        return path.parent.name

    scenario_parts = parts[scenarios_index + 1 : -1]
    category = scenario_parts[0] if scenario_parts else ""
    if len(scenario_parts) > 1 and category not in (
        "Reconnaissance",
        "SV Injection",
    ):
        scenario_parts = scenario_parts[:-1]
    return "/".join(scenario_parts) or "unknown"


def _read_rtds_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing_columns = sorted(set(RTDS_REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError(f"{path} contains no measurement rows")

    for column in ("time", *RTDS_SENSOR_COLUMNS, *RTDS_STATUS_COLUMNS):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame["time"].isna().any():
        raise ValueError(f"{path} contains missing relative timestamps")
    frame["formatted_datetime"] = pd.to_datetime(
        frame["formatted_datetime"], utc=True, errors="raise"
    )
    if frame["formatted_datetime"].isna().any():
        raise ValueError(f"{path} contains missing absolute timestamps")
    scenario = cpps_scenario_from_path(path)
    frame["run_id"] = f"{scenario}/{path.name.removesuffix('_rscad.csv')}"
    frame["scenario"] = scenario
    return frame


def load_cpps_rtds(path: str | Path) -> pd.DataFrame:
    """Load one RTDS CSV or concatenate all RTDS runs found in a directory.

    The returned frame keeps the original measurements and adds ``run_id`` and
    ``scenario`` columns. It does not align RTDS samples with PCAP frame labels.
    """
    source = Path(path)
    if source.is_dir():
        files = discover_cpps_rtds_files(source)
    elif source.is_file() and source.name.endswith("_rscad.csv"):
        files = [source]
    else:
        raise FileNotFoundError(
            f"Expected an *_rscad.csv file or CPPS data directory, got: {source}"
        )

    frame = pd.concat((_read_rtds_file(file) for file in files), ignore_index=True)
    frame["run_id"] = frame["run_id"].astype("category")
    frame["scenario"] = frame["scenario"].astype("category")
    return frame


def _read_attack_label_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing_columns = sorted(set(ATTACK_LABEL_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError(f"{path} contains no frame labels")

    frame["frame_number"] = pd.to_numeric(frame["frame_number"], errors="raise")
    frame["label"] = pd.to_numeric(frame["label"], errors="raise")
    if frame[["frame_number", "label"]].isna().any().any():
        raise ValueError(f"{path} contains missing frame numbers or labels")
    if not frame["label"].isin((0, 1)).all():
        raise ValueError(f"{path} contains labels other than 0 and 1")
    if (frame["frame_number"] < 1).any():
        raise ValueError(f"{path} contains non-positive frame numbers")
    if frame["frame_number"].duplicated().any():
        raise ValueError(f"{path} contains duplicate frame numbers")

    frame["capture"] = path.stem.removesuffix("_labels")
    frame["scenario"] = cpps_scenario_from_path(path)
    return frame


def load_cpps_attack_labels(path: str | Path) -> pd.DataFrame:
    """Load frame-level PCAP labels from one CSV or all label CSVs in a directory."""
    source = Path(path)
    if source.is_dir():
        files = sorted(source.rglob("*_labels.csv"))
        if not files:
            raise FileNotFoundError(f"No *_labels.csv files found under {source}")
    elif source.is_file() and source.name.endswith("_labels.csv"):
        files = [source]
    else:
        raise FileNotFoundError(
            f"Expected an *_labels.csv file or CPPS data directory, got: {source}"
        )

    return pd.concat(
        (_read_attack_label_file(file) for file in files), ignore_index=True
    )
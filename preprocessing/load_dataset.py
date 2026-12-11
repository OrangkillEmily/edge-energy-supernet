from pathlib import Path
import pandas as pd


def load_lead_dataset() -> pd.DataFrame:
    """
    Load the LEAD 1.0 Small dataset.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    # Get project root directory
    project_root = Path(__file__).resolve().parent.parent

    # Dataset path
    dataset_path = project_root / "data" / "raw" / "lead" / "lead1.0-small.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    return df

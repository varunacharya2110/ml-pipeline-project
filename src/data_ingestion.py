"""
Data ingestion layer.

Why this is its own module: in a real system, this is the piece that changes
most often (DB migration, new API, new file format) and it's the piece most
likely to fail silently. Isolating it means the rest of the pipeline never
needs to know where the data came from — and you can unit test validation
logic without touching a real database.
"""
import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "customer_id", "tenure_months", "monthly_charges", "contract_type",
    "support_calls", "tech_support", "payment_delay_days", "churned"
}


class DataValidationError(Exception):
    pass


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load and validate raw data. Raises DataValidationError on schema issues."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No data file at {path}. Run data/generate_data.py first.")

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows from {path}")

    _validate_schema(df)
    _validate_nulls(df)

    return df


def _validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")


def _validate_nulls(df: pd.DataFrame, max_null_frac: float = 0.05) -> None:
    null_fracs = df.isnull().mean()
    bad_cols = null_fracs[null_fracs > max_null_frac]
    if not bad_cols.empty:
        raise DataValidationError(
            f"Columns exceed {max_null_frac:.0%} null threshold: {bad_cols.to_dict()}"
        )
    # For this dataset we just drop any stray nulls under the threshold
    n_before = len(df)
    df.dropna(inplace=True)
    if len(df) < n_before:
        logger.warning(f"Dropped {n_before - len(df)} rows with null values")


if __name__ == "__main__":
    df = load_raw_data(Path(__file__).parent.parent / "data" / "raw_churn_data.csv")
    print(df.head())
    print(f"\nShape: {df.shape}")

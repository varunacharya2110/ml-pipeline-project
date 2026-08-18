"""
Feature engineering.

Key production idea baked into this file: the transformer is FIT once on
training data and then SAVED, so that at inference time (in the API) we
apply the exact same transformation instead of recomputing statistics on
whatever request comes in. This is the #1 source of training/serving skew
in real ML systems — this file exists specifically to prevent it.
"""
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_calls", "payment_delay_days"]
CATEGORICAL_FEATURES = ["contract_type"]
PASSTHROUGH_FEATURES = ["tech_support"]
TARGET = "churned"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("pass", "passthrough", PASSTHROUGH_FEATURES),
        ]
    )


def fit_transform(df: pd.DataFrame, preprocessor: ColumnTransformer = None):
    """Fit (or reuse) a preprocessor and return transformed features + target."""
    if preprocessor is None:
        preprocessor = build_preprocessor()
        X = preprocessor.fit_transform(df)
    else:
        X = preprocessor.transform(df)

    y = df[TARGET].values if TARGET in df.columns else None
    return X, y, preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def save_preprocessor(preprocessor: ColumnTransformer, path: str | Path) -> None:
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str | Path) -> ColumnTransformer:
    return joblib.load(path)


if __name__ == "__main__":
    from data_ingestion import load_raw_data

    df = load_raw_data(Path(__file__).parent.parent / "data" / "raw_churn_data.csv")
    X, y, preprocessor = fit_transform(df)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Feature names: {get_feature_names(preprocessor)}")

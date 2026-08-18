"""
Generates a synthetic customer churn dataset so the pipeline is runnable
end-to-end without depending on an external download.

In a real project you'd swap this for a DB query, S3 read, or API pull —
that's the point of isolating it in `data_ingestion.py` (see src/).
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate_churn_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 72, n_rows)
    monthly_charges = rng.normal(70, 30, n_rows).clip(15, 150)
    contract_type = rng.choice(["month-to-month", "one-year", "two-year"], n_rows, p=[0.55, 0.25, 0.20])
    support_calls = rng.poisson(2, n_rows)
    tech_support = rng.choice([0, 1], n_rows, p=[0.6, 0.4])
    payment_delay_days = rng.exponential(3, n_rows).clip(0, 60)

    # Build churn probability from a signal so the model has something real to learn
    churn_logit = (
        -0.04 * tenure_months
        + 0.015 * monthly_charges
        + 0.35 * support_calls
        + 0.02 * payment_delay_days
        - 0.6 * tech_support
        + np.where(contract_type == "month-to-month", 1.2, 0)
        + np.where(contract_type == "one-year", -0.3, 0)
        + np.where(contract_type == "two-year", -1.0, 0)
        + rng.normal(0, 1, n_rows)  # noise
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churned = rng.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customer_id": [f"CUST{i:05d}" for i in range(n_rows)],
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges.round(2),
        "contract_type": contract_type,
        "support_calls": support_calls,
        "tech_support": tech_support,
        "payment_delay_days": payment_delay_days.round(1),
        "churned": churned,
    })
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent
    df = generate_churn_data()
    df.to_csv(out_dir / "raw_churn_data.csv", index=False)
    print(f"Generated {len(df)} rows -> {out_dir / 'raw_churn_data.csv'}")
    print(f"Churn rate: {df['churned'].mean():.2%}")

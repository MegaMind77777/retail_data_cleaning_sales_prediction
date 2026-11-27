"""Data-quality checks and cleaning functions for the retail sales project."""
from pathlib import Path
import pandas as pd
import numpy as np

EXPECTED_COLUMNS = [
    "order_date", "product", "category", "quantity", "unit_price",
    "discount", "region", "payment_method", "customer_age", "sales_amount"
]

def _numeric(series):
    """Convert numbers that may contain currency symbols or commas."""
    cleaned = (series.astype("string")
               .str.replace(r"[^0-9.\-]", "", regex=True)
               .replace("", pd.NA))
    return pd.to_numeric(cleaned, errors="coerce")

def clean_sales_data(input_path, output_path=None):
    df = pd.read_csv(input_path)
    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    report = {"rows_before": int(len(df)), "duplicates_removed": 0}
    df = df[EXPECTED_COLUMNS].copy()

    # Normalize text fields.
    for col in ["product", "category", "region", "payment_method"]:
        df[col] = df[col].astype("string").str.strip().str.title()
        df[col] = df[col].replace({"": pd.NA, "Nan": pd.NA, "None": pd.NA})

    # Parse dates with mixed day/month and ISO formats.
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce", dayfirst=True, format="mixed")

    # Convert numeric fields, including currency-formatted values.
    numeric_cols = ["quantity", "unit_price", "discount", "customer_age", "sales_amount"]
    for col in numeric_cols:
        df[col] = _numeric(df[col])

    # Remove exact duplicate rows before imputing.
    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = int(before - len(df))

    # Invalid business values become missing, then are handled consistently.
    df.loc[df["quantity"] <= 0, "quantity"] = np.nan
    df.loc[df["unit_price"] <= 0, "unit_price"] = np.nan
    df.loc[~df["discount"].between(0, 1), "discount"] = np.nan
    df.loc[~df["customer_age"].between(15, 100), "customer_age"] = np.nan
    df.loc[df["sales_amount"] <= 0, "sales_amount"] = np.nan

    # Drop rows without a usable target or date; impute remaining fields.
    df = df.dropna(subset=["order_date", "sales_amount"])
    for col in ["quantity", "unit_price", "discount", "customer_age"]:
        df[col] = df[col].fillna(df[col].median())
    for col in ["product", "category", "region", "payment_method"]:
        mode = df[col].mode(dropna=True)
        df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    # Keep numeric values in sensible ranges and derive date features.
    df["quantity"] = df["quantity"].clip(lower=1)
    df["unit_price"] = df["unit_price"].clip(lower=0.01)
    df["customer_age"] = df["customer_age"].clip(15, 100)
    df["discount"] = df["discount"].clip(0, 1)
    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(int)

    report["rows_after"] = int(len(df))
    report["missing_values_after"] = int(df.isna().sum().sum())
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    return df, report

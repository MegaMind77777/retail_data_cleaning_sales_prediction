
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "cleaned_retail_sales.csv")

df["order_date"] = pd.to_datetime(df["order_date"])

# Focus on June and July 2025
period = df[
    (df["order_date"] >= "2025-06-01") &
    (df["order_date"] < "2025-08-01")
].copy()

period["month"] = period["order_date"].dt.month_name()

# Monthly business metrics
diagnostics = period.groupby("month").agg(
    total_revenue=("sales_amount", "sum"),
    total_orders=("order_date", "count"),
    units_sold=("quantity", "sum"),
    average_order_value=("sales_amount", "mean"),
    average_unit_price=("unit_price", "mean")
)

print("\nJUNE VS JULY 2025 SALES DIAGNOSTICS")
print(diagnostics.round(2).to_string())

# Category-level revenue
category_analysis = period.groupby(
    ["month", "category"]
)["sales_amount"].sum().unstack(fill_value=0)

print("\nREVENUE BY CATEGORY")
print(category_analysis.round(2).to_string())

# Export results
diagnostics.to_csv(ROOT / "output" / "sales_diagnostics.csv")
category_analysis.to_csv(ROOT / "output" / "category_diagnostics.csv")

print("\nDIAGNOSTIC ANALYSIS COMPLETED")

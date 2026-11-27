
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cleaned_retail_sales.csv"
OUTPUT_DIR = ROOT / "output" / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Convert order_date to datetime
df["order_date"] = pd.to_datetime(df["order_date"])

# Calculate monthly sales
monthly_sales = (
    df.groupby(df["order_date"].dt.to_period("M"))["sales_amount"]
    .sum()
    .sort_index()
)

monthly_sales.index = monthly_sales.index.to_timestamp()

# 1. Monthly sales trend
plt.figure(figsize=(12, 6))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Retail Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales (GHS)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_sales_trend.png")
plt.close()

# 2. Sales by product category
category_sales = (
    df.groupby("category")["sales_amount"]
    .sum()
    .sort_values()
)

plt.figure(figsize=(10, 6))
category_sales.plot(kind="barh")
plt.title("Total Sales by Product Category")
plt.xlabel("Total Sales (GHS)")
plt.ylabel("Category")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sales_by_category.png")
plt.close()

# 3. Month-over-month sales performance
monthly_change = monthly_sales.pct_change() * 100

monthly_performance = pd.DataFrame({
    "monthly_sales": monthly_sales,
    "mom_change_percent": monthly_change
})

monthly_performance.to_csv(
    ROOT / "output" / "monthly_sales_performance.csv"
)

# 4. Key findings
print("\n========== MONTHLY SALES PERFORMANCE ==========")
print(monthly_performance.round(2).to_string())

print("\n========== HIGHEST SALES MONTH ==========")
print(monthly_sales.idxmax(), monthly_sales.max())

print("\n========== LOWEST SALES MONTH ==========")
print(monthly_sales.idxmin(), monthly_sales.min())

print("\n========== BEST PERFORMING CATEGORY ==========")
print(category_sales.idxmax(), category_sales.max())

print("\n========== EDA COMPLETED SUCCESSFULLY ==========")

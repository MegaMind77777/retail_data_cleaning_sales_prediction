
# Retail Sales Intelligence & Prediction

An end-to-end data analytics and machine learning project that transforms raw retail transaction data into actionable business insights.

The project demonstrates data cleaning, exploratory data analysis, sales diagnostics, Excel reporting, interactive visualization, and machine learning-based sales estimation.

## Project Overview

Retail businesses generate transaction data that can reveal important patterns about revenue, product performance, customer behavior, and regional sales.

This project builds a complete workflow to:

- Clean and preprocess raw retail data.
- Analyze monthly sales performance.
- Identify high-performing product categories.
- Investigate changes in revenue and order volume.
- Generate professional Excel reports.
- Explore business performance through an interactive dashboard.
- Estimate sales amounts using a Random Forest regression model.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- OpenPyXL
- Joblib

## Project Structure

```text
retail_data_cleaning_sales_prediction/
│
├── data/
│   ├── raw_retail_sales.csv
│   └── cleaned_retail_sales.csv
│
├── models/
│   └── sales_prediction_model.joblib
│
├── output/
│   ├── charts/
│   ├── Retail_Sales_Analysis.xlsx
│   ├── monthly_sales_performance.csv
│   ├── sales_diagnostics.csv
│   └── category_diagnostics.csv
│
├── outputs/
│   ├── model_metrics.json
│   └── test_predictions.csv
│
├── src/
│   ├── cleaning.py
│   ├── eda.py
│   ├── sales_diagnostics.py
│   ├── train.py
│   ├── predict.py
│   └── export_excel.py
│
├── dashboard.py
├── requirements.txt
└── README.md
```

## Data Cleaning

The original demonstration dataset contained 1,225 transaction records.

The cleaning pipeline:

- Identified and removed duplicate records.
- Handled missing values.
- Prepared data for analysis and modeling.
- Exported a cleaned dataset.

Cleaning results:

| Metric | Result |
|---|---:|
| Original records | 1,225 |
| Duplicate records removed | 25 |
| Clean records | 1,200 |
| Missing values after cleaning | 0 |

## Exploratory Data Analysis

The analysis examines:

- Monthly revenue trends.
- Revenue by product category.
- Regional sales performance.
- Changes in sales over time.

### Key Findings

- February 2024 recorded the highest monthly revenue in the demonstration dataset.
- Electronics was the highest-revenue product category.
- July 2025 experienced a substantial revenue decline compared with June 2025.

These observations are descriptive and do not establish the causes of business performance changes.

## Sales Diagnostics

The project investigates the June-to-July 2025 revenue decline.

It compares:

- Total revenue.
- Number of orders.
- Units sold.
- Average order value.
- Average unit price.
- Category-level revenue.

This helps demonstrate how transaction data can be used to investigate business performance.

## Machine Learning Model

A Random Forest Regressor was developed to estimate sales amounts.

### Model Features

- Product
- Category
- Quantity
- Unit price
- Discount
- Region
- Payment method
- Customer age
- Order month
- Day of week
- Weekend indicator

### Model Evaluation

| Metric | Result |
|---|---:|
| Training records | 960 |
| Testing records | 240 |
| MAE | 51.92 |
| RMSE | 106.99 |
| R² | 0.9459 |

The metrics are from a random train/test split on synthetic demonstration data. They should not be interpreted as guaranteed performance on real retail data or as evidence of future forecasting accuracy.

## Interactive Dashboard

The Streamlit dashboard provides:

- Total revenue KPI.
- Total orders KPI.
- Units sold KPI.
- Average order value KPI.
- Monthly sales trend.
- Category revenue visualization.
- Regional revenue visualization.
- Interactive category and region filters.
- Filtered transaction data export.
- Sales prediction form.

## Excel Reporting

The generated Excel workbook includes:

- Cleaned transaction data.
- Monthly sales performance.
- Category analysis.
- Regional analysis.
- Formatted tables.
- Revenue charts.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd retail_data_cleaning_sales_prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows CMD:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Run the cleaning pipeline:

```bash
python src/cleaning.py
```

Run exploratory analysis:

```bash
python src/eda.py
```

Run sales diagnostics:

```bash
python src/sales_diagnostics.py
```

Train the machine learning model:

```bash
python src/train.py
```

Generate the Excel report:

```bash
python src/export_excel.py
```

Launch the dashboard:

```bash
streamlit run dashboard.py
```

## Business Applications

This workflow demonstrates capabilities that can support:

- Retail sales reporting.
- Data cleaning and preprocessing.
- Business performance analysis.
- Excel report automation.
- Interactive dashboards.
- Predictive modeling.

## Project Limitations

This project uses synthetic demonstration data.

The results are intended to demonstrate technical capabilities and workflow design. Real business deployment would require validation against actual client data, business rules, and operational requirements.

## Author

Python | Data Analytics | Machine Learning

Interested in building practical data solutions that help businesses understand their data and make better-informed decisions.


import pandas as pd
from pathlib import Path
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "cleaned_retail_sales.csv")

monthly = (
    df.groupby(["order_year", "order_month"])["sales_amount"]
    .sum().reset_index()
)

category = (
    df.groupby("category")
    .agg(
        total_revenue=("sales_amount", "sum"),
        units_sold=("quantity", "sum"),
        total_orders=("order_date", "count")
    )
    .reset_index()
    .sort_values("total_revenue", ascending=False)
)

region = (
    df.groupby("region")
    .agg(
        total_revenue=("sales_amount", "sum"),
        total_orders=("order_date", "count")
    )
    .reset_index()
    .sort_values("total_revenue", ascending=False)
)

file_path = OUTPUT / "Retail_Sales_Analysis.xlsx"

with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Cleaned Data", index=False)
    monthly.to_excel(writer, sheet_name="Monthly Sales", index=False)
    category.to_excel(writer, sheet_name="Category Analysis", index=False)
    region.to_excel(writer, sheet_name="Regional Analysis", index=False)

    workbook = writer.book

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions

        # Professional header styling
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(
                "solid", fgColor="1F4E78"
            )
            cell.alignment = Alignment(horizontal="center")

        # Automatic column widths
        for column in sheet.columns:
            max_length = max(
                len(str(cell.value or "")) for cell in column
            )
            sheet.column_dimensions[
                get_column_letter(column[0].column)
            ].width = min(max_length + 3, 30)

    # Currency formatting
    for sheet_name, columns in {
        "Cleaned Data": ["unit_price", "discount", "sales_amount"],
        "Monthly Sales": ["sales_amount"],
        "Category Analysis": ["total_revenue"],
        "Regional Analysis": ["total_revenue"]
    }.items():
        sheet = workbook[sheet_name]
        headers = {
            cell.value: cell.column for cell in sheet[1]
        }

        for column_name in columns:
            if column_name in headers:
                column_number = headers[column_name]

                for row in range(2, sheet.max_row + 1):
                    sheet.cell(
                        row, column_number
                    ).number_format = '"GHS " #,##0.00'

    # Monthly sales line chart
    sheet = workbook["Monthly Sales"]

    chart = LineChart()
    chart.title = "Monthly Sales Performance"
    chart.y_axis.title = "Revenue (GHS)"
    chart.x_axis.title = "Month"

    data = Reference(
        sheet, min_col=3, min_row=1, max_row=sheet.max_row
    )
    categories = Reference(
        sheet, min_col=2, min_row=2, max_row=sheet.max_row
    )

    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    chart.height = 9
    chart.width = 18

    sheet.add_chart(chart, "E2")

    # Category revenue bar chart
    sheet = workbook["Category Analysis"]

    chart = BarChart()
    chart.type = "bar"
    chart.title = "Revenue by Product Category"
    chart.x_axis.title = "Revenue (GHS)"
    chart.y_axis.title = "Category"

    data = Reference(
        sheet, min_col=2, min_row=1, max_row=sheet.max_row
    )
    categories = Reference(
        sheet, min_col=1, min_row=2, max_row=sheet.max_row
    )

    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    chart.height = 9
    chart.width = 18

    sheet.add_chart(chart, "F2")

print("\nPROFESSIONAL EXCEL REPORT CREATED")
print(file_path)

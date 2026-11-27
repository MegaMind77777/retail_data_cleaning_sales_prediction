"""Example: load the saved model and predict sales for new orders."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
bundle = joblib.load(ROOT / "models" / "sales_prediction_model.joblib")
model, features = bundle["model"], bundle["features"]

new_orders = pd.DataFrame([
    {
        "product": "Headphones", "category": "Electronics",
        "quantity": 2, "unit_price": 250.0, "discount": 0.10,
        "region": "Accra", "payment_method": "Mobile Money",
        "customer_age": 29, "order_month": 11,
        "order_dayofweek": 5, "is_weekend": 1
    }
])
new_orders = new_orders[features]
prediction = model.predict(new_orders)[0]
print(f"Predicted sales amount: GHS {prediction:,.2f}")

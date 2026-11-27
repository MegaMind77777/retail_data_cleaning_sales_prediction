
"""Train, evaluate and save the retail sales prediction model."""

from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from cleaning import clean_sales_data


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw_retail_sales.csv"
CLEAN = ROOT / "data" / "cleaned_retail_sales.csv"

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_PATH = MODEL_DIR / "sales_prediction_model.joblib"


# =====================================================
# MODEL FEATURES
# =====================================================

FEATURES = [
    "product",
    "category",
    "quantity",
    "unit_price",
    "discount",
    "region",
    "payment_method",
    "customer_age",
    "order_month",
    "order_dayofweek",
    "is_weekend"
]

TARGET = "sales_amount"

CATEGORICAL_FEATURES = [
    "product",
    "category",
    "region",
    "payment_method"
]

NUMERIC_FEATURES = [
    feature for feature in FEATURES
    if feature not in CATEGORICAL_FEATURES
]


# =====================================================
# TRAINING FUNCTION
# =====================================================

def main():

    print("\nStarting retail sales model training...\n")

    # Clean dataset
    df, cleaning_report = clean_sales_data(RAW, CLEAN)

    # Validate dataset columns
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    # Prepare features and target
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Preprocessing
    numeric_transformer = SimpleImputer(
        strategy="median"
    )

    categorical_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_transformer,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_transformer,
            CATEGORICAL_FEATURES
        )
    ])

    # Random Forest pipeline
    model = Pipeline([
        (
            "preprocessor",
            preprocessor
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=250,
                max_depth=14,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Train model
    print("Training model...")

    model.fit(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    metrics = {
        "rows_used": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "mae": round(
            float(mean_absolute_error(y_test, predictions)), 2
        ),
        "rmse": round(
            float(mean_squared_error(y_test, predictions) ** 0.5), 2
        ),
        "r2": round(
            float(r2_score(y_test, predictions)), 4
        ),
        "cleaning_report": cleaning_report
    }

    # Create output directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save model and its feature definitions together
    model_bundle = {
        "model": model,
        "features": FEATURES
    }

    joblib.dump(model_bundle, MODEL_PATH)

    # Save test predictions
    test_results = pd.DataFrame({
        "actual_sales": y_test.to_numpy(),
        "predicted_sales": predictions,
        "absolute_error": abs(
            y_test.to_numpy() - predictions
        )
    })

    test_results.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # Save evaluation metrics
    metrics_path = OUTPUT_DIR / "model_metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    # Display results
    print("\nMODEL TRAINING COMPLETED")
    print("=" * 45)

    print(json.dumps(metrics, indent=2))

    print("\nSaved model:")
    print(MODEL_PATH)

    print("\nSaved evaluation metrics:")
    print(metrics_path)

    print("\nTraining finished successfully!")


if __name__ == "__main__":
    main()

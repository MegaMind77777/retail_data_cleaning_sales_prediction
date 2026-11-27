
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "cleaned_retail_sales.csv"
MODEL_PATH = ROOT / "models" / "sales_prediction_model.joblib"

MODEL_FEATURES = [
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

st.set_page_config(
    page_title="Retail Sales Intelligence",
    page_icon="📊",
    layout="wide"
)


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    data["order_date"] = pd.to_datetime(
        data["order_date"]
    )

    return data


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. "
            "Run python src/train.py first."
        )

    model_bundle = joblib.load(MODEL_PATH)

    if not isinstance(model_bundle, dict):
        raise ValueError(
            "The saved model file does not contain "
            "the expected model dictionary."
        )

    if "model" not in model_bundle or "features" not in model_bundle:
        raise ValueError(
            "The model dictionary must contain "
            "'model' and 'features'."
        )

    model = model_bundle["model"]
    model_features = model_bundle["features"]

    if not hasattr(model, "predict"):
        raise ValueError(
            "The extracted model does not have a predict method."
        )

    if model_features != MODEL_FEATURES:
        raise ValueError(
            "The saved model features do not match "
            "the dashboard feature definitions. "
            "Retrain using the updated src/train.py."
        )

    return model, model_features


# =====================================================
# INITIALIZE APPLICATION
# =====================================================

try:

    df = load_data()
    model, model_features = load_model()

except Exception as error:

    st.error(f"Application loading failed: {error}")
    st.stop()


# =====================================================
# DASHBOARD HEADER
# =====================================================

st.title("Retail Sales Intelligence Dashboard")

st.markdown(
    "### Business performance, sales analytics and machine learning"
)

st.caption(
    "Retail Data Cleaning & Sales Prediction Portfolio Project"
)

st.divider()


# =====================================================
# SIDEBAR FILTERS
# =====================================================

st.sidebar.title("Dashboard Controls")

categories = st.sidebar.multiselect(
    "Product Categories",
    options=sorted(df["category"].dropna().unique()),
    default=sorted(df["category"].dropna().unique())
)

regions = st.sidebar.multiselect(
    "Sales Regions",
    options=sorted(df["region"].dropna().unique()),
    default=sorted(df["region"].dropna().unique())
)

filtered_df = df[
    (df["category"].isin(categories)) &
    (df["region"].isin(regions))
]


# =====================================================
# KEY PERFORMANCE INDICATORS
# =====================================================

total_revenue = filtered_df["sales_amount"].sum()

total_orders = len(filtered_df)

total_units = filtered_df["quantity"].sum()

average_order_value = (
    total_revenue / total_orders
    if total_orders > 0
    else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"GHS {total_revenue:,.2f}"
)

col2.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col3.metric(
    "Units Sold",
    f"{total_units:,.0f}"
)

col4.metric(
    "Average Order Value",
    f"GHS {average_order_value:,.2f}"
)

st.divider()


# =====================================================
# MONTHLY SALES TREND
# =====================================================

st.subheader("Monthly Sales Performance")

if not filtered_df.empty:

    monthly = (
        filtered_df.groupby(
            filtered_df["order_date"].dt.to_period("M")
        )["sales_amount"]
        .sum()
        .reset_index()
    )

    monthly["month"] = monthly["order_date"].astype(str)

    fig_monthly = px.line(
        monthly,
        x="month",
        y="sales_amount",
        markers=True,
        title="Monthly Revenue Trend",
        labels={
            "month": "Month",
            "sales_amount": "Revenue (GHS)"
        }
    )

    fig_monthly.update_layout(
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_monthly,
        use_container_width=True
    )

else:

    st.info("No data available for the selected filters.")


# =====================================================
# CATEGORY AND REGIONAL ANALYSIS
# =====================================================

col1, col2 = st.columns(2)

with col1:

    category_sales = (
        filtered_df.groupby("category")["sales_amount"]
        .sum()
        .reset_index()
    )

    fig_category = px.bar(
        category_sales,
        x="category",
        y="sales_amount",
        title="Revenue by Product Category",
        labels={
            "category": "Category",
            "sales_amount": "Revenue (GHS)"
        }
    )

    st.plotly_chart(
        fig_category,
        use_container_width=True
    )


with col2:

    region_sales = (
        filtered_df.groupby("region")["sales_amount"]
        .sum()
        .reset_index()
    )

    fig_region = px.bar(
        region_sales,
        x="region",
        y="sales_amount",
        title="Revenue by Region",
        labels={
            "region": "Region",
            "sales_amount": "Revenue (GHS)"
        }
    )

    st.plotly_chart(
        fig_region,
        use_container_width=True
    )


# =====================================================
# TRANSACTION DATA
# =====================================================

st.divider()

st.subheader("Sales Transactions")

st.dataframe(
    filtered_df,
    use_container_width=True
)

csv = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Sales Data",
    data=csv,
    file_name="filtered_retail_sales.csv",
    mime="text/csv"
)


# =====================================================
# MACHINE LEARNING SALES PREDICTION
# =====================================================

st.divider()

st.header("Sales Prediction Service")

st.write(
    "Enter order information below to estimate the expected "
    "sales amount using the trained Random Forest model."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        product = st.selectbox(
            "Product",
            sorted(df["product"].dropna().unique())
        )

        category = st.selectbox(
            "Category",
            sorted(df["category"].dropna().unique())
        )

        quantity = st.number_input(
            "Quantity",
            min_value=1,
            max_value=100,
            value=2
        )

        unit_price = st.number_input(
            "Unit Price (GHS)",
            min_value=0.01,
            value=100.0
        )

        discount = st.number_input(
            "Discount",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05
        )

    with col2:

        region = st.selectbox(
            "Region",
            sorted(df["region"].dropna().unique())
        )

        payment_method = st.selectbox(
            "Payment Method",
            sorted(df["payment_method"].dropna().unique())
        )

        customer_age = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=30
        )

        order_date = st.date_input(
            "Order Date"
        )

    submitted = st.form_submit_button(
        "Predict Sales",
        use_container_width=True
    )


# =====================================================
# GENERATE PREDICTION
# =====================================================

if submitted:

    try:

        # Prepare exactly the features used during training
        prediction_data = {

            "product": product,

            "category": category,

            "quantity": quantity,

            "unit_price": unit_price,

            "discount": discount,

            "region": region,

            "payment_method": payment_method,

            "customer_age": customer_age,

            "order_month": order_date.month,

            "order_dayofweek": order_date.weekday(),

            "is_weekend": int(
                order_date.weekday() >= 5
            )
        }

        # Match the exact training feature order
        prediction_input = pd.DataFrame(
            [prediction_data]
        )[model_features]

        # Generate prediction
        prediction = model.predict(
            prediction_input
        )[0]

        st.success(
            "Prediction generated successfully!"
        )

        st.metric(
            "Predicted Sales Amount",
            f"GHS {prediction:,.2f}"
        )

        st.caption(
            "This is a model estimate based on the supplied "
            "order information. It is not a guaranteed "
            "transaction value."
        )

        with st.expander("View prediction input"):

            st.dataframe(
                prediction_input,
                use_container_width=True
            )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Retail Sales Intelligence | Data Cleaning, Analytics "
    "& Machine Learning"
)


import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Predisence",
    page_icon="📊",
    layout="wide"
)

df = pd.read_csv("/content/Predisence_Cleaned_Data.csv")

st.title("Predisence")
st.subheader("Sales Analysis and Prediction Dashboard")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Section",
    ["Home", "Dataset Overview", "Sales Analysis",
     "Visualizations", "ML Prediction", "Model Performance"]
)

if page == "Home":
    st.header("Welcome to Predisence")
    st.write("An interactive Sales Analysis and Prediction Dashboard.")

elif page == "Dataset Overview":
    st.header("Dataset Overview")
    st.write("Dataset Shape:", df.shape)
    st.dataframe(df.head(10))

elif page == "Sales Analysis":
    st.header("Sales Analysis")

elif page == "Visualizations":
    st.header("Sales Visualizations")

elif page == "ML Prediction":
    st.header("Sales Prediction")

elif page == "Model Performance":
    st.header("Model Performance")

if page == "Home":
    st.header("Sales Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Sales", f"${df['Sales'].sum():,.2f}")

    with col2:
        st.metric("Average Sales", f"${df['Sales'].mean():,.2f}")

    with col3:
        st.metric("Total Orders", df["Order ID"].nunique())

    with col4:
        st.metric("Total Customers", df["Customer ID"].nunique())

if page == "Sales Analysis":
    st.subheader("Sales by Category")

    category_sales = df.groupby("Category")["Sales"].sum()

    st.bar_chart(category_sales)

    st.subheader("Sales by Region")

    region_sales = df.groupby("Region")["Sales"].sum()

    st.bar_chart(region_sales)

    st.subheader("Sales by Customer Segment")

    segment_sales = df.groupby("Segment")["Sales"].sum()

    st.bar_chart(segment_sales)

if page == "Visualizations":
    st.subheader("Monthly Sales Trend")

    monthly_sales = df.groupby("Year-Month")["Sales"].sum()

    st.line_chart(monthly_sales)

    st.subheader("Sales Distribution by Category")

    category_sales = df.groupby("Category")["Sales"].sum()

    fig, ax = plt.subplots()
    ax.pie(
        category_sales,
        labels=category_sales.index,
        autopct="%1.1f%%",
        startangle=90
    )

    st.pyplot(fig)
    plt.close(fig)

@st.cache_resource
def train_model():

    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np

    model_data = df[
        ["Ship Mode", "Segment", "Country", "State", "Region",
         "Category", "Sub-Category", "Year", "Month", "Sales"]
    ].copy()

    model_data = pd.get_dummies(model_data)

    X = model_data.drop("Sales", axis=1)
    y = model_data["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=25,
        min_samples_split=40,
        min_samples_leaf=8,
        max_features=0.7,
        random_state=42,
        n_jobs=2
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return model, X_test, y_test, predictions, mae, rmse, r2


if page in ["ML Prediction", "Model Performance"]:

    st.header("Random Forest Regression Model")

    model, X_test, y_test, predictions, mae, rmse, r2 = train_model()

    if page == "ML Prediction":

        st.subheader("Actual vs Predicted Sales")

        result = pd.DataFrame({
            "Actual Sales": y_test.values,
            "Predicted Sales": predictions
        })

        st.dataframe(result.head(20))

    elif page == "Model Performance":

        st.subheader("Model Evaluation Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{mae:.4f}")
        col2.metric("RMSE", f"{rmse:.4f}")
        col3.metric("R² Score", f"{r2:.4f}")

        st.subheader("Actual vs Predicted Sales")

        chart_data = pd.DataFrame({
            "Actual": y_test.values[:50],
            "Predicted": predictions[:50]
        })

        st.line_chart(chart_data)

import os

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from rules import FEATURES, add_stock_status, check_columns, make_recommendations

st.set_page_config(page_title="Fuel Inventory Dashboard", layout="wide")
st.title("FUEL INVENTORY DASHBOARD")
st.caption("Analysis of Fuel Inventory Patterns and Stock Levels in Gasoline Stations Using Data Mining")

# ---------- 1. LOAD DATA ----------
uploaded = st.sidebar.file_uploader("Upload your CSV file", type="csv")
DEFAULT_FILE = "data/fuel_inventory.csv"

if uploaded:
    df = pd.read_csv(uploaded, parse_dates=["Date"])
elif os.path.exists(DEFAULT_FILE):
    df = pd.read_csv(DEFAULT_FILE, parse_dates=["Date"])
    st.sidebar.info("Showing sample data. Upload your CSV to use real data.")
else:
    st.error("No data found. Run `python generate_data.py` first, or upload a CSV file.")
    st.stop()

missing = check_columns(df)
if missing:
    st.error(f"Your file is missing these columns: {', '.join(missing)}")
    st.stop()

df = add_stock_status(df)

# ---------- 2. FILTERS ----------
st.sidebar.header("Filters")
stations = st.sidebar.multiselect("Station", sorted(df["Station"].unique()), sorted(df["Station"].unique()))
fuels = st.sidebar.multiselect("Fuel Type", sorted(df["FuelType"].unique()), sorted(df["FuelType"].unique()))
date_range = st.sidebar.date_input("Date Range", (df["Date"].min(), df["Date"].max()))

data = df[df["Station"].isin(stations) & df["FuelType"].isin(fuels)].copy()
if len(date_range) == 2:
    data = data[(data["Date"] >= pd.to_datetime(date_range[0])) & (data["Date"] <= pd.to_datetime(date_range[1]))]

if data.empty:
    st.warning("No data for the selected filters.")
    st.stop()

k = st.sidebar.slider("Number of clusters (K)", 2, 6, 3)

# ---------- 3. SUMMARY CARDS ----------
c1, c2, c3 = st.columns(3)
c1.metric("Total Records", f"{len(data):,}")
c2.metric("Low-Stock Records", f"{int((data['StockStatus'] == 'Low').sum()):,}")
c3.metric("Average Ending Stock (L)", f"{data['EndingStock'].mean():,.0f}")

# ---------- 4. DATA MINING ----------
scaled = StandardScaler().fit_transform(data[FEATURES])
data["Cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled).astype(str)

# ---------- 5. TABS ----------
tab1, tab2, tab3 = st.tabs(["Overview", "Data Mining Results", "Recommendations"])

with tab1:
    left, mid, right = st.columns(3)
    with left:
        st.subheader("Stock Status")
        st.plotly_chart(px.pie(data, names="StockStatus"), use_container_width=True)
    with mid:
        st.subheader("Sales vs. Ending Stock")
        st.plotly_chart(px.scatter(data, x="Sales", y="EndingStock", color="StockStatus"), use_container_width=True)
    with right:
        st.subheader("Cluster Profiles")
        profile = data.groupby("Cluster")[FEATURES].mean().reset_index()
        st.plotly_chart(px.bar(profile, x="Cluster", y=FEATURES, barmode="group"), use_container_width=True)

    st.subheader("Ending Stock Over Time")
    trend = data.groupby(["Date", "FuelType"])["EndingStock"].sum().reset_index()
    st.plotly_chart(px.line(trend, x="Date", y="EndingStock", color="FuelType"), use_container_width=True)

with tab2:
    st.subheader("Classification: Random Forest")
    if data["StockStatus"].nunique() > 1 and len(data) > 30:
        X_train, X_test, y_train, y_test = train_test_split(
            data[FEATURES], data["StockStatus"], test_size=0.2, random_state=42
        )
        model = RandomForestClassifier(random_state=42).fit(X_train, y_train)
        pred = model.predict(X_test)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy_score(y_test, pred):.2%}")
        m2.metric("Precision", f"{precision_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        m3.metric("Recall", f"{recall_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        m4.metric("F1-Score", f"{f1_score(y_test, pred, average='weighted', zero_division=0):.2%}")

        labels = sorted(y_test.unique())
        cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=labels), index=labels, columns=labels)
        st.write("Confusion Matrix (rows = actual, columns = predicted)")
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues"), use_container_width=True)

        importance = pd.DataFrame({"Factor": FEATURES, "Importance": model.feature_importances_})
        st.write("Which factors matter most?")
        st.plotly_chart(px.bar(importance, x="Factor", y="Importance"), use_container_width=True)
    else:
        st.info("Not enough variety in the data to train the model. Try different filters.")

    st.subheader("Clustering: K-Means")
    st.dataframe(profile.round(0), use_container_width=True)

with tab3:
    st.subheader("Recommendations")
    for level, message in make_recommendations(data):
        getattr(st, level)(message)

    st.download_button("Download data with results (CSV)", data.to_csv(index=False), "fuel_report.csv")

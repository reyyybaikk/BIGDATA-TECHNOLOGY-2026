import streamlit as st
from pyspark.sql import SparkSession
import plotly.express as px
import pandas as pd
from sklearn.linear_model import LinearRegression
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

st.set_page_config(
    page_title="Traffic Dashboard",
    layout="wide"
)

st.title("🚦 Smart City AI Traffic Dashboard")

@st.cache_resource
def get_spark():
    return SparkSession.builder \
        .appName("Dashboard_App") \
        .getOrCreate()

spark = get_spark()

def load_parquet(folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)

    if not os.path.exists(path):
        st.error(f"⚠️ Folder data '{folder_name}' tidak ditemukan! Jalankan main script dulu.")
        st.stop()

    return spark.read.parquet(path).toPandas()

try:
    pdf = load_parquet("traffic")
    pdf_time = load_parquet("traffic_time")
    pdf_ml = load_parquet("ml_data")

except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()

locations = pdf["location"].unique()
selected_loc = st.sidebar.selectbox("Pilih Lokasi Analisis", locations)

filtered_pdf = pdf[pdf["location"] == selected_loc]

st.subheader("📊 Key Performance Indicators")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Kendaraan Semua Area", int(pdf["total_vehicle"].sum()))

with col2:
    st.metric(f"Total Kendaraan di {selected_loc}", int(filtered_pdf["total_vehicle"].sum()))

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    st.subheader("Traffic Time Series")

    pdf_time["start_time"] = pdf_time["window"].apply(
        lambda x: x[0] if isinstance(x, tuple) else x.start
    )

    fig_line = px.line(
        pdf_time,
        x="start_time",
        y="total_vehicle",
        color="location",
        markers=True,
        title="Tren Kepadatan Kendaraan per 10 Menit"
    )

    st.plotly_chart(fig_line, use_container_width=True)

with c2:
    st.subheader("🤖 AI Prediction - Linear Regression")

    ml_filtered = pdf_ml[pdf_ml["location"] == selected_loc]

    X = ml_filtered[["hour"]]
    y = ml_filtered["vehicle_count"]

    model = LinearRegression()
    model.fit(X, y)

    hour_input = st.slider(
        "Prediksi Jam Ke-",
        min_value=0,
        max_value=23,
        value=12
    )

    pred = model.predict([[hour_input]])

    st.success(
        f"Prediksi jumlah kendaraan pada jam {hour_input}:00 adalah **{int(pred[0])} kendaraan**"
    )

    pred_hours = pd.DataFrame({"hour": list(range(24))})
    pred_hours["prediction"] = model.predict(pred_hours[["hour"]])

    fig_pred = px.line(
        pred_hours,
        x="hour",
        y="prediction",
        markers=True,
        title="Visualisasi Tren Prediksi Kendaraan"
    )

    st.plotly_chart(fig_pred, use_container_width=True)
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Smart Traffic AI", layout="wide")

st.title("🚦 Smart City Traffic Dashboard")

# ============================
# LOAD DATA
# ============================
data_path = 'data/clean/traffic_smartcity_clean_v1.csv'
model_path = 'models/traffic_model_v1.pkl'

if not os.path.exists(data_path):
    st.error("File data tidak ditemukan!")
    st.stop()

if not os.path.exists(model_path):
    st.error("Model tidak ditemukan!")
    st.stop()

df = pd.read_csv(data_path)
model = joblib.load(model_path)

# ============================
# FEATURE ENGINEERING
# ============================
df['datetime'] = pd.to_datetime(df['datetime'])
df['hour'] = df['datetime'].dt.hour
df['day'] = df['datetime'].dt.dayofweek
df['lag1'] = df['traffic'].shift(1)
df = df.dropna()

# ============================
# METRICS
# ============================
col1, col2 = st.columns(2)

col1.metric("Avg Traffic", int(df['traffic'].mean()))
col2.metric("Max Traffic", int(df['traffic'].max()))

# ============================
# CHART
# ============================
st.subheader("Grafik Traffic")

fig, ax = plt.subplots()
ax.plot(df['traffic'].values)
ax.set_title("Traffic Over Time")
ax.set_xlabel("Index")
ax.set_ylabel("Jumlah Kendaraan")

st.pyplot(fig)

# ============================
# PREDICTION
# ============================
st.subheader("Prediksi Traffic")

hour = st.slider("Jam", 0, 23, 17)
day = st.slider("Hari (0=Senin, 6=Minggu)", 0, 6, 2)
lag1 = st.number_input("Traffic sebelumnya", 0, 1000, 120)

if st.button("Prediksi"):
    pred = model.predict([[hour, day, lag1]])
    st.success(f"Prediksi: {int(pred[0])} kendaraan")
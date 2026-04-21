import streamlit as st
import pandas as pd
import os
import glob
from streamlit_autorefresh import st_autorefresh

# ==================================
# CONFIG PAGE
# ==================================
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🚨",
    layout="wide"
)

# Auto refresh tiap 3 detik
st_autorefresh(interval=3000, key="refresh_dashboard")

# ==================================
# TITLE
# ==================================
st.title("🚨 Real-Time Fraud Detection Dashboard")
st.caption("Monitoring transaksi live dari Kafka + Spark Streaming")

# ==================================
# PATH OUTPUT SPARK
# ==================================
path = "stream_data/realtime_output"

# ==================================
# LOAD DATA
# ==================================
if os.path.exists(path):

    try:
        # Ambil semua file parquet
        files = glob.glob(f"{path}/*.parquet")

        # Filter file valid (>0 byte)
        files_valid = [f for f in files if os.path.getsize(f) > 0]

        if not files_valid:
            st.warning("Menunggu data realtime masuk...")
            st.stop()

        # Gabungkan semua file parquet
        df_list = [pd.read_parquet(f) for f in files_valid]
        df = pd.concat(df_list, ignore_index=True)

        if len(df) == 0:
            st.warning("Belum ada data.")
            st.stop()

        # ==================================
        # METRICS
        # ==================================
        col1, col2, col3 = st.columns(3)

        total_transaksi = len(df)

        if "status" in df.columns:
            total_fraud = len(df[df["status"] == "FRAUD"])
            total_normal = len(df[df["status"] == "NORMAL"])
        else:
            total_fraud = 0
            total_normal = 0

        col1.metric("Total Transaksi", total_transaksi)
        col2.metric("Fraud", total_fraud)
        col3.metric("Normal", total_normal)

        st.divider()

        # ==================================
        # CHART
        # ==================================
        if "status" in df.columns:
            st.subheader("📊 Statistik Fraud Detection")
            chart = df["status"].value_counts()
            st.bar_chart(chart)

        # ==================================
        # DATAFRAME
        # ==================================
        st.subheader("📄 10 Transaksi Terbaru")

        if "status" in df.columns:

            def warna_status(val):
                if val == "FRAUD":
                    return "background-color: red; color: white;"
                elif val == "NORMAL":
                    return "background-color: green; color: white;"
                return ""

            styled_df = df.tail(10).style.map(
                warna_status,
                subset=["status"]
            )

            st.dataframe(
                styled_df,
                use_container_width=True
            )

        else:
            st.dataframe(
                df.tail(10),
                use_container_width=True
            )

        # ==================================
        # DEBUG KOLOM
        # ==================================
        with st.expander("🔍 Lihat Struktur Data"):
            st.write(df.columns.tolist())

    except Exception as e:
        st.error(f"Error membaca data: {e}")

else:
    st.warning("Folder output Spark belum ditemukan.")
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="AutoMarket Smart Pricing",
    page_icon="🚗",
    layout="centered"
)

# Muat file model .pkl 
@st.cache_resource
def load_artifact():
    return joblib.load("xgboost_used_car_model.pkl")

try:
    artifact = load_artifact()
except FileNotFoundError:
    st.error("File `xgboost_used_car_model.pkl` tidak ditemukan. Pastikan file model berada di folder yang sama dengan `app.py`.")
    st.stop()

model = artifact["model"]
common_models = set(artifact["common_models"])

# Header aplikasi
st.title("🚗 AutoMarket Smart Pricing")
st.caption("Sistem Prediksi Harga Jual Mobil Bekas Menggunakan XGBoost Regressor Berbasis CRISP-DM")

# Sidebar untuk pengaturan kurs
with st.sidebar:
    st.header("⚙️ Pengaturan")
    kurs_idr = st.number_input("Kurs USD ke IDR (Rp)", min_value=10000, max_value=25000, value=16000, step=100)
    st.markdown("---")
    st.markdown("**Model Aktif:** XGBoost Regressor (Tuned)")
    st.markdown("**Test R²:** 0.8720 | **MAPE:** 18.61%")

# Pembagian 2 Tab
tab1, tab2 = st.tabs(["🔍 Prediksi Harga", "📊 Evaluasi Model"])

# ================= TAB 1: PREDIKSI HARGA =================
with tab1:
    st.subheader("Masukkan Spesifikasi Kendaraan")

    with st.form("form_prediksi"):
        col1, col2 = st.columns(2)

        with col1:
            brand = st.selectbox("Merek (Brand)", artifact["brands"])
            model_input = st.selectbox(
                "Model Mobil",
                ["Lainnya / Model Langka"] + artifact["common_models"]
            )
            model_year = st.number_input("Tahun Produksi", min_value=1974, max_value=2026, value=2019, step=1)
            milage_clean = st.number_input("Jarak Tempuh (Mil)", min_value=0, max_value=400000, value=45000, step=1000)
            horsepower = st.number_input("Tenaga Mesin (HP)", min_value=50.0, max_value=1000.0, value=250.0, step=5.0)

        with col2:
            engine_liter = st.number_input("Kapasitas Mesin (Liter)", min_value=0.8, max_value=8.4, value=2.5, step=0.1)
            fuel_type = st.selectbox("Jenis Bahan Bakar", artifact["fuel_types"])
            transmission = st.selectbox("Transmisi", artifact["transmissions"])
            accident = st.selectbox("Riwayat Kecelakaan", artifact["accidents"])
            clean_title = st.selectbox("Status Clean Title", artifact["clean_titles"])

        submit = st.form_submit_button("🔍 Prediksi Harga Wajar", use_container_width=True)

    if submit:
        # Feature engineering sesuai tahap Preprocessing di Colab (Part 2)
        car_age = max(2026 - model_year, 1)
        milage_per_year = milage_clean / car_age
        model_grouped = model_input if model_input in common_models else "Rare_Model"

        input_df = pd.DataFrame([{
            "model_year": int(model_year),
            "car_age": int(car_age),
            "milage_clean": float(milage_clean),
            "milage_per_year": float(milage_per_year),
            "horsepower": float(horsepower),
            "engine_liter": float(engine_liter),
            "brand": brand,
            "model_grouped": model_grouped,
            "fuel_type": fuel_type,
            "transmission": transmission,
            "accident": accident,
            "clean_title": clean_title,
        }])

        # Prediksi pada skala log lalu kembalikan ke USD dengan expm1
        pred_log = model.predict(input_df)[0]
        pred_usd = float(np.expm1(pred_log))
        pred_idr = pred_usd * kurs_idr

        # Rentang harga wajar berdasarkan MAPE model (18.61%)
        mape_ratio = 0.1861
        low_usd = pred_usd * (1 - mape_ratio)
        high_usd = pred_usd * (1 + mape_ratio)

        st.success("Hasil Estimasi Harga Wajar Berhasil Dihitung!")
        m1, m2 = st.columns(2)
        m1.metric("Estimasi Harga (USD)", f"${pred_usd:,.2f}")
        m2.metric("Estimasi Harga (IDR)", f"Rp {pred_idr:,.0f}".replace(",", "."))

        st.info(
            f"**Rentang Harga Wajar (±18.61% MAPE):** ${low_usd:,.2f} – ${high_usd:,.2f}\n\n"
            f"**Ringkasan Pemakaian:** Usia mobil {car_age} tahun | Rata-rata {milage_per_year:,.0f} mil/tahun"
        )

# ================= TAB 2: EVALUASI MODEL =================
with tab2:
    st.subheader("Perbandingan Hasil Evaluasi Model (Part 2)")

    eval_data = pd.DataFrame([
        {"Model": "Ridge (Baseline)", "Train R²": 0.7976, "Test R²": 0.7751, "Gap R²": 0.0225, "MAE ($)": 8594.80, "RMSE ($)": 17174.40, "MAPE (%)": 21.70, "Status": "Good Fit"},
        {"Model": "Random Forest", "Train R²": 0.9173, "Test R²": 0.7864, "Gap R²": 0.1309, "MAE ($)": 8618.61, "RMSE ($)": 16736.01, "MAPE (%)": 22.22, "Status": "Overfitting"},
        {"Model": "XGBoost (Terpilih)", "Train R²": 0.9561, "Test R²": 0.8720, "Gap R²": 0.0842, "MAE ($)": 6808.89, "RMSE ($)": 12957.63, "MAPE (%)": 18.61, "Status": "Good Fit Terbaik"},
    ])

    st.dataframe(eval_data, use_container_width=True, hide_index=True)

    st.markdown("**Grafik Perbandingan Train R² vs Test R²**")
    st.bar_chart(eval_data.set_index("Model")[["Train R²", "Test R²"]])

    st.caption(
        "XGBoost Regressor dipilih sebagai model final karena memberikan Test R² tertinggi (0.8720), "
        "tingkat error terendah (MAE $6,808.89 & MAPE 18.61%), serta tetap berada dalam kategori Good Fit."
    )
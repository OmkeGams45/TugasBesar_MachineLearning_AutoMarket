# AutoMarket Smart Pricing 🚗

Aplikasi web berbasis **Streamlit** untuk memprediksi harga wajar mobil bekas menggunakan model **XGBoost Regressor** (Tugas Besar Data Mining / Machine Learning).

## Fitur Utama
- **Prediksi Harga Wajar:** Estimasi harga dalam USD dan IDR (kurs dapat disesuaikan) beserta rentang harga berdasarkan MAPE (±18,61%).
- **Feature Engineering Otomatis:** Menghitung usia mobil dan rata-rata jarak tempuh per tahun secara otomatis dari input pengguna.
- **Evaluasi Model:** Perbandingan performa Ridge Regression, Random Forest Regressor, dan XGBoost Regressor (Test R² = 0,8720).

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py

# AutoMarket Smart Pricing

Aplikasi web berbasis **Streamlit** untuk memprediksi estimasi harga wajar mobil bekas secara *real-time* menggunakan model **XGBoost Regressor**. Proyek ini disusun sebagai bagian dari Tugas Besar mata kuliah Data Mining / Machine Learning (Part 3 — Implementasi & Deployment Model).

---

## Identitas Mahasiswa
- **Nama:** Muhammad Rafilham Aryadeca
- **NPM:** 202343501407
- **Kelas:** R7R

---

## Fitur Utama
1. **Prediksi Harga Wajar (USD & IDR):** Menghasilkan estimasi harga mobil bekas berdasarkan spesifikasi kendaraan, lengkap dengan konversi mata uang ke Rupiah (kurs dapat disesuaikan melalui *sidebar*).
2. **Rentang Harga Wajar:** Menampilkan batas bawah dan batas atas estimasi harga berdasarkan tingkat kesalahan rata-rata model (**±18,61% MAPE**).
3. **Feature Engineering Otomatis:** Menghitung usia kendaraan (`car_age`) dan rata-rata jarak tempuh per tahun (`milage_per_year`) secara otomatis dari input pengguna.
4. **Tab Evaluasi Model:** Menyajikan perbandingan performa antara model Ridge Regression, Random Forest Regressor, dan XGBoost Regressor sebagai dasar pemilihan model terbaik.

---

## Ringkasan Model Aktif
Berdasarkan hasil evaluasi pemodelan dari tahap sebelumnya, **XGBoost Regressor (Tuned)** dipilih sebagai model final karena memberikan performa terbaik dan berada pada kategori *Good Fit*:

| Metrik | Nilai |
| :--- | :--- |
| **Algoritma Final** | XGBoost Regressor (Tuned) |
| **Test R² Score** | `0.8720` |
| **MAPE** | `18.61%` |
| **Format Penyimpanan** | `xgboost_used_car_model.pkl` (Joblib) |

---

## Teknologi yang Digunakan
- **Bahasa Pemrograman:** Python 3.11
- **Framework Web:** Streamlit
- **Machine Learning & Data:** XGBoost, Scikit-Learn (`1.6.1`), Pandas, NumPy, Joblib
- **Dataset:** https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset

---

## Struktur Proyek
```text
TugasBesar_MachineLearning_AutoMarket/
├── app.py                        # Source code utama aplikasi Streamlit
├── xgboost_used_car_model.pkl    # Model terlatih hasil ekspor dari Google Colab
├── requirements.txt              # Daftar dependensi library Python
├── .gitignore                    # Daftar file/folder lokal yang diabaikan Git
└── README.md                     # Dokumentasi proyek
```

---

## Cara Menjalankan Secara Lokal

Disarankan menggunakan *environment* **Python 3.11** (misalnya melalui Conda) agar versi `scikit-learn` dan dependensi lainnya kompatibel dengan file model `.pkl`.

1. **Clone repository ini:**
   ```bash
   git clone [https://github.com/OmkeGams45/TugasBesar_MachineLearning_AutoMarket.git](https://github.com/OmkeGams45/TugasBesar_MachineLearning_AutoMarket.git)
   cd TugasBesar_MachineLearning_AutoMarket
   ```

2. **Buat dan aktifkan environment Conda (Python 3.11):**
   ```bash
   conda create -n automarket python=3.11 -y
   conda activate automarket
   ```

3. **Install seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

5. Buka browser dan akses alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`).

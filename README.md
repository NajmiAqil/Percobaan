# Percobaan

## Aplikasi Prediksi Random Forest

Aplikasi Streamlit yang memuat model Random Forest dari file `random_forest_regressor_model (1).pkl`, lalu memprediksi biaya medis tahunan dari form input tunggal.

## Menjalankan

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Model dan scaler disimpan bersama dalam file PKL. Aplikasi membaca daftar 10 fitur dari file model dan tidak melatih ulang model dari dataset.

Fitur input:

- `monthly_premium`
- `annual_premium`
- `total_claims_paid`
- `avg_claim_amount`
- `risk_score`
- `chronic_count`
- `is_high_risk`
- `days_hospitalized_last_3yrs`
- `hospitalizations_last_3yrs`
- `visits_last_year`

Nilai input tidak boleh kosong. Target prediksi adalah `annual_medical_cost`.

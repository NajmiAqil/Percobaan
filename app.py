from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("random_forest_regressor_model (1).pkl")
TARGET_COLUMN = "annual_medical_cost"
FEATURES = [
    "monthly_premium",
    "annual_premium",
    "total_claims_paid",
    "avg_claim_amount",
    "risk_score",
    "chronic_count",
    "is_high_risk",
    "days_hospitalized_last_3yrs",
    "hospitalizations_last_3yrs",
    "visits_last_year",
]

FEATURE_LABELS = {
    "monthly_premium": "Premi bulanan",
    "annual_premium": "Premi tahunan",
    "total_claims_paid": "Total klaim dibayar",
    "avg_claim_amount": "Rata-rata nilai klaim",
    "risk_score": "Skor risiko",
    "chronic_count": "Jumlah kondisi kronis",
    "is_high_risk": "Risiko tinggi",
    "days_hospitalized_last_3yrs": "Hari rawat inap (3 tahun terakhir)",
    "hospitalizations_last_3yrs": "Rawat inap (3 tahun terakhir)",
    "visits_last_year": "Kunjungan tahun lalu",
}

INTEGER_FEATURES = {
    "chronic_count",
    "days_hospitalized_last_3yrs",
    "hospitalizations_last_3yrs",
    "visits_last_year",
}
BINARY_FEATURES = {"is_high_risk"}


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    with MODEL_PATH.open("rb") as model_file:
        saved = pickle.load(model_file)
    if isinstance(saved, dict):
        return saved["model"], saved.get("scaler"), list(saved.get("features", FEATURES))
    return saved, None, list(FEATURES)


def prepare_input(values, feature_names):
    data = pd.DataFrame([values], columns=feature_names)
    for column in feature_names:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data.isna().any().any():
        raise ValueError("Semua input wajib diisi.")

    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Input tidak boleh berisi nilai tak hingga.")

    return data


def render_numeric_input(feature_name):
    is_integer = feature_name in INTEGER_FEATURES
    return st.number_input(
        FEATURE_LABELS[feature_name],
        value=None,
        placeholder="Masukkan nilai",
        step=1 if is_integer else 0.1,
        format="%d" if is_integer else "%.4f",
        key=f"input_{feature_name}",
    )


st.set_page_config(
    page_title="Health Cost AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg, #eef5f3 0%, #f7f9fc 100%); }
[data-testid="stHeader"] { height: 0; background: transparent; }
[data-testid="stSidebar"] { background: #102f3d; border-right: 0; }
[data-testid="stSidebar"] * { color: #edf7f5; }
[data-testid="stSidebar"] hr { opacity: .12; }
[data-testid="stSidebar"] [data-testid="stMetric"] { padding: 16px; border: 1px solid rgba(255,255,255,.1); border-radius: 14px; background: rgba(255,255,255,.06); }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #82dec7; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
.hero { position: relative; min-height: 220px; display: flex; align-items: center; overflow: hidden; margin-bottom: 24px; padding: 38px 44px; border-radius: 26px; color: white; background: linear-gradient(115deg, #0a3342 0%, #12615c 58%, #43a394 100%); box-shadow: 0 18px 45px rgba(29,72,78,.16); }
.hero::before { content:""; position:absolute; width:360px; height:360px; right:-130px; top:-190px; border-radius:50%; border:58px solid rgba(255,255,255,.055); }
.hero-content { position: relative; z-index: 2; }
.hero-badge { display:inline-block; margin-bottom:12px; padding:7px 12px; border:1px solid rgba(255,255,255,.16); border-radius:100px; background:rgba(255,255,255,.09); color:#bdebe0; font-size:11px; font-weight:800; letter-spacing:.14em; }
.hero h1 { margin:0; max-width:720px; color:white; font-family:'Manrope',sans-serif; font-size:clamp(34px,4vw,48px); line-height:1.08; letter-spacing:-.04em; }
.hero p { max-width:650px; margin:16px 0 0; color:#dcebea; font-size:16px; line-height:1.65; }
.hero-icon { position:absolute; z-index:2; right:58px; top:50%; transform:translateY(-50%); display:grid; width:112px; height:112px; place-items:center; border:1px solid rgba(255,255,255,.18); border-radius:50%; background:rgba(255,255,255,.10); color:#aee9da; font-size:72px; }
[data-testid="stForm"] { padding:28px; border:1px solid #dde8e5; border-radius:22px; background:rgba(255,255,255,.94); box-shadow:0 16px 38px rgba(40,78,76,.08); }
.section-title { min-height:68px; display:flex; align-items:center; gap:12px; margin-bottom:14px; padding:12px 14px; border:1px solid #e4eeeb; border-radius:14px; background:#f7faf9; }
.section-title > span { display:grid; width:42px; height:42px; place-items:center; border-radius:12px; background:#dff3ed; font-size:20px; }
.section-title div { display:flex; flex-direction:column; gap:2px; }
.section-title small { color:#849b96; font-size:10px; font-weight:800; letter-spacing:.12em; }
.section-title strong { color:#1d514b; font-family:'Manrope',sans-serif; font-size:17px; }
[data-testid="stForm"] [data-testid="stWidgetLabel"] p { color:#4a625d; font-size:13px; font-weight:700; }
[data-testid="stNumberInput"] input, [data-testid="stSelectbox"] [data-baseweb="select"] > div { min-height:46px; border-radius:10px!important; border-color:#dce7e4!important; background:#fbfdfc; color:#183a35; }
.form-divider { height:1px; margin:20px 0 16px; background:#edf2f1; }
div[data-testid="stFormSubmitButton"] button { height:54px; border:0; border-radius:12px; background:linear-gradient(135deg,#176c63,#3a9d8c); color:white; font-family:'Manrope',sans-serif; font-size:15px; font-weight:800; box-shadow:0 12px 24px rgba(25,108,99,.20); }
div[data-testid="stFormSubmitButton"] button:hover { transform:translateY(-1px); border:0; background:linear-gradient(135deg,#12584f,#2f8d7d); color:white; }
.result-panel { position:relative; overflow:hidden; margin-top:22px; padding:28px 32px; border:1px solid #d4e8e3; border-radius:20px; background:linear-gradient(135deg,#fff,#eff8f5); box-shadow:0 14px 34px rgba(40,78,76,.08); }
.result-panel::after { content:"✓"; position:absolute; right:30px; top:50%; transform:translateY(-50%); display:grid; width:64px; height:64px; place-items:center; border-radius:50%; background:#def3ed; color:#238a77; font-size:30px; }
.result-panel .label { color:#718983; font-size:12px; font-weight:800; letter-spacing:.12em; }
.result-panel .value { margin-top:7px; padding-right:80px; color:#176c63; font-family:'Manrope',sans-serif; font-size:clamp(28px,4vw,40px); font-weight:800; }
[data-testid="stAlert"] { border-radius:12px; }
.model-status { padding:16px 18px; border:1px solid rgba(255,255,255,.10); border-radius:14px; background:#111111; color:#ffffff; font-size:14px; font-weight:700; box-shadow:none; }
@media (max-width:900px) { .hero-icon{display:none} .hero{min-height:210px;padding:32px 28px} .hero h1{font-size:34px} }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🏥 Health Cost AI")
    st.markdown("**Dashboard Prediksi**")
    st.divider()
    st.markdown("**Status model**")
    st.markdown('<div class="model-status">✓ Model siap digunakan</div>', unsafe_allow_html=True)

if not MODEL_PATH.is_file():
    st.error(f"Model tidak ditemukan: {MODEL_PATH.name}")
    st.stop()

try:
    model, scaler, feature_names = load_model()
except Exception as error:
    st.error(f"Model tidak dapat dimuat: {error}")
    st.stop()

with st.sidebar:
    st.metric("Fitur input", len(feature_names))
    st.divider()
    st.caption("Masukkan data lengkap untuk hasil yang lebih akurat.")

st.markdown("""
<div class="hero">
    <div class="hero-content">
        <span class="hero-badge">PREDIKSI KESEHATAN</span>
        <h1>Estimasi Biaya Medis<br>Tahunan Anda</h1>
        <p>Dapatkan perkiraan biaya medis berdasarkan profil premi, klaim, risiko, dan riwayat kesehatan.</p>
    </div>
    <div class="hero-icon">+</div>
</div>
""", unsafe_allow_html=True)

feature_set = set(feature_names)
values = {}

with st.form("prediction_form"):
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-title"><span>💳</span><div><small>INFORMASI</small><strong>Premi & Klaim</strong></div></div>', unsafe_allow_html=True)
        for name in ["monthly_premium", "annual_premium", "total_claims_paid", "avg_claim_amount"]:
            if name in feature_set:
                values[name] = render_numeric_input(name)

    with right:
        st.markdown('<div class="section-title"><span>🩺</span><div><small>INFORMASI</small><strong>Risiko & Kesehatan</strong></div></div>', unsafe_allow_html=True)
        for name in ["risk_score", "chronic_count", "is_high_risk", "days_hospitalized_last_3yrs", "hospitalizations_last_3yrs", "visits_last_year"]:
            if name not in feature_set:
                continue
            if name in BINARY_FEATURES:
                selected = st.selectbox(FEATURE_LABELS[name], ["Pilih...", "Ya", "Tidak"], key=f"input_{name}")
                values[name] = None if selected == "Pilih..." else float(selected == "Ya")
            else:
                values[name] = render_numeric_input(name)

    st.markdown('<div class="form-divider"></div>', unsafe_allow_html=True)
    submitted = st.form_submit_button("Hitung Estimasi Biaya  →", type="primary", use_container_width=True)

if submitted:
    missing = [FEATURE_LABELS[name] for name, value in values.items() if value is None or pd.isna(value)]
    if missing:
        st.error("Lengkapi semua kolom: " + ", ".join(missing))
    else:
        try:
            model_input = prepare_input(values, feature_names)
            prediction_input = pd.DataFrame(scaler.transform(model_input), columns=feature_names) if scaler is not None else model_input
            prediction = float(np.asarray(model.predict(prediction_input)).reshape(-1)[0])
            st.markdown(f'<div class="result-panel"><div class="label">Estimasi biaya medis tahunan</div><div class="value">Rp {prediction:,.2f}</div></div>', unsafe_allow_html=True)
        except Exception as error:
            st.error(f"Prediksi gagal: {error}")
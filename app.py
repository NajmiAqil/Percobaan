from pathlib import Path

import joblib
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
    saved = joblib.load(MODEL_PATH)

    if isinstance(saved, dict):
        model = saved["model"]
        scaler = saved.get("scaler")
        feature_names = list(saved.get("features", FEATURES))
    else:
        model = saved
        scaler = None
        feature_names = list(FEATURES)

    return model, scaler, feature_names


def prepare_input(values: dict[str, float], feature_names: list[str]) -> pd.DataFrame:
    model_input = pd.DataFrame([values], columns=feature_names)

    for column in feature_names:
        model_input[column] = pd.to_numeric(model_input[column], errors="coerce")

    if model_input.isna().any().any():
        raise ValueError("Semua input wajib diisi dengan nilai angka.")

    numeric_values = model_input.to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Input tidak boleh berisi nilai tak hingga.")

    return model_input


def render_numeric_input(feature_name: str):
    is_integer = feature_name in INTEGER_FEATURES
    return st.number_input(
        FEATURE_LABELS[feature_name],
        value=None,
        placeholder="Masukkan nilai",
        step=1 if is_integer else 0.1,
        format="%d" if is_integer else "%.4f",
        key=f"input_{feature_name}",
    )


def render_form(feature_names: list[str]) -> dict[str, float] | None:
    feature_set = set(feature_names)
    values = {}

    with st.form("prediction_form"):
        left, right = st.columns(2)

        sections = [
            (
                left,
                "Premi & klaim",
                ["monthly_premium", "annual_premium", "total_claims_paid", "avg_claim_amount"],
            ),
            (
                right,
                "Risiko & kesehatan",
                [
                    "risk_score",
                    "chronic_count",
                    "is_high_risk",
                    "days_hospitalized_last_3yrs",
                    "hospitalizations_last_3yrs",
                    "visits_last_year",
                ],
            ),
        ]

        for column, title, section_features in sections:
            with column:
                st.subheader(title)
                for feature_name in section_features:
                    if feature_name not in feature_set:
                        continue

                    if feature_name in BINARY_FEATURES:
                        selected = st.selectbox(
                            FEATURE_LABELS[feature_name],
                            options=["Pilih...", "Ya", "Tidak"],
                            index=0,
                            key=f"input_{feature_name}",
                        )
                        if selected == "Pilih...":
                            values[feature_name] = None
                        else:
                            values[feature_name] = float(selected == "Ya")
                    else:
                        values[feature_name] = render_numeric_input(feature_name)

        submitted = st.form_submit_button(
            "Jalankan prediksi", type="primary", use_container_width=True
        )

    if not submitted:
        return None

    missing = [
        FEATURE_LABELS[name]
        for name, value in values.items()
        if value is None or pd.isna(value)
    ]
    if missing:
        st.error("Lengkapi semua input: " + ", ".join(missing))
        return None

    return values


st.set_page_config(
    page_title="Prediksi Biaya Medis",
    page_icon="🏥",
    layout="wide",
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #eef7f5 0%, #f8fbff 55%, #edf4ff 100%);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .hero {
        padding: 28px 32px;
        margin-bottom: 18px;
        border-radius: 22px;
        color: white;
        background: linear-gradient(135deg, #087f6d 0%, #16a085 58%, #4db5b0 100%);
        box-shadow: 0 14px 34px rgba(8, 127, 109, 0.16);
    }

    .hero h1 {
        margin: 0;
        font-size: 38px;
        line-height: 1.15;
    }

    .hero p {
        margin: 8px 0 0;
        opacity: 0.92;
        font-size: 16px;
    }

    [data-testid="stForm"] {
        padding: 24px;
        border: 1px solid rgba(31, 107, 94, 0.10);
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 10px 30px rgba(42, 74, 78, 0.08);
    }

    [data-testid="stSubheader"] {
        color: #155f54;
    }

    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] {
        border-radius: 10px;
    }

    div[data-testid="stFormSubmitButton"] button {
        height: 48px;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(135deg, #087f6d, #159b83);
        color: white;
        font-weight: 700;
        box-shadow: 0 8px 18px rgba(8, 127, 109, 0.18);
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        border: 0;
        background: linear-gradient(135deg, #076b5d, #118973);
        color: white;
    }

    .result-card {
        margin-top: 20px;
        padding: 26px;
        border-radius: 20px;
        border: 1px solid #b8ddd5;
        background: linear-gradient(135deg, #ffffff, #effaf7);
        box-shadow: 0 12px 28px rgba(42, 74, 78, 0.08);
    }

    .result-card .label {
        color: #52736d;
        font-size: 14px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .result-card .value {
        margin-top: 6px;
        color: #087f6d;
        font-size: 34px;
        font-weight: 800;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>Prediksi Biaya Medis Tahunan</h1>
    <p>Masukkan data premi, klaim, risiko, dan riwayat kesehatan untuk mendapatkan estimasi biaya medis.</p>
</div>
""", unsafe_allow_html=True)

st.caption("🏥 Model Random Forest Regressor • 10 fitur input")

if not MODEL_PATH.is_file():
    st.error(f"Model tidak ditemukan: {MODEL_PATH.name}")
    st.stop()

try:
    model, scaler, feature_names = load_model()
except Exception as error:
    st.error(f"Model tidak dapat dimuat: {error}")
    st.stop()

manual_values = render_form(feature_names)

if manual_values is not None:
    try:
        model_input = prepare_input(manual_values, feature_names)

        if scaler is not None:
            scaled_values = scaler.transform(model_input)
            prediction_input = pd.DataFrame(scaled_values, columns=feature_names)
        else:
            prediction_input = model_input

        prediction = float(np.asarray(model.predict(prediction_input)).reshape(-1)[0])
        st.markdown("""
        <div class="result-card">
            <div class="label">Estimasi biaya medis tahunan</div>
            <div class="value">Rp {:,.2f}</div>
        </div>
        """.format(prediction), unsafe_allow_html=True)
    except Exception as error:
        st.error(f"Prediksi gagal: {error}")
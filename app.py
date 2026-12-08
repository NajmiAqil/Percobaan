from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

from featurelib import MODEL_COLS, age_to_group

try:
    import joblib
except ModuleNotFoundError:
    joblib = None


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "annual_cost_prediction_model.pkl"
STYLE_PATH = BASE_DIR / "Style.css"


FORM_SECTIONS = [
    ("", "Kolom kiri", [
        "age", "smoker_status", "chronic_count", "systolic_bp",
        "diastolic_bp", "hba1c", "medication_count",
    ]),
    ("", "Kolom kanan", [
        "annual_premium", "total_claims_paid", "risk_score",
        "visits_last_year", "days_hospitalized_last_3yrs",
        "total_medical_procedures", "had_major_procedure",
    ]),
]

FEATURE_LABELS = {
    "age": "Age",
    "annual_premium": "Annual premium (USD)",
    "smoker_status": "Smoker status",
    "total_claims_paid": "Total claims paid (USD)",
    "chronic_count": "Has a chronic condition",
    "risk_score": "Risk score (0 to 1)",
    "systolic_bp": "Systolic blood pressure",
    "diastolic_bp": "Diastolic blood pressure",
    "hba1c": "HbA1c",
    "visits_last_year": "Doctor visits last year",
    "days_hospitalized_last_3yrs": "Days hospitalized (last 3 years)",
    "total_medical_procedures": "Total medical procedures",
    "medication_count": "Number of medications",
    "had_major_procedure": "Had a major procedure",
}

BINARY_FEATURES = {"chronic_count", "had_major_procedure"}


# ---------------------------------------------------------------------------
# Model dan data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    """Muat model pipeline yang disimpan dengan joblib."""
    if joblib is not None:
        return joblib.load(MODEL_PATH)

    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def prepare_input(values):
    """Susun satu baris DataFrame dengan urutan kolom MODEL_COLS."""
    row = pd.DataFrame([{
        "annual_premium": values["annual_premium"],
        "total_claims_paid": values["total_claims_paid"],
        "risk_score": values["risk_score"],
        "visits_last_year": values["visits_last_year"],
        "days_hospitalized_last_3yrs": values["days_hospitalized_last_3yrs"],
        "medication_count": values["medication_count"],
        "had_major_procedure": values["had_major_procedure"],
        "total_procedure": values["total_medical_procedures"],
        "smoker": values["smoker_status"],
        "age_group": age_to_group(values["age"]),
        "has_chronic": values["chronic_count"],
        "systolic_bp": values["systolic_bp"],
        "diastolic_bp": values["diastolic_bp"],
        "hba1c": values["hba1c"],
    }])[MODEL_COLS]

    if row.isna().any().any():
        raise ValueError("Semua input wajib diisi.")

    return row


def predict_cost(model, values):
    model_input = prepare_input(values)
    prediction = float(model.predict(model_input)[0])
    return max(prediction, 0.0)


# ---------------------------------------------------------------------------
# Komponen tampilan
# ---------------------------------------------------------------------------
def load_styles():
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-content">
                <h1>Annual Medical Cost Estimator</h1>
                <p>Estimate based on a public insurance dataset. For learning purposes only, not medical or financial advice.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input(name):
    """Tampilkan widget yang sesuai dengan jenis fitur."""
    label = FEATURE_LABELS[name]
    key = f"input_{name}"

    defaults = {
        "age": 45,
        "annual_premium": 460.0,
        "total_claims_paid": 0.0,
        "systolic_bp": 118,
        "diastolic_bp": 74,
        "hba1c": 5.40,
        "medication_count": 1,
        "visits_last_year": 2,
        "days_hospitalized_last_3yrs": 0,
        "total_medical_procedures": 0,
    }

    if name == "smoker_status":
        return st.selectbox(label, ["Never", "Former", "Current"], index=0, key=key)

    if name == "risk_score":
        return st.slider(label, 0.0, 1.0, 0.50, step=0.01, key=key)

    if name in BINARY_FEATURES:
        return float(st.checkbox(label, value=False, key=key))

    limits = {
        "age": (0, 100, 1),
        "annual_premium": (200.0, 11000.0, 10.0),
        "total_claims_paid": (0.0, 75000.0, 50.0),
        "systolic_bp": (60, 190, 1),
        "diastolic_bp": (40, 120, 1),
        "hba1c": (3.0, 12.0, 0.1),
        "medication_count": (0, 11, 1),
        "visits_last_year": (0, 25, 1),
        "days_hospitalized_last_3yrs": (0, 21, 1),
        "total_medical_procedures": (0, 22, 1),
    }

    minimum, maximum, step = limits[name]
    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=defaults.get(name, minimum),
        step=step,
        format="%d" if step == 1 else "%.1f",
        key=key,
    )


def render_form(feature_names):
    """Tampilkan formulir, lalu kembalikan (isian, status_tombol)."""
    values = {}

    with st.form("prediction_form"):
        columns = st.columns(len(FORM_SECTIONS), gap="medium")

        for column, (icon, title, names) in zip(columns, FORM_SECTIONS):
            with column:
                for name in names:
                    values[name] = render_input(name)

        submitted = st.form_submit_button(
            "Predict",
            type="primary",
            use_container_width=False,
        )

    return values, submitted


def render_result(prediction, age_group):
    st.markdown(
        '<div class="result-panel">'
        '<div class="label">Estimated annual medical cost (USD)</div>'
        f'<div class="value">{prediction:,.0f}</div>'
        f'<div class="result-note">Age group used by the model: {age_group}. '
        'This model relies heavily on the annual premium, and its predictions are off by about 15% on average.</div>'
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Aplikasi utama
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Annual Medical Cost Estimator",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    load_styles()

    if not MODEL_PATH.is_file():
        st.error("Model belum tersedia. Ekspor model notebook sebagai annual_cost_prediction_model.pkl.")
        st.stop()

    try:
        model = load_model()
    except Exception as error:
        st.error(f"Model tidak dapat dimuat: {error}")
        st.stop()

    render_hero()
    values, submitted = render_form(MODEL_COLS)

    if not submitted:
        return

    missing = [
        FEATURE_LABELS[name]
        for name, value in values.items()
        if value is None or pd.isna(value)
    ]
    if missing:
        st.error("Lengkapi semua kolom: " + ", ".join(missing))
        return

    try:
        prediction = predict_cost(model, values)
        render_result(prediction, age_to_group(values["age"]))
    except Exception as error:
        st.error(f"Prediksi gagal: {error}")


if __name__ == "__main__":
    main()
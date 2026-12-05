from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "random_forest_regressor_model (1).pkl"
STYLE_PATH = BASE_DIR / "Style.css"

# Kolom formulir: (ikon, judul, daftar fitur)
FORM_SECTIONS = [
    (
        "💳",
        "Premi & Klaim",
        [
            "monthly_premium",
            "annual_premium",
            "total_claims_paid",
            "avg_claim_amount",
        ],
    ),
    (
        "🩺",
        "Risiko & Kesehatan",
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

# Urutan fitur default, dipakai jika file model tidak menyimpannya
DEFAULT_FEATURES = [name for _, _, names in FORM_SECTIONS for name in names]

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


# ---------------------------------------------------------------------------
# Model dan data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    """Kembalikan (model, scaler, nama_fitur) dari file pickle."""
    saved = joblib.load(MODEL_PATH)

    if isinstance(saved, dict):
        features = list(saved.get("features", DEFAULT_FEATURES))
        return saved["model"], saved.get("scaler"), features

    return saved, None, list(DEFAULT_FEATURES)


def prepare_input(values, feature_names):
    """Ubah isian formulir menjadi DataFrame satu baris yang tervalidasi."""
    data = pd.DataFrame([values], columns=feature_names)
    data = data.apply(pd.to_numeric, errors="coerce")

    if data.isna().any().any():
        raise ValueError("Semua input wajib diisi.")

    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Input tidak boleh berisi nilai tak hingga.")

    return data


def predict_cost(model, scaler, values, feature_names):
    """Hitung estimasi biaya medis tahunan."""
    model_input = prepare_input(values, feature_names)

    if scaler is not None:
        model_input = pd.DataFrame(
            scaler.transform(model_input), columns=feature_names
        )

    return float(np.asarray(model.predict(model_input)).reshape(-1)[0])


# ---------------------------------------------------------------------------
# Komponen tampilan
# ---------------------------------------------------------------------------
def load_styles():
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_header():
    with st.sidebar:
        st.markdown("### 🏥 Health Cost AI")
        st.markdown("**Dashboard Prediksi**")
        st.divider()


def render_sidebar_status(feature_count):
    with st.sidebar:
        st.markdown("**Status model**")
        st.markdown(
            '<div class="model-status">✓ Model siap digunakan</div>',
            unsafe_allow_html=True,
        )
        st.metric("Fitur input", feature_count)
        st.divider()
        st.caption("Masukkan data lengkap untuk hasil yang lebih akurat.")


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-content">
                <span class="hero-badge">PREDIKSI KESEHATAN</span>
                <h1>Estimasi Biaya Medis<br>Tahunan Anda</h1>
                <p>Dapatkan perkiraan biaya medis berdasarkan profil premi,
                klaim, risiko, dan riwayat kesehatan.</p>
            </div>
            <div class="hero-icon">+</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(icon, title):
    st.markdown(
        f'<div class="section-title"><span>{icon}</span>'
        f"<div><small>INFORMASI</small><strong>{title}</strong></div></div>",
        unsafe_allow_html=True,
    )


def render_input(name):
    """Tampilkan widget yang sesuai dengan jenis fitur."""
    label = FEATURE_LABELS[name]
    key = f"input_{name}"

    if name in BINARY_FEATURES:
        selected = st.selectbox(label, ["Pilih...", "Ya", "Tidak"], key=key)
        return None if selected == "Pilih..." else float(selected == "Ya")

    is_integer = name in INTEGER_FEATURES
    return st.number_input(
        label,
        value=None,
        placeholder="Masukkan nilai",
        step=1 if is_integer else 0.1,
        format="%d" if is_integer else "%.4f",
        key=key,
    )


def render_form(feature_names):
    """Tampilkan formulir, lalu kembalikan (isian, status_tombol)."""
    values = {}

    with st.form("prediction_form"):
        columns = st.columns(len(FORM_SECTIONS), gap="large")

        for column, (icon, title, names) in zip(columns, FORM_SECTIONS):
            with column:
                render_section_title(icon, title)
                for name in names:
                    if name in feature_names:
                        values[name] = render_input(name)

        st.markdown('<div class="form-divider"></div>', unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Hitung Estimasi Biaya  →",
            type="primary",
            use_container_width=True,
        )

    return values, submitted


def render_result(prediction):
    st.markdown(
        '<div class="result-panel">'
        '<div class="label">Estimasi biaya medis tahunan</div>'
        f'<div class="value">Rp {prediction:,.2f}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Aplikasi utama
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Health Cost AI",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_styles()
    render_sidebar_header()

    if not MODEL_PATH.is_file():
        st.error(f"Model tidak ditemukan: {MODEL_PATH.name}")
        st.stop()

    try:
        model, scaler, feature_names = load_model()
    except Exception as error:
        st.error(f"Model tidak dapat dimuat: {error}")
        st.stop()

    render_sidebar_status(len(feature_names))
    render_hero()
    values, submitted = render_form(feature_names)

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
        render_result(predict_cost(model, scaler, values, feature_names))
    except Exception as error:
        st.error(f"Prediksi gagal: {error}")


if __name__ == "__main__":
    main()
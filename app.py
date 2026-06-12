import os
import pickle

import numpy as np
import streamlit as st

from utils.pdf_generator import generate_combined_pdf

# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CKD Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: linear-gradient(135deg, #f7fbff 0%, #eef7f6 45%, #f9fbff 100%);
        }

        .main-header {
            padding: 2rem;
            border-radius: 24px;
            background: linear-gradient(135deg, #0f766e 0%, #0891b2 100%);
            color: white;
            box-shadow: 0 18px 45px rgba(15, 118, 110, 0.18);
            margin-bottom: 1.5rem;
        }

        .main-header h1 {
            font-size: 2.5rem;
            margin-bottom: 0.4rem;
            font-weight: 800;
        }

        .main-header p {
            font-size: 1rem;
            opacity: 0.95;
            margin-bottom: 0;
        }

        .info-card {
            padding: 1.2rem;
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(15, 118, 110, 0.12);
            box-shadow: 0 10px 30px rgba(2, 44, 34, 0.06);
            height: 100%;
        }

        .info-card h3 {
            margin: 0 0 0.5rem 0;
            color: #0f766e;
            font-size: 1.05rem;
        }

        .info-card p {
            margin: 0;
            color: #475569;
            font-size: 0.92rem;
        }

        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0f172a;
            margin: 1rem 0 0.6rem 0;
        }

        .risk-card {
            padding: 1.5rem;
            border-radius: 22px;
            text-align: center;
            color: white;
            margin-top: 1rem;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.15);
        }

        .risk-low {
            background: linear-gradient(135deg, #16a34a, #22c55e);
        }

        .risk-moderate {
            background: linear-gradient(135deg, #f59e0b, #f97316);
        }

        .risk-high {
            background: linear-gradient(135deg, #dc2626, #ef4444);
        }

        .risk-card h2 {
            margin-bottom: 0.35rem;
            font-size: 2rem;
        }

        .risk-card p {
            margin-bottom: 0;
            font-size: 0.95rem;
            opacity: 0.95;
        }

        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.25);
            padding: 1rem;
            border-radius: 18px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        }

        .stButton > button {
            border-radius: 14px;
            border: 0;
            background: linear-gradient(135deg, #0f766e, #0891b2);
            color: white;
            font-weight: 700;
            padding: 0.75rem 1.2rem;
            box-shadow: 0 12px 25px rgba(8, 145, 178, 0.22);
        }

        .stDownloadButton > button {
            border-radius: 14px;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    with open("models/ckd_model.pkl", "rb") as file:
        lab_model = pickle.load(file)

    with open("models/ckd_symptom_model.pkl", "rb") as file:
        symptom_model = pickle.load(file)

    return lab_model, symptom_model


lab_model, symptom_model = load_models()
os.makedirs("reports", exist_ok=True)

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 CKD Screening")
    st.write("AI-based kidney disease risk assessment using symptoms and basic lab values.")
    st.markdown("---")
    st.markdown("### Project Modules")
    st.write("✅ Symptom-based prediction")
    st.write("✅ Lab-test-based prediction")
    st.write("✅ Combined risk assessment")
    st.write("✅ Downloadable PDF report")
    st.markdown("---")
    st.info("This tool is for screening/demo purpose only. Please consult a medical professional for diagnosis.")

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>Chronic Kidney Disease Prediction System</h1>
        <p>Modern ML-powered healthcare dashboard for CKD risk screening, patient insights, and report generation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

card1, card2, card3 = st.columns(3)
with card1:
    st.markdown(
        """
        <div class="info-card">
            <h3>🧠 Machine Learning</h3>
            <p>Uses trained ML models to estimate CKD risk from symptom and lab inputs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with card2:
    st.markdown(
        """
        <div class="info-card">
            <h3>📊 Smart Assessment</h3>
            <p>Combines clinical indicators and symptom patterns for better screening output.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with card3:
    st.markdown(
        """
        <div class="info-card">
            <h3>📄 PDF Report</h3>
            <p>Generates a clean patient report with selected symptoms, lab data, and result.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div class='section-title'>Patient Information</div>", unsafe_allow_html=True)
patient_col1, patient_col2 = st.columns([2, 1])
with patient_col1:
    name = st.text_input("Patient Name", placeholder="Enter patient name")
with patient_col2:
    patient_id = st.text_input("Patient ID / Case No. (optional)", placeholder="CKD-001")

# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🩺 Symptoms", "🧪 Lab Test", "📌 Summary"])

with tab1:
    st.markdown("<div class='section-title'>Select Patient Symptoms</div>", unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)

    with s1:
        fatigue = st.checkbox("Fatigue")
        swelling = st.checkbox("Swelling")
    with s2:
        appetite = st.checkbox("Loss of appetite")
        nausea = st.checkbox("Nausea")
    with s3:
        urination = st.checkbox("Frequent urination")
        blood = st.checkbox("Blood in urine")
    with s4:
        bp = st.checkbox("High BP")
        diabetes = st.checkbox("Diabetes")

with tab2:
    st.markdown("<div class='section-title'>Enter Lab Test Details</div>", unsafe_allow_html=True)
    l1, l2, l3, l4 = st.columns(4)

    with l1:
        age = st.number_input("Age", min_value=1, max_value=100, value=35)
    with l2:
        bp_val = st.number_input("Blood Pressure", min_value=50, max_value=200, value=120)
    with l3:
        sc = st.number_input("Serum Creatinine", min_value=0.1, max_value=10.0, value=1.2, step=0.1)
    with l4:
        hemo = st.number_input("Hemoglobin", min_value=5.0, max_value=20.0, value=13.5, step=0.1)

with tab3:
    selected_symptoms = [
        symptom
        for symptom, value in {
            "Fatigue": fatigue,
            "Swelling": swelling,
            "Loss of Appetite": appetite,
            "Nausea": nausea,
            "Frequent Urination": urination,
            "Blood in Urine": blood,
            "High BP": bp,
            "Diabetes": diabetes,
        }.items()
        if value
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Symptoms", len(selected_symptoms))
    m2.metric("Age", age)
    m3.metric("Blood Pressure", bp_val)
    m4.metric("Creatinine", sc)

    st.write("**Selected Symptoms:**", ", ".join(selected_symptoms) if selected_symptoms else "No symptoms selected")

# -----------------------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------------------
st.markdown("---")
predict_col, reset_col = st.columns([1, 4])

with predict_col:
    predict_clicked = st.button("🔍 Predict Risk", use_container_width=True)

if predict_clicked:
    if not name.strip():
        st.warning("Please enter patient name before prediction.")
    else:
        symptom_input = np.array(
            [[
                int(fatigue),
                int(swelling),
                int(appetite),
                int(nausea),
                int(urination),
                int(blood),
                int(bp),
                int(diabetes),
            ]]
        )

        lab_input = np.array(
            [[age, bp_val, 1.02, 1, 0, 120, 40, sc, 135, 4.5, hemo, 40, 8000, 5]]
        )

        symptom_pred = symptom_model.predict(symptom_input)[0]
        lab_pred = lab_model.predict(lab_input)[0]

        if symptom_pred == 1 and lab_pred == 1:
            result = "High Risk"
            risk_class = "risk-high"
            message = "Both symptom and lab models indicate CKD risk. Medical consultation is strongly recommended."
        elif symptom_pred == 1 or lab_pred == 1:
            result = "Moderate Risk"
            risk_class = "risk-moderate"
            message = "One model indicates possible CKD risk. Further clinical evaluation is recommended."
        else:
            result = "Low Risk"
            risk_class = "risk-low"
            message = "Current inputs show lower CKD risk. Continue regular health monitoring."

        st.markdown(
            f"""
            <div class="risk-card {risk_class}">
                <h2>{result}</h2>
                <p>{message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.session_state["report"] = {
            "name": name,
            "patient_id": patient_id,
            "symptoms": selected_symptoms,
            "lab_data": {
                "Age": age,
                "Blood Pressure": bp_val,
                "Creatinine": sc,
                "Hemoglobin": hemo,
            },
            "result": result,
        }

# -----------------------------------------------------------------------------
# Report Download
# -----------------------------------------------------------------------------
if "report" in st.session_state:
    st.markdown("<div class='section-title'>Download Patient Report</div>", unsafe_allow_html=True)

    if st.button("📄 Generate PDF Report"):
        pdf_path = generate_combined_pdf(
            st.session_state["report"]["name"],
            st.session_state["report"]["symptoms"],
            st.session_state["report"]["lab_data"],
            st.session_state["report"]["result"],
        )

        with open(pdf_path, "rb") as file:
            st.download_button(
                "⬇ Download CKD Report",
                file,
                file_name=os.path.basename(pdf_path),
                mime="application/pdf",
                use_container_width=True,
            )

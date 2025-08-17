import streamlit as st
import joblib
import numpy as np

# Custom CSS for modern look
st.markdown(
    """
    <style>
    body {
        background-color: #f5f5f5;
    }
    .main {
        background-color: #fff8f0;
        border-radius: 12px;
        padding: 2rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.07);
        margin-top: 2rem;
    }
    .stButton>button {
        background-color: #b8860b;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 2rem;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background-color: #a67c00;
        color: #fffbe6;
    }
    .stTextInput>div>input, .stNumberInput>div>input {
        border-radius: 8px;
        border: 1px solid #b8860b;
        background-color: #fffbe6;
    }
    .stSelectbox>div>div>div>div {
        border-radius: 8px;
        border: 1px solid #b8860b;
        background-color: #fffbe6;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🩺 Kidney Disease Prediction 🧑‍⚕️")
st.markdown("""
#### Enter Patient Details
""")

# Input fields
with st.form("input_form"):
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    creatinine = st.number_input("Creatinine Level (mg/dL)", min_value=0.0, max_value=20.0, value=1.0, format="%.2f")
    bun = st.number_input("BUN (mg/dL)", min_value=0.0, max_value=200.0, value=15.0, format="%.2f")
    diabetes = st.radio("Does the person have Diabetes?", ["No", "Yes"], horizontal=True)
    hypertension = st.radio("Does the person have Hypertension?", ["No", "Yes"], horizontal=True)
    gfr = st.number_input("GFR (mL/min/1.73m²)", min_value=0.0, max_value=200.0, value=90.0, format="%.2f")
    urine_output = st.number_input("Urine Output (mL/day)", min_value=0.0, max_value=10000.0, value=1500.0, format="%.2f")
    submit = st.form_submit_button("Predict CKD Status")

if submit:
    # Preprocess categorical inputs
    diabetes_val = 1 if diabetes == "Yes" else 0
    hypertension_val = 1 if hypertension == "Yes" else 0
    # Prepare input for model
    input_features = np.array([[age, creatinine, bun, diabetes_val, hypertension_val, gfr, urine_output]])
    # Load model
    model = joblib.load("logistic_regression_model.pkl")
    pred = model.predict(input_features)[0]
    ckd_status = "Yes" if pred == 1 else "No"
    emoji = "😢" if ckd_status == "Yes" else "😊"
    st.markdown(f"## Person has kidney disease: <span style='color:{'#b8860b' if ckd_status=='Yes' else '#228B22'}'>{ckd_status}</span> {emoji}", unsafe_allow_html=True) 
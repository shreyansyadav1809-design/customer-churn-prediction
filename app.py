import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="ChurnAI | Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #f8fafc;
    }

    .main-title {
        font-size: 45px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #64748b;
        margin-bottom: 30px;
    }

    .result-card {
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    .high-risk {
        background: #fee2e2;
        border: 2px solid #ef4444;
    }

    .low-risk {
        background: #dcfce7;
        border: 2px solid #22c55e;
    }

    .result-title {
        font-size: 30px;
        font-weight: 800;
    }

    .probability {
        font-size: 48px;
        font-weight: 800;
        margin: 10px;
    }

    .info-box {
        padding: 20px;
        border-radius: 15px;
        background: white;
        border: 1px solid #e2e8f0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# MODEL PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


try:

    model = load_model()

except Exception as e:

    st.error("❌ Model could not be loaded.")

    st.write("Expected model location:")

    st.code(str(MODEL_PATH))

    st.write("Error:")

    st.code(str(e))

    st.stop()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">📊 ChurnAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered Customer Churn Prediction & Risk Analysis'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("👤 Customer Details")

st.sidebar.write(
    "Enter customer information and generate an AI-powered churn prediction."
)

st.sidebar.divider()


# =========================================================
# CUSTOMER PROFILE
# =========================================================

st.subheader("👤 Customer Profile")

col1, col2, col3 = st.columns(3)


with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35,
        step=1
    )


with col2:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )


with col3:

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12,
        step=1
    )


# =========================================================
# BILLING INFORMATION
# =========================================================

st.subheader("💳 Billing Information")

col1, col2, col3 = st.columns(3)


with col1:

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=1000.0,
        value=70.0,
        step=1.0
    )


with col2:

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=100000.0,
        value=float(70 * 12),
        step=10.0
    )


with col3:

    contract_type = st.selectbox(
        "Contract Type",
        [
            "Month-to-Month",
            "One-Year",
            "Two-Year"
        ]
    )


# =========================================================
# SERVICES
# =========================================================

st.subheader("🌐 Services")

col1, col2 = st.columns(2)


with col1:

    internet_service = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber Optic",
            "None"
        ]
    )


with col2:

    tech_support = st.selectbox(
        "Tech Support",
        [
            "Yes",
            "No"
        ]
    )


# =========================================================
# CUSTOMER SUMMARY
# =========================================================

st.divider()

st.subheader("📋 Customer Summary")

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)


with summary_col1:

    st.metric(
        "Age",
        f"{age}"
    )


with summary_col2:

    st.metric(
        "Tenure",
        f"{tenure} months"
    )


with summary_col3:

    st.metric(
        "Monthly Charges",
        f"${monthly_charges:,.2f}"
    )


with summary_col4:

    st.metric(
        "Contract",
        contract_type
    )


# =========================================================
# PREDICT BUTTON
# =========================================================

st.divider()

predict_button = st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True,
    type="primary"
)


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    try:

        # -------------------------------------------------
        # CREATE RAW INPUT
        # -------------------------------------------------

        input_data = pd.DataFrame({

            "Age": [age],

            "Gender": [gender],

            "Tenure": [tenure],

            "MonthlyCharges": [monthly_charges],

            "ContractType": [contract_type],

            "InternetService": [internet_service],

            "TotalCharges": [total_charges],

            "TechSupport": [tech_support]

        })


        # -------------------------------------------------
        # ENCODING
        # -------------------------------------------------

        input_data = pd.get_dummies(
            input_data,
            columns=[
                "Gender",
                "ContractType",
                "InternetService",
                "TechSupport"
            ]
        )


        # -------------------------------------------------
        # MATCH MODEL FEATURES
        # -------------------------------------------------

        if hasattr(model, "feature_names_in_"):

            training_columns = list(
                model.feature_names_in_
            )

            input_data = input_data.reindex(
                columns=training_columns,
                fill_value=0
            )


        # -------------------------------------------------
        # PREDICTION
        # -------------------------------------------------

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(
            input_data
        )[0][1]

        probability_percentage = probability * 100


        # =================================================
        # RESULT
        # =================================================

        st.divider()

        st.subheader("🎯 Prediction Result")


        if prediction == 1:

            st.markdown(
                f"""
                <div class="result-card high-risk">

                    <div class="result-title">
                        🔴 HIGH CHURN RISK
                    </div>

                    <div class="probability">
                        {probability_percentage:.2f}%
                    </div>

                    <div>
                        This customer is likely to churn.
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            st.warning(
                "⚠️ Consider contacting this customer "
                "with a retention offer."
            )

        else:

            st.markdown(
                f"""
                <div class="result-card low-risk">

                    <div class="result-title">
                        🟢 LOW CHURN RISK
                    </div>

                    <div class="probability">
                        {probability_percentage:.2f}%
                    </div>

                    <div>
                        This customer is unlikely to churn.
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            st.success(
                "✅ Customer currently shows a low "
                "probability of churn."
            )


        # =================================================
        # RESULT METRICS
        # =================================================

        st.write("")

        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Churn Probability",
                f"{probability_percentage:.2f}%"
            )


        with col2:

            if prediction == 1:
                risk = "HIGH"
            else:
                risk = "LOW"

            st.metric(
                "Risk Level",
                risk
            )


        with col3:

            st.metric(
                "Customer Tenure",
                f"{tenure} months"
            )


        # =================================================
        # INPUT DATA
        # =================================================

        with st.expander("🔍 View Model Input"):

            st.dataframe(
                input_data,
                use_container_width=True
            )


    except Exception as e:

        st.error(
            "❌ Prediction failed."
        )

        st.code(
            str(e)
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "ChurnAI • Built with Python • Pandas • Scikit-learn • "
    "XGBoost • Streamlit"
)

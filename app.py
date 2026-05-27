import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="MigraineSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# LOAD MODEL FILES
# =========================================================

model = joblib.load("best_migraine_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* =========================================================
MAIN APP
========================================================= */

.stApp {
    background: linear-gradient(to right, #020617, #0f172a);
    color: white;
}

/* =========================================================
SIDEBAR
========================================================= */

section[data-testid="stSidebar"] {
    background: #020617;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Sidebar labels */

section[data-testid="stSidebar"] label {
    color: white !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px;
}

/* Sidebar title */

.sidebar-title {
    font-size: 32px;
    font-weight: 800;
    color: white;
    margin-bottom: 20px;
}

/* =========================================================
MAIN TITLES
========================================================= */

.main-title {
    font-size: 60px;
    font-weight: 900;
    text-align: center;
    color: white;
    margin-top: 10px;
    margin-bottom: 10px;
}

.sub-title {
    text-align: center;
    font-size: 22px;
    color: #cbd5e1;
    margin-bottom: 40px;
}

/* =========================================================
GLASS CARD
========================================================= */

.glass {
    background: rgba(255,255,255,0.06);
    border-radius: 24px;
    padding: 30px;
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 10px 40px rgba(0,0,0,0.4);
}

/* =========================================================
METRIC CARDS
========================================================= */

.metric-card {
    background: rgba(255,255,255,0.06);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}

.metric-title {
    font-size: 18px;
    color: #cbd5e1;
    margin-bottom: 10px;
    font-weight: 600;
}

.metric-value {
    font-size: 34px;
    font-weight: 800;
    color: white;
}

/* =========================================================
BUTTONS
========================================================= */

.stButton > button {
    width: 100%;
    background: linear-gradient(to right, #2563eb, #7c3aed);
    color: white;
    border-radius: 14px;
    border: none;
    height: 55px;
    font-size: 20px;
    font-weight: 700;
    transition: all 0.3s ease;
    box-shadow: 0 8px 20px rgba(37,99,235,0.3);
}

.stButton > button:hover {
    transform: scale(1.02);
    background: linear-gradient(to right, #1d4ed8, #6d28d9);
}

/* =========================================================
PREDICTION BOX
========================================================= */

.prediction-box {
    background: linear-gradient(to right, #2563eb, #7c3aed);
    padding: 30px;
    border-radius: 24px;
    text-align: center;
    font-size: 34px;
    font-weight: 800;
    color: white;
    margin-top: 20px;
    margin-bottom: 30px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.4);
}

/* =========================================================
TABLES
========================================================= */

[data-testid="stDataFrame"] {
    border-radius: 15px;
    overflow: hidden;
}

/* =========================================================
SLIDERS
========================================================= */

.stSlider > div > div {
    color: #38bdf8 !important;
}

/* =========================================================
FEATURE KNOWLEDGE SECTION
========================================================= */

.feature-section {
    margin-top: 40px;
    margin-bottom: 30px;
}

.feature-card {
    background: rgba(255,255,255,0.06);
    border-radius: 18px;
    padding: 20px;
    margin-top: 10px;
    margin-bottom: 10px;
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}

.feature-title {
    font-size: 24px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.feature-description {
    font-size: 17px;
    color: #cbd5e1;
    line-height: 1.8;
}

/* =========================================================
EXPANDER
========================================================= */

.streamlit-expanderHeader {
    font-size: 20px !important;
    font-weight: 700 !important;
    color: white !important;
}

/* =========================================================
FOOTER
========================================================= */

.footer {
    text-align: center;
    color: gray;
    margin-top: 30px;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown(
    "<div class='main-title'>🧠 MigraineSense AI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Advanced AI Powered Migraine Prediction System</div>",
    unsafe_allow_html=True
)

# =========================================================
# FEATURE KNOWLEDGE DATABASE
# =========================================================

feature_info = {

    "Age":
    "Migraine frequency and neurological sensitivity can vary significantly with age.",

    "Gender":
    "Hormonal fluctuations make migraines more common in females.",

    "Migraine_Frequency":
    "Frequent migraine episodes may indicate chronic migraine disorder.",

    "Warning_Signs_Before":
    "Visual aura, tingling, and warning signs often appear before migraines.",

    "Sleep_Trigger":
    "Poor sleep quality is one of the strongest migraine triggers.",

    "Duration_of_Migraine":
    "Long-lasting migraines may indicate severe neurological activity.",

    "Takes_Medicine":
    "Medication usage influences migraine frequency and severity.",

    "Feels_Dizzy_Before":
    "Dizziness may indicate vestibular migraine or nervous system involvement.",

    "Nausea":
    "Nausea occurs due to nervous system activation during migraines.",

    "Sensitivity_to_Light":
    "Photophobia occurs because migraine increases sensory sensitivity.",

    "Sensitivity_to_Sound":
    "Migraine can increase sound sensitivity due to brain overstimulation.",

    "Stress_Level":
    "Stress increases cortisol and strongly triggers migraine attacks.",

    "Sleep_Hours":
    "Insufficient sleep disrupts brain recovery mechanisms.",

    "Caffeine_Intake":
    "Excess caffeine or caffeine withdrawal may trigger migraines.",

    "Water_Intake":
    "Dehydration significantly increases migraine risk.",

    "Screen_Time":
    "Excessive screen exposure strains the eyes and nervous system.",

    "Physical_Activity":
    "Low activity levels may increase stress and migraine frequency.",

    "Heart_Rate":
    "Abnormal heart rate may indicate stress-related neurological imbalance.",

    "Pain_Level":
    "Higher pain intensity usually correlates with severe migraines."
}

# =========================================================
# FEATURE KNOWLEDGE CENTER
# =========================================================

st.markdown("""
<div class='feature-section'>
    <h2 style='color:white; font-weight:800;'>
    🧬 Migraine Feature Knowledge Center
    </h2>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style='color:#cbd5e1; font-size:18px; margin-bottom:20px;'>
Click any feature below to understand how it affects migraine risk.
</div>
""", unsafe_allow_html=True)

for feature, explanation in feature_info.items():

    with st.expander(f"📌 {feature}"):

        st.markdown(f"""
        <div class='feature-card'>
            <div class='feature-title'>
                {feature}
            </div>

            <div class='feature-description'>
                {explanation}
            </div>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    "<div class='sidebar-title'>⚙ Patient Parameters</div>",
    unsafe_allow_html=True
)

input_data = {}

# =========================================================
# DYNAMIC FEATURE INPUTS
# =========================================================

for feature in feature_names:

    feature_lower = feature.lower()

    # AGE

    if "age" in feature_lower:

        value = st.sidebar.slider(
            feature,
            1,
            100,
            25
        )

    # GENDER

    elif "gender" in feature_lower:

        gender = st.sidebar.selectbox(
            feature,
            ["Male", "Female"]
        )

        value = 1 if gender == "Male" else 0

    # BINARY FEATURES

    elif (
        "medicine" in feature_lower or
        "dizzy" in feature_lower or
        "warning" in feature_lower or
        "nausea" in feature_lower or
        "vomit" in feature_lower or
        "sensitivity" in feature_lower
    ):

        option = st.sidebar.selectbox(
            feature,
            ["No", "Yes"]
        )

        value = 1 if option == "Yes" else 0

    # SLEEP

    elif "sleep" in feature_lower:

        value = st.sidebar.slider(
            feature,
            0.0,
            12.0,
            7.0
        )

    # STRESS / QUALITY / TRIGGER

    elif (
        "stress" in feature_lower or
        "quality" in feature_lower or
        "trigger" in feature_lower
    ):

        value = st.sidebar.slider(
            feature,
            0,
            10,
            5
        )

    # FREQUENCY

    elif "frequency" in feature_lower:

        value = st.sidebar.slider(
            feature,
            0,
            30,
            5
        )

    # HEART RATE

    elif (
        "heart" in feature_lower or
        "bpm" in feature_lower
    ):

        value = st.sidebar.slider(
            feature,
            40,
            150,
            75
        )

    # CAFFEINE

    elif "caffeine" in feature_lower:

        value = st.sidebar.slider(
            feature,
            0,
            15,
            2
        )

    # PAIN

    elif "pain" in feature_lower:

        value = st.sidebar.slider(
            feature,
            0,
            10,
            5
        )

    # DEFAULT

    else:

        value = st.sidebar.number_input(
            feature,
            value=0.0
        )

    input_data[feature] = value

# =========================================================
# METRIC CARDS
# =========================================================

feature_values = list(input_data.values())

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Total Features</div>
        <div class='metric-value'>{len(feature_names)}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Average Input</div>
        <div class='metric-value'>{round(np.mean(feature_values),2)}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Model</div>
        <div class='metric-value'>Random Forest</div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# MAIN CONTAINER
# =========================================================

with st.container():

    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    st.subheader("📊 AI Prediction Dashboard")

    if st.button("🔍 Analyze Migraine Risk"):

        # CREATE DATAFRAME

        input_df = pd.DataFrame([input_data])

        # FEATURE ORDER

        input_df = input_df[feature_names]

        # SCALE

        input_scaled = scaler.transform(input_df)

        # PREDICT

        prediction = model.predict(input_scaled)[0]

        probability = model.predict_proba(input_scaled)[0][1]

        # =================================================
        # GAUGE CHART
        # =================================================

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={'text': "Migraine Risk %"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "cyan"},
                'steps': [
                    {'range': [0, 40], 'color': "green"},
                    {'range': [40, 70], 'color': "orange"},
                    {'range': [70, 100], 'color': "red"}
                ]
            }
        ))

        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # =================================================
        # RESULT BOX
        # =================================================

        if prediction == 1:

            st.markdown(f"""
            <div class='prediction-box'>
                ⚠ HIGH MIGRAINE RISK<br><br>
                Probability: {probability*100:.2f}%
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class='prediction-box'>
                ✅ LOW MIGRAINE RISK<br><br>
                Confidence: {(1-probability)*100:.2f}%
            </div>
            """, unsafe_allow_html=True)

        # =================================================
        # SUMMARY TABLE
        # =================================================

        st.subheader("📋 Patient Summary")

        summary_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": list(input_data.values())
        })

        st.dataframe(
            summary_df,
            use_container_width=True
        )

        # =================================================
        # FEATURE VISUALIZATION
        # =================================================

        st.subheader("📈 Feature Visualization")

        chart_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": list(input_data.values())
        })

        st.bar_chart(
            chart_df.set_index("Feature")
        )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class='footer'>
Built with ❤️ using Streamlit + Machine Learning
</div>
""", unsafe_allow_html=True)
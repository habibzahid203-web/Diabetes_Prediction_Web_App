import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -----------------------
# Load Model
# -----------------------
MODEL_PATH = "diabetes_model.pkl"   # change to your .pkl file
DATASET_PATH = "diabetes.csv"       # Pima Indians Diabetes dataset (same columns model was trained on)

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

# -----------------------
# Auto-compute Model Metrics + Fit Scaler (cached so it only runs once)
# -----------------------
# IMPORTANT: This model was trained on SCALED features (StandardScaler),
# so raw form inputs must be scaled the same way before prediction.
# Metrics below are computed automatically from the dataset on a held-out
# test split (20%) that the model has not been evaluated on before —
# they are NOT hardcoded.
@st.cache_resource
def load_scaler_and_metrics():
    df = pd.read_csv(DATASET_PATH)
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaler fit on training portion only (no data leakage) for metrics calc
    scaler_eval = StandardScaler()
    scaler_eval.fit(X_train)
    X_test_scaled = scaler_eval.transform(X_test)

    y_pred = model.predict(X_test_scaled)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
    }

    # Scaler fit on FULL dataset — used for real-time predictions from the form
    scaler_prod = StandardScaler()
    scaler_prod.fit(X)

    return scaler_prod, metrics

scaler, MODEL_METRICS = load_scaler_and_metrics()

# -----------------------
# Page Config
# -----------------------
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

# -----------------------
# Session State Setup
# -----------------------
if "page" not in st.session_state:
    st.session_state.page = "login"
if "user" not in st.session_state:
    st.session_state.user = {}

# -----------------------
# LOGIN PAGE
# -----------------------
if st.session_state.page == "login":
    # Hide sidebar in login page
    st.markdown(
        """
        <style>
            section[data-testid="stSidebar"] {display: none;}
            .stApp {background-color: #90EE90;}  /* Light green background */
            .login-title {color: #2b7a0b; text-align: center;}  /* Dark green text */
            label {color: #2b7a0b !important;}  /* Dark green labels */
            .stTextInput > div > div > input,
            .stPasswordInput > div > div > input {
                background-color: white;
                color: #2b7a0b;
                border: 2px solid #2b7a0b;
                border-radius: 8px;
            }
            .stButton button {
                background-color: #2b7a0b;
                color: white;
                font-weight: bold;
                border-radius: 8px;
                width: 100%;
            }
            .stButton button:hover {
                background-color: #1a5a06;
            }
            .login-form-container {
                background-color: rgba(255, 255, 255, 0.9);
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.2);
                max-width: 400px;
                margin: auto;
                margin-top: 50px;
            }
            .app-name-box {
                background-color: rgba(255, 255, 255, 0.9);
                padding: 15px;
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.15);
                max-width: 400px;
                margin: auto;
                margin-top: 30px;
                text-align: center;
                font-size: 24px;
                font-weight: bold;
                color: #2b7a0b;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<div class='app-name-box'>Diabetes Prediction</div>", unsafe_allow_html=True)

    st.markdown("<h1 class='login-title'>🔐 Login Form</h1>", unsafe_allow_html=True)

    with st.form(key="login_form"):
        fname = st.text_input("First Name")
        lname = st.text_input("Last Name")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submit_login = st.form_submit_button("➡️ Login")

    if submit_login:
        if fname and lname and email and password:
            st.session_state.user = {
                "fname": fname,
                "lname": lname,
                "email": email
            }
            st.session_state.page = "form"
            st.rerun()
        else:
            st.error("⚠️ Please fill all fields.")

# -----------------------
# OTHER PAGES (Sidebar Visible)
# -----------------------
else:
    # Sidebar (visible on all pages except login)
    st.sidebar.title("📌 About Me")
    st.sidebar.write("**Name:** Habib Zahid")
    st.sidebar.write("**Email:** habibzahid203@gmail.com")
    st.sidebar.write("**Service:** Machine Learning & AI Solutions")
    st.sidebar.write("**Description:** I am passionate about using AI & ML to solve real-world problems.")

    st.sidebar.markdown("---")
    st.sidebar.info("💡 This tool predicts diabetes risk and provides health tips.")

    # Logout button in sidebar
    st.sidebar.markdown("---")
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state.page = "login"
        st.session_state.user = {}
        st.rerun()

    # Header CSS
    logo_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/Flag_of_Pakistan.svg/32px-Flag_of_Pakistan.svg.png"
    st.markdown(f"""
        <style>
            .header-container {{
                display: flex;
                align-items: center;
                background-color: #2b7a0b;
                padding: 8px;
                border-radius: 5px;
                margin-bottom: 20px;
            }}
            .header-container img {{
                height: 30px;
                margin-right: 10px;
            }}
            .header-title {{
                font-size: 22px;
                color: white;
                font-weight: bold;
            }}
            .stApp {{
                background-color: #d4f5d2;
            }}
            /* Logout button style */
            .stButton button {{
                background-color: #ff4444;
                color: white;
                font-weight: bold;
                border-radius: 8px;
            }}
            .stButton button:hover {{
                background-color: #cc0000;
            }}
            /* Metrics card style */
            .metrics-card {{
                background-color: white;
                border-radius: 12px;
                padding: 15px 20px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.15);
                margin-top: 15px;
                margin-bottom: 15px;
            }}
            .metrics-title {{
                color: #2b7a0b;
                font-weight: bold;
                font-size: 16px;
                margin-bottom: 8px;
            }}
            .metric-row {{
                display: flex;
                justify-content: space-between;
                padding: 4px 0;
                font-size: 14px;
                color: #333;
            }}
            .metric-value {{
                font-weight: bold;
                color: #2b7a0b;
            }}
        </style>
        <div class="header-container">
            <img src="{logo_url}">
            <div class="header-title">Pak Service</div>
        </div>
    """, unsafe_allow_html=True)

    # -----------------------
    # FORM PAGE
    # -----------------------
    if st.session_state.page == "form":
        st.title("🩺 Diabetes Prediction Form by Habib Zahid")
        if st.session_state.user:
            full_name = f"{st.session_state.user.get('fname', '')} {st.session_state.user.get('lname', '')}"
            st.markdown(f"### 👋 Welcome, **{full_name.strip()}**")

        st.markdown("Enter the patient's details below to check the likelihood of diabetes.")
        with st.form(key='input_form'):
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
            glucose = st.slider("Glucose Level", 0, 200, 120)
            blood_pressure = st.slider("Blood Pressure", 0, 140, 70)
            skin_thickness = st.slider("Skin Thickness", 0, 100, 20)
            insulin = st.slider("Insulin Level", 0, 900, 79)
            bmi = st.slider("BMI", 0.0, 70.0, 25.0)
            dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
            age = st.slider("Age", 0, 120, 33)

            submit_button = st.form_submit_button(label='🔍 Predict')

        if submit_button:
            st.session_state.input_data = pd.DataFrame({
                'Pregnancies': [pregnancies],
                'Glucose': [glucose],
                'BloodPressure': [blood_pressure],
                'SkinThickness': [skin_thickness],
                'Insulin': [insulin],
                'BMI': [bmi],
                'DiabetesPedigreeFunction': [dpf],
                'Age': [age]
            })
            st.session_state.page = "result"
            st.rerun()

    # -----------------------
    # RESULT PAGE
    # -----------------------
    elif st.session_state.page == "result":
        st.title("🔍 Prediction Result")

        # Scale the raw form input the SAME way the model was trained
        # (fixes the earlier bug where raw values were fed directly to the model)
        input_scaled = scaler.transform(st.session_state.input_data)

        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)

        if prediction[0] == 1:
            st.error("⚠️ **Diabetes Positive**")
            st.markdown("### 🩺 Recommended Precautions:")
            precautions = [
                "Maintain a healthy diet (low sugar, high fiber)",
                "Exercise daily for at least 30 minutes",
                "Monitor your blood glucose regularly",
                "Reduce stress through relaxation",
                "Follow medical advice strictly"
            ]
            for p in precautions:
                st.write(f"✅ {p}")
        else:
            st.success("✅ **Diabetes Negative**")
            st.info("Maintain a healthy lifestyle to avoid diabetes risk.")

        # Probability chart
        fig, ax = plt.subplots()
        ax.bar(["Negative", "Positive"], prediction_proba[0], color=["green", "red"])
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1)
        for i, val in enumerate(prediction_proba[0]):
            ax.text(i, val + 0.02, f"{val*100:.1f}%", ha='center')
        st.pyplot(fig)

        # Confidence score of THIS specific prediction (changes every time)
        confidence = max(prediction_proba[0]) * 100
        st.markdown(f"**🔎 Prediction Confidence:** `{confidence:.1f}%`")

        # -----------------------
        # Model Performance Metrics — auto-computed from dataset, NOT hardcoded
        # -----------------------
        metrics_html = f"""
        <div class="metrics-card">
            <div class="metrics-title">📊 Model Performance (auto-calculated on test data)</div>
            <div class="metric-row"><span>Accuracy</span><span class="metric-value">{MODEL_METRICS['Accuracy']*100:.2f}%</span></div>
            <div class="metric-row"><span>Precision</span><span class="metric-value">{MODEL_METRICS['Precision']*100:.2f}%</span></div>
            <div class="metric-row"><span>Recall</span><span class="metric-value">{MODEL_METRICS['Recall']*100:.2f}%</span></div>
            <div class="metric-row"><span>F1-Score</span><span class="metric-value">{MODEL_METRICS['F1-Score']*100:.2f}%</span></div>
        </div>
        """
        st.markdown(metrics_html, unsafe_allow_html=True)
        st.caption("Ye metrics dataset se khud calculate hoti hain (sklearn se), model ki overall performance batati hain — har prediction ka result nahi.")

        # Back Button
        if st.button("⬅️ Back to Form"):
            st.session_state.page = "form"
            st.rerun()

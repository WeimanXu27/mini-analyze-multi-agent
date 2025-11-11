import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mini Analyze", page_icon="🤖", layout="wide")

# ===== CSS =====
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #1e3c72, #2a5298);
    }
    .main-title {
        text-align: center;
        font-size: 3em;
        color: white;
        font-weight: bold;
        margin-bottom: 0.3em;
    }
    .subtitle {
        text-align: center;
        font-size: 1.2em;
        color: #f0f0f0;
        margin-bottom: 2em;
    }
    .cards-container {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 25px;
        margin-top: 30px;
    }
    .card {
        background-color: white;
        width: 260px;
        height: 180px;
        border-radius: 20px;
        box-shadow: 0px 6px 20px rgba(0,0,0,0.15);
        text-align: center;
        padding: 20px;
        transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
        cursor: pointer;
        text-decoration: none;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .card:hover {
        transform: translateY(-6px);
        box-shadow: 0px 10px 30px rgba(0,0,0,0.25);
    }
    .card-icon {
        font-size: 2.5em;
        margin-bottom: 12px;
    }
    .card-title {
        font-size: 1.2em;
        font-weight: bold;
        margin-bottom: 6px;
        color: #333;
    }
    .card-desc {
        font-size: 0.9em;
        color: #666;
    }
    .center-btn {
        text-align: center;
        margin-top: 40px;
    }
    .get-started-btn {
        background-color: #ff6b6b;
        color: white;
        padding: 14px 40px;
        border-radius: 30px;
        font-size: 1.2em;
        font-weight: bold;
        text-decoration: none;
        transition: background 0.3s ease-in-out;
    }
    .get-started-btn:hover {
        background-color: #ff4757;
    }
    </style>
""", unsafe_allow_html=True)

# ===== Title =====
st.markdown("<h1 class='main-title'>Mini Analyze</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Your first Data science AI agent, providing an end-to-end assistant for Data Cleaning, Analysis, Modeling, and Reporting 📊</p>", unsafe_allow_html=True)

# ===== Upload File =====
uploaded_file = st.file_uploader("Upload a CSV file and open the sidebar from the Top-Left corner (>>) to interact with the specialized AI Data Scientist!", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Store in session state
    st.session_state["dataset"] = df
    st.session_state["uploaded_filename"] = uploaded_file.name

    st.success(f"✅ Uploaded: {uploaded_file.name}")

# ===== Handle Navigation =====
query_params = st.query_params
if "page" in query_params:
    st.switch_page(f"pages/{query_params['page']}.py")

st.page_link("pages/01_📂_Upload_and_Schema.py", label="Step1: Upload & Schema", icon="📂")
st.page_link("pages/02_📊_Data_Visualization.py", label="Step2: Data Visualization", icon="📊")
st.page_link("pages/03_Data_preparation.py", label="Step3: Data Preparation", icon="🛠️")
st.page_link("pages/04_🤖_Modeling_and_Evaluation.py", label="Step4: Modeling & Evaluation", icon="🤖")
st.page_link("pages/05_📑_Report.py", label="Step5: Report", icon="📑")
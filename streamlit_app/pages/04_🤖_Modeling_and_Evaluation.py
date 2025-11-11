from numbers import Number

import pandas as pd
import streamlit as st

from chatbot import chatbot_sidebar
from utils import (
    ModelingError,
    prepare_model_inputs,
    run_kmeans_model,
    train_supervised_model,
)

def display_model_results(results: list[dict], problem_type: str) -> None:
    if not results:
        st.error("❌ Modeling did not produce any results. Please check your inputs.")
        return

    st.markdown("### 📊 Model Results")

    for res in results:
        metric_value = res.get("metric_value")
        formatted_metric = (
            f"{float(metric_value):.4f}" if isinstance(metric_value, Number) else metric_value
        )

        st.markdown(f"#### ✅ {res.get('name')}")
        st.write(f"**{res.get('metric_label')}:** {formatted_metric}")

        if res.get("extra_message"):
            st.caption(res["extra_message"])

        for idx, (title, content) in enumerate(res.get("sections", [])):
            with st.expander(title, expanded=(idx == 0)):
                if isinstance(content, pd.DataFrame):
                    st.dataframe(content, width="stretch")
                else:
                    st.write(content)

    best_model_entry = results[0]
    st.session_state["best_model_name"] = best_model_entry.get("name")
    st.session_state["best_score"] = best_model_entry.get("metric_value")
    st.session_state["problem_type"] = problem_type

    if problem_type == "classification":
        st.success(
            f"🏆 Model Trained: **{best_model_entry['name']}** "
            f"with {best_model_entry['metric_label']} = {best_model_entry['metric_value']:.4f}"
        )
    elif problem_type == "regression":
        st.success(
            f"🏆 Model Trained: **{best_model_entry['name']}** "
            f"with {best_model_entry['metric_label']} = {best_model_entry['metric_value']:.4f}"
        )
    else:
        st.success(
            f"✨ Clustering complete. "
            f"{best_model_entry['metric_label']} = {best_model_entry['metric_value']:.4f}"
        )


st.session_state["page_name"] = "Modeling and Evaluation"

st.title("🤖 Modeling & Evaluation")

# -------------------------
# Load dataset
# -------------------------
if "dataset" not in st.session_state:
    st.warning("⚠️ Please upload a dataset first.")
    st.stop()

if "prepared_dataset" in st.session_state:
    df = st.session_state["prepared_dataset"].copy()
    st.info(
        "📦 Using the prepared dataset from the Data Preparation page. "
        "Reset there if you need the original columns."
    )
else:
    df = st.session_state["dataset"].copy()

# -------------------------
# Target Column Selection
# -------------------------
st.markdown("### 🎯 Select Target Column")

target_col = st.selectbox("Choose the target column:", df.columns, key="target_select")

if st.button("Confirm Target"):
    st.session_state["target_col"] = target_col
    st.session_state["run_modeling"] = False  # reset before running
    st.success(f"✅ Target column set to **{target_col}**")

# -------------------------
# Model Selection
# -------------------------
st.markdown("### 🧠 Select Model")
model_options = [
    "Linear Regression",
    "Logistic Regression",
    "Random Forest",
    "SVM",
    "K-means Clustering",
]
selected_model = st.selectbox("Choose the modeling algorithm:", model_options, key="model_select")

if selected_model == "K-means Clustering":
    st.session_state.setdefault("kmeans_clusters", 3)
    st.number_input(
        "Number of clusters (k):",
        min_value=2,
        max_value=20,
        value=st.session_state["kmeans_clusters"],
        step=1,
        key="kmeans_clusters",
    )

# -------------------------
# Run Modeling Button
# -------------------------
needs_target = selected_model != "K-means Clustering"

if not needs_target or "target_col" in st.session_state:
    if st.button("🚀 Run Modeling"):
        st.session_state["run_modeling"] = True
else:
    st.info("ℹ️ Please confirm a target column before running this model.")

# -------------------------
# Modeling Logic
# -------------------------
if st.session_state.get("run_modeling", False):

    with st.spinner("⏳ Training model... Please wait."):
        selected_model = st.session_state.get("model_select")
        needs_target = selected_model != "K-means Clustering" if selected_model else True
        target_col = st.session_state.get("target_col")

        if not selected_model:
            st.error("❌ Please select a model before running.")
            st.session_state["run_modeling"] = False
        elif needs_target and (target_col is None or target_col not in df.columns):
            st.error("❌ Please confirm a valid target column for this model.")
            st.session_state["run_modeling"] = False
        else:
            df_work = df.copy()

            try:
                X_encoded, y_series = prepare_model_inputs(df_work, target_col, needs_target)

                if selected_model == "K-means Clustering":
                    n_clusters = int(st.session_state.get("kmeans_clusters", 3))
                    results, problem_type = run_kmeans_model(X_encoded, n_clusters)
                else:
                    problem_type, results = train_supervised_model(
                        selected_model,
                        X_encoded,
                        y_series,
                    )

                display_model_results(results, problem_type)

            except ModelingError as err:
                st.error(f"❌ {err}")
                st.session_state["run_modeling"] = False
            except Exception as err:  # pragma: no cover - surface unexpected errors
                st.error(f"❌ {selected_model} failed: {err}")
                st.session_state["run_modeling"] = False

chatbot_sidebar()

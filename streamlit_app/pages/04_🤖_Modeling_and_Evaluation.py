from numbers import Number

import pandas as pd
import streamlit as st

from chatbot import chatbot_sidebar
from backend.agents import (
    explain_modeling_error_with_llm,
    summarize_model_performance_with_llm,
)
from utils import (
    ModelingError,
    prepare_model_inputs,
    run_kmeans_model,
    train_supervised_model,
    recommend_model_from_dataset,
)


# =========================================================
# Helper: display modeling results
# =========================================================
def display_model_results(
    results: list[dict],
    problem_type: str,
    data_summary: str | None = None,
) -> None:
    """
    Render modeling results, call the performance summary agent,
    and store the best model information in session_state.
    """
    if not results:
        st.error("❌ Modeling did not produce any results. Please check your inputs.")
        return

    st.markdown("### 📊 Model Results")

    for res in results:
        metric_value = res.get("metric_value")
        if isinstance(metric_value, Number):
            formatted_metric = f"{float(metric_value):.4f}"
        else:
            formatted_metric = metric_value

        st.markdown(f"#### ✅ {res.get('name')}")
        st.write(f"**{res.get('metric_label')}:** {formatted_metric}")

        if res.get("extra_message"):
            st.caption(res["extra_message"])

        for idx, (title, content) in enumerate(res.get("sections", [])):
            with st.expander(title, expanded=(idx == 0)):
                if isinstance(content, pd.DataFrame):
                    st.dataframe(content, use_container_width=True)
                else:
                    st.write(content)

    # 只取当前结果列表中的第一个作为“最佳模型”
    best_model_entry = results[0]
    st.session_state["best_model_name"] = best_model_entry.get("name")
    st.session_state["best_score"] = best_model_entry.get("metric_value")
    st.session_state["problem_type"] = problem_type
    st.session_state["best_metric_label"] = best_model_entry.get("metric_label", "score")

    metric_label = best_model_entry.get("metric_label", "score")
    metric_value = best_model_entry.get("metric_value")

    try:
        metric_str = f"{float(metric_value):.4f}"
    except Exception:
        metric_str = str(metric_value)

    # 人类可读的简短 summary（给 Report 用的 fallback）
    if problem_type == "classification":
        summary = (
            f"Trained a classification model using **{best_model_entry.get('name')}**. "
            f"The primary metric ({metric_label}) on the validation split is {metric_str}."
        )
    elif problem_type == "regression":
        summary = (
            f"Trained a regression model using **{best_model_entry.get('name')}**. "
            f"The primary metric ({metric_label}) on the validation split is {metric_str}."
        )
    else:
        summary = (
            f"Trained a clustering model using **{best_model_entry.get('name')}**. "
            f"The primary metric ({metric_label}) is {metric_str}."
        )

    st.session_state["modeling_result_summary"] = summary
    st.session_state.pop("modeling_error_explanation", None)

    # 调用模型表现评价 Agent（LLM），生成更详细的解读
    try:
        ai_eval = summarize_model_performance_with_llm(
            model_name=best_model_entry.get("name", "Unknown model"),
            problem_type=problem_type,
            primary_metric_name=metric_label,
            primary_metric_value=metric_value,
            dataset_name="current dataset",
            extra_context=data_summary,
        )
        st.session_state["modeling_ai_evaluation"] = ai_eval
    except Exception:
        ai_eval = None

    # 成功提示
    if problem_type in ("classification", "regression"):
        st.success(
            f"🏆 Model Trained: **{best_model_entry['name']}** "
            f"with {metric_label} = {metric_str}"
        )
    else:
        st.success(f"✨ Clustering complete. {metric_label} = {metric_str}")

    # 在页面下方展示 AI 的模型评价（如果有）
    if ai_eval:
        st.markdown("---")
        st.markdown("### 🤖 AI Evaluation of This Model")
        st.markdown(ai_eval)


# =========================================================
# Page setup
# =========================================================
st.session_state["page_name"] = "Modeling and Evaluation"
st.title("🤖 Modeling & Evaluation")

# -------------------------
# Load dataset
# -------------------------
if "dataset" not in st.session_state:
    st.warning("⚠️ Please upload a dataset first on the Data Schema page.")
    st.stop()

# 优先使用准备后的数据集
if "prepared_dataset" in st.session_state:
    df = st.session_state["prepared_dataset"].copy()
    st.info(
        "📦 Using the prepared dataset from the Data Preparation page. "
        "Reset there if you need the original columns."
    )
else:
    df = st.session_state["dataset"].copy()
    st.warning(
        "ℹ️ You are currently modeling on the original uploaded dataset. "
        "For better results, consider visiting the Data Preparation page "
        "to clean missing values, encode categories, and drop unused columns."
    )

# 基本检查
if df.shape[1] < 2:
    st.error(
        "❌ The dataset has fewer than 2 columns. "
        "Please ensure you have at least one feature and one target column. "
        "You may need to reset the prepared dataset on the Data Preparation page."
    )
    st.stop()

if df.isna().sum().sum() > 0:
    st.warning(
        "⚠️ The current dataset still contains missing values. "
        "Models can still run, but performance may be unreliable. "
        "Consider removing or imputing missing values in the Data Preparation page."
    )

# -------------------------
# Target Column Selection
# -------------------------
st.markdown("### 🎯 Select Target Column")

target_col_widget = st.selectbox(
    "Choose the target column:",
    df.columns,
    key="target_select",
)

if st.button("Confirm Target"):
    st.session_state["target_col"] = target_col_widget
    st.session_state["run_modeling"] = False
    st.success(f"✅ Target column set to **{target_col_widget}**")

# -------------------------
# Model Selection + Recommendation
# -------------------------
st.markdown("### 🧠 Select Model")

model_options = [
    "Linear Regression",
    "Logistic Regression",
    "Random Forest",
    "SVM",
    "K-means Clustering",
]

# 用规则引擎，根据当前数据 + target 推荐模型
target_for_recommendation = (
    st.session_state.get("target_col") or target_col_widget
)
problem_type_hint, recommended_model = recommend_model_from_dataset(
    df=df,
    target_col=target_for_recommendation,
)

# 记录 problem_type_hint，后面如果需要可以复用
if problem_type_hint:
    st.session_state["problem_type"] = problem_type_hint

# 构建显示 label（带 ⭐），以及 label -> 纯模型名 映射
display_to_plain: dict[str, str] = {}
display_options: list[str] = []
for name in model_options:
    if name == recommended_model:
        label = f"{name}  ⭐ Recommended"
    else:
        label = name
    display_options.append(label)
    display_to_plain[label] = name

# 默认选中推荐模型，如果没有推荐就选第一个
if recommended_model and recommended_model in model_options:
    default_index = model_options.index(recommended_model)
else:
    default_index = 0

selected_label = st.selectbox(
    "Choose the modeling algorithm:",
    display_options,
    index=default_index,
    key="model_select_label",
)

# 利用映射确保拿到“干净”的模型名
plain_model_name = display_to_plain.get(selected_label, model_options[0])
st.session_state["selected_model_name"] = plain_model_name
selected_model = plain_model_name

st.caption(f"Currently selected algorithm: **{selected_model}**")

# K-means 需要额外参数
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

        selected_model = st.session_state.get("selected_model_name")
        needs_target = selected_model != "K-means Clustering" if selected_model else True
        target_col = st.session_state.get("target_col")

        if not selected_model:
            st.error("❌ Please select a model before running.")
            st.session_state["run_modeling"] = False

        elif needs_target and (target_col is None or target_col not in df.columns):
            st.error("❌ Please confirm a valid target column for this model.")
            st.info(
                "Tip: If you changed column names or dropped columns in "
                "Data Preparation, you may need to re-confirm the target column."
            )
            st.session_state["run_modeling"] = False

        elif needs_target and df.drop(columns=[target_col]).shape[1] == 0:
            st.error(
                "❌ No feature columns remain after removing the target column. "
                "Please go back to the Data Preparation page and avoid dropping "
                "all non-target columns."
            )
            st.session_state["run_modeling"] = False

        else:
            df_work = df.copy()

            try:
                # 准备特征和目标
                X_encoded, y_series = prepare_model_inputs(
                    df_work,
                    target_col,
                    needs_target,
                )

                # 运行不同模型
                if selected_model == "K-means Clustering":
                    n_clusters = int(st.session_state.get("kmeans_clusters", 3))
                    results, problem_type = run_kmeans_model(X_encoded, n_clusters)
                else:
                    problem_type, results = train_supervised_model(
                        selected_model,
                        X_encoded,
                        y_series,
                    )

                # 构造一个给 AI Evaluation 用的 context summary
                data_summary = (
                    f"rows={df_work.shape[0]}, cols={df_work.shape[1]}, "
                    f"target_col={target_col}, selected_model={selected_model}"
                )

                display_model_results(results, problem_type, data_summary=data_summary)

            except ModelingError as err:
                base_message = f"Modeling could not run: {err}"
                st.error(f"❌ {base_message}")
                guidance = (
                    "Suggested next steps:\n"
                    "- Check that the target column type matches the chosen model "
                    "(numeric for regression, categorical for classification).\n"
                    "- Ensure you still have at least one feature column after "
                    "cleaning and dropping columns on the Data Preparation page.\n"
                    "- If one-hot encoding was applied, verify that the dataset "
                    "is not empty after encoding."
                )
                st.info(guidance)

                st.session_state["modeling_error_explanation"] = (
                    base_message + "\n\n" + guidance
                )
                st.session_state.pop("modeling_ai_evaluation", None)
                st.session_state["run_modeling"] = False

            except Exception as err:
                error_text = str(err)
                st.error(
                    f"❌ {selected_model} failed with an unexpected error: {error_text}"
                )

                data_summary = (
                    f"rows={df_work.shape[0]}, cols={df_work.shape[1]}, "
                    f"target_col={target_col}, needs_target={needs_target}"
                )

                explanation = explain_modeling_error_with_llm(
                    error_text=error_text,
                    model_name=selected_model or "Unknown model",
                    data_summary=data_summary,
                )

                st.info(explanation)

                st.session_state["modeling_error_explanation"] = explanation
                st.session_state.pop("modeling_ai_evaluation", None)
                st.session_state["run_modeling"] = False

# ---------------------------------------------------------
# Next steps hint
# ---------------------------------------------------------
st.markdown("---")
st.info(
    "After you are satisfied with the modeling results, go to the "
    "**Report** page to run the full analysis and generate the "
    "final narrative report."
)

# Sidebar chatbot
chatbot_sidebar()

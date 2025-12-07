from numbers import Number
from typing import Any

import pandas as pd
import streamlit as st

from chatbot import chatbot_sidebar
from backend.agents import (
    explain_modeling_error_with_llm,
    summarize_model_performance_with_llm,
)
from utils import (
    ModelingError,
    ensure_prepared_dataset,
    prepare_model_inputs,
    run_kmeans_model,
    train_supervised_model,
    recommend_model_from_dataset,
)


# =========================================================
# Helper: display modeling results
# =========================================================
def display_model_results(
    results: list[dict[str, Any]],
    problem_type: str,
    data_summary: str | None = None,
) -> None:
    """
    Render model results and build a rich modeling_result_summary + AI evaluation.

    Parameters
    ----------
    results:
        List of dictionaries returned by the modeling utilities. Each entry should
        contain:
          * name, metric_label, metric_value
          * extra_message
          * sections: list of (title, content) where content may be a DataFrame
            or markdown text.
    problem_type:
        One of "classification", "regression", or "clustering".
    data_summary:
        Optional short description of the dataset to provide extra context to
        the LLM-based evaluation.
    """
    if not results:
        st.info("No modeling results were produced.")
        return

    # Assume the results are already sorted by primary metric.
    primary_model_entry = results[0]

    # ------------------------------------------------------------
    # 1. Render table of candidate models.
    # ------------------------------------------------------------
    st.markdown("### Model Performance Summary")

    table_rows: list[list[Any]] = [["Model", "Metric", "Score", "Notes"]]
    for res in results:
        name = res.get("name", "Unknown model")
        metric_label = res.get("metric_label", "Score")
        metric_value = res.get("metric_value")
        extra_message = res.get("extra_message", "")

        if isinstance(metric_value, (int, float)):
            metric_str = f"{metric_value:.4f}"
        else:
            metric_str = str(metric_value)

        table_rows.append([name, metric_label, metric_str, extra_message])

    table_df = pd.DataFrame(table_rows[1:], columns=table_rows[0])
    st.dataframe(table_df, use_container_width=True)

    # ------------------------------------------------------------
    # 2. Render detailed sections for each model.
    # ------------------------------------------------------------
    st.markdown("---")
    st.markdown("### Detailed Results")

    for idx, res in enumerate(results):
        name = res.get("name", f"Model {idx + 1}")
        st.markdown(f"#### {name}")

        metric_label = res.get("metric_label", "Score")
        metric_value = res.get("metric_value")
        if isinstance(metric_value, (int, float)):
            metric_str = f"{metric_value:.4f}"
        else:
            metric_str = str(metric_value)
        st.write(f"**{metric_label}:** {metric_str}")

        extra_message = res.get("extra_message")
        if extra_message:
            st.write(extra_message)

        for section in res.get("sections", []):
            title, content = section
            if title:
                st.markdown(f"**{title}**")
            if isinstance(content, pd.DataFrame):
                st.dataframe(content, use_container_width=True)
            else:
                st.write(content)

        st.markdown("---")

    # ------------------------------------------------------------
    # 3. Pick best model and extract diagnostics.
    # ------------------------------------------------------------
    best_model_entry = primary_model_entry
    best_model_name = best_model_entry.get("name", "Unknown model")
    primary_metric_label = best_model_entry.get("metric_label", "Score")
    primary_metric_value = best_model_entry.get("metric_value")

    if isinstance(primary_metric_value, (int, float)):
        primary_metric_str = f"{primary_metric_value:.4f}"
    else:
        primary_metric_str = str(primary_metric_value)

    st.session_state["best_model_name"] = best_model_name
    st.session_state["best_score"] = primary_metric_value
    st.session_state["best_metric_label"] = primary_metric_label
    st.session_state["problem_type"] = problem_type

    # These will be filled from the sections.
    metrics_df: pd.DataFrame | None = None
    confusion_df: pd.DataFrame | None = None
    feature_importance_df: pd.DataFrame | None = None
    cluster_counts_df: pd.DataFrame | None = None

    for title, content in best_model_entry.get("sections", []):
        if not isinstance(content, pd.DataFrame):
            continue

        cols_lower = {c.lower() for c in content.columns}

        # Metrics table: has "Metric" and "Value".
        if {"metric", "value"}.issubset(cols_lower):
            metrics_df = content
            continue

        # Confusion matrix: index name "Actual" and columns name "Predicted".
        if (
            str(getattr(content.index, "name", "")).lower() == "actual"
            and str(getattr(content.columns, "name", "")).lower() == "predicted"
        ):
            confusion_df = content
            continue

        # Feature importance or coefficients.
        if any("importance" in c for c in cols_lower) or any(
            "coefficient" in c for c in cols_lower
        ):
            feature_importance_df = content
            continue

        # K-means cluster counts.
        if {"cluster", "count"}.issubset({c.capitalize() for c in content.columns}):
            cluster_counts_df = content
            continue

    detailed_lines: list[str] = []

    # ------------------------------------------------------------
    # 3a. Metrics-based narrative.
    # ------------------------------------------------------------
    if metrics_df is not None:
        col_map = {c.lower(): c for c in metrics_df.columns}
        mcol = col_map.get("metric")
        vcol = col_map.get("value")

        if mcol and vcol:
            metric_map: dict[str, float] = {}
            for _, row in metrics_df.iterrows():
                value = row[vcol]
                try:
                    value_float = float(value)
                except Exception:
                    continue
                metric_map[str(row[mcol]).strip().lower()] = value_float

            def get_metric(name: str) -> float | None:
                return metric_map.get(name.lower())

            acc = get_metric("accuracy")
            prec = get_metric("precision")
            rec = get_metric("recall")
            f1 = get_metric("f1")
            r2 = get_metric("r2")
            mae = get_metric("mae")
            rmse = get_metric("rmse")
            mse = get_metric("mse")
            mape = get_metric("mape")
            inertia = get_metric("inertia")
            silhouette = get_metric("silhouette")

            if problem_type == "classification":
                parts: list[str] = []
                if acc is not None:
                    parts.append(f"accuracy ≈ {acc:.3f}")
                if prec is not None:
                    parts.append(f"precision ≈ {prec:.3f}")
                if rec is not None:
                    parts.append(f"recall ≈ {rec:.3f}")
                if f1 is not None:
                    parts.append(f"F1 ≈ {f1:.3f}")
                if parts:
                    detailed_lines.append(
                        "Key classification metrics for the best model: "
                        + ", ".join(parts)
                        + "."
                    )

            elif problem_type == "regression":
                parts = []
                if r2 is not None:
                    parts.append(f"R² ≈ {r2:.3f}")
                if mae is not None:
                    parts.append(f"MAE ≈ {mae:.3f}")
                if rmse is not None:
                    parts.append(f"RMSE ≈ {rmse:.3f}")
                if mse is not None:
                    parts.append(f"MSE ≈ {mse:.3f}")
                if mape is not None:
                    parts.append(f"MAPE ≈ {mape:.3f}")
                if parts:
                    detailed_lines.append(
                        "Key regression metrics for the best model: "
                        + ", ".join(parts)
                        + "."
                    )

            elif problem_type == "clustering":
                parts = []
                if inertia is not None:
                    parts.append(f"inertia ≈ {inertia:.3f}")
                if silhouette is not None:
                    parts.append(f"silhouette score ≈ {silhouette:.3f}")
                if parts:
                    detailed_lines.append(
                        "Key clustering metrics for the best model: "
                        + ", ".join(parts)
                        + "."
                    )

    # ------------------------------------------------------------
    # 3b. Confusion matrix → class imbalance and error patterns.
    # ------------------------------------------------------------
    if problem_type == "classification" and confusion_df is not None:
        try:
            row_sums = confusion_df.sum(axis=1)
            total = float(row_sums.sum())
            if total > 0:
                dist_parts = [
                    f"{cls}: {int(cnt)} ({cnt / total:.1%})"
                    for cls, cnt in row_sums.items()
                ]
                detailed_lines.append(
                    "Class distribution in the test split: " + ", ".join(dist_parts) + "."
                )

                max_share = float(row_sums.max() / total)
                if max_share >= 0.8:
                    detailed_lines.append(
                        "The test set is strongly imbalanced (one class dominates more than 80% of examples)."
                    )
                elif max_share >= 0.6:
                    detailed_lines.append(
                        "The test set is moderately imbalanced (one class holds around 60–80% of examples)."
                    )

            # Major misclassification pattern.
            off_diag = confusion_df.copy()
            for i in off_diag.index:
                if i in off_diag.columns:
                    off_diag.loc[i, i] = 0
            max_err = off_diag.to_numpy().max()
            if max_err > 0:
                actual, predicted = off_diag.stack().idxmax()
                base = float(row_sums.loc[actual]) if row_sums.loc[actual] > 0 else None
                if base:
                    frac = max_err / base
                    detailed_lines.append(
                        f"The most frequent error is predicting `{predicted}` when the true class is "
                        f"`{actual}` ({int(max_err)} cases, about {frac:.1%} of that class)."
                    )
        except Exception:
            # If anything fails, skip confusion-based commentary.
            pass

    # ------------------------------------------------------------
    # 3c. Feature importance / coefficients.
    # ------------------------------------------------------------
    if feature_importance_df is not None:
        try:
            col_map = {c.lower(): c for c in feature_importance_df.columns}
            feature_col = (
                col_map.get("feature")
                or col_map.get("variable")
                or list(feature_importance_df.columns)[0]
            )
            importance_col = (
                col_map.get("importance")
                or col_map.get("coefficient")
                or list(feature_importance_df.columns)[1]
            )

            top_feats = (
                feature_importance_df.sort_values(importance_col, ascending=False)
                .head(5)
                .reset_index(drop=True)
            )
            feat_parts = [
                f"{row[feature_col]} ({row[importance_col]:.3f})"
                for _, row in top_feats.iterrows()
                if isinstance(row[importance_col], (int, float))
            ]
            if feat_parts:
                detailed_lines.append(
                    "Top features driving the model (approximate importance or coefficient magnitude): "
                    + ", ".join(feat_parts)
                    + "."
                )
        except Exception:
            pass

    # ------------------------------------------------------------
    # 3d. Clustering: cluster size balance.
    # ------------------------------------------------------------
    if problem_type == "clustering" and cluster_counts_df is not None:
        try:
            counts = cluster_counts_df.set_index(cluster_counts_df.columns[0])[
                cluster_counts_df.columns[1]
            ]
            total = float(counts.sum())
            if total > 0:
                parts = [
                    f"Cluster {idx}: {int(cnt)} ({cnt / total:.1%})"
                    for idx, cnt in counts.items()
                ]
                detailed_lines.append(
                    "Cluster size distribution: " + ", ".join(parts) + "."
                )
        except Exception:
            pass

    # ------------------------------------------------------------
    # 4. Persist modeling_result_summary and call AI evaluation.
    # ------------------------------------------------------------
    bullet_lines = (
        "\n".join(f"- {line}" for line in detailed_lines) if detailed_lines else ""
    )
    modeling_result_summary = (
        f"**Best model:** `{best_model_name}` "
        f"with **{primary_metric_label} = {primary_metric_str}`.\n\n"
    )
    if bullet_lines:
        modeling_result_summary += (
            "Key diagnostics for the best model:\n\n" + bullet_lines
        )

    st.session_state["modeling_result_summary"] = modeling_result_summary

    # Extended context for the LLM.
    extended_context_parts: list[str] = []
    if data_summary:
        extended_context_parts.append(str(data_summary).strip())
    if detailed_lines:
        extended_context_parts.append(
            "Detailed diagnostics for the best model:\n" + "\n".join(detailed_lines)
        )

    extra_context = "\n\n".join(extended_context_parts) if extended_context_parts else None

    # ✅ Correct call to the helper in backend/agents.py
    modeling_ai_evaluation = summarize_model_performance_with_llm(
        model_name=best_model_name,
        problem_type=problem_type,
        primary_metric_name=primary_metric_label,
        primary_metric_value=primary_metric_value,
        dataset_name="current dataset",
        extra_context=extra_context,
    )

    st.session_state["modeling_ai_evaluation"] = modeling_ai_evaluation

    # Display the AI evaluation on the page (no chatbot() needed).
    if modeling_ai_evaluation:
        st.markdown("---")
        st.markdown("### 🤖 AI Evaluation of This Model")
        st.markdown(modeling_ai_evaluation)


def main() -> None:
    st.session_state["page_name"] = "Modeling and Evaluation"
    st.title("🤖 Modeling and Evaluation")

    if "dataset" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")
        st.stop()

    source_df = st.session_state["dataset"]
    dataset_signature = st.session_state.get("uploaded_filename", "session_dataset")
    prepared_df = ensure_prepared_dataset(st.session_state, source_df, dataset_signature)

    st.markdown("### Dataset Overview")
    st.caption(f"Shape: {prepared_df.shape[0]} rows × {prepared_df.shape[1]} columns")
    with st.expander("📄 Preview Dataset", expanded=False):
        st.dataframe(prepared_df.head(20), use_container_width=True)

    st.divider()

    # Target column selection
    st.markdown("### Step 1: Select Target Column (Optional)")
    st.write(
        "Choose a target column for supervised learning, or leave as 'None' for unsupervised clustering."
    )

    all_cols = list(prepared_df.columns)
    target_options = ["None"] + all_cols
    current_target = st.session_state.get("modeling_target_col", "None")

    try:
        current_index = target_options.index(current_target) if current_target in target_options else 0
    except ValueError:
        current_index = 0

    selected_target = st.selectbox(
        "Target Column",
        options=target_options,
        index=current_index,
        key="modeling_target_select",
        help="Select the column you want to predict, or 'None' for clustering",
    )

    target_col = None if selected_target == "None" else selected_target
    st.session_state["modeling_target_col"] = selected_target

    st.divider()

    # Model recommendation
    st.markdown("### Step 2: Model Recommendation")
    problem_type_hint, recommended_model = recommend_model_from_dataset(prepared_df, target_col)

    if recommended_model:
        st.info(
            f"💡 **Recommended Model:** `{recommended_model}` "
            f"(Problem type: {problem_type_hint or 'unknown'})"
        )
    else:
        st.warning("⚠️ No model recommendation available for this dataset configuration.")

    st.divider()

    # Model selection
    st.markdown("### Step 3: Select and Run Model")

    if target_col is None:
        # Unsupervised models
        model_options = ["K-means Clustering"]
        default_model = "K-means Clustering"
    else:
        # Supervised models
        model_options = [
            "Logistic Regression",
            "Linear Regression",
            "Random Forest",
            "SVM",
        ]
        default_model = recommended_model if recommended_model and recommended_model != "K-means Clustering" else model_options[0]

    selected_model = st.selectbox(
        "Model Algorithm",
        options=model_options,
        index=model_options.index(default_model) if default_model in model_options else 0,
        key="modeling_algorithm_select",
    )

    # Additional parameters for K-means
    n_clusters = 3
    if selected_model == "K-means Clustering":
        n_clusters = st.number_input(
            "Number of Clusters",
            min_value=2,
            max_value=min(20, len(prepared_df)),
            value=3,
            step=1,
            key="kmeans_n_clusters",
        )

    # Run model button
    run_model = st.button("🚀 Train Model", type="primary", use_container_width=True)

    if run_model:
        try:
            with st.spinner("Training model... This may take a moment."):
                if selected_model == "K-means Clustering":
                    # Unsupervised: K-means
                    X_encoded, _ = prepare_model_inputs(prepared_df, target_col, needs_target=False)
                    results, problem_type = run_kmeans_model(X_encoded, n_clusters)
                else:
                    # Supervised models
                    X_encoded, y_series = prepare_model_inputs(prepared_df, target_col, needs_target=True)
                    problem_type, results = train_supervised_model(selected_model, X_encoded, y_series)

                # Get data summary for context
                data_summary = (
                    f"Dataset: {prepared_df.shape[0]} rows, {prepared_df.shape[1]} columns. "
                    f"Target: {target_col if target_col else 'None (clustering)'}."
                )

                # Display results
                display_model_results(results, problem_type, data_summary=data_summary)

                st.success("✅ Model training completed!")

        except ModelingError as e:
            st.error(f"❌ Modeling Error: {str(e)}")
            # Try to get LLM explanation
            try:
                error_explanation = explain_modeling_error_with_llm(str(e), prepared_df, target_col)
                if error_explanation:
                    st.info(f"💡 **AI Explanation:** {error_explanation}")
            except Exception:
                pass  # If LLM explanation fails, just show the error

        except Exception as e:
            st.error(f"❌ Unexpected error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

    # Show previous results if available
    if "best_model_name" in st.session_state and not run_model:
        st.divider()
        st.markdown("### Previous Model Results")
        if "modeling_result_summary" in st.session_state:
            st.markdown(st.session_state["modeling_result_summary"])
        if "modeling_ai_evaluation" in st.session_state and st.session_state["modeling_ai_evaluation"]:
            st.markdown("---")
            st.markdown("### 🤖 AI Evaluation of This Model")
            st.markdown(st.session_state["modeling_ai_evaluation"])


if __name__ == "__main__":
    main()

chatbot_sidebar()
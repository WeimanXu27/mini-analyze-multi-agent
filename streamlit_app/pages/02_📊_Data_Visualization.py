import importlib
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import describe
import streamlit as st
import io
import base64
import re

from chatbot import chatbot_sidebar
from utils import dataset_summary_caption, ensure_data_card
from backend.graph_core import run_eda_summary_on_dataframe

def _save_figure_to_viz_images(fig, title: str) -> None:
    """
    Convert a Matplotlib figure to a base64 data URI and store it
    in st.session_state['viz_images'] so the Report page can reuse
    the exact same charts.
    """
    if "viz_images" not in st.session_state:
        st.session_state["viz_images"] = []

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    data_uri = f"data:image/png;base64,{encoded}"

    st.session_state["viz_images"].append(
        {
            "title": title,
            "data_uri": data_uri,
        }
    )


def _load_statsmodels_support() -> Tuple[bool, object, object]:
    """Attempt to import statsmodels helpers and return availability."""
    statsmodels_spec = importlib.util.find_spec("statsmodels")
    if not statsmodels_spec:
        return False, None, None

    try:
        statsmodels_outliers = importlib.import_module("statsmodels.stats.outliers_influence")
        statsmodels_tools = importlib.import_module("statsmodels.tools.tools")
        vif_fn = getattr(statsmodels_outliers, "variance_inflation_factor", None)
        add_const_fn = getattr(statsmodels_tools, "add_constant", None)
        has_support = vif_fn is not None and add_const_fn is not None
        return has_support, vif_fn, add_const_fn
    except ModuleNotFoundError:
        return False, None, None


HAS_VIF_SUPPORT, variance_inflation_factor, add_constant = _load_statsmodels_support()


def render_page_setup() -> None:
    st.session_state["page_name"] = "DataVisualization"
    st.title("📊 Data Visualization")

    st.markdown(
        """
        <style>
        .scrollable-table { overflow-x: auto; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_data_card_and_preview(df: pd.DataFrame) -> Tuple[list[str], list[str]]:
    st.header("📋 Data Card & Preview")

    # Ensure data_card exists (auto-generate if needed)
    data_card = ensure_data_card(st.session_state, df)
    st.subheader("📋 Column Information")
    st.dataframe(data_card, width="stretch", hide_index=True)

    st.subheader("👀 Data Preview")
    with st.container():
        st.markdown('<div class="scrollable-table">', unsafe_allow_html=True)
        st.dataframe(df.head(10), width="stretch", height=420)
        st.markdown("</div>", unsafe_allow_html=True)

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=["int64", "float64"]).columns.tolist()
    st.caption(dataset_summary_caption(df))

    return numeric_cols, categorical_cols


def render_descriptive_stats(df: pd.DataFrame, numeric_cols: Iterable[str]) -> pd.DataFrame:
    stats_data = {}
    for col in numeric_cols:
        stats = describe(df[col].dropna())
        stats_data[col] = {
            "count": stats.nobs,
            "mean": stats.mean,
            "variance": stats.variance,
            "min": stats.minmax[0],
            "max": stats.minmax[1],
            "skewness": stats.skewness,
            "kurtosis": stats.kurtosis,
        }

    descriptive_df = pd.DataFrame(stats_data).T
    st.session_state["scipy_stats"] = descriptive_df
    st.dataframe(descriptive_df, width="stretch")
    return descriptive_df


def render_histograms_and_boxplots(df: pd.DataFrame, numeric_cols: Iterable[str]) -> None:
    """
    For each numeric column, show a histogram and a boxplot in the UI,
    and save the figures into st.session_state['viz_images'] so that
    the Report page can embed the same charts.
    """
    numeric_cols = list(numeric_cols)

    for col_name in numeric_cols:
        st.markdown(f"**{col_name}**")
        col1, col2 = st.columns(2)

        # Histogram
        with col1:
            try:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(df[col_name], bins=30, kde=True, ax=ax, color="orange")
                ax.set_title(f"Histogram: {col_name}", fontsize=10)
                plt.tight_layout()
                st.pyplot(fig)

                # Save for report
                _save_figure_to_viz_images(fig, f"Histogram of {col_name}")

                plt.close(fig)
            except Exception as err:
                st.error(f"Error plotting histogram for {col_name}: {err}")

        # Boxplot
        with col2:
            try:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.boxplot(y=df[col_name], ax=ax, color="skyblue")
                ax.set_title(f"Box Plot: {col_name}", fontsize=10)
                ax.set_ylabel("")
                plt.tight_layout()
                st.pyplot(fig)

                # Save for report
                _save_figure_to_viz_images(fig, f"Box plot of {col_name}")

                plt.close(fig)
            except Exception as err:
                st.error(f"Error plotting boxplot for {col_name}: {err}")

        st.markdown("---")


def render_correlation_analysis(df: pd.DataFrame, numeric_cols: Iterable[str]) -> None:
    numeric_cols = list(numeric_cols)
    if len(numeric_cols) <= 1:
        st.info("ℹ️ Need at least 2 numeric columns to generate a correlation heatmap.")
        return

    try:
        corr = df[numeric_cols].corr(numeric_only=True)
        st.session_state["correlation_matrix"] = corr

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            corr,
            annot=True,
            cmap="coolwarm",
            center=0,
            fmt=".2f",
            square=True,
            ax=ax,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title("Correlation Matrix", fontsize=14, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)

        # Save for report
        _save_figure_to_viz_images(fig, "Correlation matrix (numeric features)")

        plt.close(fig)
    except Exception as err:
        st.error(f"Error generating correlation heatmap: {err}")


def render_vif_analysis(df: pd.DataFrame, numeric_cols: Iterable[str]) -> None:
    st.markdown("##### 📊 VIF Analysis")
    if not HAS_VIF_SUPPORT:
        st.caption("Install statsmodels to compute variance inflation factors.")
        return

    numeric_cols = list(numeric_cols)
    numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce").copy()
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan).dropna()

    if numeric_df.empty or numeric_df.shape[1] < 2:
        st.caption("Need at least two numeric columns with valid values to compute VIF.")
        return

    zero_var_cols = [col for col in numeric_df.columns if numeric_df[col].std(ddof=0) == 0]
    if zero_var_cols:
        st.caption(f"Skipping VIF for constant columns: {', '.join(zero_var_cols)}.")
        numeric_df = numeric_df.drop(columns=zero_var_cols)

    if numeric_df.shape[1] < 2:
        st.caption("Need at least two non-constant numeric columns to compute VIF.")
        return

    try:
        X_vif = add_constant(numeric_df, has_constant="add")
        vif_data = []
        for idx, column in enumerate(X_vif.columns):
            if column == "const":
                continue
            vif_value = variance_inflation_factor(X_vif.values, idx)
            vif_data.append({"Variable": column, "VIF": float(vif_value)})
        vif_df = (
            pd.DataFrame(vif_data)
            .sort_values(by="VIF", ascending=False)
            .reset_index(drop=True)
        )
        st.session_state["vif_df"] = vif_df
        st.dataframe(vif_df, width="stretch")
    except Exception as err:
        st.warning(f"Unable to compute VIF: {err}")


def render_numeric_analysis(df: pd.DataFrame, numeric_cols: Iterable[str]) -> None:
    numeric_cols = list(numeric_cols)
    if not numeric_cols:
        return

    # Reset stored visualization images each time we render numeric analysis.
    # Categorical plots and correlation heatmap will append to this list.
    st.session_state["viz_images"] = []

    st.header("📊 Numeric Columns Analysis")
    st.markdown("##### 📊 Descriptive Statistics")
    render_descriptive_stats(df, numeric_cols)

    st.markdown("##### 📊 Histograms and Boxplots")
    render_histograms_and_boxplots(df, numeric_cols)

    st.markdown("##### 🔗 Correlation Analysis")
    render_correlation_analysis(df, numeric_cols)

    render_vif_analysis(df, numeric_cols)


def render_categorical_analysis(df: pd.DataFrame, categorical_cols: Iterable[str]) -> None:
    """
    Render bar charts for categorical columns and save them into
    st.session_state['viz_images'] for the Report page.
    """
    categorical_cols = list(categorical_cols)
    if not categorical_cols:
        return

    st.subheader("📋 Categorical Columns Analysis")
    st.markdown("##### 📊 Bar Charts")

    cols_per_row = min(3, len(categorical_cols))
    for idx in range(0, len(categorical_cols), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for column_idx, col_name in enumerate(categorical_cols[idx: idx + cols_per_row]):
            with row_cols[column_idx]:
                try:
                    unique_count = df[col_name].nunique()
                    if unique_count > 20:
                        st.caption(
                            f"Skipping bar chart for '{col_name}' because it has "
                            f"{unique_count} unique categories (too many to display cleanly)."
                        )
                        continue

                    value_counts = df[col_name].value_counts(dropna=False).reset_index()
                    value_counts.columns = ["category", "count"]

                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.barplot(
                        data=value_counts,
                        x="count",
                        y="category",
                        hue="category",
                        palette="Set2",
                        ax=ax,
                        legend=False,
                    )
                    ax.set_title(f"Bar Chart: {col_name}", fontsize=10)
                    ax.set_xlabel("Count")
                    ax.set_ylabel("")
                    plt.tight_layout()
                    st.pyplot(fig)

                    # Save for report
                    _save_figure_to_viz_images(fig, f"Bar chart of {col_name}")

                    plt.close(fig)
                except Exception as err:
                    st.error(f"Error plotting {col_name}: {err}")


def _strip_json_block(text: str) -> str:
    """
    Remove a trailing fenced JSON block (```json ... ```) if present.

    We keep only the human-readable markdown part that should appear in
    the Agent Summary panel and the PDF report.
    """
    if not text:
        return ""

    # Work on a lower-cased copy for robust matching.
    lower_text = text.lower()

    # Look for common patterns like ```json or ``` json.
    for needle in ("```json", "``` json"):
        idx = lower_text.find(needle)
        if idx != -1:
            # Return everything before the JSON fence.
            return text[:idx].rstrip()

    # No JSON fence found – just trim surrounding whitespace.
    return text.strip()



def render_agent_summary_section(
    df: pd.DataFrame,
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
) -> None:
    """
    Render the Agent Summary section for the visualization page.

    This function:
      * Builds a structured data_profile (numeric stats, correlations, VIF,
        categorical value counts) for the backend visualization agent.
      * Calls the LangGraph EDA / visualization agent to generate a
        chart-aware narrative.
      * Falls back to a simple rule-based summary if the agent fails.
      * Exposes an editable text area whose content is stored in
        st.session_state["agent_viz_report"].
    """
    st.subheader("🤖 Agent Summary Report")

    default_text = (
        "Click **Generate Agent Summary Report** to let the agent summarize "
        "key patterns in the dataset (distributions, correlations, and "
        "categorical patterns). You can then edit the text below."
    )

    # Core text used by the rest of the app.
    if "agent_viz_report" not in st.session_state:
        st.session_state["agent_viz_report"] = default_text

    # Widget-level value so the text area and session_state stay in sync.
    if "agent_viz_report_input" not in st.session_state:
        st.session_state["agent_viz_report_input"] = st.session_state[
            "agent_viz_report"
        ]

    def _sync_agent_viz_report() -> None:
        """Sync text area content back into agent_viz_report."""
        st.session_state["agent_viz_report"] = st.session_state.get(
            "agent_viz_report_input",
            st.session_state.get("agent_viz_report", default_text),
        )

    def _build_fallback_summary() -> str:
        """Simple non-LLM fallback summary based on basic statistics."""
        lines: list[str] = []
        lines.append(
            f"The dataset contains {df.shape[0]:,} rows and {df.shape[1]} columns."
        )
        lines.append(
            f"There are {len(list(numeric_cols))} numeric columns and "
            f"{len(list(categorical_cols))} categorical columns."
        )

        corr = st.session_state.get("correlation_matrix")
        if corr is not None and not corr.empty:
            try:
                corr_abs = corr.abs()
                # Remove self-correlation
                for c in corr_abs.columns:
                    corr_abs.loc[c, c] = 0.0
                stacked = corr_abs.unstack().sort_values(ascending=False)
                stacked = stacked[stacked > 0]
                if not stacked.empty:
                    (col_a, col_b), max_val = stacked.index[0], stacked.iloc[0]
                    lines.append(
                        "The strongest linear relationship appears between "
                        f"`{col_a}` and `{col_b}` (|correlation| ≈ {max_val:.2f})."
                    )
            except Exception:
                # If anything fails, quietly skip correlation commentary.
                pass

        lines.append(
            "Overall, consider focusing on variables with strong correlations "
            "to the target or to each other, and review categorical features "
            "with highly imbalanced distributions."
        )
        return "\n\n".join(lines)

    # ------------------------------------------------------------------
    # Build structured data_profile for the visualization agent.
    # ------------------------------------------------------------------
    numeric_cols_list = list(numeric_cols)
    categorical_cols_list = list(categorical_cols)

    scipy_stats = st.session_state.get("scipy_stats")
    corr = st.session_state.get("correlation_matrix")
    vif_df = st.session_state.get("vif_df")

    # Top-k category counts per categorical column (useful for bar-chart reasoning).
    categorical_value_counts: dict[str, dict[str, int]] = {}
    for col in categorical_cols_list:
        try:
            vc = df[col].value_counts(dropna=False).head(15)
            categorical_value_counts[col] = {
                str(idx): int(val) for idx, val in vc.items()
            }
        except Exception:
            continue

    data_profile: dict[str, object] = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "column_types": {
            **{col: "numeric" for col in numeric_cols_list},
            **{col: "categorical" for col in categorical_cols_list},
        },
        "numeric_summary": scipy_stats.to_dict(orient="index")
        if isinstance(scipy_stats, pd.DataFrame)
        else None,
        "correlation_matrix": corr.to_dict()
        if isinstance(corr, pd.DataFrame)
        else None,
        "vif": vif_df.to_dict(orient="records")
        if isinstance(vif_df, pd.DataFrame)
        else None,
        "categorical_value_counts": categorical_value_counts,
    }

    # ------------------------------------------------------------------
    # Trigger the agent to generate / refresh the summary.
    # ------------------------------------------------------------------
    col1, col2 = st.columns([1, 3])

    with col1:
        if st.button("Generate Agent Summary Report", type="primary"):
            user_goal = (
                st.session_state.get("agentic_goal_text")
                or st.session_state.get("business_goal")
                or "Please summarize the main distribution patterns and correlations in this dataset."
            )

            try:
                with st.spinner("Creating summary report..."):
                    eda_insights, data_profile = run_eda_summary_on_dataframe(
                        df,
                        user_message=user_goal,
                    )

                if eda_insights:
                    # Remove any trailing ```json ... ``` block for UI display
                    cleaned_text = _strip_json_block(eda_insights)

                    # Update both the core text and the widget's text with CLEAN narrative
                    st.session_state["agent_viz_report"] = cleaned_text
                    st.session_state["agent_viz_report_input"] = cleaned_text
                else:
                    # No narrative returned → fall back to rule-based summary
                    fallback = _build_fallback_summary()
                    st.session_state["agent_viz_report"] = fallback
                    st.session_state["agent_viz_report_input"] = fallback


                # Cache the structured profile for potential reuse on other pages.
                if data_profile is not None:
                    st.session_state["agent_data_profile"] = data_profile

            except Exception as err:
                st.warning(
                    "The visualization agent could not generate a summary. "
                    "A simple rule-based summary has been provided instead."
                )
                fallback = _build_fallback_summary() + f"\n\n(Agent error: {err})"
                st.session_state["agent_viz_report"] = fallback
                st.session_state["agent_viz_report_input"] = fallback

    with col2:
        st.caption(
            "You can regenerate the agent summary at any time. "
            "The text is fully editable and will be saved in the report."
        )

    # ------------------------------------------------------------------
    # Editable text area.
    # ------------------------------------------------------------------
    st.text_area(
        "Agent's analysis and recommendations:",
        key="agent_viz_report_input",
        height=500,
        help=(
            "This section contains the AI agent's summary of the visualizations "
            "and recommendations. You can edit it freely."
        ),
        on_change=_sync_agent_viz_report,
    )


def main() -> None:
    render_page_setup()

    if "dataset" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")
        st.stop()

    df = st.session_state["dataset"]

    numeric_cols, categorical_cols = render_data_card_and_preview(df)
    st.divider()

    render_numeric_analysis(df, numeric_cols)
    st.divider()

    render_categorical_analysis(df, categorical_cols)
    st.divider()

    render_agent_summary_section(df, numeric_cols, categorical_cols)


if __name__ == "__main__":
    main()

chatbot_sidebar()

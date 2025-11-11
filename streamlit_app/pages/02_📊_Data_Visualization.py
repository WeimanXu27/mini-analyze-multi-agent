import importlib
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import describe
import streamlit as st

from chatbot import chatbot_sidebar
from utils import dataset_summary_caption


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

    if "data_card" in st.session_state:
        st.subheader("📋 Column Information")
        st.dataframe(st.session_state["data_card"], width="stretch", hide_index=True)
    else:
        st.info(
            "ℹ️ No column information found. Please go to the Upload & Schema page to edit and save column information."
        )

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
    for col_name in numeric_cols:
        st.markdown(f"**{col_name}**")
        col1, col2 = st.columns(2)

        with col1:
            try:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(df[col_name], bins=30, kde=True, ax=ax, color="orange")
                ax.set_title(f"Histogram: {col_name}", fontsize=10)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            except Exception as err:
                st.error(f"Error plotting histogram for {col_name}: {err}")

        with col2:
            try:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.boxplot(y=df[col_name], ax=ax, color="skyblue")
                ax.set_title(f"Box Plot: {col_name}", fontsize=10)
                ax.set_ylabel("")
                plt.tight_layout()
                st.pyplot(fig)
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

    st.header("📊 Numeric Columns Analysis")
    st.markdown("##### 📊 Descriptive Statistics")
    render_descriptive_stats(df, numeric_cols)

    st.markdown("##### 📊 Histograms and Boxplots")
    render_histograms_and_boxplots(df, numeric_cols)

    st.markdown("##### 🔗 Correlation Analysis")
    render_correlation_analysis(df, numeric_cols)

    render_vif_analysis(df, numeric_cols)


def render_categorical_analysis(df: pd.DataFrame, categorical_cols: Iterable[str]) -> None:
    categorical_cols = list(categorical_cols)
    if not categorical_cols:
        return

    st.subheader("📋 Categorical Columns Analysis")
    st.markdown("##### 📊 Bar Charts")

    cols_per_row = min(3, len(categorical_cols))
    for idx in range(0, len(categorical_cols), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for column_idx, col_name in enumerate(categorical_cols[idx : idx + cols_per_row]):
            with row_cols[column_idx]:
                try:
                    unique_count = df[col_name].nunique()
                    if unique_count > 20:
                        st.info(f"{col_name}: Too many unique values ({unique_count})")
                        continue

                    fig, ax = plt.subplots(figsize=(6, 4))
                    value_counts = df[col_name].value_counts().head(10)
                    value_counts_df = value_counts.reset_index()
                    value_counts_df.columns = ["category", "count"]
                    sns.barplot(
                        data=value_counts_df,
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
                    plt.close(fig)
                except Exception as err:
                    st.error(f"Error plotting {col_name}: {err}")


def render_agent_summary_section() -> None:
    st.subheader("🤖 Agent Summary Report")

    default_text = "call agent to generate summary report"  # TODO
    st.session_state.setdefault("agent_viz_report", default_text)

    if st.button("Generate Agent Summary Report"):
        st.session_state["agent_viz_report"] = default_text

    report_text = st.text_area(
        "Agent's analysis and recommendations will appear here:",
        value=st.session_state["agent_viz_report"],
        height=500,
        key="agent_report_text",
        help="This section will contain the AI agent's summary of the visualizations and recommendations.",
    )
    st.session_state["agent_viz_report"] = report_text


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

    render_agent_summary_section()


if __name__ == "__main__":
    main()

chatbot_sidebar()

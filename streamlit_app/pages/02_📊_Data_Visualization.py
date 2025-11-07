import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import prompts

from chatbot import chatbot_sidebar, ds_agent

# -------------------------
# Page Setup
# -------------------------
st.session_state["page_name"] = "DataVisualization"
st.title("📊 Data Visualization")

# Check if dataset exists in session_state
if "dataset" not in st.session_state:
    st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")
    st.stop()

st.markdown(
    """
    <style>
    .scrollable-table { overflow-x: auto; }
    </style>
    """,
    unsafe_allow_html=True
)

if "dataset" in st.session_state:
    df = st.session_state["dataset"]

    # ===== 1. Data Card and Data Preview =====
    st.header("📋 Data Card & Preview")
    
    # Display saved column information if available
    if "data_card" in st.session_state:
        data_card = st.session_state["data_card"]
        st.subheader("📋 Column Information")
        st.dataframe(
            data_card,
            width='stretch',
            hide_index=True
        )
    else:
        st.info("ℹ️ No column information found. Please go to the Upload & Schema page to edit and save column information.")
    
    # Data Preview
    st.subheader("👀 Data Preview")
    with st.container():
        st.markdown('<div class="scrollable-table">', unsafe_allow_html=True)
        st.dataframe(df.head(10), width='stretch', height=420)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Quick stats
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=["int64", "float64"]).columns.tolist()
    
    st.caption(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]} | Numeric: {len(num_cols)} | Categorical: {len(cat_cols)}")
    
    st.divider()
    
    # ===== 2. Univariate Analysis =====
    st.header("📊 Univariate Analysis")
    
    # Numeric columns analysis
    if num_cols:
        st.subheader("📈 Numeric Columns Analysis")
        
        # Boxplots for all numeric columns
        st.markdown("##### 📦 Boxplots")
        if len(num_cols) > 0:
            # Calculate number of columns for grid layout
            n_cols = min(3, len(num_cols))
            cols_per_row = n_cols
            
            for i in range(0, len(num_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, col_name in enumerate(num_cols[i:i+cols_per_row]):
                    with row_cols[j]:
                        try:
                            fig, ax = plt.subplots(figsize=(6, 4))
                            sns.boxplot(y=df[col_name], ax=ax, color="skyblue")
                            ax.set_title(f"Box Plot: {col_name}", fontsize=10)
                            ax.set_ylabel("")
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)
                        except Exception as e:
                            st.error(f"Error plotting {col_name}: {str(e)}")
        
        # Histograms for all numeric columns
        st.markdown("##### 📊 Histograms")
        if len(num_cols) > 0:
            n_cols = min(3, len(num_cols))
            cols_per_row = n_cols
            
            for i in range(0, len(num_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, col_name in enumerate(num_cols[i:i+cols_per_row]):
                    with row_cols[j]:
                        try:
                            fig, ax = plt.subplots(figsize=(6, 4))
                            sns.histplot(df[col_name], bins=30, kde=True, ax=ax, color="orange")
                            ax.set_title(f"Histogram: {col_name}", fontsize=10)
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)
                        except Exception as e:
                            st.error(f"Error plotting {col_name}: {str(e)}")
    
    # Categorical columns analysis
    if cat_cols:
        st.subheader("📋 Categorical Columns Analysis")
        st.markdown("##### 📊 Bar Charts")
        
        if len(cat_cols) > 0:
            n_cols = min(3, len(cat_cols))
            cols_per_row = n_cols
            
            for i in range(0, len(cat_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, col_name in enumerate(cat_cols[i:i+cols_per_row]):
                    with row_cols[j]:
                        try:
                            # Limit unique values for better visualization
                            unique_count = df[col_name].nunique()
                            if unique_count > 20:
                                st.info(f"{col_name}: Too many unique values ({unique_count})")
                            else:
                                fig, ax = plt.subplots(figsize=(6, 4))
                                value_counts = df[col_name].value_counts().head(10)
                                sns.barplot(x=value_counts.values, y=value_counts.index, ax=ax, palette="Set2")
                                ax.set_title(f"Bar Chart: {col_name}", fontsize=10)
                                ax.set_xlabel("Count")
                                ax.set_ylabel("")
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close(fig)
                        except Exception as e:
                            st.error(f"Error plotting {col_name}: {str(e)}")
    
    st.divider()
    
    # ===== 3. Correlation Map =====
    st.header("🔗 Correlation Analysis")
    
    if len(num_cols) > 1:
        st.subheader("📌 Correlation Heatmap")
        try:
            corr = df[num_cols].corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, 
                       fmt='.2f', square=True, ax=ax, cbar_kws={"shrink": 0.8})
            ax.set_title("Correlation Matrix", fontsize=14, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.error(f"Error generating correlation heatmap: {str(e)}")
    else:
        st.info("ℹ️ Need at least 2 numeric columns to generate a correlation heatmap.")
    
    st.divider()
    
    # ===== 4. Agent Summary Report =====
    st.subheader("🤖 Agent Summary Report")

    # Initialize agent report in session state if not exists
    if "agent_viz_report" not in st.session_state:
        st.session_state["agent_viz_report"] = ds_agent(prompt=prompts.visualization_prompt(business_objective="predict the price of the Airbnb listings", df=df.head(5).to_string(), data_card=data_card.to_string()))

    agent_report = st.text_area(
        "Agent's analysis and recommendations will appear here:",
        value=st.session_state["agent_viz_report"],
        height=200,
        key="agent_report_text",
        help="This section will contain the AI agent's summary of the visualizations and recommendations."
    )

else:
    st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")


chatbot_sidebar()

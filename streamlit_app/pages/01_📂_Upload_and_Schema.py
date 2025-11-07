import streamlit as st
import pandas as pd
import utils

from chatbot import chatbot_sidebar

# -------------------------
# Page Setup
# -------------------------

st.session_state["page_name"] = "DataSchema"
st.title("📂 Data Schema")

# Check if dataset exists in session_state
if "dataset" not in st.session_state:
    st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")
    st.stop()
    
# Load dataset
df = st.session_state["dataset"]

st.header(f"Dataset: {st.session_state['uploaded_filename']}")
st.subheader("📊 Dataset Overview")

# -------------------------
# Dataset Metrics
# -------------------------

num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = df.select_dtypes(exclude=["int64", "float64"]).columns.tolist()
null_count = df.isnull().sum().sum()
duplicate_count = df.duplicated().sum()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Rows", f"{df.shape[0]:,}")
    st.metric("Numeric Columns", len(num_cols))

with col2:
    st.metric("Total Columns", df.shape[1])
    st.metric("Categorical Columns", len(cat_cols))

with col3:
    st.metric("Null Values", f"{null_count:,}")
    st.metric("Duplicates", f"{duplicate_count:,}")

# -------------------------
# Data Card
# -------------------------
st.subheader("📋 Data Card")


with st.container():
    # Configure column types for editing
    column_config = {
        "Column Name": st.column_config.TextColumn("Column Name", disabled=True),
        "Data Type": st.column_config.TextColumn("Data Type"),
        "Description": st.column_config.TextColumn("Description"),
        "Measure/Category": st.column_config.SelectboxColumn("Measure/Category", options=["Measure", "Category"]),
        "Continuous/Discrete/Nominal/Ordinal": st.column_config.SelectboxColumn("Continuous/Discrete/Nominal/Ordinal", options=["Continuous", "Discrete", "Nominal", "Ordinal"]),
    }

    # Initialize data_card from session_state if it exists, otherwise create new one
    if "data_card" in st.session_state:
        initial_data_card = st.session_state["data_card"]
    else:
        initial_data_card = utils.data_card(df)

    data_card = st.data_editor(
            initial_data_card,
            column_config=column_config,
            use_container_width=True,
            hide_index=True,
            key="column_info_editor"
        )
    
    # Automatically save the edited data_card to session_state
    st.session_state["data_card"] = data_card
    
    # Save button for edited columns
    if st.button("💾 Save Column Information", type="primary", use_container_width=True):
        st.session_state["data_card"] = data_card
        st.success("✅ Column information saved! You can now use this in other pages.")

# -------------------------
# Data Preview
# -------------------------
st.subheader("👀 Data Preview")
st.dataframe(df.head())

# -------------------------
# Cleaning Options
# - Need to renovate with more cleaning options
# -------------------------
st.subheader("Cleaning Options")

if st.checkbox("Remove Missing Values"):
    df = df.dropna()

if st.checkbox("Remove Duplicates"):
    df = df.drop_duplicates()

if st.checkbox("Standardize Column Names"):
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# -------------------------
# Save Cleaned Data
# -------------------------
if st.button("💾 Save Cleaned Dataset"):
    st.session_state["dataset"] = df  # replace original dataset
    st.success("✅ Cleaned dataset saved! This version will be used in the next steps.")

st.subheader("Preview of Cleaned Data")
st.write(df.head())

# -------------------------
# Download Option
# -------------------------
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Download as CSV",
    data=csv,
    file_name="cleaned_dataset.csv",
    mime="text/csv",
)


chatbot_sidebar()

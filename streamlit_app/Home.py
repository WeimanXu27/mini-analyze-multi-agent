"""
Home page for Mini Analyze application.
Provides data source connection interfaces for various databases and file uploads.
"""

import pandas as pd
import streamlit as st

from ui_components import (
    import_sql_agent_functions,
    render_bigquery_tab,
    render_csv_upload_tab,
    render_googlesheets_tab,
    render_llm_selector_sidebar,
    render_sql_database_tab,
    store_dataset,
)

# ============================================================================
# Page Configuration
# ============================================================================
st.set_page_config(page_title="Mini Analyze", page_icon="🤖", layout="wide")

# ============================================================================
# CSS Styling
# ============================================================================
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



# ============================================================================
# Main UI
# ============================================================================

# Title
st.markdown("<h1 class='main-title'>Mini Analyze</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>Your first Data science AI agent, providing an end-to-end assistant for Data Cleaning, Analysis, Modeling, and Reporting 📊</p>",
    unsafe_allow_html=True
)

# Data Source Selection with Tabs
st.markdown("### 📊 Connect to Your Data Source")
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📤 Upload CSV",
    "🔵 BigQuery",
    "📑 Google Sheets",
    "❄️ Snowflake",
    "🐘 PostgreSQL",
    "🗄️ MySQL",
    "🔴 Redshift"
])

# Tab 1: Upload CSV
with tab1:
    render_csv_upload_tab()

# Tab 2: BigQuery
with tab2:
    render_bigquery_tab()

# Tab 3: Google Sheets
with tab3:
    render_googlesheets_tab()

# Tab 4: Snowflake
with tab4:
    sql_funcs = import_sql_agent_functions()
    if sql_funcs:
        def create_sf_db(**kwargs):
            return sql_funcs["create_snowflake_sqldb"](
                user=kwargs["user"],
                password=kwargs["password"],
                account=kwargs["account"],
                warehouse=kwargs["warehouse"],
                database=kwargs["database"],
                schema=kwargs["schema"],
            )
        
        render_sql_database_tab(
            db_name="Snowflake",
            credentials_key="sf_credentials",
            db_key="sf_db",
            generated_sql_key="sf_generated_sql",
            create_db_func=create_sf_db,
            database_type="snowflake",
            credential_fields={
                "user": {"type": "text", "help": "Your Snowflake username", "key": "sf_user"},
                "password": {"type": "password", "help": "Your Snowflake password", "key": "sf_password"},
                "account": {"type": "text", "help": "Your Snowflake account identifier", "key": "sf_account"},
                "warehouse": {"type": "text", "help": "Snowflake warehouse name", "key": "sf_warehouse"},
                "database": {"type": "text", "help": "Database name", "key": "sf_database"},
                "schema": {"type": "text", "help": "Schema name", "key": "sf_schema"},
            },
        )

# Tab 5: PostgreSQL
with tab5:
    sql_funcs = import_sql_agent_functions()
    if sql_funcs:
        def create_pg_db(**kwargs):
            return sql_funcs["create_postgresql_sqldb"](
                host=kwargs["host"],
                port=int(kwargs["port"]),
                database=kwargs["database"],
                user=kwargs["user"],
                password=kwargs["password"],
            )
        
        render_sql_database_tab(
            db_name="PostgreSQL",
            credentials_key="pg_credentials",
            db_key="pg_db",
            generated_sql_key="pg_generated_sql",
            create_db_func=create_pg_db,
            database_type="postgresql",
            credential_fields={
                "host": {"type": "text", "default": "localhost", "help": "Database host address", "key": "pg_host"},
                "port": {"type": "number", "default": 5432, "help": "PostgreSQL port (default: 5432)", "key": "pg_port"},
                "database": {"type": "text", "help": "Database name", "key": "pg_database"},
                "user": {"type": "text", "help": "PostgreSQL username", "key": "pg_user"},
                "password": {"type": "password", "help": "PostgreSQL password", "key": "pg_password"},
            },
        )

# Tab 6: MySQL
with tab6:
    sql_funcs = import_sql_agent_functions()
    if sql_funcs:
        def create_mysql_db(**kwargs):
            return sql_funcs["create_mysql_sqldb"](
                host=kwargs["host"],
                port=int(kwargs["port"]),
                database=kwargs["database"],
                user=kwargs["user"],
                password=kwargs["password"],
            )
        
        render_sql_database_tab(
            db_name="MySQL",
            credentials_key="mysql_credentials",
            db_key="mysql_db",
            generated_sql_key="mysql_generated_sql",
            create_db_func=create_mysql_db,
            database_type="mysql",
            credential_fields={
                "host": {"type": "text", "default": "localhost", "help": "Database host address", "key": "mysql_host"},
                "port": {"type": "number", "default": 3306, "help": "MySQL port (default: 3306)", "key": "mysql_port"},
                "database": {"type": "text", "help": "Database name", "key": "mysql_database"},
                "user": {"type": "text", "help": "MySQL username", "key": "mysql_user"},
                "password": {"type": "password", "help": "MySQL password", "key": "mysql_password"},
            },
        )

# Tab 7: Amazon Redshift
with tab7:
    sql_funcs = import_sql_agent_functions()
    if sql_funcs:
        def create_rs_db(**kwargs):
            return sql_funcs["create_redshift_sqldb"](
                host=kwargs["host"],
                port=int(kwargs["port"]),
                database=kwargs["database"],
                user=kwargs["user"],
                password=kwargs["password"],
            )
        
        render_sql_database_tab(
            db_name="Redshift",
            credentials_key="rs_credentials",
            db_key="rs_db",
            generated_sql_key="rs_generated_sql",
            create_db_func=create_rs_db,
            database_type="redshift",
            credential_fields={
                "host": {"type": "text", "help": "Redshift cluster endpoint (e.g., example.123456789.us-east-1.redshift.amazonaws.com)", "key": "rs_host"},
                "port": {"type": "number", "default": 5439, "help": "Redshift port (default: 5439)", "key": "rs_port"},
                "database": {"type": "text", "help": "Database name", "key": "rs_database"},
                "user": {"type": "text", "help": "Redshift username", "key": "rs_user"},
                "password": {"type": "password", "help": "Redshift password", "key": "rs_password"},
            },
        )

# Display Current Dataset Info
if "dataset" in st.session_state:
    st.markdown("---")
    st.markdown("### 📋 Current Dataset")
    df_current = st.session_state["dataset"]
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Filename", st.session_state.get("uploaded_filename", "Unknown"))
    with col2:
        st.metric("Rows", f"{df_current.shape[0]:,}")
    with col3:
        st.metric("Columns", df_current.shape[1])
    st.info("💡 Open the sidebar from the Top-Left corner (>>) to interact with the specialized AI Data Scientist!")

# Navigation Links
st.page_link("pages/01_📂_Data_Schema.py", label="Step1: DataSchema", icon="📂")
st.page_link("pages/02_📊_Data_Visualization.py", label="Step2: Data Visualization", icon="📊")
st.page_link("pages/03_🔧_Data_preparation.py", label="Step3: Data Preparation", icon="🔧")
st.page_link("pages/04_🤖_Modeling_and_Evaluation.py", label="Step4: Modeling & Evaluation", icon="🤖")
st.page_link("pages/05_📑_Report.py", label="Step5: Export Report", icon="📑")

# LLM Selector in Sidebar (appears at bottom of sidebar on all pages)
render_llm_selector_sidebar()

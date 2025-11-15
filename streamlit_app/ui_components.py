"""
UI Components for Mini Analyze application.

This module contains reusable Streamlit UI components for data source connections
and dataset management.
"""

import json
import os
import sys
from typing import Any, Dict, Optional, Callable

import pandas as pd
import streamlit as st

# Add parent directory to path for sql_agent imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


# ============================================================================
# Dataset Management
# ============================================================================

def store_dataset(df: pd.DataFrame, filename: str) -> None:
    """
    Store dataset in session state.
    
    Args:
        df: DataFrame to store
        filename: Name identifier for the dataset
    """
    st.session_state["dataset"] = df
    st.session_state["uploaded_filename"] = filename


# ============================================================================
# SQL Agent Import Helper
# ============================================================================

def import_sql_agent_functions() -> Optional[Dict[str, Callable]]:
    """
    Import sql_agent functions with fallback path handling.
    
    Returns:
        Dictionary of sql_agent functions or None if import fails
    """
    try:
        from sql_agent import (
            create_snowflake_sqldb,
            create_postgresql_sqldb,
            create_mysql_sqldb,
            create_redshift_sqldb,
            create_toolkit_and_tools,
            generate_sql_from_question,
            execute_sql_to_dataframe,
        )
        return {
            "create_snowflake_sqldb": create_snowflake_sqldb,
            "create_postgresql_sqldb": create_postgresql_sqldb,
            "create_mysql_sqldb": create_mysql_sqldb,
            "create_redshift_sqldb": create_redshift_sqldb,
            "create_toolkit_and_tools": create_toolkit_and_tools,
            "generate_sql_from_question": generate_sql_from_question,
            "execute_sql_to_dataframe": execute_sql_to_dataframe,
        }
    except ImportError:
        try:
            from streamlit_app.sql_agent import (
                create_snowflake_sqldb,
                create_postgresql_sqldb,
                create_mysql_sqldb,
                create_redshift_sqldb,
                create_toolkit_and_tools,
                generate_sql_from_question,
                execute_sql_to_dataframe,
            )
            return {
                "create_snowflake_sqldb": create_snowflake_sqldb,
                "create_postgresql_sqldb": create_postgresql_sqldb,
                "create_mysql_sqldb": create_mysql_sqldb,
                "create_redshift_sqldb": create_redshift_sqldb,
                "create_toolkit_and_tools": create_toolkit_and_tools,
                "generate_sql_from_question": generate_sql_from_question,
                "execute_sql_to_dataframe": execute_sql_to_dataframe,
            }
        except ImportError as e:
            st.error(f"❌ Failed to import sql_agent: {str(e)}")
            return None


# ============================================================================
# Data Source Connection UI Components
# ============================================================================

def render_sql_database_tab(
    db_name: str,
    credentials_key: str,
    db_key: str,
    generated_sql_key: str,
    create_db_func,
    database_type: str,
    credential_fields: Dict[str, Dict[str, Any]],
) -> None:
    """
    Render a SQL database connection tab with AI SQL generation.
    
    Args:
        db_name: Display name of the database
        credentials_key: Session state key for credentials
        db_key: Session state key for database connection
        generated_sql_key: Session state key for generated SQL
        create_db_func: Function to create database connection
        database_type: Database type string for SQL generation
        credential_fields: Dict of field configs {field_name: {type, default, help, key}}
    """
    st.markdown(f"#### Connect to {db_name}")
    st.info(f"💡 Enter your {db_name} credentials, then ask a question to generate SQL queries using AI.")
    
    # Credentials section
    st.markdown("##### 🔐 Credentials")
    with st.form(f"{db_name.lower()}_credentials_form"):
        col1, col2 = st.columns(2)
        fields = {}
        field_items = list(credential_fields.items())
        mid_point = (len(field_items) + 1) // 2
        
        with col1:
            for field_name, config in field_items[:mid_point]:
                field_type = config.get("type", "text")
                default = config.get("default", "")
                help_text = config.get("help", "")
                key = config.get("key", f"{db_name.lower()}_{field_name}")
                
                if field_type == "number":
                    fields[field_name] = st.number_input(
                        field_name.replace("_", " ").title(),
                        value=default if default else 0,
                        min_value=1,
                        max_value=65535,
                        help=help_text,
                        key=key
                    )
                elif field_type == "password":
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        type="password",
                        help=help_text,
                        key=key
                    )
                else:
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        value=default if default else "",
                        help=help_text,
                        key=key
                    )
        
        with col2:
            for field_name, config in field_items[mid_point:]:
                field_type = config.get("type", "text")
                default = config.get("default", "")
                help_text = config.get("help", "")
                key = config.get("key", f"{db_name.lower()}_{field_name}")
                
                if field_type == "number":
                    fields[field_name] = st.number_input(
                        field_name.replace("_", " ").title(),
                        value=default if default else 0,
                        min_value=1,
                        max_value=65535,
                        help=help_text,
                        key=key
                    )
                elif field_type == "password":
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        type="password",
                        help=help_text,
                        key=key
                    )
                else:
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        value=default if default else "",
                        help=help_text,
                        key=key
                    )
        
        connect_btn = st.form_submit_button(f"Connect to {db_name}", type="primary")
        
        if connect_btn:
            # Check if all required fields are filled (non-empty strings or non-zero numbers)
            all_filled = all(
                (isinstance(v, (int, float)) and v > 0) or (isinstance(v, str) and v.strip())
                for v in fields.values()
            )
            if not all_filled:
                st.warning("⚠️ Please fill in all required credential fields.")
            else:
                st.session_state[credentials_key] = fields
                st.success("✅ Credentials saved! You can now ask questions below.")
    
    # Question and SQL generation section
    if credentials_key in st.session_state:
        st.markdown("---")
        st.markdown("##### 🤖 Ask a Question (AI SQL Agent)")
        
        question_key = f"{db_name.lower()}_question"
        user_question = st.text_area(
            "Enter your question about the data:",
            height=100,
            help=f"Ask a natural language question about your {db_name} data. The AI will generate a SQL query for you.",
            placeholder="e.g., Show me the top 10 customers by revenue",
            key=question_key
        )
        
        generate_sql_btn = st.button("Generate SQL Query", type="primary", key=f"generate_{db_name.lower()}_sql_btn")
        
        if generate_sql_btn:
            if not user_question:
                st.warning("⚠️ Please enter a question.")
            else:
                try:
                    sql_funcs = import_sql_agent_functions()
                    if not sql_funcs:
                        return
                    
                    credentials = st.session_state[credentials_key]
                    
                    with st.spinner(f"🔗 Connecting to {db_name} and analyzing schema..."):
                        db = create_db_func(**credentials)
                        llm, toolkit, tools = sql_funcs["create_toolkit_and_tools"](db)
                    
                    with st.spinner("🧠 Generating SQL query..."):
                        generated_sql = sql_funcs["generate_sql_from_question"](
                            llm=llm,
                            tools=tools,
                            db=db,
                            question=user_question,
                            database_type=database_type,
                        )
                    
                    st.session_state[generated_sql_key] = generated_sql
                    st.session_state[db_key] = db
                    st.success("✅ SQL query generated successfully!")
                    
                except ImportError as e:
                    st.error(f"❌ Required packages not installed. Please check requirements.txt")
                except Exception as e:
                    st.error(f"❌ Error generating SQL: {str(e)}")
                    st.exception(e)
        
        # Display generated SQL
        if generated_sql_key in st.session_state:
            st.markdown("---")
            st.markdown("##### 📝 Generated SQL Query")
            st.code(st.session_state[generated_sql_key], language="sql")
            
            # Allow user to edit SQL
            st.markdown("###### ✏️ Edit SQL (Optional)")
            edited_sql_key = f"{db_name.lower()}_edited_sql"
            edited_sql = st.text_area(
                "Edit the SQL query if needed:",
                value=st.session_state[generated_sql_key],
                height=150,
                key=edited_sql_key
            )
            
            execute_btn = st.button("Execute SQL & Load Data", type="primary", key=f"execute_{db_name.lower()}_sql_btn")
            
            if execute_btn:
                try:
                    sql_funcs = import_sql_agent_functions()
                    if not sql_funcs:
                        return
                    
                    # Get or recreate db connection
                    if db_key in st.session_state:
                        db = st.session_state[db_key]
                    else:
                        credentials = st.session_state[credentials_key]
                        db = create_db_func(**credentials)
                    
                    sql_to_execute = edited_sql if edited_sql else st.session_state[generated_sql_key]
                    
                    with st.spinner("🏃 Executing SQL query..."):
                        df = sql_funcs["execute_sql_to_dataframe"](db, sql_to_execute)
                    
                    credentials = st.session_state[credentials_key]
                    db_name_short = credentials.get("database", db_name.lower())
                    store_dataset(df, f"{db_name.lower()}_{db_name_short}")
                    st.success(f"✅ Successfully loaded data from {db_name} ({df.shape[0]} rows, {df.shape[1]} columns)")
                    
                    # Display preview
                    st.markdown("###### 👀 Data Preview")
                    st.dataframe(df.head(100), width='stretch')
                    
                except Exception as e:
                    st.error(f"❌ Error executing SQL: {str(e)}")
                    st.exception(e)
    else:
        st.info(f"👆 Please enter your {db_name} credentials above and click 'Connect to {db_name}' first.")


def render_csv_upload_tab() -> None:
    """Render CSV file upload tab."""
    st.markdown("#### Upload a CSV file")
    uploaded_file = st.file_uploader(
        "Choose a CSV file to upload",
        type=["csv"],
        help="Upload a CSV file from your local machine"
    )
    
    if st.button("Load data", key="load_csv", type="primary"):
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                store_dataset(df, uploaded_file.name)
                st.success(f"✅ Successfully loaded: {uploaded_file.name} ({df.shape[0]} rows, {df.shape[1]} columns)")
            except Exception as e:
                st.error(f"❌ Error loading CSV file: {str(e)}")
        else:
            st.warning("⚠️ Please upload a CSV file first.")


def render_bigquery_tab() -> None:
    """Render BigQuery connection tab."""
    st.markdown("#### Connect to BigQuery")
    st.info("💡 You'll need a Google Cloud service account JSON key with BigQuery access.")
    
    with st.form("bigquery_form"):
        project_id = st.text_input("Project ID", help="Your Google Cloud project ID")
        query = st.text_area(
            "SQL Query",
            height=150,
            help="Enter your SQL query to fetch data from BigQuery",
            placeholder="SELECT * FROM `project.dataset.table` LIMIT 1000"
        )
        json_key = st.text_area(
            "Service Account JSON Key",
            height=200,
            help="Paste your service account JSON key here"
        )
        
        submit_bq = st.form_submit_button("Load data", type="primary")
        
        if submit_bq:
            if not all([project_id, query, json_key]):
                st.warning("⚠️ Please fill in all required fields.")
            else:
                try:
                    from google.oauth2 import service_account
                    from google.cloud import bigquery
                    
                    credentials = service_account.Credentials.from_service_account_info(
                        json.loads(json_key)
                    )
                    client = bigquery.Client(credentials=credentials, project=project_id)
                    query_job = client.query(query)
                    df = query_job.to_dataframe()
                    
                    store_dataset(df, f"bigquery_{project_id}")
                    st.success(f"✅ Successfully loaded data from BigQuery ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError:
                    st.error("❌ Required package not installed. Please install: pip install google-cloud-bigquery google-auth")
                except json.JSONDecodeError:
                    st.error("❌ Invalid JSON key format. Please check your service account key.")
                except Exception as e:
                    st.error(f"❌ Error connecting to BigQuery: {str(e)}")


def render_googlesheets_tab() -> None:
    """Render Google Sheets connection tab."""
    st.markdown("#### Connect to Google Sheets")
    st.info("💡 You'll need a Google Cloud service account JSON key with Google Sheets API access.")
    
    with st.form("googlesheets_form"):
        sheet_url = st.text_input(
            "Google Sheet URL",
            help="The full URL of your Google Sheet",
            placeholder="https://docs.google.com/spreadsheets/d/.../edit"
        )
        sheet_name = st.text_input(
            "Sheet Name",
            help="Name of the specific sheet/tab (leave empty for first sheet)",
            placeholder="Sheet1 (optional)"
        )
        json_key = st.text_area(
            "Service Account JSON Key",
            height=200,
            help="Paste your service account JSON key here"
        )
        
        submit_gs = st.form_submit_button("Load data", type="primary")
        
        if submit_gs:
            if not all([sheet_url, json_key]):
                st.warning("⚠️ Please provide both Sheet URL and JSON key.")
            else:
                try:
                    import gspread
                    from google.oauth2.service_account import Credentials
                    
                    scopes = ["https://www.googleapis.com/auth/spreadsheets.readonly"]
                    credentials = Credentials.from_service_account_info(
                        json.loads(json_key), scopes=scopes
                    )
                    client = gspread.authorize(credentials)
                    
                    sheet = client.open_by_url(sheet_url)
                    worksheet = sheet.worksheet(sheet_name) if sheet_name else sheet.sheet1
                    data = worksheet.get_all_records()
                    df = pd.DataFrame(data)
                    
                    filename = sheet_name if sheet_name else worksheet.title
                    store_dataset(df, f"googlesheet_{filename}")
                    st.success(f"✅ Successfully loaded data from Google Sheets: {filename} ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError:
                    st.error("❌ Required package not installed. Please install: pip install gspread google-auth")
                except json.JSONDecodeError:
                    st.error("❌ Invalid JSON key format. Please check your service account key.")
                except Exception as e:
                    st.error(f"❌ Error connecting to Google Sheets: {str(e)}")


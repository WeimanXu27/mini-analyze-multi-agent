"""
UI Components for Mini Analyze application.

This module contains reusable Streamlit UI components for data source connections
and dataset management.
"""

import hashlib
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
    
    # Get existing credentials from session state if available
    existing_credentials = st.session_state.get(credentials_key, {})
    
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
                
                # Use existing credential value if available, otherwise use default
                existing_value = existing_credentials.get(field_name, None)
                
                if field_type == "number":
                    # For numbers, use existing value or default or 0
                    initial_value = existing_value if existing_value is not None else (default if default else 0)
                    fields[field_name] = st.number_input(
                        field_name.replace("_", " ").title(),
                        value=initial_value,
                        min_value=1,
                        max_value=65535,
                        help=help_text,
                        key=key
                    )
                elif field_type == "password":
                    # For passwords, we can't show the actual value, but we can use empty string
                    # The key will maintain the value in session state
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        type="password",
                        value=existing_value if existing_value else "",
                        help=help_text,
                        key=key
                    )
                else:
                    # For text fields, use existing value or default
                    initial_value = existing_value if existing_value is not None else (default if default else "")
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        value=initial_value,
                        help=help_text,
                        key=key
                    )
        
        with col2:
            for field_name, config in field_items[mid_point:]:
                field_type = config.get("type", "text")
                default = config.get("default", "")
                help_text = config.get("help", "")
                key = config.get("key", f"{db_name.lower()}_{field_name}")
                
                # Use existing credential value if available, otherwise use default
                existing_value = existing_credentials.get(field_name, None)
                
                if field_type == "number":
                    # For numbers, use existing value or default or 0
                    initial_value = existing_value if existing_value is not None else (default if default else 0)
                    fields[field_name] = st.number_input(
                        field_name.replace("_", " ").title(),
                        value=initial_value,
                        min_value=1,
                        max_value=65535,
                        help=help_text,
                        key=key
                    )
                elif field_type == "password":
                    # For passwords, we can't show the actual value, but we can use empty string
                    # The key will maintain the value in session state
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        type="password",
                        value=existing_value if existing_value else "",
                        help=help_text,
                        key=key
                    )
                else:
                    # For text fields, use existing value or default
                    initial_value = existing_value if existing_value is not None else (default if default else "")
                    fields[field_name] = st.text_input(
                        field_name.replace("_", " ").title(),
                        value=initial_value,
                        help=help_text,
                        key=key
                    )
        
        connect_btn = st.form_submit_button(f"Connect to {db_name}", type="primary")
        
        if connect_btn:
            # For password fields, if left empty, preserve existing password
            for field_name, config in credential_fields.items():
                if config.get("type") == "password":
                    if not fields[field_name] or fields[field_name].strip() == "":
                        # If password field is empty, use existing password if available
                        if existing_credentials and field_name in existing_credentials:
                            fields[field_name] = existing_credentials[field_name]
            
            # Check if all required fields are filled (non-empty strings or non-zero numbers)
            all_filled = all(
                (isinstance(v, (int, float)) and v > 0) or (isinstance(v, str) and v.strip())
                for v in fields.values()
            )
            if not all_filled:
                st.warning("⚠️ Please fill in all required credential fields.")
            else:
                st.session_state[credentials_key] = fields
                
                # Establish connection immediately when Connect button is clicked
                try:
                    sql_funcs = import_sql_agent_functions()
                    if sql_funcs:
                        # Session state keys for caching
                        llm_key = f"{db_name.lower()}_llm"
                        toolkit_key = f"{db_name.lower()}_toolkit"
                        tools_key = f"{db_name.lower()}_tools"
                        credentials_hash_key = f"{db_name.lower()}_credentials_hash"
                        
                        # Create a hash of credentials to detect changes
                        credentials_str = json.dumps(fields, sort_keys=True)
                        credentials_hash = hashlib.md5(credentials_str.encode()).hexdigest()
                        
                        with st.spinner(f"🔗 Connecting to {db_name} and analyzing schema (this may take a moment)..."):
                            db = create_db_func(**fields)
                            llm, toolkit, tools = sql_funcs["create_toolkit_and_tools"](db, session_state=st.session_state)
                            
                            # Cache everything
                            st.session_state[db_key] = db
                            st.session_state[llm_key] = llm
                            st.session_state[toolkit_key] = toolkit
                            st.session_state[tools_key] = tools
                            st.session_state[credentials_hash_key] = credentials_hash
                        
                        st.success("✅ Connected successfully! You can now ask questions below.")
                    else:
                        st.success("✅ Credentials saved! You can now ask questions below.")
                except Exception as e:
                    st.error(f"❌ Error connecting to {db_name}: {str(e)}")
                    st.exception(e)
                    # Clear any partial connection state on error
                    for key in [db_key, llm_key, toolkit_key, tools_key, credentials_hash_key]:
                        if key in st.session_state:
                            del st.session_state[key]
    
    # Question and SQL generation section
    if credentials_key in st.session_state:
        st.markdown("---")
        st.markdown("##### 🤖 Ask a Question (AI SQL Agent)")
        
        # Session state keys for caching
        llm_key = f"{db_name.lower()}_llm"
        toolkit_key = f"{db_name.lower()}_toolkit"
        tools_key = f"{db_name.lower()}_tools"
        credentials_hash_key = f"{db_name.lower()}_credentials_hash"
        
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
                    
                    # Create a hash of credentials to detect changes
                    credentials_str = json.dumps(credentials, sort_keys=True)
                    credentials_hash = hashlib.md5(credentials_str.encode()).hexdigest()
                    
                    # Check if we need to recreate connections (credentials changed or don't exist)
                    need_new_connection = (
                        credentials_hash_key not in st.session_state or
                        st.session_state[credentials_hash_key] != credentials_hash or
                        db_key not in st.session_state or
                        llm_key not in st.session_state or
                        tools_key not in st.session_state
                    )
                    
                    if need_new_connection:
                        with st.spinner(f"🔗 Connecting to {db_name} and analyzing schema (this may take a moment)..."):
                            db = create_db_func(**credentials)
                            llm, toolkit, tools = sql_funcs["create_toolkit_and_tools"](db, session_state=st.session_state)
                            
                            # Cache everything
                            st.session_state[db_key] = db
                            st.session_state[llm_key] = llm
                            st.session_state[toolkit_key] = toolkit
                            st.session_state[tools_key] = tools
                            st.session_state[credentials_hash_key] = credentials_hash
                    else:
                        # Reuse cached connections (much faster!)
                        db = st.session_state[db_key]
                        llm = st.session_state[llm_key]
                        tools = st.session_state[tools_key]
                    
                    with st.spinner("🧠 Generating SQL query..."):
                        generated_sql = sql_funcs["generate_sql_from_question"](
                            llm=llm,
                            tools=tools,
                            db=db,
                            question=user_question,
                            database_type=database_type,
                        )
                    
                    st.session_state[generated_sql_key] = generated_sql
                    # Clear the edited SQL so the text_area will use the new generated SQL value
                    edited_sql_key = f"{db_name.lower()}_edited_sql"
                    if edited_sql_key in st.session_state:
                        del st.session_state[edited_sql_key]
                    st.success("✅ SQL query generated successfully!")
                    
                except ImportError as e:
                    st.error(f"❌ Required packages not installed. Please check requirements.txt")
                except Exception as e:
                    st.error(f"❌ Error generating SQL: {str(e)}")
                    st.exception(e)
                    # Clear cache on error to force reconnection next time
                    for key in [db_key, llm_key, toolkit_key, tools_key, credentials_hash_key]:
                        if key in st.session_state:
                            del st.session_state[key]
        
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


# ============================================================================
# LLM Selection Sidebar Component
# ============================================================================

def render_llm_selector_sidebar() -> None:
    """
    Render LLM provider and model selection in the sidebar.
    
    This component appears at the bottom of the sidebar and allows users to:
    - Select LLM provider (OpenAI or Gemini)
    - Select specific model
    - Enter API keys if not set in environment variables
    
    The selection is stored in session state and used by all agents.
    """
    try:
        from llm_factory import (
            get_available_providers,
            get_models_for_provider,
            DEFAULT_PROVIDER,
            DEFAULT_MODEL,
            GEMINI_AVAILABLE,
        )
    except ImportError:
        try:
            from streamlit_app.llm_factory import (
                get_available_providers,
                get_models_for_provider,
                DEFAULT_PROVIDER,
                DEFAULT_MODEL,
                GEMINI_AVAILABLE,
            )
        except ImportError:
            st.sidebar.error("❌ LLM factory not available")
            return
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🤖 LLM Settings")
    
    # Initialize session state defaults
    if "llm_provider" not in st.session_state:
        st.session_state["llm_provider"] = DEFAULT_PROVIDER
    if "llm_model" not in st.session_state:
        st.session_state["llm_model"] = DEFAULT_MODEL
    
    # Get available providers
    available_providers = get_available_providers()
    
    # Provider selection (display with capitalized names, but store lowercase)
    provider_display_names = {p: p.capitalize() for p in available_providers}
    display_options = [provider_display_names[p] for p in available_providers]
    
    # Get current provider display name
    current_provider = st.session_state["llm_provider"]
    current_display = provider_display_names.get(current_provider, display_options[0])
    
    try:
        current_index = display_options.index(current_display)
    except ValueError:
        current_index = 0
    
    selected_provider_display = st.sidebar.selectbox(
        "Provider",
        options=display_options,
        index=current_index,
        help="Select the LLM provider to use for all agents",
        key="llm_provider_select"
    )
    
    # Convert back to lowercase for storage
    selected_provider = selected_provider_display.lower()
    
    # Update session state
    if selected_provider != st.session_state["llm_provider"]:
        st.session_state["llm_provider"] = selected_provider
        # Reset model to default for new provider
        models = get_models_for_provider(selected_provider)
        if models:
            st.session_state["llm_model"] = models[0]
    
    # Model selection
    models = get_models_for_provider(selected_provider)
    if models:
        current_model = st.session_state.get("llm_model", models[0])
        
        # Find index of current model, or default to first
        try:
            current_index = models.index(current_model)
        except ValueError:
            current_index = 0
        
        selected_model = st.sidebar.selectbox(
            "Model",
            options=models,
            index=current_index,
            help=f"Select the specific {selected_provider_display} model",
            key="llm_model_select"
        )
        st.session_state["llm_model"] = selected_model
    else:
        st.sidebar.warning(f"No models available for {selected_provider_display}")
        return
    
    # API Key inputs
    st.sidebar.markdown("#### API Keys")
    st.sidebar.markdown(
        "<small>💡 API keys can also be set via environment variables</small>",
        unsafe_allow_html=True
    )
    
    if selected_provider == "openai":
        env_key = os.getenv("OPENAI_API_KEY", "")
        session_key = st.session_state.get("openai_api_key", "")
        default_value = session_key or env_key
        
        openai_key = st.sidebar.text_input(
            "OpenAI API Key",
            type="password",
            value=default_value,
            help="Enter your OpenAI API key (or set OPENAI_API_KEY env var)",
            key="openai_api_key_input"
        )
        
        if openai_key and openai_key != env_key:
            st.session_state["openai_api_key"] = openai_key
        elif not openai_key and env_key:
            st.session_state["openai_api_key"] = env_key
            st.sidebar.info("✅ Using API key from environment")
        elif not openai_key and not env_key:
            st.sidebar.warning("⚠️ Please enter your OpenAI API key above or set OPENAI_API_KEY environment variable.")
    
    elif selected_provider == "gemini":
        # Check if Gemini package is available
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            gemini_available = True
        except ImportError:
            gemini_available = False
        
        if not gemini_available:
            st.sidebar.error(
                "⚠️ Gemini support requires langchain-google-genai. "
                "Install with: pip install langchain-google-genai"
            )
        else:
            # Get value from session state or environment variables
            env_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
            session_key = st.session_state.get("gemini_api_key", "")
            default_value = session_key or env_key
            
            gemini_key = st.sidebar.text_input(
                "Gemini API Key",
                type="password",
                value=default_value,
                help="Enter your Google/Gemini API key (or set GOOGLE_API_KEY or GEMINI_API_KEY env var)",
                key="gemini_api_key_input"
            )
            
            # Update session state
            if gemini_key and gemini_key != env_key:
                # User entered a key, store it
                st.session_state["gemini_api_key"] = gemini_key
            elif not gemini_key and env_key:
                # Use environment variable if available
                st.session_state["gemini_api_key"] = env_key
                st.sidebar.info("✅ Using API key from environment")
            elif not gemini_key and not env_key:
                # Clear session state if empty and no env var
                if "gemini_api_key" in st.session_state:
                    del st.session_state["gemini_api_key"]
                st.sidebar.warning("⚠️ Please enter your Gemini API key above or set GOOGLE_API_KEY or GEMINI_API_KEY environment variable.")
    
    # Display current selection
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Current:** {selected_provider_display} - {st.session_state['llm_model']}",
        help="This selection applies to all agents (SQL, Backend, Chatbot)"
    )


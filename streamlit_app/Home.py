import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mini Analyze", page_icon="🤖", layout="wide")

# ===== CSS =====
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

# ===== Title =====
st.markdown("<h1 class='main-title'>Mini Analyze</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Your first Data science AI agent, providing an end-to-end assistant for Data Cleaning, Analysis, Modeling, and Reporting 📊</p>", unsafe_allow_html=True)

# ===== Data Source Selection with Tabs =====
st.markdown("### 📊 Connect to Your Data Source")
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📤 Upload CSV", 
    "🔵 BigQuery", 
    "❄️ Snowflake", 
    "📑 Google Sheets",
    "🐘 PostgreSQL",
    "🗄️ MySQL",
    "🔴 Redshift"
])

# ===== Tab 1: Upload CSV =====
with tab1:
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
                # Store in session state
                st.session_state["dataset"] = df
                st.session_state["uploaded_filename"] = uploaded_file.name
                st.success(f"✅ Successfully loaded: {uploaded_file.name} ({df.shape[0]} rows, {df.shape[1]} columns)")
            except Exception as e:
                st.error(f"❌ Error loading CSV file: {str(e)}")
        else:
            st.warning("⚠️ Please upload a CSV file first.")

# ===== Tab 2: BigQuery =====
with tab2:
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
                    
                    # Store in session state
                    st.session_state["dataset"] = df
                    st.session_state["uploaded_filename"] = f"bigquery_{project_id}"
                    st.success(f"✅ Successfully loaded data from BigQuery ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError as e:
                    st.error("❌ Required package not installed. Please install: pip install google-cloud-bigquery google-auth")
                except json.JSONDecodeError:
                    st.error("❌ Invalid JSON key format. Please check your service account key.")
                except Exception as e:
                    st.error(f"❌ Error connecting to BigQuery: {str(e)}")

# ===== Tab 3: Snowflake =====
with tab3:
    st.markdown("#### Connect to Snowflake")
    st.info("💡 Enter your Snowflake credentials and SQL query to fetch data.")
    
    with st.form("snowflake_form"):
        col1, col2 = st.columns(2)
        with col1:
            user = st.text_input("User", help="Your Snowflake username")
            account = st.text_input("Account", help="Your Snowflake account identifier")
            warehouse = st.text_input("Warehouse", help="Snowflake warehouse name")
        with col2:
            password = st.text_input("Password", type="password", help="Your Snowflake password")
            database = st.text_input("Database", help="Database name")
            schema = st.text_input("Schema", help="Schema name")
        
        query = st.text_area(
            "SQL Query",
            height=150,
            help="Enter your SQL query to fetch data from Snowflake",
            placeholder="SELECT * FROM table_name LIMIT 1000"
        )
        
        submit_sf = st.form_submit_button("Load data", type="primary")
        
        if submit_sf:
            if not all([user, password, account, warehouse, database, schema, query]):
                st.warning("⚠️ Please fill in all required fields.")
            else:
                try:
                    import snowflake.connector
                    
                    conn = snowflake.connector.connect(
                        user=user,
                        password=password,
                        account=account,
                        warehouse=warehouse,
                        database=database,
                        schema=schema
                    )
                    cur = conn.cursor()
                    cur.execute(query)
                    
                    # Get column names
                    columns = [desc[0] for desc in cur.description]
                    # Fetch all rows
                    rows = cur.fetchall()
                    df = pd.DataFrame(rows, columns=columns)
                    
                    # Close connection
                    cur.close()
                    conn.close()
                    
                    # Store in session state
                    st.session_state["dataset"] = df
                    st.session_state["uploaded_filename"] = f"snowflake_{database}.{schema}"
                    st.success(f"✅ Successfully loaded data from Snowflake ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError as e:
                    st.error("❌ Required package not installed. Please install: pip install snowflake-connector-python")
                except Exception as e:
                    st.error(f"❌ Error connecting to Snowflake: {str(e)}")

# ===== Tab 4: Google Sheets =====
with tab4:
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
                    
                    # Open the sheet
                    sheet = client.open_by_url(sheet_url)
                    
                    # Get the worksheet
                    if sheet_name:
                        worksheet = sheet.worksheet(sheet_name)
                    else:
                        worksheet = sheet.sheet1
                    
                    # Get all records
                    data = worksheet.get_all_records()
                    df = pd.DataFrame(data)
                    
                    # Store in session state
                    filename = sheet_name if sheet_name else worksheet.title
                    st.session_state["dataset"] = df
                    st.session_state["uploaded_filename"] = f"googlesheet_{filename}"
                    st.success(f"✅ Successfully loaded data from Google Sheets: {filename} ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError as e:
                    st.error("❌ Required package not installed. Please install: pip install gspread google-auth")
                except json.JSONDecodeError:
                    st.error("❌ Invalid JSON key format. Please check your service account key.")
                except Exception as e:
                    st.error(f"❌ Error connecting to Google Sheets: {str(e)}")

# ===== Tab 5: PostgreSQL =====
with tab5:
    st.markdown("#### Connect to PostgreSQL")
    st.info("💡 Enter your PostgreSQL connection details and SQL query to fetch data.")
    
    with st.form("postgresql_form"):
        col1, col2 = st.columns(2)
        with col1:
            host = st.text_input("Host", value="localhost", help="Database host address")
            port = st.number_input("Port", value=5432, min_value=1, max_value=65535, help="PostgreSQL port (default: 5432)")
            database = st.text_input("Database", help="Database name")
        with col2:
            user = st.text_input("User", help="PostgreSQL username")
            password = st.text_input("Password", type="password", help="PostgreSQL password")
        
        query = st.text_area(
            "SQL Query",
            height=150,
            help="Enter your SQL query to fetch data from PostgreSQL",
            placeholder="SELECT * FROM table_name LIMIT 1000"
        )
        
        submit_pg = st.form_submit_button("Load data", type="primary")
        
        if submit_pg:
            if not all([host, port, database, user, password, query]):
                st.warning("⚠️ Please fill in all required fields.")
            else:
                try:
                    from sqlalchemy import create_engine
                    
                    conn_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
                    engine = create_engine(conn_string)
                    df = pd.read_sql_query(query, engine)
                    engine.dispose()
                    
                    # Store in session state
                    st.session_state["dataset"] = df
                    st.session_state["uploaded_filename"] = f"postgresql_{database}"
                    st.success(f"✅ Successfully loaded data from PostgreSQL ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError as e:
                    st.error("❌ Required package not installed. Please install: pip install psycopg2-binary sqlalchemy")
                except Exception as e:
                    st.error(f"❌ Error connecting to PostgreSQL: {str(e)}")

# ===== Tab 6: MySQL =====
with tab6:
    st.markdown("#### Connect to MySQL/MariaDB")
    st.info("💡 Enter your MySQL or MariaDB connection details and SQL query to fetch data.")
    
    with st.form("mysql_form"):
        col1, col2 = st.columns(2)
        with col1:
            host = st.text_input("Host", value="localhost", help="Database host address")
            port = st.number_input("Port", value=3306, min_value=1, max_value=65535, help="MySQL port (default: 3306)")
            database = st.text_input("Database", help="Database name")
        with col2:
            user = st.text_input("User", help="MySQL username")
            password = st.text_input("Password", type="password", help="MySQL password")
        
        query = st.text_area(
            "SQL Query",
            height=150,
            help="Enter your SQL query to fetch data from MySQL",
            placeholder="SELECT * FROM table_name LIMIT 1000"
        )
        
        submit_mysql = st.form_submit_button("Load data", type="primary")
        
        if submit_mysql:
            if not all([host, port, database, user, password, query]):
                st.warning("⚠️ Please fill in all required fields.")
            else:
                try:
                    from sqlalchemy import create_engine
                    
                    conn_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
                    engine = create_engine(conn_string)
                    df = pd.read_sql_query(query, engine)
                    engine.dispose()
                    
                    # Store in session state
                    st.session_state["dataset"] = df
                    st.session_state["uploaded_filename"] = f"mysql_{database}"
                    st.success(f"✅ Successfully loaded data from MySQL ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError as e:
                    st.error("❌ Required package not installed. Please install: pip install pymysql sqlalchemy")
                except Exception as e:
                    st.error(f"❌ Error connecting to MySQL: {str(e)}")

# ===== Tab 7: Amazon Redshift =====
with tab7:
    st.markdown("#### Connect to Amazon Redshift")
    st.info("💡 Enter your Amazon Redshift cluster connection details and SQL query to fetch data.")
    
    with st.form("redshift_form"):
        col1, col2 = st.columns(2)
        with col1:
            host = st.text_input("Host", help="Redshift cluster endpoint (e.g., example.123456789.us-east-1.redshift.amazonaws.com)")
            port = st.number_input("Port", value=5439, min_value=1, max_value=65535, help="Redshift port (default: 5439)")
            database = st.text_input("Database", help="Database name")
        with col2:
            user = st.text_input("User", help="Redshift username")
            password = st.text_input("Password", type="password", help="Redshift password")
        
        query = st.text_area(
            "SQL Query",
            height=150,
            help="Enter your SQL query to fetch data from Redshift",
            placeholder="SELECT * FROM table_name LIMIT 1000"
        )
        
        submit_rs = st.form_submit_button("Load data", type="primary")
        
        if submit_rs:
            if not all([host, port, database, user, password, query]):
                st.warning("⚠️ Please fill in all required fields.")
            else:
                try:
                    from sqlalchemy import create_engine
                    
                    # Redshift uses PostgreSQL protocol
                    conn_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
                    engine = create_engine(conn_string)
                    df = pd.read_sql_query(query, engine)
                    engine.dispose()
                    
                    # Store in session state
                    st.session_state["dataset"] = df
                    st.session_state["uploaded_filename"] = f"redshift_{database}"
                    st.success(f"✅ Successfully loaded data from Amazon Redshift ({df.shape[0]} rows, {df.shape[1]} columns)")
                except ImportError as e:
                    st.error("❌ Required package not installed. Please install: pip install psycopg2-binary sqlalchemy")
                except Exception as e:
                    st.error(f"❌ Error connecting to Amazon Redshift: {str(e)}")

# ===== Display Current Dataset Info =====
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

# ===== Handle Navigation =====
query_params = st.query_params
if "page" in query_params:
    st.switch_page(f"pages/{query_params['page']}.py")

st.page_link("pages/01_📂_Data_Schema.py", label="Step1: DataSchema", icon="📂")
st.page_link("pages/02_📊_Data_Visualization.py", label="Step2: Data Visualization", icon="📊")
st.page_link("pages/03_🔧_Data_preparation.py", label="Step3: Data Preparation", icon="🔧")
st.page_link("pages/04_🤖_Modeling_and_Evaluation.py", label="Step4: Modeling & Evaluation", icon="🤖")
st.page_link("pages/05_📑_Report.py", label="Step5: Export Report", icon="📑")
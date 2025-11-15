"""
SQL Agent module for generating and executing SQL queries using LangChain.

This module provides functions to connect to various SQL databases (Snowflake,
PostgreSQL, MySQL, Redshift) and generate SQL queries from natural language
questions using OpenAI's LLM.
"""

import os
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI

if TYPE_CHECKING:
    import pandas as pd

# ============================================================================
# Environment Configuration
# ============================================================================

load_dotenv()


def get_env(name: str) -> str:
    """
    Fetch environment variable or raise a clear error if missing.
    
    Args:
        name: Environment variable name
        
    Returns:
        Environment variable value
        
    Raises:
        ValueError: If environment variable is not set
    """
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


# ============================================================================
# Snowflake Connection
# ============================================================================

def build_snowflake_uri(
    user: Optional[str] = None,
    password: Optional[str] = None,
    account: Optional[str] = None,
    database: Optional[str] = None,
    schema: Optional[str] = None,
    warehouse: Optional[str] = None,
    role: Optional[str] = None,
) -> str:
    """
    Build Snowflake URI from parameters or environment variables.
    
    If parameters are provided, use them. Otherwise, fall back to env vars.
    
    Args:
        user: Snowflake username
        password: Snowflake password
        account: Snowflake account identifier
        database: Database name
        schema: Schema name
        warehouse: Warehouse name
        role: Role name (optional)
        
    Returns:
        Snowflake SQLAlchemy URI string
    """
    if user is None:
        user = get_env("SF_USER")
    if password is None:
        password = get_env("SF_PASSWORD")
    if account is None:
        account = get_env("SF_ACCOUNT")
    if database is None:
        database = get_env("SF_DATABASE")
    if schema is None:
        schema = get_env("SF_SCHEMA")
    if warehouse is None:
        warehouse = get_env("SF_WAREHOUSE")
    if role is None:
        try:
            role = get_env("SF_ROLE")
        except ValueError:
            # Role is optional
            role = None

    base = f"snowflake://{user}:{password}@{account}/{database}/{schema}"
    params = f"?warehouse={warehouse}"
    if role:
        params += f"&role={role}"

    return base + params


def create_snowflake_sqldb(
    sample_rows: int = 5,
    user: Optional[str] = None,
    password: Optional[str] = None,
    account: Optional[str] = None,
    database: Optional[str] = None,
    schema: Optional[str] = None,
    warehouse: Optional[str] = None,
    role: Optional[str] = None,
) -> SQLDatabase:
    """
    Create a LangChain SQLDatabase bound to Snowflake.
    
    Can use parameters or fall back to environment variables.
    
    Args:
        sample_rows: Number of sample rows to include in table info
        user: Snowflake username
        password: Snowflake password
        account: Snowflake account identifier
        database: Database name
        schema: Schema name
        warehouse: Warehouse name
        role: Role name (optional)
        
    Returns:
        SQLDatabase instance connected to Snowflake
    """
    uri = build_snowflake_uri(
        user=user,
        password=password,
        account=account,
        database=database,
        schema=schema,
        warehouse=warehouse,
        role=role,
    )

    db = SQLDatabase.from_uri(
        uri,
        sample_rows_in_table_info=sample_rows,
    )
    return db


# ============================================================================
# PostgreSQL Connection
# ============================================================================

def create_postgresql_sqldb(
    sample_rows: int = 5,
    host: str = "localhost",
    port: int = 5432,
    database: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
) -> SQLDatabase:
    """
    Create a LangChain SQLDatabase bound to PostgreSQL.
    
    Args:
        sample_rows: Number of sample rows to include in table info
        host: Database host address
        port: PostgreSQL port (default: 5432)
        database: Database name
        user: PostgreSQL username
        password: PostgreSQL password
        
    Returns:
        SQLDatabase instance connected to PostgreSQL
    """
    conn_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
    
    db = SQLDatabase.from_uri(
        conn_string,
        sample_rows_in_table_info=sample_rows,
    )
    return db


# ============================================================================
# MySQL Connection
# ============================================================================

def create_mysql_sqldb(
    sample_rows: int = 5,
    host: str = "localhost",
    port: int = 3306,
    database: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
) -> SQLDatabase:
    """
    Create a LangChain SQLDatabase bound to MySQL.
    
    Args:
        sample_rows: Number of sample rows to include in table info
        host: Database host address
        port: MySQL port (default: 3306)
        database: Database name
        user: MySQL username
        password: MySQL password
        
    Returns:
        SQLDatabase instance connected to MySQL
    """
    conn_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
    
    db = SQLDatabase.from_uri(
        conn_string,
        sample_rows_in_table_info=sample_rows,
    )
    return db


# ============================================================================
# Amazon Redshift Connection
# ============================================================================

def create_redshift_sqldb(
    sample_rows: int = 5,
    host: Optional[str] = None,
    port: int = 5439,
    database: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
) -> SQLDatabase:
    """
    Create a LangChain SQLDatabase bound to Amazon Redshift.
    
    Redshift uses PostgreSQL protocol.
    
    Args:
        sample_rows: Number of sample rows to include in table info
        host: Redshift cluster endpoint
        port: Redshift port (default: 5439)
        database: Database name
        user: Redshift username
        password: Redshift password
        
    Returns:
        SQLDatabase instance connected to Redshift
    """
    conn_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
    
    db = SQLDatabase.from_uri(
        conn_string,
        sample_rows_in_table_info=sample_rows,
    )
    return db


# ============================================================================
# SQL Toolkit and Tools
# ============================================================================

def create_toolkit_and_tools(db: SQLDatabase) -> Tuple[ChatOpenAI, SQLDatabaseToolkit, Dict[str, Any]]:
    """
    Create SQLDatabaseToolkit and a dict of tools keyed by tool.name.
    
    Args:
        db: SQLDatabase instance
        
    Returns:
        Tuple of (LLM, toolkit, tools_dict)
    """
    llm = ChatOpenAI(
        model="gpt-4o",  # Updated to use gpt-4o
        temperature=0,
    )

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = {tool.name: tool for tool in toolkit.get_tools()}

    return llm, toolkit, tools


# ============================================================================
# SQL Generation
# ============================================================================

def generate_sql_from_question(
    llm: ChatOpenAI,
    tools: Dict[str, Any],
    db: SQLDatabase,
    question: str,
    database_type: str = "auto",
) -> str:
    """
    Use the LLM to generate a SQL query from a natural language question.
    
    The LLM will:
    - Look at schema via sql_db_schema (for all usable tables)
    - Generate a single SQL query for the question
    
    Args:
        llm: ChatOpenAI instance
        tools: Dictionary of SQL tools
        db: SQLDatabase instance
        question: Natural language question
        database_type: "snowflake", "postgresql", "mysql", "redshift", or "auto"
        
    Returns:
        Generated SQL query string
    """
    # Auto-detect database type if not specified
    if database_type == "auto":
        dialect = db.dialect.lower()
        if "snowflake" in dialect:
            database_type = "snowflake"
        elif "postgresql" in dialect or "postgres" in dialect:
            # Redshift also uses postgresql dialect, check if it's redshift
            if "redshift" in dialect:
                database_type = "redshift"
            else:
                database_type = "postgresql"
        elif "mysql" in dialect or "mariadb" in dialect:
            database_type = "mysql"
        else:
            database_type = "generic"
    
    # Get schema information
    table_names = sorted(db.get_usable_table_names())
    if "sql_db_schema" in tools and table_names:
        table_names_str = ", ".join(table_names)
        schema_info = tools["sql_db_schema"].invoke({"table_names": table_names_str})
    else:
        # Fallback: if no tables or tool, we still give the model *something*
        schema_info = (
            f"Usable tables: {table_names}"
            if table_names
            else "No usable tables found; you may not be able to answer the question."
        )

    # Define system prompts for different database types
    database_prompts = {
        "snowflake": "You are an expert Snowflake SQL query generator. Write exactly ONE valid Snowflake SQL query.",
        "postgresql": "You are an expert PostgreSQL SQL query generator. Write exactly ONE valid PostgreSQL SQL query.",
        "mysql": "You are an expert MySQL SQL query generator. Write exactly ONE valid MySQL SQL query.",
        "redshift": "You are an expert Amazon Redshift SQL query generator. Write exactly ONE valid Redshift SQL query.",
        "generic": "You are an expert SQL query generator. Write exactly ONE valid SQL query.",
    }
    
    base_prompt = database_prompts.get(database_type, database_prompts["generic"])

    system_prompt = f"""
{base_prompt}

You will be given:
- The database schema (tables and columns).
- A user's natural-language question.

Your task:
- Write exactly ONE valid {database_type.upper()} SQL query that answers the question.
- Use ONLY the tables and columns from the provided schema.
- Do NOT invent table or column names.
- Do NOT provide explanations, comments, or markdown.
- Output ONLY the SQL query text, nothing else.
"""

    user_prompt = f"""
Database schema:
{schema_info}

User question:
{question}
"""

    response = llm.invoke(
        [
            ("system", system_prompt),
            ("user", user_prompt),
        ]
    )

    sql = response.content.strip()

    # Strip simple ```sql code fences if the model adds them
    if sql.startswith("```"):
        # Remove surrounding backticks
        sql = sql.strip("`")
        # After stripping backticks, there might still be "sql\n"
        if sql.lower().startswith("sql"):
            sql = sql[3:].lstrip()

    return sql


# ============================================================================
# SQL Execution
# ============================================================================

def run_sql_with_toolkit(tools: Dict[str, Any], sql: str) -> str:
    """
    Execute the given SQL using the sql_db_query tool from the toolkit.
    
    Args:
        tools: Dictionary of SQL tools
        sql: SQL query to execute
        
    Returns:
        Query result as string
        
    Raises:
        ValueError: If sql_db_query tool is not available
    """
    if "sql_db_query" not in tools:
        raise ValueError("sql_db_query tool not available in toolkit.")

    result = tools["sql_db_query"].invoke(sql)
    return result


def execute_sql_to_dataframe(
    db: SQLDatabase,
    sql: str,
) -> "pd.DataFrame":
    """
    Execute SQL query and return results as a pandas DataFrame.
    
    Args:
        db: SQLDatabase instance
        sql: SQL query to execute
        
    Returns:
        Query results as pandas DataFrame
    """
    import pandas as pd
    
    # Use the underlying SQLAlchemy engine
    engine = db._engine
    df = pd.read_sql_query(sql, engine)
    return df


# ============================================================================
# Utility Functions
# ============================================================================

def show_tables_and_columns(db: SQLDatabase, tools: Dict[str, Any]) -> None:
    """
    Print the list of tables and their schemas.
    
    Uses db.get_usable_table_names() to get a real Python list.
    Uses sql_db_schema tool to fetch schema for those tables.
    
    Args:
        db: SQLDatabase instance
        tools: Dictionary of SQL tools
    """
    print("📚 Inspecting tables using toolkit...\n")

    # Get usable table names from the DB directly
    table_names = sorted(db.get_usable_table_names())
    if not table_names:
        print("⚠️ No usable tables found in this database/schema.")
        print("   Check that SF_SCHEMA in your .env points to a real data schema,\n"
              "   not INFORMATION_SCHEMA.\n")
        return

    print("Available tables:")
    for name in table_names:
        print(f"  - {name}")
    print()

    # Show schema for those tables using toolkit tool
    if "sql_db_schema" in tools:
        # IMPORTANT: sql_db_schema expects table_names as a *string*, not a list
        table_names_str = ", ".join(table_names)
        schema_info = tools["sql_db_schema"].invoke({"table_names": table_names_str})
        print("Table schemas (via sql_db_schema):")
        print(schema_info)
        print()
    else:
        print("Tool sql_db_schema not found in toolkit.\n")

    print("✅ Above are the tables and their schemas in the current database context.\n")


# ============================================================================
# Main Entry Point (for CLI usage)
# ============================================================================

def main():
    """Main entry point for CLI usage."""
    print("🚀 Initializing Snowflake SQL toolkit session (no agent)...")

    # 1. Connect to Snowflake
    db = create_snowflake_sqldb()
    print(f"Dialect: {db.dialect}\n")

    # 2. Create toolkit & tools
    llm, toolkit, tools = create_toolkit_and_tools(db)

    # 3. Show tables and columns using toolkit + db
    show_tables_and_columns(db, tools)

    # If there are no usable tables, stop early
    if not db.get_usable_table_names():
        return

    # 4. Ask the user for a natural-language question
    print("💬 Now you can ask a question about this schema.")
    user_question = input("👉 Enter your question: ").strip()

    if not user_question:
        print("No question provided. Exiting.")
        return

    # 5. Use LLM + toolkit schema tool to generate SQL
    sql = generate_sql_from_question(llm, tools, db, user_question)

    # 6. Run the SQL via the sql_db_query tool
    result = run_sql_with_toolkit(tools, sql)

    print("\n✅ Query result:")
    print(result)


if __name__ == "__main__":
    main()

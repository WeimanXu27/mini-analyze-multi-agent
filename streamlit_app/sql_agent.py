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
from langchain_core.language_models import BaseChatModel

# Try to import LLM factory
try:
    from llm_factory import create_llm
except ImportError:
    try:
        from streamlit_app.llm_factory import create_llm
    except ImportError:
        # Fallback to ChatOpenAI if factory not available
        from langchain_openai import ChatOpenAI
        def create_llm(provider=None, model_name=None, temperature=0, api_key=None):
            return ChatOpenAI(model=model_name or "gpt-4o", temperature=temperature)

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

def create_toolkit_and_tools(db: SQLDatabase, session_state: Optional[Dict[str, Any]] = None) -> Tuple[BaseChatModel, SQLDatabaseToolkit, Dict[str, Any]]:
    """
    Create SQLDatabaseToolkit and a dict of tools keyed by tool.name.
    
    Uses the LLM factory to create the LLM instance based on user selection.
    
    Args:
        db: SQLDatabase instance
        session_state: Optional session state dict (e.g., st.session_state) to read LLM selection
        
    Returns:
        Tuple of (LLM, toolkit, tools_dict)
    """
    # Try to get session state from streamlit if not provided
    if session_state is None:
        try:
            import streamlit as st
            session_state = st.session_state
        except (ImportError, RuntimeError):
            # Not in Streamlit context, use defaults
            session_state = None
    
    llm = create_llm(temperature=0, from_session_state=session_state)

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = {tool.name: tool for tool in toolkit.get_tools()}

    return llm, toolkit, tools


# ============================================================================
# SQL Generation - Helper Functions
# ============================================================================

def get_few_shot_examples(database_type: str) -> str:
    """
    Return few-shot examples for the given database type.
    
    Args:
        database_type: Database type identifier
        
    Returns:
        String containing few-shot examples
    """
    examples = {
        "snowflake": """
Example 1:
Question: "What are the top 5 customers by total sales?"
THINKING:
- Need to aggregate sales by customer
- Likely need to JOIN customers and orders/sales tables
- Use SUM() for total sales, GROUP BY customer, ORDER BY DESC, LIMIT 5
- Map "customers" to customer table, "sales" to sales/orders table
SQL:
SELECT c.customer_id, c.customer_name, SUM(s.amount) as total_sales
FROM customers c
JOIN sales s ON c.customer_id = s.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY total_sales DESC
LIMIT 5;

Example 2:
Question: "How many orders were placed in the last 30 days?"
THINKING:
- Need to filter orders by date
- Use DATEADD() for date arithmetic in Snowflake
- COUNT(*) for number of orders
- Filter WHERE order_date >= DATEADD(day, -30, CURRENT_DATE())
SQL:
SELECT COUNT(*) as order_count
FROM orders
WHERE order_date >= DATEADD(day, -30, CURRENT_DATE());
""",
        "postgresql": """
Example 1:
Question: "What are the top 5 customers by total sales?"
THINKING:
- Need to aggregate sales by customer
- Likely need to JOIN customers and orders/sales tables
- Use SUM() for total sales, GROUP BY customer, ORDER BY DESC, LIMIT 5
- Map "customers" to customer table, "sales" to sales/orders table
SQL:
SELECT c.customer_id, c.customer_name, SUM(s.amount) as total_sales
FROM customers c
JOIN sales s ON c.customer_id = s.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY total_sales DESC
LIMIT 5;

Example 2:
Question: "How many orders were placed in the last 30 days?"
THINKING:
- Need to filter orders by date
- Use CURRENT_DATE - INTERVAL '30 days' for date arithmetic in PostgreSQL
- COUNT(*) for number of orders
SQL:
SELECT COUNT(*) as order_count
FROM orders
WHERE order_date >= CURRENT_DATE - INTERVAL '30 days';
""",
        "mysql": """
Example 1:
Question: "What are the top 5 customers by total sales?"
THINKING:
- Need to aggregate sales by customer
- Likely need to JOIN customers and orders/sales tables
- Use SUM() for total sales, GROUP BY customer, ORDER BY DESC, LIMIT 5
- Map "customers" to customer table, "sales" to sales/orders table
SQL:
SELECT c.customer_id, c.customer_name, SUM(s.amount) as total_sales
FROM customers c
JOIN sales s ON c.customer_id = s.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY total_sales DESC
LIMIT 5;

Example 2:
Question: "How many orders were placed in the last 30 days?"
THINKING:
- Need to filter orders by date
- Use DATE_SUB() for date arithmetic in MySQL
- COUNT(*) for number of orders
SQL:
SELECT COUNT(*) as order_count
FROM orders
WHERE order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY);
""",
        "redshift": """
Example 1:
Question: "What are the top 5 customers by total sales?"
THINKING:
- Need to aggregate sales by customer
- Likely need to JOIN customers and orders/sales tables
- Use SUM() for total sales, GROUP BY customer, ORDER BY DESC, LIMIT 5
- Map "customers" to customer table, "sales" to sales/orders table
SQL:
SELECT c.customer_id, c.customer_name, SUM(s.amount) as total_sales
FROM customers c
JOIN sales s ON c.customer_id = s.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY total_sales DESC
LIMIT 5;

Example 2:
Question: "How many orders were placed in the last 30 days?"
THINKING:
- Need to filter orders by date
- Use DATEADD() for date arithmetic in Redshift
- COUNT(*) for number of orders
SQL:
SELECT COUNT(*) as order_count
FROM orders
WHERE order_date >= DATEADD(day, -30, CURRENT_DATE);
""",
    }
    
    return examples.get(database_type, "")


def validate_sql_syntax(sql: str, database_type: str) -> Tuple[bool, Optional[str]]:
    """
    Basic SQL syntax validation.
    
    Args:
        sql: SQL query to validate
        database_type: Database type for context
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    sql_upper = sql.upper().strip()
    
    # Check for dangerous operations (read-only queries only)
    dangerous_keywords = ["DROP", "DELETE", "TRUNCATE", "ALTER", "CREATE", "INSERT", "UPDATE"]
    for keyword in dangerous_keywords:
        if f" {keyword} " in f" {sql_upper} ":
            return False, f"Query contains dangerous keyword: {keyword}. Only SELECT queries are allowed."
    
    # Check for basic SQL structure
    if not any(keyword in sql_upper for keyword in ["SELECT", "WITH"]):
        return False, "Query must start with SELECT or WITH"
    
    # Basic syntax checks
    if sql_upper.count("SELECT") > 1 and "UNION" not in sql_upper:
        # Multiple SELECTs without UNION might indicate malformed query
        pass  # Allow subqueries
    
    return True, None


def extract_sql_from_response(response_text: str) -> str:
    """
    Extract SQL query from LLM response, handling various formats.
    
    Args:
        response_text: Raw response from LLM
        
    Returns:
        Cleaned SQL query string
    """
    sql = response_text.strip()
    
    # Handle markdown code fences
    if sql.startswith("```"):
        # Remove surrounding backticks
        sql = sql.strip("`")
        # After stripping backticks, there might still be "sql\n"
        if sql.lower().startswith("sql"):
            sql = sql[3:].lstrip()
    
    # Handle "SQL:" prefix
    if sql.upper().startswith("SQL:"):
        sql = sql[4:].lstrip()
    
    # Extract SQL if there's a "THINKING:" section
    if "SQL:" in sql.upper():
        parts = sql.upper().split("SQL:")
        if len(parts) > 1:
            sql = "SQL:".join(parts[1:]).lstrip()
            # Remove the "SQL:" prefix we just added
            if sql.upper().startswith("SQL:"):
                sql = sql[4:].lstrip()
    
    return sql.strip()


def detect_database_type(db: SQLDatabase) -> str:
    """
    Auto-detect database type from SQLDatabase dialect.
    
    Args:
        db: SQLDatabase instance
        
    Returns:
        Database type string
    """
    dialect = db.dialect.lower()
    if "snowflake" in dialect:
        return "snowflake"
    elif "postgresql" in dialect or "postgres" in dialect:
        if "redshift" in dialect:
            return "redshift"
        return "postgresql"
    elif "mysql" in dialect or "mariadb" in dialect:
        return "mysql"
    else:
        return "generic"


def get_schema_info(db: SQLDatabase, tools: Dict[str, Any], include_samples: bool = False) -> str:
    """
    Get schema information with optional sample data.
    
    Args:
        db: SQLDatabase instance
        tools: Dictionary of SQL tools
        include_samples: Whether to include sample data from tables
        
    Returns:
        Schema information string
    """
    table_names = sorted(db.get_usable_table_names())
    
    if "sql_db_schema" in tools and table_names:
        table_names_str = ", ".join(table_names)
        schema_info = tools["sql_db_schema"].invoke({"table_names": table_names_str})
        
        # Optionally add sample data
        if include_samples and len(table_names) <= 10:  # Limit to avoid token bloat
            sample_data_info = "\n\nSample data from tables (first 2 rows each):\n"
            for table in table_names[:5]:  # Limit to first 5 tables
                try:
                    sample_query = f"SELECT * FROM {table} LIMIT 2"
                    sample_result = tools["sql_db_query"].invoke(sample_query)
                    sample_data_info += f"\n{table}:\n{sample_result}\n"
                except Exception:
                    # Skip if we can't get sample data
                    pass
            schema_info += sample_data_info
        
        return schema_info
    else:
        # Fallback
        return (
            f"Usable tables: {table_names}"
            if table_names
            else "No usable tables found; you may not be able to answer the question."
        )


# ============================================================================
# SQL Generation - Main Function
# ============================================================================

def generate_sql_from_question(
    llm: BaseChatModel,
    tools: Dict[str, Any],
    db: SQLDatabase,
    question: str,
    database_type: str = "auto",
    use_cot: bool = True,
    use_few_shot: bool = True,
    max_retries: int = 2,
    validate_before_return: bool = True,
    include_sample_data: bool = False,
) -> str:
    """
    Use the LLM to generate a SQL query from a natural language question.
    
    Enhanced with Chain of Thought (CoT), few-shot examples, error handling,
    and query validation for improved accuracy.
    
    Args:
        llm: BaseChatModel instance (from LLM factory)
        tools: Dictionary of SQL tools
        db: SQLDatabase instance
        question: Natural language question
        database_type: "snowflake", "postgresql", "mysql", "redshift", or "auto"
        use_cot: Whether to use Chain of Thought prompting (default: True)
        use_few_shot: Whether to include few-shot examples (default: True)
        max_retries: Maximum number of retry attempts on errors (default: 2)
        validate_before_return: Whether to validate SQL syntax before returning (default: True)
        include_sample_data: Whether to include sample data in schema context (default: False)
        
    Returns:
        Generated SQL query string
        
    Raises:
        ValueError: If unable to generate valid SQL after max retries
    """
    # Auto-detect database type if not specified
    if database_type == "auto":
        database_type = detect_database_type(db)
    
    # Get schema information
    schema_info = get_schema_info(db, tools, include_samples=include_sample_data)
    
    # Define system prompts for different database types
    database_prompts = {
        "snowflake": "You are an expert Snowflake SQL query generator.",
        "postgresql": "You are an expert PostgreSQL SQL query generator.",
        "mysql": "You are an expert MySQL SQL query generator.",
        "redshift": "You are an expert Amazon Redshift SQL query generator.",
        "generic": "You are an expert SQL query generator.",
    }
    
    base_prompt = database_prompts.get(database_type, database_prompts["generic"])
    
    # Build enhanced system prompt with CoT
    cot_instructions = ""
    if use_cot:
        cot_instructions = """
THINKING PROCESS:
1. Parse the question to identify:
   - What data to retrieve (SELECT clause)
   - Which tables to use (FROM/JOIN clauses)
   - What filters to apply (WHERE clause)
   - What aggregations needed (GROUP BY, COUNT, SUM, AVG, etc.)
   - How to sort results (ORDER BY clause)
   - Any limits needed (LIMIT clause)

2. Map question terms to schema:
   - Match natural language terms to actual table/column names from the schema
   - Identify relationships between tables (foreign keys, join conditions)
   - Determine appropriate JOIN types (INNER, LEFT, RIGHT, FULL)
   - Consider data types when writing conditions

3. Construct the query step-by-step:
   - Start with SELECT clause (specify exact column names from schema)
   - Add FROM clause with primary table
   - Add JOIN clauses if multiple tables needed
   - Add WHERE conditions (use proper syntax for {database_type})
   - Add GROUP BY if using aggregations (include all non-aggregated columns)
   - Add HAVING if filtering on aggregated values
   - Add ORDER BY if sorting is needed
   - Add LIMIT if top N or pagination requested

4. Verify the query:
   - All table/column names exist in the schema
   - JOIN conditions are correct
   - Data types match in comparisons
   - Aggregations are properly grouped
   - Syntax is correct for {database_type}
"""
    
    system_prompt = f"""
{base_prompt}

CRITICAL RULES:
1. Use ONLY tables and columns from the provided schema
2. Never invent or guess table/column names - they must match exactly
3. Pay attention to data types (especially dates, numbers, strings)
4. Use proper {database_type.upper()}-specific syntax and functions
5. Handle NULL values appropriately (use COALESCE, IS NULL, etc. when needed)
6. Use appropriate JOIN types (INNER, LEFT, RIGHT, FULL) based on the question
7. For aggregations, include ALL non-aggregated columns in GROUP BY
8. Use proper date/time functions for {database_type.upper()}
9. Be careful with string comparisons (case sensitivity, trimming, etc.)

{cot_instructions}

OUTPUT FORMAT:
{"First, provide your thinking, then the SQL query:" if use_cot else "Output only the SQL query:"}
{"THINKING:" + chr(10) + "[Your step-by-step reasoning]" + chr(10) + chr(10) + "SQL:" if use_cot else ""}
[The SQL query only - no markdown, no code fences, no explanations]
"""
    
    # Get few-shot examples if enabled
    few_shot_examples = ""
    if use_few_shot:
        few_shot_examples = get_few_shot_examples(database_type)
        if few_shot_examples:
            few_shot_examples = f"\n\nHere are some examples:\n{few_shot_examples}\n"
    
    # Main generation loop with retry mechanism
    error_history = []
    current_question = question
    
    for attempt in range(max_retries + 1):
        # Build user prompt
        error_context = ""
        if error_history:
            error_context = f"\n\n⚠️ PREVIOUS ATTEMPT ERRORS (learn from these):\n"
            error_context += "\n".join(f"- {err}" for err in error_history[-2:])  # Last 2 errors
            error_context += "\n\nPlease fix the query based on these errors.\n"
        
        user_prompt = f"""
Database schema:
{schema_info}
{few_shot_examples}
{error_context}
User question:
{current_question}
"""
        
        try:
            # Generate SQL
            response = llm.invoke(
                [
                    ("system", system_prompt),
                    ("user", user_prompt),
                ]
            )
            
            sql = extract_sql_from_response(response.content)
            
            # Validate SQL syntax
            if validate_before_return:
                is_valid, validation_error = validate_sql_syntax(sql, database_type)
                if not is_valid:
                    error_history.append(f"Validation error: {validation_error}")
                    if attempt < max_retries:
                        current_question = f"{question}\n\nValidation error: {validation_error}"
                        continue
                    else:
                        raise ValueError(f"SQL validation failed after {max_retries + 1} attempts: {validation_error}")
            
            # Try to execute the query to catch runtime errors (optional but recommended)
            try:
                # Dry run: try to validate with a LIMIT 0 if possible, or just check syntax
                # For now, we'll skip this to avoid unnecessary DB calls, but it's an option
                pass
            except Exception as e:
                error_history.append(f"Execution error: {str(e)}")
                if attempt < max_retries:
                    current_question = f"{question}\n\nSQL execution error: {str(e)}"
                    continue
                else:
                    # Return the SQL anyway - let the caller handle execution
                    pass
            
            # Success!
            return sql
            
        except Exception as e:
            error_msg = str(e)
            error_history.append(f"Generation error: {error_msg}")
            
            if attempt < max_retries:
                current_question = f"{question}\n\nError: {error_msg}"
                continue
            else:
                raise ValueError(
                    f"Failed to generate valid SQL after {max_retries + 1} attempts. "
                    f"Errors: {'; '.join(error_history)}"
                )
    
    # Should not reach here, but just in case
    raise ValueError("Failed to generate SQL query")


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

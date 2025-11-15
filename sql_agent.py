import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit


# -----------------------------------------------------------
# Load environment variables from .env
# -----------------------------------------------------------
load_dotenv()


def get_env(name: str) -> str:
    """Fetch env var or raise a clear error if missing."""
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


# -----------------------------------------------------------
# Build Snowflake SQLAlchemy URI
# -----------------------------------------------------------
def build_snowflake_uri() -> str:
    """
    Uses these env vars (set in .env):

      SF_USER
      SF_PASSWORD
      SF_ACCOUNT          # e.g. HBCQAPH-TNB17163 or xy12345.us-east-1
      SF_DATABASE
      SF_SCHEMA
      SF_WAREHOUSE
      SF_ROLE
    """
    user = get_env("SF_USER")
    password = get_env("SF_PASSWORD")
    account = get_env("SF_ACCOUNT")
    database = get_env("SF_DATABASE")
    schema = get_env("SF_SCHEMA")
    warehouse = get_env("SF_WAREHOUSE")
    role = get_env("SF_ROLE")

    base = f"snowflake://{user}:{password}@{account}/{database}/{schema}"
    params = f"?warehouse={warehouse}&role={role}"

    return base + params


# -----------------------------------------------------------
# Create SQLDatabase object for Snowflake
# -----------------------------------------------------------
def create_snowflake_sqldb(sample_rows: int = 5) -> SQLDatabase:
    """
    Create a LangChain SQLDatabase bound to Snowflake.
    """
    uri = build_snowflake_uri()
    print(f"🔗 Using Snowflake URI: {uri}\n")

    db = SQLDatabase.from_uri(
        uri,
        sample_rows_in_table_info=sample_rows,
        # You can restrict tables if you want:
        # include_tables=["YOUR_TABLE_1", "YOUR_TABLE_2"],
    )
    return db


# -----------------------------------------------------------
# Create Toolkit and tools dict
# -----------------------------------------------------------
def create_toolkit_and_tools(db: SQLDatabase):
    """
    Create SQLDatabaseToolkit and a dict of tools keyed by tool.name.
    """
    llm = ChatOpenAI(
        model="gpt-4.1",  # or "gpt-4.1-mini", "gpt-5.1", etc.
        temperature=0,
    )

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = {tool.name: tool for tool in toolkit.get_tools()}

    return llm, toolkit, tools


# -----------------------------------------------------------
# Show tables & columns using toolkit + db
# -----------------------------------------------------------
def show_tables_and_columns(db: SQLDatabase, tools: dict) -> None:
    """
    Print the list of tables and their schemas.

    - Uses db.get_usable_table_names() to get a real Python list.
    - Uses sql_db_schema tool to fetch schema for those tables.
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

    print("✅ Above are the tables and their schemas in the current Snowflake context.\n")


# -----------------------------------------------------------
# Use LLM to generate SQL from natural-language question
# -----------------------------------------------------------
def generate_sql_from_question(
    llm: ChatOpenAI,
    tools: dict,
    db: SQLDatabase,
    question: str,
) -> str:
    """
    Use the LLM (no agent) to:
      - look at schema via sql_db_schema (for all usable tables)
      - generate a single Snowflake SQL query for the question
    """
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

    system_prompt = """
You are an expert Snowflake SQL query generator.

You will be given:
- The database schema (tables and columns).
- A user's natural-language question.

Your task:
- Write exactly ONE valid Snowflake SQL query that answers the question.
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
        # remove surrounding backticks
        sql = sql.strip("`")
        # after stripping backticks, there might still be "sql\n"
        if sql.lower().startswith("sql"):
            sql = sql[3:].lstrip()

    print("🧠 Generated SQL:")
    print(sql)
    print()

    return sql


# -----------------------------------------------------------
# Execute SQL via toolkit-level tool
# -----------------------------------------------------------
def run_sql_with_toolkit(tools: dict, sql: str) -> str:
    """
    Execute the given SQL using the sql_db_query tool from the toolkit.
    """
    if "sql_db_query" not in tools:
        raise ValueError("sql_db_query tool not available in toolkit.")

    print("🏃 Running query via sql_db_query...\n")
    result = tools["sql_db_query"].invoke(sql)
    return result


# -----------------------------------------------------------
# Main entry point
# -----------------------------------------------------------
def main():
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

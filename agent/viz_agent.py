# file: viz_agent.py

from typing import Dict, Any, List
from langchain.chat_models import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate

def exploratory_summary(data_path: str) -> Dict[str, Any]:
    """Generate summary stats of dataset at data_path."""
    # TODO implement
    return {"summary": "…", "columns": {"col1": {"mean": 0, "std": 1}}}

def recommend_visualisations(data_path: str) -> List[Dict[str, Any]]:
    """Return list of recommended visualisations and rationale."""
    # TODO implement
    return [
        {"type": "histogram", "variable": "age", "rationale": "distribution of age"},
        {"type": "scatter", "variables": ["income","churn_rate"], "rationale": "relation between income and churn"}
    ]

def generate_visualisation_code(recs: List[Dict[str, Any]], data_path: str) -> str:
    """Generate python code (matplotlib/seaborn) to produce visualisations."""
    # TODO implement
    code = "import seaborn as sns\n# …"
    return code

def create_viz_agent(llm: ChatOpenAI) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a data visualization specialist agent."),
        ("system", "Given a cleaned dataset path, you will produce summary statistics per column, recommend visualisations (univariate & bivariate), and generate Python code to produce them."),
        ("human", "{input}")
    ])
    tools = [
        {"name": "exploratory_summary",         "func": exploratory_summary,         "description": "Get summary stats"},
        {"name": "recommend_visualisations",     "func": recommend_visualisations,     "description": "Recommend visualisations and rationale"},
        {"name": "generate_visualisation_code",  "func": generate_visualisation_code,  "description": "Generate code for visualisations"}
    ]
    agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools)
    return executor

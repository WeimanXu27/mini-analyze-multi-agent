# backend/graph_core.py
"""LangGraph supervisor workflow wiring for MiniAnalyze."""

from __future__ import annotations

from typing import Callable, Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from . import agents
from .state import (
    GraphState,
    STAGE_BUSINESS_UNDERSTANDING,
    STAGE_DATA_MODELING,
    STAGE_DATA_PREPARATION,
    STAGE_DATA_UNDERSTANDING,
    STAGE_DATA_VISUALIZATION,
    STAGE_FINAL_REPORT,
    STAGE_MODEL_EVALUATION,
)

SUPERVISOR_NODE = "supervisor"


def supervisor_node(state: GraphState) -> GraphState:
    """
    Inspect the current stage / refinement flag and leave a routing breadcrumb.

    The actual branching is handled via conditional edges; this node simply appends a
    lightweight system note for traceability.
    """
    note = SystemMessage(
        content=(
            f"[Supervisor] Routing stage={state['stage']} "
            f"needs_refinement={state['needs_refinement']}"
        )
    )
    new_state = dict(state)
    new_state["messages"] = [*state["messages"], note]
    return new_state  # type: ignore[return-value]


def business_understanding_node(state: GraphState) -> GraphState:
    return agents.business_understanding_agent(state)


def data_understanding_node(state: GraphState) -> GraphState:
    return agents.data_understanding_agent(state)


def data_preparation_node(state: GraphState) -> GraphState:
    return agents.data_preparation_agent(state)


def data_visualization_node(state: GraphState) -> GraphState:
    return agents.data_visualization_agent(state)


def data_modeling_node(state: GraphState) -> GraphState:
    return agents.data_modeling_agent(state)


def model_evaluation_node(state: GraphState) -> GraphState:
    return agents.model_evaluation_agent(state)


def final_report_node(state: GraphState) -> GraphState:
    return agents.final_report_agent(state)


def _supervisor_router(state: GraphState) -> str:
    """
    Map the current stage to the node name that should run next.

    After the evaluation stage, the stage stored inside the state already reflects
    whether we should loop back (data_preparation) or advance (final_report).
    """
    return state["stage"]


def build_graph() -> StateGraph[GraphState]:
    """Construct the LangGraph workflow (uncompiled) for MiniAnalyze."""
    graph = StateGraph(GraphState)

    # Nodes
    graph.add_node(SUPERVISOR_NODE, supervisor_node)
    graph.add_node(STAGE_BUSINESS_UNDERSTANDING, business_understanding_node)
    graph.add_node(STAGE_DATA_UNDERSTANDING, data_understanding_node)
    graph.add_node(STAGE_DATA_PREPARATION, data_preparation_node)
    graph.add_node(STAGE_DATA_VISUALIZATION, data_visualization_node)
    graph.add_node(STAGE_DATA_MODELING, data_modeling_node)
    graph.add_node(STAGE_MODEL_EVALUATION, model_evaluation_node)
    graph.add_node(STAGE_FINAL_REPORT, final_report_node)

    graph.set_entry_point(SUPERVISOR_NODE)

    graph.add_conditional_edges(
        SUPERVISOR_NODE,
        _supervisor_router,
        {
            STAGE_BUSINESS_UNDERSTANDING: STAGE_BUSINESS_UNDERSTANDING,
            STAGE_DATA_UNDERSTANDING: STAGE_DATA_UNDERSTANDING,
            STAGE_DATA_PREPARATION: STAGE_DATA_PREPARATION,
            STAGE_DATA_VISUALIZATION: STAGE_DATA_VISUALIZATION,
            STAGE_DATA_MODELING: STAGE_DATA_MODELING,
            STAGE_MODEL_EVALUATION: STAGE_MODEL_EVALUATION,
            STAGE_FINAL_REPORT: STAGE_FINAL_REPORT,
        },
    )

    # After each specialist node (except final) we loop back to the supervisor for routing.
    for stage in (
        STAGE_BUSINESS_UNDERSTANDING,
        STAGE_DATA_UNDERSTANDING,
        STAGE_DATA_PREPARATION,
        STAGE_DATA_VISUALIZATION,
        STAGE_DATA_MODELING,
        STAGE_MODEL_EVALUATION,
    ):
        graph.add_edge(stage, SUPERVISOR_NODE)

    graph.add_edge(STAGE_FINAL_REPORT, END)

    return graph


_GRAPH = None


def get_graph():
    """
    Return a singleton instance of the compiled workflow graph.

    The first call builds and compiles the StateGraph; later calls reuse it.
    """
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph().compile()
    return _GRAPH


def run_simple_demo(user_message: str) -> str:
    """
    Minimal smoke test that runs the graph once from the starting stage.

    NOTE: This will trigger real LLM calls unless OPENAI_API_KEY is set to a mock.
    """
    initial_state: GraphState = {
        "messages": [HumanMessage(content=user_message)],
        "stage": STAGE_BUSINESS_UNDERSTANDING,
        "raw_dataset": None,
        "prepared_dataset": None,
        "data_profile": None,
        "eda_insights": None,
        "prep_advice": None,
        "model_outputs": None,
        "eval_summary": None,
        "final_report": None,
        "needs_refinement": False,
        "user_context": None,
    }
    graph = get_graph()
    result_state: GraphState = graph.invoke(initial_state)
    # Find the last AI/system message for quick inspection.
    for message in reversed(result_state["messages"]):
        if isinstance(message, (SystemMessage, HumanMessage)):
            continue
        return message.content
    return "[No assistant response recorded]"


def run_pipeline_on_dataframe(
    df,
    target: str | None = None,
    task_type: str = "classification",
    user_message: str | None = None,
):
    """
    Convenience helper for Streamlit.

    Inputs:
      - df: pandas DataFrame already in memory
      - target: name of the target column (or None if unknown)
      - task_type: "classification" or "regression"
      - user_message: high-level goal text

    Returns:
      - final_report: markdown string
      - metrics: dict of numeric metrics (f1, auc, r2, etc.)
      - model_outputs: full model_outputs dict from the state
    """
    if user_message is None:
        if target:
            user_message = f"I want to analyze '{target}' using this dataset."
        else:
            user_message = "I want to analyze this dataset."

    # Build initial graph state
    initial_state: GraphState = {
        "messages": [HumanMessage(content=user_message)],
        "stage": STAGE_BUSINESS_UNDERSTANDING,
        "raw_dataset": df,
        # Important: pass the real DataFrame so the modeling agent can train a model.
        "prepared_dataset": df,
        "data_profile": None,
        "eda_insights": None,
        "prep_advice": None,
        "model_outputs": None,
        "eval_summary": None,
        "final_report": None,
        "needs_refinement": False,
        "user_context": {
            "task_type": task_type,
            "target": target,
            "business_summary": user_message,
        },
    }

    graph = get_graph()
    result_state: GraphState = graph.invoke(initial_state)

    final_report = (result_state.get("final_report") or "").strip()

    model_outputs = result_state.get("model_outputs") or {}
    metrics: dict[str, float] = {}

    if isinstance(model_outputs, dict):
        # 1) Prefer model_outputs["metrics"] as the canonical metrics dict.
        inner = model_outputs.get("metrics")
        if isinstance(inner, dict):
            for k, v in inner.items():
                if isinstance(v, (int, float)):
                    metrics[k] = float(v)

        # 2) Also collect any numeric fields at the top level (e.g., f1, auc, r2).
        for k, v in model_outputs.items():
            if isinstance(v, (int, float)) and k not in metrics:
                metrics[k] = float(v)

    return final_report, metrics, model_outputs


def run_eda_summary_on_dataframe(
    df,
    user_message: str | None = None,
    data_profile: dict | None = None,
):
    """
    Lightweight helper for the Streamlit Data Visualization page.

    It runs the LangGraph workflow on the given DataFrame and returns the
    EDA / visualization narrative produced by the data understanding and
    data visualization agents.

    Parameters
    ----------
    df:
        Pandas DataFrame already loaded in memory.
    user_message:
        Optional text describing the user's goal, such as
        "Please help me understand and visualize this dataset."
    data_profile:
        Optional structured profile built on the Streamlit side
        (numeric summary, correlations, VIF, categorical value counts, etc.).

    Returns
    -------
    eda_insights: str
        Markdown string combining EDA narrative and visualization plan.
    data_profile: dict | None
        Structured profile stored in the graph state (may be None).
        If the graph updates the profile, the updated version is returned.
    """
    if user_message is None:
        user_message = "Please help me understand and visualize this dataset."

    initial_state: GraphState = {
        "messages": [HumanMessage(content=user_message)],
        "stage": STAGE_BUSINESS_UNDERSTANDING,
        "raw_dataset": df,
        # Prepared dataset is not required for visualization-only use.
        "prepared_dataset": None,
        # Pass the structured profile from Streamlit into the graph.
        "data_profile": data_profile,
        "eda_insights": None,
        "prep_advice": None,
        "model_outputs": None,
        "eval_summary": None,
        "final_report": None,
        "needs_refinement": False,
        "user_context": {
            "business_summary": user_message,
        },
    }

    graph = get_graph()
    result_state: GraphState = graph.invoke(initial_state)

    eda_insights = (result_state.get("eda_insights") or "").strip()
    returned_profile = result_state.get("data_profile") or data_profile

    return eda_insights, returned_profile


def run_final_report_from_components(
    df,
    *,
    user_message: str,
    task_type: str,
    target: str | None,
    viz_summary: str | None,
    modeling_summary: str | None,
    evaluation_text: str | None,
    best_model_name: str | None,
    primary_metric_name: str | None,
    primary_metric_value,
) -> str:
    """Build a GraphState from Streamlit components and call final_report_agent.

    This is used by the Streamlit Report page so that the Final Report
    reuses the same LangGraph agent logic while respecting the model that
    was actually trained on the Modeling page.
    """

    # Normalize task type
    task_type = (task_type or "classification").lower()

    initial_state: GraphState = {
        "messages": [HumanMessage(content=user_message)],
        "stage": STAGE_FINAL_REPORT,
        "raw_dataset": df,
        "prepared_dataset": df,
        "data_profile": None,
        "eda_insights": viz_summary,
        "prep_advice": None,
        "model_outputs": {
            "best_model_name": best_model_name,
            "problem_type": task_type,
            "primary_metric_name": primary_metric_name,
            "primary_metric_value": primary_metric_value,
            "modeling_result_summary": modeling_summary,
        },
        "eval_summary": evaluation_text,
        "final_report": None,
        "needs_refinement": False,
        "user_context": {
            "task_type": task_type,
            "target": target,
            "business_summary": user_message,
        },
    }

    new_state = agents.final_report_agent(initial_state)
    return (new_state.get("final_report") or "").strip()


def run_demo_with_csv(
    csv_path: str,
    target: str,
    task_type: str = "classification",
    user_message: str | None = None,
) -> str:
    """
    Convenience helper to run the full MiniAnalyze pipeline on a local CSV file.

    This is only for backend testing before wiring up Streamlit.

    Args:
        csv_path: Path to a CSV file readable by pandas.
        target: Name of the target column in the CSV.
        task_type: "classification" or "regression".
        user_message: Optional natural-language request describing the analysis.
    """
    # Local import so pandas stays an optional dependency.
    try:
        import pandas as pd  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "pandas is required for run_demo_with_csv, but it could not be imported."
        ) from exc

    # 1. Load the CSV into a DataFrame
    df = pd.read_csv(csv_path)

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found in CSV columns: {list(df.columns)}"
        )

    # 2. Default user message if none is provided
    if user_message is None:
        user_message = f"I want to analyze '{target}' using this dataset."

    # 3. Build initial GraphState, very类似 run_simple_demo，
    #    但把 raw_dataset / prepared_dataset 换成真实的 DataFrame
    initial_state: GraphState = {
        "messages": [HumanMessage(content=user_message)],
        "stage": STAGE_BUSINESS_UNDERSTANDING,
        "raw_dataset": df,
        "prepared_dataset": df,
        "data_profile": None,
        "eda_insights": None,
        "prep_advice": None,
        "model_outputs": None,
        "eval_summary": None,
        "final_report": None,
        "needs_refinement": False,
        "user_context": {
            "target": target,
            "task_type": task_type,
            "source": "csv_demo",
        },
    }

    # 4. Run the graph
    graph = get_graph()
    result_state: GraphState = graph.invoke(initial_state)

    # 5. Same as run_simple_demo: return the last assistant message
    for message in reversed(result_state["messages"]):
        if isinstance(message, (SystemMessage, HumanMessage)):
            continue
        return message.content

    return "[No assistant response recorded]"


def run_demo_with_dataframe(df, target: str, task_type: str = "classification", dataset_name: str = "uploaded.csv") -> str:
    """
    Run the MiniAnalyze pipeline using an in-memory pandas DataFrame.
    Returns the final report markdown string.
    """
    import tempfile
    import os

    # 1. 把 DataFrame 暂存为一个临时 csv 文件
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", newline="", encoding="utf-8") as tmp:
        df.to_csv(tmp.name, index=False)
        tmp_path = tmp.name

    try:
        # 2. 调用现成的 run_demo_with_csv
        return run_demo_with_csv(csv_path=tmp_path, target=target, task_type=task_type)
    finally:
        # 3. 清理临时文件（如果你愿意可以保留调试用，就别删）
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def run_demo_with_mock_classification() -> str:
    """
    Test helper that runs the full pipeline on a synthetic classification dataset.

    This does NOT require Streamlit or a real CSV upload. It just creates
    a small pandas DataFrame in memory, sets the target column, and then
    invokes the LangGraph workflow.
    """
    try:
        import pandas as pd  # type: ignore
        from sklearn.datasets import make_classification  # type: ignore
    except Exception:
        return "[run_demo_with_mock_classification] pandas or scikit-learn not installed."

    # 1) Create a synthetic binary classification dataset
    X, y = make_classification(
        n_samples=300,
        n_features=8,
        n_informative=5,
        n_redundant=0,
        random_state=42,
    )
    feature_names = [f"feat_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y  # target column

    # 2) Build initial state with dataset + context
    initial_state: GraphState = {
        "messages": [
            HumanMessage(content="Demo: predict readmission risk from patient features.")
        ],
        "stage": STAGE_BUSINESS_UNDERSTANDING,
        "raw_dataset": df,
        "prepared_dataset": df,  # for now we treat raw == prepared
        "data_profile": None,
        "eda_insights": None,
        "prep_advice": None,
        "model_outputs": None,
        "eval_summary": None,
        "final_report": None,
        "needs_refinement": False,
        "user_context": {
            "business_summary": (
                "We want to build a classification model that predicts whether "
                "a patient will be readmitted."
            ),
            "task_type": "classification",
            "target": "target",
        },
    }

    graph = get_graph()
    result_state: GraphState = graph.invoke(initial_state)

    # 3) Return the last assistant message as a quick view
    for message in reversed(result_state["messages"]):
        if isinstance(message, (SystemMessage, HumanMessage)):
            continue
        return message.content
    return "[No assistant response recorded]"

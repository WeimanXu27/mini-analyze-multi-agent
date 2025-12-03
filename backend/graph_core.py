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


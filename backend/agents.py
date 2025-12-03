# backend/agents.py
"""Skeleton specialist agents for the MiniAnalyze LangGraph workflow."""

from __future__ import annotations

import os

from typing import Callable, Dict, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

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

load_dotenv()

DEFAULT_MODEL_NAME = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0


def _call_llm(system_prompt: str, state: GraphState) -> AIMessage:
    """
    Run a lightweight LLM call with the current conversation context.

    Falls back to a placeholder response if the real call fails (e.g., missing API key),
    so that the supervisor graph can still be exercised locally.
    """
    conversation: list[BaseMessage] = [SystemMessage(content=system_prompt), *state["messages"]]
    llm = ChatOpenAI(model=DEFAULT_MODEL_NAME, temperature=DEFAULT_TEMPERATURE)
    try:
        response = llm.invoke(conversation)
    except Exception as exc:  # pragma: no cover - defensive guard for local testing
        response = AIMessage(
            content=f"[Placeholder response from {DEFAULT_MODEL_NAME}: {exc}]",
        )
    if not isinstance(response, AIMessage):
        response = AIMessage(content=response.content)
    return response


def _update_state(state: GraphState, ai_message: AIMessage, *, next_stage: Optional[str], **updates) -> GraphState:
    """Return a shallow-copied state with appended message and stage transition."""
    new_state = dict(state)
    new_state["messages"] = [*state["messages"], ai_message]
    if next_stage:
        new_state["stage"] = next_stage
    if updates:
        new_state.update(updates)
    return new_state  # type: ignore[return-value]


def _should_refine(state: GraphState) -> bool:
    """
    Rudimentary heuristic to toggle refinement loops.

    For now we treat any recent human request mentioning 'refine' or 'improve'
    as a signal to re-run Data Preparation / Modeling. This is a placeholder
    until we integrate concrete metric thresholds.
    """
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            text = message.content.lower()
            return any(keyword in text for keyword in ("refine", "improve", "adjust"))
    return False


def business_understanding_agent(state: GraphState) -> GraphState:
    """Capture goals, KPIs, and constraints before touching the data."""
    system_prompt = (
        "You are the Business Understanding specialist. Clarify the user's objectives, "
        "success metrics, and constraints before any technical work begins. "
        "Summarize the business question and note data caveats."
    )
    ai_message = _call_llm(system_prompt, state)
    updates = {
        "user_context": {
            "business_summary": ai_message.content,
            "source_stage": STAGE_BUSINESS_UNDERSTANDING,
        }
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_UNDERSTANDING,
        **updates,
    )


def data_understanding_agent(state: GraphState) -> GraphState:
    """Review schema, missingness, distribution, and correlations."""
    system_prompt = (
        "You are the Data Understanding specialist. Discuss schema integrity, "
        "missing values, distributions, and correlations. Reference any available "
        "data card or profile artifacts."
    )
    ai_message = _call_llm(system_prompt, state)
    updates = {
        "data_profile": {
            "summary": ai_message.content,
            "source_stage": STAGE_DATA_UNDERSTANDING,
            # TODO: populate with real scipy_stats, correlation_matrix, vif_df, etc.
        }
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_PREPARATION,
        **updates,
    )


def data_preparation_agent(state: GraphState) -> GraphState:
    """Recommend cleaning, encoding, and feature engineering steps."""
    system_prompt = (
        "You are the Data Preparation specialist. Suggest concrete cleaning, feature "
        "engineering, and encoding actions based on the current dataset profile."
    )
    ai_message = _call_llm(system_prompt, state)
    updates = {
        "prep_advice": ai_message.content,
        "prepared_dataset": state.get("prepared_dataset") or "prepared_dataset_placeholder",
        # TODO: integrate with actual pandas transformations & session state references.
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_VISUALIZATION,
        **updates,
    )


def data_visualization_agent(state: GraphState) -> GraphState:
    """Narrate key visual insights and recommend plots."""
    system_prompt = (
        "You are the Data Visualization specialist. Propose meaningful charts, explain "
        "univariate/bivariate insights, and relate them to the business objective."
    )
    ai_message = _call_llm(system_prompt, state)
    updates = {
        "eda_insights": ai_message.content,
        # TODO: emit structured chart configs or code snippets once visualization helpers exist.
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_MODELING,
        **updates,
    )


def data_modeling_agent(state: GraphState) -> GraphState:
    """Select candidate models and sketch training/evaluation plans."""
    system_prompt = (
        "You are the Data Modeling specialist. Choose suitable algorithms, outline "
        "training steps, and note expected metrics given the prepared data."
    )
    ai_message = _call_llm(system_prompt, state)
    updates = {
        "model_outputs": {
            "notes": ai_message.content,
            "models_considered": ["Linear Regression", "Random Forest"],
            # TODO: replace placeholders with sklearn pipeline outputs and metrics.
        }
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_MODEL_EVALUATION,
        **updates,
    )


def model_evaluation_agent(state: GraphState) -> GraphState:
    """Interpret metrics, surface risks, and decide on refinement needs."""
    system_prompt = (
        "You are the Model Evaluation specialist. Interpret model metrics, highlight "
        "risks or biases, and recommend whether the workflow should loop back for refinement."
    )
    ai_message = _call_llm(system_prompt, state)
    needs_refinement = _should_refine(state)
    updates = {
        "eval_summary": ai_message.content,
        "needs_refinement": needs_refinement,
    }
    next_stage = STAGE_DATA_PREPARATION if needs_refinement else STAGE_FINAL_REPORT
    return _update_state(
        state,
        ai_message,
        next_stage=next_stage,
        **updates,
    )


def final_report_agent(state: GraphState) -> GraphState:
    """Generate a concise narrative summarizing the entire workflow."""
    system_prompt = (
        "You are the Final Report specialist. Summarize business goals, data insights, "
        "preparation steps, modeling decisions, and evaluation outcomes in a coherent narrative."
    )
    ai_message = _call_llm(system_prompt, state)
    updates = {
        "needs_refinement": False,
        "eval_summary": state.get("eval_summary") or "Evaluation already captured upstream.",
        # TODO: emit structured report content consumable by the Streamlit report page/PDF exporter.
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_FINAL_REPORT,
        **updates,
    )


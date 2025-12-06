# backend/state.py
"""Shared workflow state definition for the MiniAnalyze LangGraph backend."""

from __future__ import annotations

from typing import Any, List, Optional, TypedDict

from langchain_core.messages import BaseMessage

# Stage constants keep routing logic centralized and readable.
STAGE_BUSINESS_UNDERSTANDING = "business_understanding"
STAGE_DATA_UNDERSTANDING = "data_understanding"
STAGE_DATA_PREPARATION = "data_preparation"
STAGE_DATA_VISUALIZATION = "data_visualization"
STAGE_DATA_MODELING = "data_modeling"
STAGE_MODEL_EVALUATION = "model_evaluation"
STAGE_FINAL_REPORT = "final_report"

# Canonical stage order for straightforward progression logic.
STAGE_ORDER = [
    STAGE_BUSINESS_UNDERSTANDING,
    STAGE_DATA_UNDERSTANDING,
    STAGE_DATA_PREPARATION,
    STAGE_DATA_VISUALIZATION,
    STAGE_DATA_MODELING,
    STAGE_MODEL_EVALUATION,
    STAGE_FINAL_REPORT,
]


class GraphState(TypedDict):
    """
    Dict-style state container threaded through the LangGraph workflow.

    The fields mirror the artifacts produced in the Streamlit app:
    - ``data_profile`` can point to schema metadata, ``scipy_stats``, correlation matrices, or VIF tables.
    - ``eda_insights`` holds natural-language summaries from the visualization agent.
    - ``prep_advice`` captures feature engineering / cleaning recommendations aligned with Data Preparation.
    - ``model_outputs`` stores lightweight representations of trained models, metrics, or cached plots.
    - ``eval_summary`` communicates post-model diagnostics and drives ``needs_refinement`` decisions.
    - ``final_report`` captures the markdown that the Streamlit Report page can render.
    """

    messages: List[BaseMessage]
    stage: str  # one of the STAGE_* constants

    raw_dataset: Optional[Any]
    prepared_dataset: Optional[Any]
    data_profile: Optional[Any]
    eda_insights: Optional[Any]
    prep_advice: Optional[Any]
    model_outputs: Optional[Any]
    eval_summary: Optional[Any]
    final_report: Optional[Any]

    needs_refinement: bool
    user_context: Optional[dict]


def get_next_stage(current_stage: str) -> Optional[str]:
    """Return the canonical next stage or ``None`` if already at the final stage."""
    try:
        idx = STAGE_ORDER.index(current_stage)
    except ValueError:
        return None
    if idx + 1 >= len(STAGE_ORDER):
        return None
    return STAGE_ORDER[idx + 1]


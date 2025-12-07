"""Skeleton specialist agents for the MiniAnalyze LangGraph workflow."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

# Try to import LLM factory
try:
    from streamlit_app.llm_factory import create_llm
except ImportError:
    try:
        from llm_factory import create_llm
    except ImportError:
        # Fallback to ChatOpenAI if factory not available
        from langchain_openai import ChatOpenAI
        def create_llm(provider=None, model_name=None, temperature=0, from_session_state=None):
            return ChatOpenAI(model=model_name or DEFAULT_MODEL_NAME, temperature=temperature)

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

load_dotenv(find_dotenv())

DEFAULT_MODEL_NAME = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0
PROJECT_CONTEXT = (
    "Mini Analyze is an end-to-end Streamlit workspace augmented by dataset-aware LangChain "
    "agents. It mirrors a CRISP-DM style flow (Business Understanding → Data Understanding → "
    "Data Preparation → Data Visualization → Modeling → Evaluation → Final Report) and speaks "
    "to business stakeholders and hands-on analysts alike."
)


def _build_llm(
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
) -> BaseChatModel:
    """
    Small helper to build an LLM client using the LLM factory.
    
    Tries to get provider/model from Streamlit session state if available,
    otherwise uses defaults or provided parameters.

    It assumes the appropriate API key is available in environment variables
    or Streamlit session state.
    """
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature
    
    # Try to access Streamlit session state if available
    session_state = None
    try:
        import streamlit as st
        if hasattr(st, 'session_state'):
            session_state = st.session_state
    except (ImportError, RuntimeError):
        # Not in Streamlit context, use defaults
        pass
    
    # Use factory with session state (if available) or defaults
    return create_llm(
        model_name=model_name,
        temperature=temp,
        from_session_state=session_state,
    )


def _humanize_stage(stage: Optional[str]) -> str:
    if not stage:
        return "overall workflow"
    return stage.replace("_", " ").title()


def _truncate_text(text: str, limit: int = 900) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3].rstrip()}..."


def _stringify(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, default=str)
    else:
        text = str(value)
    return text.strip() or None


def _format_context_block(state: GraphState) -> str:
    context_parts: list[str] = []
    user_ctx = state.get("user_context")
    if isinstance(user_ctx, dict):
        summary = user_ctx.get("business_summary")
        if summary:
            context_parts.append(f"Business Summary: {_truncate_text(str(summary))}")
    for label, value in (
        ("Data Profile", state.get("data_profile")),
        ("EDA Insights", state.get("eda_insights")),
        ("Prep Advice", state.get("prep_advice")),
        ("Model Outputs", state.get("model_outputs")),
        ("Evaluation Summary", state.get("eval_summary")),
    ):
        text = _stringify(value)
        if text:
            context_parts.append(f"{label}: {_truncate_text(text)}")
    return "\n".join(context_parts) if context_parts else "No downstream artifacts yet."


def _ensure_user_context(state: GraphState) -> dict[str, Any]:
    ctx = state.get("user_context")
    if not isinstance(ctx, dict):
        ctx = {}
    return dict(ctx)


def _append_markdown_section(existing: Optional[str], heading: str, body: str) -> str:
    body = body.strip()
    if not body:
        return existing or ""
    section = f"### {heading}\n{body}"
    return section if not existing else f"{existing.rstrip()}\n\n{section}"


def _latest_human_message(state: GraphState) -> str:
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message.content
    return ""


def _strip_json_fence(text: str) -> str:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    return candidate


def _parse_json_content(content: str) -> Optional[Any]:
    candidate = _strip_json_fence(content)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _extract_json_block(text: str) -> Optional[str]:
    """Return the inner JSON from the first ```json fenced block."""
    if not text:
        return None
    match = re.search(r"```json\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()


def _parse_evaluation_verdict(text: str) -> Optional[dict[str, Any]]:
    """Parse the structured verdict emitted by the evaluation agent."""
    if not text:
        return None
    json_block = _extract_json_block(text)
    if not json_block:
        return None
    try:
        parsed = json.loads(json_block)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _decide_refinement_from_verdict(
    state: GraphState, verdict: Optional[dict[str, Any]], evaluation_text: str
) -> bool:
    """
    Determine whether to loop back for refinement using layered signals.

    Priority:
    1) Structured JSON verdict from the evaluation agent.
    2) Explicit human request to refine / improve / adjust.
    3) Keyword heuristics on the evaluation narrative.
    """

    # 1) Prefer explicit JSON verdict if available
    if verdict is not None:
        if "needs_refinement" in verdict:
            return bool(verdict.get("needs_refinement"))

        verdict_str = str(verdict.get("verdict", "")).lower()
        if verdict_str in {"fail", "refine", "rerun"}:
            return True
        if verdict_str in {"pass", "ok", "acceptable"}:
            return False

    # 2) Human explicitly asked to refine / improve / adjust
    if _should_refine(state):
        return True

    # 3) Last-resort heuristic on evaluation narrative
    evaluation_lower = (evaluation_text or "").lower()
    fallback_keywords = (
        "poor",
        "unacceptable",
        "underperform",
        "underperforming",
        "high error",
        "should refine",
        "needs refinement",
    )
    return any(keyword in evaluation_lower for keyword in fallback_keywords)


def _call_llm(role_prompt: str, state: GraphState, stage_override: Optional[str] = None) -> AIMessage:
    """
    Run a lightweight LLM call with stage-aware context.

    Falls back to a placeholder response if the real call fails (e.g., missing API key),
    so that the supervisor graph can still be exercised locally.
    """
    stage_label = _humanize_stage(stage_override or state.get("stage"))
    context_block = _format_context_block(state)
    system_prompt = (
        f"{PROJECT_CONTEXT}\n"
        f"You are currently supporting the {stage_label} stage of the workflow.\n"
        f"{role_prompt.strip()}\n"
        "Context available from earlier stages:\n"
        f"{context_block}"
    )
    conversation: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        *state["messages"][-8:],
    ]
    llm = _build_llm()
    try:
        response = llm.invoke(conversation)
    except Exception as exc:  # pragma: no cover - defensive guard for local testing
        response = AIMessage(content=f"[Placeholder response from {DEFAULT_MODEL_NAME}: {exc}]")
    if not isinstance(response, AIMessage):
        response = AIMessage(content=response.content)
    return response


def _update_state(
    state: GraphState, ai_message: AIMessage, *, next_stage: Optional[str], **updates
) -> GraphState:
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
    """
    Capture the project brief, constraints, and desired impact.

    Consumes: latest human request + user_context
    Produces: structured narrative stored under ``user_context['business_summary']``.
    """

    latest_request = _truncate_text(_latest_human_message(state) or "No explicit request provided.", 350)
    role_prompt = (
        "You are the Business Understanding specialist. Translate stakeholder goals into data-science-ready "
        "language before any technical work begins. Reference the most recent human request when available.\n"
        "Respond with four short sections (2-3 sentences each):\n"
        "Business Goal(s): ...\n"
        "Constraints & Assumptions: ...\n"
        "Target Outcome: ...\n"
        "Stakeholder Narrative: ...\n"
        f"Latest user phrasing to ground your writing: \"{latest_request}\""
    )
    ai_message = _call_llm(role_prompt, state, stage_override=STAGE_BUSINESS_UNDERSTANDING)
    user_context = _ensure_user_context(state)
    user_context.update(
        {
            "business_summary": ai_message.content.strip(),
            "latest_user_request": latest_request,
        }
    )
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_UNDERSTANDING,
        user_context=user_context,
    )


def data_understanding_agent(state: GraphState) -> GraphState:
    """
    Interpret schema clues, data quality signals, and relationships.

    Writes a narrative to ``eda_insights`` while keeping a lightweight trace in ``data_profile``.
    """

    role_prompt = (
        "You are the Data Understanding specialist. Assume data_profile will eventually include schema, missingness, "
        "basic stats, correlations, and VIF diagnostics. Draft a narrative using these headings (2 sentences each):\n"
        "Data Quality & Missingness:\n"
        "Distribution Highlights:\n"
        "Relationships & Multicollinearity:"
    )
    ai_message = _call_llm(role_prompt, state, stage_override=STAGE_DATA_UNDERSTANDING)
    eda_insights = _append_markdown_section(
        state.get("eda_insights"),
        "Data Understanding Highlights",
        ai_message.content.strip(),
    )
    data_profile = dict(state.get("data_profile") or {})
    data_profile["narrative"] = ai_message.content.strip()
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_PREPARATION,
        data_profile=data_profile,
        eda_insights=eda_insights,
    )


def data_preparation_agent(state: GraphState) -> GraphState:
    """
    Outline cleaning, feature engineering, and encoding strategies.

    Stores prose guidance under ``prep_advice`` so pandas/sklearn steps can hook in later.
    """

    role_prompt = (
        "You are the Data Preparation specialist. Provide actionable recommendations the engineering notebook can follow.\n"
        "Use the following headings with concise bullet sentences:\n"
        "Cleaning Steps:\n"
        "Feature Engineering Ideas:\n"
        "Encoding & Splitting Guidance:"
    )
    ai_message = _call_llm(role_prompt, state, stage_override=STAGE_DATA_PREPARATION)
    
    prepared = state.get("prepared_dataset")
    
    updates = {
        "prep_advice": ai_message.content.strip(),
        "prepared_dataset": prepared if prepared is not None else "prepared_dataset_placeholder",
    }
    
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_VISUALIZATION,
        **updates,
    )


def data_visualization_agent(state: GraphState) -> GraphState:
    """
    EDA & Visualization specialist.

    This agent:
      * Interprets histograms, boxplots, correlation heatmaps, bar charts, and VIF tables.
      * Infers the likely target column and relates features to that target when possible.
      * Produces a concise, decision-focused markdown summary with clear sections.
      * Emits a structured JSON block with key EDA findings, which is stored back into
        `state["data_profile"]["eda_structured"]` for downstream agents (e.g., modeling).

    The JSON summary includes:
      - likely_primary_target: str | null
      - target_candidates: list[str]
      - high_risk_features: list[str]
      - skewed_numeric_features: list[str]
      - high_vif_features: list[str]
      - categorical_imbalance_features: list[str]
      - notes: list[str]
    """

    # ------------------------------------------------------------------
    # 1) Pull data and profile from the graph state
    # ------------------------------------------------------------------
    df = state.get("raw_dataset")
    data_profile = state.get("data_profile") or {}
    if not isinstance(data_profile, dict):
        data_profile = {}

    # Upstream context (business summary, previous notes, etc.)
    context_block = _format_context_block(state)

    # Lightweight schema description from the DataFrame
    if getattr(df, "dtypes", None) is not None:
        schema_lines = [
            f"- {col}: {str(dtype)}"
            for col, dtype in df.dtypes.items()
        ]
        schema_block = "\n".join(schema_lines)
    else:
        schema_block = "Schema not available (no DataFrame attached)."

    # JSON-style view of the structured profile (numeric stats, corr, VIF, etc.)
    data_profile_str = json.dumps(data_profile, indent=2, default=str)

    # ------------------------------------------------------------------
    # 2) Prompt: chart-specific, target-aware, JSON-emitting description
    # ------------------------------------------------------------------
    role_prompt = f"""
You are the **EDA & Visualization specialist** for the Mini-Analyze project.

You receive:
- A tabular dataset (pandas DataFrame).
- A lightweight schema description (column names and dtypes).
- A `data_profile` object with:
  * numeric_summary: per-column statistics including mean, std, min, max, skew, kurtosis.
  * correlation_matrix: correlations between numeric columns.
  * vif: Variance Inflation Factor values for numeric predictors.
  * categorical_value_counts: top categories and their counts for each categorical column.

The Streamlit app has already rendered:
- Histograms and boxplots for each numeric column.
- A correlation heatmap for numeric columns.
- Bar charts for categorical columns.
- (Optionally) a VIF table for numeric predictors.

DATA SCHEMA
-----------
{schema_block}

UPSTREAM CONTEXT
----------------
{context_block}

DATA PROFILE (JSON-like)
------------------------
{data_profile_str}

YOUR OBJECTIVES
---------------
1. Infer a **likely target column** (if any), based on:
   - Column names containing words such as: `readmit`, `readmission`, `default`,
     `churn`, `mortality`, `risk`, `label`, `target`, `is_`, `has_`, `outcome`.
   - Binary or low-cardinality categorical columns that look like outcomes.
   If you are unsure, list several candidates instead of guessing a single one.

2. Produce a **chart-specific, insight-rich narrative** that:
   - Refers explicitly to the charts:
     * "In the histogram of `Age` ..."
     * "The boxplot of `Age` vs `Readmission within 30 Days` ..."
     * "In the correlation heatmap, `BMI` and `Weight` ..."
     * "The VIF table shows ..."
   - Talks about:
     * skewness and heavy tails,
     * outliers and their likely interpretation,
     * strong positive/negative correlations,
     * multicollinearity from high VIF values,
     * categorical imbalance in bar charts.

3. Emit a **concise, decision-focused summary** suitable for a busy stakeholder:
   - Prefer actionable bullet points over long paragraphs.
   - Emphasize *what the charts imply* for risk / outcomes / modeling,
     not just what the charts look like.

4. At the end, emit a **JSON summary** inside a ```json fenced block with:
   - likely_primary_target: str or null
   - target_candidates: list of strings
   - high_risk_features: list of features strongly associated with the target or risk
   - skewed_numeric_features: list of numeric columns with strong skewness or heavy tails
   - high_vif_features: list of numeric columns with high VIF (e.g., > 5)
   - categorical_imbalance_features: list of categorical columns with severe imbalance
   - notes: list of short textual notes (strings) capturing any other key EDA warnings

CRITICAL RULES
--------------
- Use exact column names as they appear in the schema. Do NOT invent new feature names.
- Infer the domain (healthcare, automotive, education, retail, finance, etc.) only from
  column names like `patient_id`, `readmission`, `price`, `student`, `order_id`, etc.
  If the domain is unclear, speak in generic terms such as "records" or "entities".
- Never hallucinate business entities, KPIs, or processes that are not implied by the columns.
- When you mention relationships, tie them to the chart:
  * Histograms/boxplots → distribution shape and outliers.
  * Correlation heatmap → positive/negative correlations and multicollinearity risk.
  * VIF table → which predictors are redundant or unstable.
  * Bar charts → dominant categories and severe imbalance.
- Be numerically *qualitative*: you may reference approximate values that are consistent
  with the profile (e.g., "around 0.3", "around 60%"), but do not fabricate precise
  numbers if they are not in the profile.

OUTPUT FORMAT
-------------
**PART 1 — Human-readable markdown (for the report), with emoji headings:**

Use exactly these sections (keep them short and decision-focused):

### 📊 Dataset & Domain Overview
- 2–4 bullet points summarizing what the dataset appears to represent, row/column counts,
  and key variable types.

### 📈 Univariate Distributions & Outliers
- 3–6 bullet points describing important histograms and boxplots:
  * which numeric variables are strongly right/left-skewed,
  * which have heavy tails or extreme outliers,
  * any obvious data-quality issues (e.g., impossible values).

### 🔗 Relationships, Correlations, and VIF
- 3–6 bullet points describing:
  * 2–5 strongest correlations and their direction,
  * any hints of non-linear relationships,
  * professional interpretation of VIF:
    - VIF > 5 → multicollinearity to watch;
    - VIF > 10 → severe multicollinearity, explain why this is a problem for regression.

### 🧩 Categorical Patterns
- 3–6 bullet points describing:
  * dominant categories,
  * severe imbalance (one category dominating),
  * how categorical patterns relate to the likely target where possible.

### ✅ Implications for Modeling
- **Promising Predictors:** bullet list of key features that appear most predictive of the target.
- **Risks:** bullet list mentioning skewed targets, heavy tails, high VIF, severe class imbalance,
  missingness, or any other modeling risk.
- **Next Steps:** a short, numbered list (3–6 items) of concrete modeling or preprocessing actions.

**PART 2 — JSON summary (for the backend), inside a fenced code block:**

```json
{{
  "likely_primary_target": "column_name_or_null",
  "target_candidates": ["...", "..."],
  "high_risk_features": ["...", "..."],
  "skewed_numeric_features": ["...", "..."],
  "high_vif_features": ["...", "..."],
  "categorical_imbalance_features": ["...", "..."],
  "notes": ["short note 1", "short note 2"]
}}
```
If you truly do not know a value, use: null or [] as appropriate.

Do NOT put any text after the closing ``` of the JSON block.
""".strip()

    # ------------------------------------------------------------------
    # 3) Call the LLM
    # ------------------------------------------------------------------

    ai_message = _call_llm(
    role_prompt,
    state,
    stage_override=STAGE_DATA_VISUALIZATION,
    )

    # ------------------------------------------------------------------
    # 4) Parse the JSON summary from the model output (if present)
    # ------------------------------------------------------------------

    eda_structured: Optional[dict[str, Any]] = None
    
    try:
        json_block = _extract_json_block(ai_message.content)
        if json_block:
            eda_structured = json.loads(json_block)
    except Exception:
        # If parsing fails, we simply skip structured fields and keep the narrative.
        eda_structured = None

    # Attach structured EDA info back into the data_profile for downstream agents
    updated_profile = dict(data_profile)
    if eda_structured:
        updated_profile["eda_structured"] = eda_structured

    # ------------------------------------------------------------------
    # 5) Update graph state and move to the Modeling stage
    # ------------------------------------------------------------------

    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_DATA_MODELING,
        eda_insights=ai_message.content,
        data_profile=updated_profile,
    )
    

def data_modeling_agent(state: GraphState) -> GraphState:
    """
    Data Modeling Agent.

    Responsibilities:
    - Read business context, EDA notes, preparation advice, and (optionally) a prepared dataset.
    - Ask an LLM to design a modeling blueprint (task type, target, candidate models, metric plan).
    - If a prepared pandas DataFrame and target column are available AND sklearn is installed,
      train a simple baseline model and compute numeric metrics.
    - Store both the blueprint and the metrics under ``model_outputs`` for downstream evaluation.
    """

    # -------------------------
    # 0. Optional imports for real training
    # -------------------------
    try:
        import pandas as pd  # type: ignore
        from sklearn.model_selection import train_test_split  # type: ignore
        from sklearn.linear_model import LogisticRegression, LinearRegression  # type: ignore
        from sklearn.metrics import (  # type: ignore
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
            r2_score,
            mean_squared_error,
            mean_absolute_error,
        )
        SKLEARN_AVAILABLE = True
    except Exception:
        pd = None  # type: ignore
        SKLEARN_AVAILABLE = False

    # -------------------------
    # 1. Gather context
    # -------------------------
    user_ctx = state.get("user_context") or {}
    business_summary = None
    declared_target = None
    declared_task_type = None

    if isinstance(user_ctx, dict):
        business_summary = user_ctx.get("business_summary")
        declared_target = user_ctx.get("target") or user_ctx.get("target_column")
        declared_task_type = user_ctx.get("task_type")

    eda_insights = state.get("eda_insights")
    prep_advice = state.get("prep_advice")
    data_profile = state.get("data_profile")

    context_snippets = [
        ("Business summary", business_summary),
        ("EDA insights", eda_insights),
        ("Preparation advice", prep_advice),
        ("Data profile", data_profile),
    ]

    context_text_parts: list[str] = []
    for label, value in context_snippets:
        if not value:
            continue
        if isinstance(value, str):
            snippet = _truncate_text(value, 600)
        else:
            snippet = _truncate_text(str(value), 600)
        context_text_parts.append(f"{label}:\n{snippet}")

    context_block = "\n\n".join(context_text_parts) or "No additional context was provided."

    # -------------------------
    # 2. Ask LLM for modeling blueprint (JSON only)
    # -------------------------
    role_prompt = f"""
You are the Data Modeling specialist in the MiniAnalyze workflow.

You will receive high-level context about the business goal, the data, and any preparation advice:

{context_block}

Your task is to design a modeling blueprint that a data scientist could follow.

Respond ONLY with valid JSON (no markdown, no code fences) using this schema:

{{
  "task_type": "classification" | "regression" | "clustering" | "time_series" | "other",
  "target": "name of the target variable, or null if unknown",
  "candidate_models": [
    {{
      "name": "Logistic Regression",
      "why": "Short rationale based on the business goal and data characteristics."
    }}
  ],
  "metrics_plan": {{
    "primary": "F1/AUC/RMSE/etc",
    "secondary": ["Precision", "Recall", "MAPE", "R2", "..."]
  }},
  "validation_plan": "Train/validation split and cross-validation strategy.",
  "hyperparam_tuning": "Ideas for which hyperparameters to tune and how."
}}

Guidelines:
- Choose task_type and metrics consistent with the business goal and data.
- When you are unsure of the target, set "target" to null and explain assumptions in candidate_models.
- Do NOT include any text outside the JSON.
""".strip()

    ai_message = _call_llm(role_prompt, state, stage_override=STAGE_DATA_MODELING)

    blueprint: Optional[dict[str, Any]] = None
    try:
        candidate = _parse_json_content(ai_message.content)
        if isinstance(candidate, dict):
            blueprint = candidate
    except Exception:
        blueprint = None

    if blueprint is None:
        blueprint = {
            "task_type": declared_task_type or "classification",
            "target": declared_target,
            "candidate_models": [],
            "metrics_plan": {},
            "validation_plan": "",
            "hyperparam_tuning": "",
        }

    task_type = blueprint.get("task_type") or declared_task_type
    target_name = blueprint.get("target") or declared_target

    # -------------------------
    # 3. Optional real training on prepared_dataset
    # -------------------------
    metrics: dict[str, float] = {}

    prepared = state.get("prepared_dataset")
    if SKLEARN_AVAILABLE and prepared is not None and target_name:
        try:
            # We only train if prepared is a pandas DataFrame and contains the target column.
            if pd is not None and isinstance(prepared, pd.DataFrame) and target_name in prepared.columns:
                df = prepared.copy()
                y = df[target_name]
                X = df.drop(columns=[target_name])

                # Simple heuristic: numeric target -> regression, else classification.
                inferred_is_regression = pd.api.types.is_numeric_dtype(y)
                is_regression_task = (task_type == "regression") or inferred_is_regression

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

                if is_regression_task:
                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    # avoid division by zero
                    mape = float((abs((y_test - y_pred) / (y_test + 1e-8))).mean())
                    r2 = r2_score(y_test, y_pred)

                    metrics.update(
                        {
                            "rmse": float(mse ** 0.5),
                            "mae": float(mae),
                            "mape": float(mape),
                            "r2": float(r2),
                        }
                    )
                    task_type = "regression"
                else:
                    # Classification baseline
                    model = LogisticRegression(max_iter=1000)
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, average="binary", zero_division=0)
                    rec = recall_score(y_test, y_pred, average="binary", zero_division=0)
                    f1 = f1_score(y_test, y_pred, average="binary", zero_division=0)

                    metrics.update(
                        {
                            "accuracy": float(acc),
                            "precision": float(prec),
                            "recall": float(rec),
                            "f1": float(f1),
                        }
                    )

                    # Try to compute AUC for binary classification if probabilities available
                    try:
                        if hasattr(model, "predict_proba"):
                            proba = model.predict_proba(X_test)
                            if proba.shape[1] == 2:
                                auc = roc_auc_score(y_test, proba[:, 1])
                                metrics["auc"] = float(auc)
                    except Exception:
                        pass

                    task_type = "classification"
        except Exception:
            # If anything fails during training, we silently skip metrics.
            metrics = {}

    # -------------------------
    # 4. Build model_outputs structure
    # -------------------------
    model_outputs: dict[str, Any] = {
        "narrative": (ai_message.content or "").strip(),
        "task_type": task_type,
        "target": target_name,
        "candidate_models": blueprint.get("candidate_models", []),
        "metrics_plan": blueprint.get("metrics_plan", {}),
        "validation_plan": blueprint.get("validation_plan", ""),
        "hyperparam_tuning": blueprint.get("hyperparam_tuning", ""),
        "metrics": metrics,
    }

    # For compatibility with the evaluation agent, mirror key metrics at top level.
    for k, v in metrics.items():
        model_outputs[k] = v

    # -------------------------
    # 5. Update state and move to evaluation
    # -------------------------
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_MODEL_EVALUATION,
        model_outputs=model_outputs,
    )


def model_evaluation_agent(state: GraphState) -> GraphState:
    """
    Upgraded Model Evaluation Agent.

    - Reads model_outputs metrics
    - Applies simple rules to decide pass/fail
    - Produces a *qualitative* markdown explanation (no new numeric scores)
    - Appends a JSON verdict block at the end
    - Sets next_stage based on needs_refinement
    """
    import json as _json

    # -------------------------
    # 1. Extract metrics
    # -------------------------
    metrics = state.get("model_outputs", {}) or {}
    lower_metrics = {str(k).lower(): v for k, v in metrics.items()}

    is_classification = any(
        k in lower_metrics for k in ("f1", "auc", "precision", "recall", "accuracy")
    )
    is_regression = any(
        k in lower_metrics for k in ("r2", "mape", "rmse", "mae")
    )

    # -------------------------
    # 2. Apply threshold rules
    # -------------------------
    verdict = "pass"
    needs_refinement = False
    reason = "Model performance meets required thresholds."

    if is_classification:
        f1 = lower_metrics.get("f1")
        auc = lower_metrics.get("auc")
        acc = lower_metrics.get("accuracy")

        # Very rough, classroom-style thresholds
        if f1 is not None and f1 < 0.70:
            verdict = "fail"
            needs_refinement = True
            reason = f"F1 score is below 0.70 (current value: {f1:.3f})."
        if auc is not None and auc < 0.70:
            verdict = "fail"
            needs_refinement = True
            reason = f"AUC is below 0.70 (current value: {auc:.3f})."
        if acc is not None and acc < 0.75:
            verdict = "fail"
            needs_refinement = True
            reason = f"Accuracy appears modest (current value: {acc:.3f})."

    elif is_regression:
        r2 = lower_metrics.get("r2")
        mape = lower_metrics.get("mape")
        rmse = lower_metrics.get("rmse")
        mae = lower_metrics.get("mae")

        if r2 is not None and r2 < 0.80:
            verdict = "fail"
            needs_refinement = True
            reason = f"R2 is below 0.80 (current value: {r2:.3f})."
        if mape is not None and mape > 0.15:
            verdict = "fail"
            needs_refinement = True
            reason = f"MAPE is above 0.15 (current value: {mape:.3f})."
        if rmse is not None and mae is not None and rmse > 2 * mae:
            # Example of using multiple metrics qualitatively
            verdict = "fail"
            needs_refinement = True
            reason = "RMSE is much larger than MAE, which may indicate large outliers."

    # --------------------------------------------
    # 3. Prevent infinite loop (if already refined)
    # --------------------------------------------
    if state.get("needs_refinement") is True:
        needs_refinement = False
        verdict = "pass"
        reason = "Second evaluation — refinement limit reached. Proceeding to final report."

    # -------------------------
    # 4. Build markdown prompt
    # -------------------------
    metrics_for_prompt = _json.dumps(metrics, indent=2)

    role_prompt = f"""
You are the Model Evaluation specialist for the Mini-Analyze project.

Here are the model's metrics as a JSON object:
{metrics_for_prompt}

You have already applied simple threshold rules and arrived at this internal verdict:
- verdict: {verdict}
- needs_refinement: {str(needs_refinement).lower()}
- reason: {reason}

Your task is to write a *qualitative* evaluation for a graduate analytics student.

CRITICAL RULES:
- Do **not** invent new numeric performance values. If you mention a metric value, it must appear in the JSON above.
- Prefer qualitative language like "strong", "moderate", or "weak" performance over quoting many numbers.
- If the metrics dictionary includes keys related to class distribution, confusion matrices, or feature importances,
  discuss imbalance, typical errors (false positives / false negatives), and which features seem most influential.
- Point out practical risks (e.g., class imbalance, small sample size, overfitting risk, extrapolation risk).
- Give 3–5 specific next steps the student could take in the Mini-Analyze app
  (for example: collect more positive cases, adjust the class_weight parameter, try a different model, tune
  hyperparameters, or improve data preparation).

Write your answer in markdown with the following headings:

### Overall Model Performance
### Business Interpretation
### Risks & Limitations
### Recommendation

After the markdown, append a fenced JSON verdict block **using exactly this format**:

```json
{{
  "verdict": "{verdict}",
  "needs_refinement": {str(needs_refinement).lower()},
  "reason": "{reason}"
}}
```
Only output markdown followed by the JSON block.
""".strip()
    # -------------------------
    # 5. Generate evaluation text (LLM)
    # -------------------------
    ai_message = _call_llm(role_prompt, state, stage_override=STAGE_MODEL_EVALUATION)
    evaluation_text = ai_message.content or ""

    # -------------------------
    # 6. Routing
    # -------------------------
    next_stage = STAGE_DATA_PREPARATION if needs_refinement else STAGE_FINAL_REPORT

    # -------------------------
    # 7. Update global state
    # -------------------------
    updates = {
        "eval_summary": evaluation_text,
        "needs_refinement": needs_refinement,
        "model_evaluation_verdict": verdict,
        "messages": state["messages"] + [ai_message],
    }
    return _update_state(state, ai_message, next_stage=next_stage, **updates)


def final_report_agent(state: GraphState) -> GraphState:
    """
    Assemble a stakeholder-friendly markdown report referencing every stage.

    This upgraded version is explicitly aware of:
      - user_context.task_type (classification / regression / clustering)
      - user_context.target
      - model_outputs (best model, primary metric, modeling summary)
      - eval_summary (AI evaluation of the model or error explanation)
    """

    # ----- 1. Extract structured hints from the state -----
    user_ctx = state.get("user_context") or {}
    if not isinstance(user_ctx, dict):
        user_ctx = {}

    task_type = (user_ctx.get("task_type") or "classification").lower()
    target = user_ctx.get("target") or "the target variable"

    model_outputs = state.get("model_outputs") or {}
    if not isinstance(model_outputs, dict):
        model_outputs = {}

    eval_summary = state.get("eval_summary") or ""

    best_model_name = (
        model_outputs.get("best_model_name")
        or model_outputs.get("model_name")
        or model_outputs.get("estimator_name")
    )
    primary_metric_name = (
        model_outputs.get("primary_metric_name")
        or model_outputs.get("metric_label")
        or model_outputs.get("metric_name")
        or "primary metric"
    )
    primary_metric_value = model_outputs.get("primary_metric_value")
    modeling_result_summary = model_outputs.get("modeling_result_summary") or ""

    # ----- 2. Role prompt for the final report -----
    role_prompt = (
        "You are the Final Report specialist for the Mini-Analyze project. "
        "Combine business context, EDA notes, data preparation, modeling decisions, and evaluation guidance "
        "into a markdown report for business readers.\n\n"
        "Use the following headings EXACTLY and in this order:\n"
        "### Business Understanding\n"
        "### Data Insights & Visualization Plan\n"
        "### Preparation Blueprint\n"
        "### Modeling Strategy\n"
        "### Evaluation & Risks\n"
        "### Recommended Next Steps\n\n"
        "Requirements:\n"
        f"- Treat the task type as **{task_type}** and the target as **{target}** whenever they appear in the context.\n"
        "- When writing the **Modeling Strategy** section, explicitly reference:\n"
        "  - the chosen best model (if provided in model_outputs),\n"
        "  - the main evaluation metric name and value (e.g., Accuracy = 0.8820),\n"
        "  - and any short modeling summary included in the context.\n"
        "- Do NOT claim that you used models or metrics that are not present in the context (for example, do not mention "
        "linear regression if the chosen model is a Random Forest classifier).\n"
        "- When writing the **Evaluation & Risks** section, draw heavily on the evaluation summary: discuss strengths, "
        "limitations, class imbalance, confusion-matrix patterns (common false positives / false negatives), "
        "and feature-importance insights *if they appear in the evaluation or modeling summaries*.\n"
        "- In **Recommended Next Steps**, give 3–5 concrete, practical actions grounded in the actual modeling "
        "result and dataset size (e.g., hyperparameter tuning, feature engineering, collecting more data, "
        "trying alternative models such as Random Forest or regularized regression).\n"
        "- Each section should be 2–4 sentences (or short bullet points) and must stay consistent with the context. "
        "If some artifact is missing (e.g., no EDA or no model), clearly say that the step was not completed yet "
        "instead of inventing details.\n"
    )

    # ----- 3. Build a compact synthetic modeling context -----
    modeling_context_lines: list[str] = []
    if best_model_name:
        modeling_context_lines.append(f"- Best model: {best_model_name}")
    if primary_metric_name and primary_metric_value is not None:
        modeling_context_lines.append(
            f"- Main metric: {primary_metric_name} = {primary_metric_value}"
        )
    if modeling_result_summary:
        modeling_context_lines.append(
            f"- Modeling result summary: {_truncate_text(str(modeling_result_summary), 800)}"
        )
    if eval_summary:
        modeling_context_lines.append(
            f"- Evaluation summary from previous agent: {_truncate_text(str(eval_summary), 800)}"
        )

    if modeling_context_lines:
        # Overwrite eval_summary in a copied state so that the context block
        # always contains a concise modeling recap.
        state = dict(state)
        state["eval_summary"] = "\n".join(modeling_context_lines)

    # ----- 4. Call the LLM -----
    ai_message = _call_llm(
        role_prompt,
        state,
        stage_override=STAGE_FINAL_REPORT,
    )

    updates = {
        "needs_refinement": False,
        "final_report": (ai_message.content or "").strip(),
    }
    return _update_state(
        state,
        ai_message,
        next_stage=STAGE_FINAL_REPORT,
        **updates,
    )


def explain_modeling_error_with_llm(
    error_text: str,
    model_name: str,
    data_summary: Optional[str] = None,
) -> str:
    """
    Use the same OpenAI backend to translate low-level scikit-learn error
    messages into a student-friendly explanation plus next-step guidance.

    This is intentionally lightweight and does not depend on the graph state,
    so that the Streamlit modeling page can call it directly.
    """
    # System role: you are a tutor explaining ML errors for this project
    system_prompt = (
        f"{PROJECT_CONTEXT}\n"
        "You are a friendly machine learning tutor helping a USC graduate "
        "student understand scikit-learn modeling error messages inside the "
        "Mini Analyze app.\n"
        "Explain what went wrong in plain English and suggest concrete next "
        "steps the student can take in the app (especially on the Data "
        "Preparation and Modeling pages)."
    )

    # Human message with the raw error and minimal context
    user_prompt = (
        "You are given an error message raised by a scikit-learn model.\n\n"
        f"- Selected model: {model_name}\n"
        f"- Data summary: {data_summary or 'not provided'}\n\n"
        "Full error message:\n"
        "```text\n"
        f"{error_text}\n"
        "```\n\n"
        "Task:\n"
        "1. In 2–3 sentences, explain in plain English what most likely went wrong.\n"
        "2. Then, in a short bullet list, give 2–4 practical next steps the "
        "student can take **inside this Mini Analyze app** "
        "(for example: 'Go to the Data Preparation page and drop rows with "
        "missing values in feature columns').\n\n"
        "Keep the answer concise. Do not repeat the raw error text verbatim."
    )

    conversation: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    try:
        llm = _build_llm(temperature=0.2)
        response = llm.invoke(conversation)
        return response.content.strip()
    except Exception:
        # Fallback when the LLM is not available (e.g., missing API key)
        return (
            "The underlying scikit-learn model raised an error while training. "
            "Common causes include missing values, incompatible target/feature "
            "types, or using a regression model for a categorical target (or "
            "vice versa).\n\n"
            "Please double-check the target column, feature columns, and the "
            "cleaning steps on the Data Preparation page, then try running the "
            "model again."
        )


def summarize_model_performance_with_llm(
    model_name: str,
    problem_type: str,
    primary_metric_name: str,
    primary_metric_value: float | str,
    dataset_name: str | None = None,
    extra_context: str | None = None,
) -> str:
    """
    Use the OpenAI chat backend to generate a structured, student-friendly
    evaluation of a trained model's performance.

    This is intentionally lightweight and does not depend on the graph state,
    so that the Streamlit modeling page can call it directly.

    Args:
        model_name: Name of the algorithm (e.g., "Random Forest", "Logistic Regression").
        problem_type: One of {"classification", "regression", "clustering"} when known.
        primary_metric_name: Name of the main evaluation metric (e.g., "Accuracy", "R²", "Silhouette Score").
        primary_metric_value: Numerical value of the main metric (or string if already formatted).
        dataset_name: Optional short name for the dataset (for context in the explanation).
        extra_context: Optional additional information, such as
            - number of rows / features,
            - class imbalance notes,
            - whether features were one-hot encoded,
            - anything else that might help the explanation.

    Returns:
        A markdown-formatted string summarizing:
          1) overall performance,
          2) strengths,
          3) limitations/risks,
          4) recommended next steps.
    """
    # Fallbacks and normalization
    dataset_label = dataset_name or "the dataset"
    problem_label = problem_type or "unknown-type"

    try:
        metric_value_float = float(primary_metric_value)
        metric_value_str = f"{metric_value_float:.4f}"
    except Exception:
        metric_value_str = str(primary_metric_value)

    context_snippet = extra_context or ""
    if context_snippet:
        context_snippet = context_snippet.strip()
        if len(context_snippet) > 600:
            context_snippet = context_snippet[:600] + "... [truncated]"

    system_prompt = (
        f"{PROJECT_CONTEXT}\n"
        "You are an analytics mentor for USC ISE-547 students. "
        "Your job is to interpret model performance metrics in a practical, "
        "non-judgmental way. The student has trained a classical ML model on a real dataset.\n\n"
        "Write in short, clear paragraphs, avoiding heavy math notation. "
        "Assume the reader has taken an intro ML class but is still learning.\n\n"
        "Always structure your answer with the following headings (markdown):\n"
        "### Performance Summary\n"
        "### Strengths\n"
        "### Limitations and Risks\n"
        "### Recommended Next Steps\n"
    )

    user_prompt = (
        "Here is the context of the trained model:\n"
        f"- Dataset: {dataset_label}\n"
        f"- Problem type: {problem_label}\n"
        f"- Model: {model_name}\n"
        f"- Primary metric: {primary_metric_name} = {metric_value_str}\n"
    )

    if context_snippet:
        user_prompt += f"- Extra context: {context_snippet}\n"

    user_prompt += (
        "\nUsing this information, please:\n"
        "1. Briefly describe what the metric value means for this type of problem.\n"
        "2. Highlight where this model is likely doing well.\n"
        "3. Point out realistic limitations, including overfitting risks or data issues.\n"
        "4. Suggest 3–5 concrete, practical next steps (e.g., try a different model, "
        "adjust class imbalance, engineer features, tune hyperparameters), tailored to "
        "this specific situation.\n"
        "Avoid copying the bullet list above; instead, write cohesive paragraphs under each heading."
    )

    llm = _build_llm()  # reuse the same helper used by other agents
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    try:
        ai_message = llm.invoke(messages)
        content = ai_message.content.strip() if ai_message and ai_message.content else ""
    except Exception as err:  # pragma: no cover - defensive fallback
        content = (
            "### Performance Summary\n"
            f"The {model_name} model achieved {primary_metric_name} = {metric_value_str}. "
            "Due to an internal error, a detailed AI-generated analysis is not available.\n\n"
            "### Strengths\n"
            "- The model successfully trained and produced a valid evaluation metric.\n\n"
            "### Limitations and Risks\n"
            "- Automatic interpretation of the metrics failed due to a backend error "
            f"({err}).\n\n"
            "### Recommended Next Steps\n"
            "- Manually inspect the metrics and, if needed, try an alternative model or "
            "different preprocessing choices.\n"
        )

    return content

from typing import Literal
from .state import MiniAnalyzeState
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from langgraph.graph import END
from . import prompts
import json
import pandas as pd

'''
Workflow:
START → BusinessUnderstanding → DataUnderstanding → DataPreparation → Modeling → Evaluation → ReportGeneration
'''

_llm = None

def get_llm():
    """Lazy-load LLM to avoid initialization errors before env vars are loaded"""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model="gpt-5")
    return _llm


'''
1. Business Understanding
- Read dataset from CSV file
- Read business objective from user input
- Read data card from user input
- Define the business objective
'''

def business_understanding(state: MiniAnalyzeState) -> Command[Literal["data_understanding"]]:
    """Use LLM to understand the business objective and data"""
    # For now, we skip this step and go directly to data understanding
    # The objective and data_card are already in the state
    return Command(
        update={"next_node": "data_understanding"},
        goto="data_understanding"
    )


'''
2. Data Understanding

'''
def safe_head_markdown(df: pd.DataFrame, n: int = 5) -> str:
    # convert df.head() to something compact & string-safe
    # We DON'T send huge CSV.
    return df.head(n).to_string(index=False)


def data_understanding(state: MiniAnalyzeState) -> Command[Literal["data_preparation"]]:
    df = state["df"]

    # Build runtime prompt with real metadata
    prompt_text = prompts.data_understanding_prompt.format(
        objective=state["objective"],
        data_card=state["data_card"],
        shape_rows=df.shape[0],
        shape_cols=df.shape[1],
        dtypes_block=df.dtypes.to_string(),
        head_block=safe_head_markdown(df)
    )

    # Call model
    raw_response = get_llm().invoke([HumanMessage(content=prompt_text)])
    # raw_response.content should be the JSON string we asked for
    parsed = json.loads(raw_response.content)

    # Update the state in a structured way
    state["data_understanding"] = {
        "report_markdown": parsed.get("report_markdown", ""),
        "quality_flags": parsed.get("quality_flags", {}),
        "code": parsed.get("code", "")
    }

    # Let downstream node know we’re ready for preparation
    return Command(
        update={
            "data_understanding": state["data_understanding"],
            "next_node": "data_preparation"
        },
        goto="data_preparation"
    )

'''
3. Data Preparation
- Clean/transform data: handle missingness, encode categorical variables, feature engineering, splitting train/test, etc.
'''

def data_preparation(state: MiniAnalyzeState) -> Command[Literal["modeling"]]:
    df = state["df"]

    # Pull quality flags from previous step so prep can act intelligently
    data_under = state.get("data_understanding", {})
    quality_flags = data_under.get("quality_flags", {})

    prompt_text = prompts.data_preparation_prompt.format(
        objective=state["objective"],
        data_card=state["data_card"],
        quality_flags=json.dumps(quality_flags, indent=2),
        shape_rows=df.shape[0],
        shape_cols=df.shape[1],
        dtypes_block=df.dtypes.to_string(),
        head_block=safe_head_markdown(df)
    )

    raw_response = get_llm().invoke([HumanMessage(content=prompt_text)])
    parsed = json.loads(raw_response.content)

    state["data_preparation"] = {
        "cleaning_plan": parsed.get("cleaning_plan", ""),
        "transformed_df_code": parsed.get("transformed_df_code", ""),
        "notes": parsed.get("notes", "")
    }

    return Command(
        update={
            "data_preparation": state["data_preparation"],
            "next_node": "modeling"
        },
        goto="modeling"
    )

''' 
4. Modeling
- Choose modeling approach (e.g., regression/classification)fitting the business question, train model(s) on prepared data.
- The modeling plan
- Training code
- Evaluation code (to be run after training)
- Candidate models
'''

def modeling(state: MiniAnalyzeState) -> Command[Literal["evaluation"]]:
    df = state["df"]

    # We'll reference preparation output to inform modeling
    data_prep = state.get("data_preparation", {})
    cleaning_plan = data_prep.get("cleaning_plan", "")
    prep_notes = data_prep.get("notes", "")

    prompt_text = prompts.modeling_prompt.format(
        objective=state["objective"],
        data_card=state["data_card"],
        cleaning_plan=cleaning_plan,
        prep_notes=prep_notes,
    )

    raw_response = get_llm().invoke([HumanMessage(content=prompt_text)])
    parsed = json.loads(raw_response.content)

    state["modeling"] = {
        "modeling_goal": parsed.get("modeling_goal", ""),
        "candidate_models": parsed.get("candidate_models", []),
        "train_code": parsed.get("train_code", ""),
        "eval_code": parsed.get("eval_code", "")
    }

    return Command(
        update={
            "modeling": state["modeling"],
            "next_node": "evaluation"
        },
        goto="evaluation"
    )


'''
5. Evaluation
- Evaluate model(s) on test / hold-out: compute metrics, maybe compare models, check assumptions.
'''

def evaluation(state: MiniAnalyzeState) -> Command[Literal["report_generation"]]:
    modeling_block = state.get("modeling", {})

    candidate_models = modeling_block.get("candidate_models", [])
    prompt_text = prompts.evaluation_prompt.format(
        objective=state["objective"],
        modeling_goal=modeling_block.get("modeling_goal", ""),
        candidate_models=json.dumps(candidate_models, indent=2) if candidate_models else "[]",
        train_code=modeling_block.get("train_code", ""),
        eval_code=modeling_block.get("eval_code", "")
    )

    raw_response = get_llm().invoke([HumanMessage(content=prompt_text)])
    parsed = json.loads(raw_response.content)

    state["evaluation"] = {
        "metrics_summary": parsed.get("metrics_summary", ""),
        "eval_plots_code": parsed.get("eval_plots_code", "")
    }

    return Command(
        update={
            "evaluation": state["evaluation"],
            "next_node": "report_generation"
        },
        goto="report_generation"
    )


'''
6. Report Generation
- Generate final report: summary of business question, data understanding, method, results, actionable insights and every steps in the workflow. Output in a python notebook.
- Executive narrative
- Bullet summary of data issues + cleaning
- Modeling approach + results
- Reusable code references (profiling code, prep code, train code, eval code)
'''

def report_generation(state: MiniAnalyzeState) -> Command:
    du = state.get("data_understanding", {})
    dp = state.get("data_preparation", {})
    mdl = state.get("modeling", {})
    ev = state.get("evaluation", {})

    prompt_text = prompts.report_generation_prompt.format(
        objective=state["objective"],
        data_card=state["data_card"],

        data_understanding_report=du.get("report_markdown", ""),
        quality_flags=json.dumps(du.get("quality_flags", {}), indent=2),

        cleaning_plan=dp.get("cleaning_plan", ""),
        prep_notes=dp.get("notes", ""),
        prep_code=dp.get("transformed_df_code", ""),

        modeling_goal=mdl.get("modeling_goal", ""),
        candidate_models=json.dumps(mdl.get("candidate_models", []), indent=2),
        train_code=mdl.get("train_code", ""),

        metrics_summary=ev.get("metrics_summary", ""),
        eval_plots_code=ev.get("eval_plots_code", "")
    )

    raw_response = get_llm().invoke([HumanMessage(content=prompt_text)])
    # Here raw_response.content is already markdown (not JSON)
    final_markdown = raw_response.content

    state["final_report"] = {
        "notebook_markdown": final_markdown
    }

    return Command(
        update={
            "final_report": state["final_report"],
            "next_node": "END"
        },
        goto=END
    )

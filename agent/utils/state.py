from typing import TypedDict, Literal, Optional, Dict, Any
import pandas as pd


class DataUnderstandingBlock(TypedDict, total=False):
    report_markdown: str          # human summary
    quality_flags: Dict[str, Any] # structured issues
    code: str                     # profiling / EDA code

class DataPreparationBlock(TypedDict, total=False):
    cleaning_plan: str            # markdown "what we will do"
    transformed_df_code: str      # code to apply cleaning
    notes: str                    # any assumptions / warnings

class ModelingBlock(TypedDict, total=False):
    modeling_goal: str           # markdown: what we're predicting / why
    candidate_models: list[str]  # e.g. ["RandomForestRegressor", "XGBoostRegressor"]
    train_code: str              # full runnable code for training
    eval_code: str               # code that computes metrics / plots

class EvaluationBlock(TypedDict, total=False):
    metrics_summary: str         # markdown summary of results and interpretation
    eval_plots_code: str         # matplotlib code for plotting residuals, ROC, etc.

class ReportBlock(TypedDict, total=False):
    notebook_markdown: str       # final assembled markdown report (EDA -> Prep -> Model -> Eval)

class MiniAnalyzeState(TypedDict, total=False):
    # Inputs
    # Business Understanding
    df: pd.DataFrame
    objective: str
    data_card: str

    data_understanding: DataUnderstandingBlock
    data_preparation: DataPreparationBlock
    modeling: ModelingBlock
    evaluation: EvaluationBlock
    final_report: ReportBlock

    next_node: Optional[Literal[
        "business_understanding",
        "data_understanding",
        "data_preparation",
        "modeling",
        "evaluation",
        "report_generation",
        "END"
    ]]

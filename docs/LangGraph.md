# LangGraph for MiniAnalyze

1. Define the stages (based on CRISP-DM style).
2. Map each stage to an “agent/node” in a LangGraph.
3. Give you an example LangGraph graph definition (Python-style) showing nodes, edges, and conditional routing depending on objective (classification vs clustering vs forecasting, etc.).
## Stages

### 1. BusinessUnderstandingNode

**Input from user:**

- `dataset` (the actual dataframe or a handle to it)
    
- `business_objective` (ex: “predict churn in 30 days”, “segment users”)
    
- `data_card` (column-by-column human description: semantic meaning, units, sensitive?, etc.)
    

**Responsibilities:**

- Classify the task type:
    
    - classification
        
    - regression
        
    - forecasting
        
    - clustering / descriptive
        
    - anomaly_detection
        
    - prescriptive
        
- Store objective + context for later evaluation (“what does ‘good’ mean?”)
    

**Output fields added to state:**

- `objective_type`
    
- `business_context` (human-readable framing of the problem)
    
- Pass through `dataset` and `data_card` to next node
    

---

### 2. DataUnderstandingNode (BIG upgrade)

**Responsibilities now:**

- Basic profiling:
    
    - schema (column names, types)
        
    - missingness %
        
    - cardinality of categoricals
        
    - numeric distribution summaries (mean, std, min, max, skew)
        
    - outlier / data quality flags
        
- Visual / EDA branch if the task is descriptive (ex: clustering / segmentation / “I just want insights”):
    
    - univariate plots (each column vs frequency/value)
        
    - bivariate checks (target vs features OR feature vs feature if no target)
        
    - correlations or group comparisons
        
- Recommend missing value handling strategy (drop vs impute vs fill with domain value)
    
- Recommend feature engineering steps
    

**Output fields added to state:**

- `data_profile` (all summaries + warnings)
    
- `eda_insights` (only populated for descriptive use cases like clustering / “explore this dataset”)
    
- `prep_advice` (concrete next steps to clean/encode/impute/transform)
    

This node does **not** actually apply cleaning. It only thinks and advises.

---

### 3. DataPreparationNode

**Responsibilities:**

- Turn `prep_advice` into action.
    
- Produce cleaned / encoded / split data ready for modeling.
    

(We are still keeping this node logically, because the next node needs the prepared data to actually train. Even if you didn’t restate it just now, it’s still part of the pipeline after profiling.)

**Output fields added to state:**

- `prepared_data_handle`
    
- `prep_log` (what we actually did: imputed age with median, one-hot encoded gender, etc.)
    

---

### 4. ModelingNode

**Responsibilities:**

- Train or fit based on `objective_type`
    
    - classification/regression/forecasting/anomaly_detection → supervised/forecast models
        
    - clustering/descriptive → segmentation / pattern mining
        
- Store metrics or structural findings (clusters, anomalies, feature importances)
    

**Output fields added to state:**

- `model_outputs` (models tried, best model, metrics, cluster definitions, etc.)
    

---

### 5. EvaluationNode

**Responsibilities:**

- Translate technical performance to business meaning using `business_objective`
    
- Say “is this acceptable?” vs “we need to improve features”
    
- Set `needs_refinement`
    

**Output fields added to state:**

- `eval_summary`
    
- `needs_refinement`
    

Loop:

- If `needs_refinement` = True → go back to DataPreparationNode (feature engineering cycle)
    
- Else → go to StopNode
    

Note: DeploymentPlanningNode is now optional. We can fold deployment thinking into StopNode since you want StopNode to output full summary/plan/code.

---

### 6. StopNode (FINAL DELIVERABLE)

**Responsibilities:**

- Produce:
    
    - Executive summary (business → data → model → evaluation)
        
    - Action plan / deployment notes
        
    - AND: the code “recipe” to reproduce all steps so far
        
        - EDA code (profiling, plots)
            
        - Prep code (cleaning/imputing/encoding)
            
        - Modeling code (fit + eval)
            
- This is now “the artifact” you hand the stakeholder.
    

**Output fields:**

- `final_report`
    
- `final_code_bundle`  
    (like a big generated notebook script or modular functions)
    

Then graph ends.

---

## Updated LangGraph design (code sketch)

Here’s how that looks in LangGraph-style Python.

```python
from typing import TypedDict, Literal, Any, Dict, List
from langgraph.graph import StateGraph, END


# -----------------
# State definition
# -----------------

class PipelineState(TypedDict, total=False):
    # User input
    dataset: Any                      # e.g. pandas.DataFrame reference
    business_objective: str           # "predict churn in 30 days"
    data_card: Dict[str, str]         # {"age": "customer age in years", ...}

    # Business understanding
    objective_type: Literal[
        "classification",
        "regression",
        "forecasting",
        "clustering",
        "anomaly_detection",
        "prescriptive"
    ]
    business_context: str

    # Data understanding / EDA
    data_profile: Dict[str, Any]
    eda_insights: List[str]
    prep_advice: List[str]

    # Preparation
    prepared_data_handle: Any
    prep_log: List[str]

    # Modeling
    model_outputs: Dict[str, Any]

    # Evaluation
    eval_summary: str
    needs_refinement: bool

    # Final
    final_report: str
    final_code_bundle: str


# -----------------
# Nodes
# -----------------

def BusinessUnderstandingNode(state: PipelineState) -> PipelineState:
    """
    Decide task type and document business context.
    """
    objective_text = state["business_objective"].lower()

    if "segment" in objective_text or "cluster" in objective_text:
        objective = "clustering"
    elif "anomaly" in objective_text or "fraud" in objective_text or "outlier" in objective_text:
        objective = "anomaly_detection"
    elif "forecast" in objective_text or "predict next" in objective_text or "time series" in objective_text:
        objective = "forecasting"
    elif "optimize" in objective_text or "recommend action" in objective_text or "policy" in objective_text:
        objective = "prescriptive"
    elif "price" in objective_text or "how much" in objective_text:
        objective = "regression"
    else:
        objective = "classification"

    state["objective_type"] = objective
    state["business_context"] = (
        "Business goal: "
        + state["business_objective"]
        + f"\nInterpreted as task type: {objective}."
        + "\nDomain meanings per data_card: "
        + str(state["data_card"])
    )
    return state


def DataUnderstandingNode(state: PipelineState) -> PipelineState:
    """
    Profile data + generate EDA insights + recommend prep.
    """
    df = state["dataset"]
    task = state["objective_type"]

    # --- schema / missingness / distributions ---
    # (Pseudo summaries; real code would compute these from df)
    data_profile = {
        "schema": {col: "float" for col in ["age", "income", "churn_flag"]},
        "missing_pct": {"age": 0.01, "income": 0.12, "churn_flag": 0.00},
        "distribution_notes": {
            "age": "roughly normal, slight right tail",
            "income": "right-skewed, long tail high earners"
        },
        "quality_flags": [
            "income has 12% missing -> must impute or mark 'unknown_income'",
            "extreme outliers in income above 500k"
        ]
    }

    # --- EDA for descriptive / clustering tasks ---
    eda_insights: List[str] = []
    if task == "clustering":
        eda_insights.append("Customers appear to group into 4 spend/engagement tiers.")
        eda_insights.append("High spenders also have high support usage -> possible 'VIP but high cost' segment.")
    elif task in ["classification", "regression"]:
        eda_insights.append("Target seems correlated with income and tenure.")
        eda_insights.append("Strong class imbalance: churn_flag=1 is only ~20%. Consider rebalancing.")
    elif task == "forecasting":
        eda_insights.append("Strong weekly seasonality, mild upward trend.")
    elif task == "anomaly_detection":
        eda_insights.append("Small cluster of records with impossible values -> likely fraud/noise.")

    # --- Preparation advice based on what we just saw ---
    prep_advice = [
        "Impute income using median per segment.",
        "One-hot encode categorical columns (e.g., region, plan_type).",
        "Scale skewed numeric features using log transform.",
    ]
    if task == "classification":
        prep_advice.append("Handle class imbalance with SMOTE or class weights.")
    if task == "forecasting":
        prep_advice.append("Create lag features, rolling means, and train/val split by time.")
    if task == "clustering":
        prep_advice.append("Standardize all numeric features before clustering.")
    if task == "anomaly_detection":
        prep_advice.append("Use robust scaler so distance-based anomaly methods aren't dominated by outliers.")

    state["data_profile"] = data_profile
    state["eda_insights"] = eda_insights
    state["prep_advice"] = prep_advice
    return state


def DataPreparationNode(state: PipelineState) -> PipelineState:
    """
    Apply the prep_advice to produce clean/model-ready data.
    """
    # Pseudo-log of what we did:
    prep_log = [
        "Filled missing income with median by customer segment.",
        "Applied log1p transform to income.",
        "One-hot encoded plan_type.",
        "Standardized numeric features.",
        "Split train/test (80/20) with stratification on churn_flag."
    ]
    state["prep_log"] = prep_log
    state["prepared_data_handle"] = "df_prepared_ref"
    return state


def ModelingNode(state: PipelineState) -> PipelineState:
    """
    Train/fit based on objective_type.
    """
    task = state["objective_type"]

    if task == "classification":
        model_desc = "GradientBoostedClassifier(best) vs LogisticBaseline."
        metrics = {"f1": 0.79, "auc": 0.91, "precision_at_top10pct": 0.42}
    elif task == "regression":
        model_desc = "GradientBoostedRegressor(best) vs LinearRegression."
        metrics = {"rmse": 2.4, "r2": 0.87}
    elif task == "forecasting":
        model_desc = "LSTM forecaster with lag+rolling features."
        metrics = {"mape": 0.12}
    elif task == "clustering":
        model_desc = "KMeans(k=4) chosen; clusters differ on spend and support usage."
        metrics = {"silhouette": 0.62}
    elif task == "anomaly_detection":
        model_desc = "IsolationForest flagged top 1% as anomalies."
        metrics = {"anomaly_count": 37}
    elif task == "prescriptive":
        model_desc = "Policy network recommending next-best-offer per customer state."
        metrics = {"expected_reward_gain": 0.15}
    else:
        model_desc = "Unknown"
        metrics = {}

    state["model_outputs"] = {
        "model_desc": model_desc,
        "metrics": metrics
    }
    return state


def EvaluationNode(state: PipelineState) -> PipelineState:
    """
    Check if result is good enough for the stated business objective.
    """
    task = state["objective_type"]
    obj = state["business_objective"]
    m = state["model_outputs"]["metrics"]

    if task == "classification":
        acceptable = (m.get("f1", 0) >= 0.75)
        summary = (
            f"For objective '{obj}': F1={m.get('f1')}, AUC={m.get('auc')}.\n"
            "Model can identify high-risk customers early for retention outreach."
        )
    elif task == "clustering":
        acceptable = (m.get("silhouette", 0) >= 0.5)
        summary = (
            f"For objective '{obj}': Silhouette={m.get('silhouette')}.\n"
            "We found 4 distinct segments with meaningful spend/engagement patterns."
        )
    elif task == "forecasting":
        acceptable = (m.get("mape", 1) <= 0.15)
        summary = (
            f"For objective '{obj}': MAPE={m.get('mape')}.\n"
            "Forecast is accurate enough for short-term planning."
        )
    elif task == "regression":
        acceptable = (m.get("r2", 0) >= 0.8)
        summary = (
            f"For objective '{obj}': R²={m.get('r2')}, RMSE={m.get('rmse')}.\n"
            "Good enough to estimate price/amount for decision support."
        )
    elif task == "anomaly_detection":
        acceptable = True  # manual review driven
        summary = (
            f"For objective '{obj}': {m.get('anomaly_count')} anomalies flagged.\n"
            "Use these for fraud/QA review workflows."
        )
    elif task == "prescriptive":
        acceptable = (m.get("expected_reward_gain", 0) >= 0.1)
        summary = (
            f"For objective '{obj}': expected_reward_gain={m.get('expected_reward_gain')}.\n"
            "Policy looks profitable enough to consider limited rollout."
        )
    else:
        acceptable = False
        summary = "No evaluation rule defined."

    state["eval_summary"] = summary
    state["needs_refinement"] = (not acceptable)
    return state


def StopNode(state: PipelineState) -> PipelineState:
    """
    Final deliverable:
    - Business summary
    - Data understanding + EDA takeaways
    - Prep steps
    - Modeling results
    - Evaluation meaning
    - Deployment / next step
    - Reproducible code bundle (pseudo-notebook)
    """

    # High-level deployment / usage guidance
    if state["objective_type"] in ["classification", "regression", "forecasting", "anomaly_detection"]:
        deployment_plan = (
            "Next step: productionize as batch job + dashboard. "
            "Add monitoring for drift, missing data spikes, and metric drops."
        )
    elif state["objective_type"] == "clustering":
        deployment_plan = (
            "Next step: publish segment labels and segment profiles to marketing/CRM. "
            "Use them for targeting, personalization, and ROI tracking."
        )
    elif state["objective_type"] == "prescriptive":
        deployment_plan = (
            "Next step: expose policy as a decision API for human review. "
            "Log chosen actions and outcomes for continuous improvement."
        )
    else:
        deployment_plan = "Next step: (not defined)."

    # Code bundle: this is the “recipe notebook”
    # (In reality you'd generate code from earlier steps; here we assemble a draft.)
    code_lines = [
        "# --- 1. Load data & context ---",
        "import pandas as pd",
        "df = load_your_data()",  # placeholder
        f"business_objective = {repr(state['business_objective'])}",
        f"data_card = {repr(state['data_card'])}",
        "",
        "# --- 2. Profiling / EDA ---",
        "# Schema, missingness, distributions, univariate/bivariate plots",
        "profile = profile_dataframe(df)  # you implement",
        "plot_univariate(df)              # hist / bar / box",
        "plot_bivariate(df)               # pairplot / target vs feature",
        "",
        "# --- 3. Data Prep ---",
        "# Apply imputations, encodings, scaling, feature engineering",
        "# Example:",
        "df_prep = prepare_data(df, steps=[",
        "    'impute_missing',",
        "    'encode_categoricals',",
        "    'scale_numeric',",
        "    'handle_class_imbalance_if_needed',",
        "    'create_time_lags_if_forecasting'",
        "])",
        "",
        "# --- 4. Modeling ---",
        "model, metrics = train_model(df_prep, task=objective_type)",
        "print(metrics)",
        "",
        "# --- 5. Evaluation ---",
        "evaluate_business(metrics, business_objective)",
        "",
        "# --- 6. Deployment Plan ---",
        "# e.g. batch scoring job, dashboard, segment handoff, or decision API",
    ]
    code_bundle = "\n".join(code_lines)

    # Final narrative report for stakeholders
    final_report = (
        "===== BUSINESS CONTEXT =====\n"
        + state["business_context"] + "\n\n"
        "===== DATA UNDERSTANDING / EDA =====\n"
        + f"Profile: {state['data_profile']}\n"
        + f"Insights: {state['eda_insights']}\n\n"
        "===== PREPARATION PLAN =====\n"
        + f"Advice before prep: {state['prep_advice']}\n"
        + f"Applied prep steps: {state.get('prep_log', [])}\n\n"
        "===== MODELING & RESULTS =====\n"
        + f"{state.get('model_outputs', {})}\n\n"
        "===== EVALUATION =====\n"
        + state.get("eval_summary", "") + "\n\n"
        "===== DEPLOYMENT / NEXT STEP =====\n"
        + deployment_plan + "\n"
    )

    state["final_report"] = final_report
    state["final_code_bundle"] = code_bundle
    return state


# -----------------
# Conditional routing
# -----------------

def eval_router(state: PipelineState) -> str:
    # If model isn't good enough, loop back to DataPreparationNode, else finalize.
    return "refine" if state["needs_refinement"] else "finalize"


# -----------------
# Build the graph
# -----------------

def build_graph():
    graph = StateGraph(PipelineState)

    # Nodes in order
    graph.add_node("BusinessUnderstanding", BusinessUnderstandingNode)
    graph.add_node("DataUnderstanding", DataUnderstandingNode)
    graph.add_node("DataPreparation", DataPreparationNode)
    graph.add_node("Modeling", ModelingNode)
    graph.add_node("Evaluation", EvaluationNode)
    graph.add_node("Stop", StopNode)

    # Edges
    graph.add_edge("BusinessUnderstanding", "DataUnderstanding")
    graph.add_edge("DataUnderstanding", "DataPreparation")
    graph.add_edge("DataPreparation", "Modeling")
    graph.add_edge("Modeling", "Evaluation")

    # Conditional branch after Evaluation
    graph.add_conditional_edges(
        "Evaluation",
        eval_router,
        {
            "refine": "DataPreparation",  # loop for feature engineering / better prep
            "finalize": "Stop"
        },
    )

    # Entry / Exit
    graph.set_entry_point("BusinessUnderstanding")
    graph.set_finish_point("Stop")

    return graph
```

---

### Quick recap of what changed based on your instructions

- **Input expectations set in BusinessUnderstandingNode:**  
    User must give dataset + business objective + data card.
    
- **DataUnderstandingNode is now both profiling + “EDA advisor”:**  
    It not only describes the data and visual patterns, but also recommends how to clean it next.
    
- **StopNode is now the final deliverable:**  
    It returns:
    
    - narrative summary for stakeholders,
        
    - deployment next steps,
        
    - AND a reproducible code template that documents the whole pipeline (profiling → prep → model → eval).
        

This is now a pretty realistic backbone for an “AI data scientist agent” in LangGraph.
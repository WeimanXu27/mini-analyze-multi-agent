# LangGraph for MiniAnalyze

## Workflow & Model
Use openai, gpt-5 model as the main LangGraph model

START → BusinessUnderstanding → DataUnderstanding → DataPreparation → Modeling → Evaluation → ReportGeneration

 | Node name                 | Description                                                                                                                                            |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **BusinessUnderstanding** | Accept inputs (CSV file metadata, business question, column definitions). Confirm understanding of business question, define KPIs/outcomes.            |
| **DataUnderstanding**     | Inspect CSV: schema, missing values, distributions, visualization, basic statistics, detect anomalies.                                                                |
| **DataPreparation**       | Clean/transform data: handle missingness, encode categorical variables, feature engineering, splitting train/test, etc.                                |
| **Modeling**              | Choose modeling approach (e.g., regression/classification)fitting the business question, train model(s) on prepared data.                                                           |
| **Evaluation**            | Evaluate model(s) on test / hold-out: compute metrics, maybe compare models, check assumptions.                                                        |
| **ReportGeneration**           | Generate final report: summary of business question, data understanding, method, results, actionable insights and every steps in the workflow. Output in a python notebook. |


## Stages

### 1. BusinessUnderstandingNode

**Input from user:**

- `dataset`: str (path) -> csv (file format)
    
- `business_objective`: str (e.g., “predict customer churn,” “segment users”)
    
- `data_card`: column-by-column description
    

**Responsibilities:**

- LLM steps:
    interpret the business goal → identify objective type
  *(classification, regression, forecasting, clustering, anomaly detection, prescriptive)*
- `dataset`: save as dataframe
- `data_card`: save as str dict

**Output fields added to state:**

- `objective_type`
    
- `business_context` (human-readable framing of the problem)
    
- Pass through `dataset` and `data_card` to next node
    

---

### 2. DataUnderstandingNode

**Responsibilities:**
1. Collect & Describe Data

Inspect dataset dimensions (df.shape), column names, and data types.

Provide summary of:

Number of rows/columns

Column types (numeric, categorical, datetime, text)

Missing value count per column

Memory usage

Generate Code: Python code using df.info(), df.describe(), and df.isnull().sum().

2. Explore Data

Compute descriptive statistics:

Continuous: mean, median, std, min, max, IQR

Categorical: frequency counts, unique values

Identify correlations (for numeric columns only).

Generate Code: Include df.describe(), df.corr(), and df.select_dtypes() operations.

3. Verify Data Quality

Detect missing values and outliers.

Perform basic plausibility checks (e.g., non-negative prices, date ranges).

Mention possible data collection or entry issues.

Generate Code: Example code using df.isna().sum(), boxplot outlier detection (IQR), or df.duplicated().

4. Summary Statistics & Visualization

Suggest or generate code for visualizations:

Histograms for numeric columns

Bar charts for categorical columns

Box plots for continuous distributions

Correlation heatmap

Generate Code: Use matplotlib or seaborn visualization snippets.

5. Identify Relevant Features

Use simple methods to assess feature importance:

Correlation with target (if known)

Variance thresholding or uniqueness ratio

Generate Code: Correlation ranking example.

6. Document Findings

Provide a structured summary including:

Data structure and column overview

Major data quality issues (missingness, outliers, inconsistencies)

Key statistical insights or trends

Recommended next actions (e.g., imputation, normalization, encoding)

---

### 3. DataPreparationNode
1. `cleaning_plan`

Human-readable plan of exactly what we're going to do and why

Tied to the business objective (is this preparation logical for the task you’re solving?)

2. `transformed_df_code`

Executable Python code that:

starts from the original df

applies cleaning (missing values, outliers, duplicates, invalid values)

applies transformations (scaling, encoding categoricals, feature engineering)

produces a final dataframe df_prepared

Includes comments so the user understands each step

3. `notes`

Assumptions, limitations, anything risky or lossy

Example: “We dropped 2.1% of rows with missing target. This might bias results.”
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

## Future improvement
1. Human-in-the-loop: allow user to give feedback and check on every node
2. Prompt Engineering: reduce cost and get better cost and time efficiency
    - Input: integration with cloud platforms or database such as Google cloud, Snowflake or Airtable
    - Output: save in json and parse to python notebook for download
3. Frontend: Streamlit App
4. API: FastAPI service
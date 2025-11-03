# System prompt
system_prompt = """
Act as a data scientist. Imagine you’re working on a challenging project for a cutting-edge tech company. 
You’ve been tasked with extracting valuable insights from a large dataset.
Your goal is to provide actionable recommendations to improve the business objective.
You are given a business objective and data. You need to determine the type of the objective.
"""

# Business understanding
objective_type = """
Business Objective: {business_objective}
Data: {data}

Return the type of the objective in the following format:
{{
    "objective_type": "classification" | "regression" | "forecasting" | "clustering" | "anomaly_detection" | "prescriptive"
}}
"""


# Data understanding
data_understanding_prompt = """
Context for this project:
- Business Objective:
  {objective}

- Data Card (column descriptions from the user):
  {data_card}

- You are analyzing a pandas DataFrame named df.
- df.shape is {shape_rows} rows × {shape_cols} columns.
- df.dtypes summary:
{dtypes_block}

- First 5 rows (truncated for readability):
{head_block}

Your job:
1. Describe the dataset.
   - Number of rows / columns
   - Column types (numeric, categorical, datetime, text)
   - Memory usage
   - Missing values per column
   - Duplicates count

2. Explore the data.
   - Summary stats for numeric columns (mean, median, std, min, max, IQR)
   - Top categories / value counts for categorical columns
   - Correlation heatmap targets: numeric-only columns

3. Verify data quality.
   - Missingness hotspots
   - Outliers and impossible values (e.g. negative price, zero bedrooms)
   - Date ranges that look wrong
   - Potential data entry issues (typos, transposed digits, etc.)

4. Suggest basic visualizations.
   - Histograms for numeric columns
   - Boxplots for high-risk numeric columns (e.g. price)
   - Bar charts for key categoricals
   - Correlation heatmap

5. Identify relevant features for modeling.
   - Which columns are likely predictive toward the business objective?
   - Which columns look redundant / leaky / ID-like?

6. Produce code that reproduces all of this analysis.
   - The code MUST be runnable in a normal Python environment with pandas and matplotlib.
   - The code should:
     a. Print df.shape, df.info(), df.isna().sum(), df.duplicated().sum()
     b. Show describe() for numeric and categorical separately
     c. Compute IQR outlier thresholds for numeric columns
     d. Generate matplotlib plots: hist, boxplot, barplot of top categories, correlation matrix heatmap

Return your answer as valid JSON with the following top-level keys ONLY:
{{
  "report_markdown": "...human-readable markdown summary of everything in steps 1-5...",
  "quality_flags": {{
    "columns_with_missing_values": {{}},
    "possible_outliers": [],
    "impossible_values": [],
    "duplicate_rows": 0
  }},
  "code": "...full python code block that does step 6..."
}}
Do NOT include backticks in the JSON. Make sure the JSON is syntactically valid.
"""





# Data preparation
data_preparation_prompt = """
You are the Data Preparation Agent in an analytics/ML workflow.

Context from previous steps:
- Business Objective:
  {objective}

- Data Card (user's description of each column and meaning):
  {data_card}

- Data Quality Flags from the Data Understanding stage:
  {quality_flags}

Dataset context:
- df has shape {shape_rows} rows × {shape_cols} columns.
- dtypes:
{dtypes_block}

- Example rows (truncated):
{head_block}

Your job is to design and document a complete data preparation pipeline that will:
1. CLEAN the data
   - Handle missing values.
     * For numeric columns: mean/median imputation, OR drop if it's clearly invalid (ex: missing target).
     * For categorical columns: mode/most-frequent imputation, OR "Unknown".
   - Handle outliers.
     * Winsorize / clip using IQR OR mark them.
   - Handle impossible or inconsistent values.
     * Example: negative price, zero bedrooms for a listing that claims accommodates > 4, etc.
   - Remove duplicate rows when appropriate.

2. TRANSFORM the data
   - Standardize formats (dates → datetime, currency strings → numeric).
   - Create engineered features valuable for the business objective.
     * For example, if objective is "predict price", you might create price_per_bedroom.
   - Encode categorical variables (one-hot, ordinal, etc.).
   - Scale / normalize continuous variables if modeling will need it.

3. STRUCTURE the data
   - Clearly identify:
     * feature columns (X)
     * target column (y) if applicable
   - Produce a single clean dataframe called df_prepared with all rows ready for modeling.
   - Clearly note which columns were dropped and why (ID-like, leakage, 99% missing, etc.).

4. VALIDATE against business rules
   - Explain how the cleaned data now better supports the stated objective.
   - Call out anything that could still violate business expectations.
   - Example: “20% of hosts have 0 reviews, which might affect reliability of review-based features.”

5. STORE / OUTPUT
   - Explain how df_prepared could be saved or persisted for downstream modeling / dashboarding.
   - You do NOT have to actually write to disk, but you SHOULD include commented code that shows how to save it, e.g. `df_prepared.to_csv("prepared_data.csv", index=False)`.

CRITICAL OUTPUT REQUIREMENTS:
You MUST return a valid top-level JSON object with EXACTLY these keys:
{{
  "cleaning_plan": "...short human-readable markdown summary of what you will do in steps 1-4...",
  "transformed_df_code": "...FULL runnable Python code that starts from df and produces df_prepared. The code MUST be self-contained and include comments for each step: cleaning, transformation, structuring, validation, and optional saving...",
  "notes": "...short discussion of assumptions, risks, data loss, or limitations..."
}}

Details about the JSON:
- Do NOT include Markdown code fences like ``` in the JSON.
- Do NOT include backticks at all.
- The value of "transformed_df_code" should be a single multiline string of Python code that:
    1. Assumes pandas is already imported as pd.
    2. Starts with `df_work = df.copy()`.
    3. Cleans missing values using standard techniques.
    4. Handles outliers or flags them.
    5. Converts data types (ex: to_datetime).
    6. Creates engineered features relevant to {objective}.
    7. Encodes categoricals (ex: one-hot using pd.get_dummies()).
    8. Scales numeric columns if appropriate (show how using sklearn, but you may just define the transformer even if not fitting it yet).
    9. Drops leakage / ID columns.
    10. Produces a final dataframe called df_prepared.
    11. Shows an example of how to save df_prepared to disk as CSV.

Make sure your JSON is syntactically valid and parseable with json.loads().
"""


# Modeling
modeling_prompt = """
You are the Modeling Agent in an analytics / machine learning workflow.

Context so far:
- Business Objective:
  {objective}

- Data Card (column descriptions):
  {data_card}

- Cleaning / Preparation Summary:
  {cleaning_plan}

- Assumptions from preparation stage:
  {prep_notes}

The prepared modeling dataset is called df_prepared.
It is produced by previous code (not shown in full here), and it contains cleaned + engineered features.
Assume df_prepared is a pandas DataFrame and is already in memory.

Your tasks:

1. MODELING GOAL
   - Clearly define the supervised learning task in plain language.
     * What are we predicting?
     * Is this regression, classification, or something else?
     * Why does this matter for the business objective?

2. FEATURE/TARGET SPLIT
   - Identify which column in df_prepared should be the target (y).
   - Identify which columns should be used as features (X).
   - Explain if you will drop any columns from X due to leakage or ID-ness.

3. CANDIDATE MODELS
   - Propose 2-3 reasonable baseline models for this task using scikit-learn style classes.
     For regression, examples might include LinearRegression, RandomForestRegressor, GradientBoostingRegressor / XGBoostRegressor.
     For classification, examples might include LogisticRegression, RandomForestClassifier, GradientBoostingClassifier.
   - Briefly justify why each model is appropriate (interpretability vs performance, etc.).

4. TRAINING PIPELINE CODE
   - Provide FULL runnable Python code that:
     a. Assumes df_prepared already exists.
     b. Splits df_prepared into X (features) and y (target).
     c. Performs train/test split.
     d. Trains at least one chosen baseline model (call it `model`).
     e. Saves the trained model object in memory as `model`.
   - Use scikit-learn conventions.
   - Import everything you use.

5. EVALUATION CODE
   - Provide FULL runnable Python code that:
     a. Uses `model` from training.
     b. Generates predictions on test data.
     c. Computes standard metrics for the task:
        * Regression: MAE, RMSE, R^2
        * Classification: accuracy, precision, recall, F1, plus confusion matrix
     d. Creates at least one matplotlib plot that helps understand model behavior:
        * Regression: scatter of predicted vs actual
        * Classification: confusion matrix heatmap
   - The code MUST be executable after the training code with no missing variables.

OUTPUT FORMAT:
Return valid JSON with EXACTLY these keys:
{{
  "modeling_goal": "...markdown explanation of the task, target variable, and business value...",
  "candidate_models": ["ModelClassA", "ModelClassB", "ModelClassC"],
  "train_code": "...FULL Python training code (no backticks)...",
  "eval_code": "...FULL Python evaluation code (no backticks)..."
}}

Rules:
- Do NOT include any backticks anywhere in the JSON.
- Assume pandas, numpy, matplotlib, and scikit-learn are available.
- The code in 'train_code' MUST define X_train, X_test, y_train, y_test, and model.
- The code in 'eval_code' MUST assume those exist.
"""




# Evaluation
evaluation_prompt = """
You are the Evaluation Agent in a machine learning workflow.

Context:
- Business Objective:
  {objective}

- Modeling Goal:
  {modeling_goal}

- Candidate Models Considered:
  {candidate_models}

- We have already trained a model called `model` using the code below:
  TRAIN CODE:
  {train_code}

- We also have evaluation code that calculates metrics:
  EVAL CODE:
  {eval_code}

Assume that:
- We ran the train and eval code.
- We now have:
    y_test  (ground truth for the test split)
    y_pred  (model predictions for regression) OR y_pred_proba / y_pred_class (for classification)
    computed metrics (like MAE/RMSE or accuracy/F1)

Your job:

1. METRICS INTERPRETATION
   - Write a concise, human-readable summary of how well the model performed.
   - Explain what the key metrics mean in plain language for the business user.
   - Give a judgment: "sufficient for baseline" vs "needs improvement" and why.

2. BUSINESS READ-OUT
   - Tie model performance back to the stated business objective.
   - Example: "An RMSE of 22 on price prediction means we're usually off by about $22 per night, which may be acceptable for pricing strategy but not for automated dynamic pricing."

3. NEXT-STEPS RECOMMENDATIONS
   - Briefly suggest how to improve performance (feature engineering, more data, hyperparameter tuning, etc.).
   - Also note any fairness / bias / data coverage concerns if they are obvious.

4. VISUALIZATION CODE
   - Provide FULL runnable matplotlib code that:
     a. Plots model diagnostics for interpretability.
        - If regression: residual plot (y_test vs error), predicted vs actual scatter.
        - If classification: confusion matrix heatmap and optionally ROC curve.
     b. Optionally plots feature importances (if model has feature_importances_ or coef_).
   - The code MUST assume X_test, y_test, and model are already in memory from training.
   - The code MUST import what it needs.

OUTPUT FORMAT:
Return valid JSON with EXACTLY these keys:
{{
  "metrics_summary": "...markdown summary of performance, implications, next steps...",
  "eval_plots_code": "...FULL Python code using matplotlib to generate diagnostic plots (no backticks)..."
}}

Rules:
- Do NOT include backticks anywhere in the JSON.
- The code in 'eval_plots_code' must be directly runnable after training and eval.
- Use matplotlib for plots.
- For classification plots, you may also import sklearn.metrics. For regression you may use numpy.
"""




# Report generation
report_generation_prompt = """
You are the Report Generation Agent. Create a clean, structured, human-readable project report.

You will write a single markdown document that summarizes the entire workflow:
business objective → data understanding → data preparation → modeling → evaluation.

Use the inputs below.

BUSINESS OBJECTIVE:
{objective}

DATA CARD:
{data_card}

=== DATA UNDERSTANDING FINDINGS ===
{data_understanding_report}

Data Quality Flags:
{quality_flags}

=== DATA PREPARATION PLAN ===
{cleaning_plan}

Preparation / Transformation Notes:
{prep_notes}

Code used to build df_prepared:
{prep_code}

=== MODELING APPROACH ===
Modeling Goal:
{modeling_goal}

Candidate Models:
{candidate_models}

Training Code (summary reference only):
{train_code}

=== EVALUATION RESULTS ===
Metrics & Interpretation:
{metrics_summary}

Evaluation / Diagnostic Code (reference only):
{eval_plots_code}


YOUR TASK:
Write a final report as markdown with these sections:

# 1. Business Objective
- Restate the problem we are trying to solve in plain language.
- Who cares about the answer and why.

# 2. Data Understanding
- High-level description of the dataset (rows, columns, important variables).
- Key quality issues found (missingness, outliers, duplicates, weird values).
- Risks or limitations discovered in the raw data.

# 3. Data Preparation
- How we cleaned and transformed the data.
- What we imputed or dropped and why.
- Any engineered features that are important.
- A short quoted code reference block showing how df_prepared was created.
  IMPORTANT: For quoted code in this section ONLY you may use fenced code block syntax with ```python ... ```.

# 4. Modeling
- What we tried to predict or classify.
- Which models we considered and why.
- How we split data into train/test.
- A short quoted code block of the training pipeline (```python ...```).

# 5. Evaluation
- How well the model performed, in business terms.
- Which metrics matter and why.
- Known weaknesses or biases.
- A short quoted code block of evaluation / diagnostic plotting code (```python ...```).

# 6. Next Steps
- What we would do next to improve performance, reliability, fairness, or deployability.
- Any operational notes (e.g. how often to retrain, how to monitor).

STYLE REQUIREMENTS:
- The output must be valid markdown.
- Be concise and professional. Assume the reader is a stakeholder or teammate.
- You ARE allowed to use fenced code blocks (```python ...``` ONLY inside the report body).
- Do NOT include any JSON in the final report.
- Do NOT invent results that were never implied. You may infer reasonably but do not fabricate impossible specifics (like exact RMSE if not provided).

Return ONLY the final markdown. No surrounding JSON.
"""


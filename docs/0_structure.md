# Structure

We'll split responsibilities cleanly across three layers.

* React (frontend)
* FastAPI (backend API surface + session/state)
* LangGraph (agentic reasoning + step planning)

## A. React Frontend

Main jobs:

* Let the user upload the CSV, provide the business goal, and optionally enrich with a quick “data card” (column notes) before kickoff.
* Visualize the LangGraph loop (Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Final Report) with clear status and the ability to revisit Data Preparation when refinement is requested.
* Render structured outputs from each LangGraph phase (objective type, business context, data profile, prep advice, model metrics, evaluation commentary).
* Capture user decisions at every handoff: accept the recommendation, tweak parameters, or request a refinement loop.
* Surface tooling artifacts (plots, tables, clusters) alongside the agent narrative so the user can validate the evidence.
* Trigger “Export final report” once the Evaluation step is satisfied and the Final Report bundle is ready.

Key React views/components:

1. **SessionSetup**

   * CSV upload + business objective entry
   * Optional text area or CSV to capture a light “data card”
   * On submit → call FastAPI `/session/init` and persist `session_id`
   * Shows the agent’s initial objective classification and context summary
2. **LoopAwareStepper**

   * Renders the LangGraph phases with badges (in-progress / done / needs-refinement)
   * For each phase, shows:

     * Structured payloads (`objective_type`, `data_profile`, `prep_log`, `model_outputs`, `eval_summary`)
     * Visual artifacts (plots, tables) streamed as base64 PNGs
     * Agent rationale and the suggested next action
     * Controls: [Accept Step] [Adjust Parameters] [Request Refinement] — a refinement sends the user back to Data Preparation with prefilled context
3. **ParameterDrawer**

   * Slide-in panel for changing step parameters (target column, feature filters, model settings)
   * Persists user overrides and replays them on the next `/run_step` call
4. **ReportView**

   * Displays the final narrative + recommended plan generated during the Final Report phase
   * Provides download options (Markdown, zipped artifacts)

React keeps the active `session_id` and a lightweight `agent_state` cache (current phase, last recommendation, refinement flag) so every interaction stays in sync with the backend loop.


## B. FastAPI Backend

FastAPI is the coordination hub between the React client, deterministic Python tooling, and the LangGraph agent.

Main jobs:

1. Manage per-session state: uploaded data, derived artifacts, LangGraph outputs, and the current loop phase.
2. Run deterministic utilities (profiling, feature engineering, model training) and persist their structured results.
3. Call LangGraph with the latest context so it can generate narratives, recommendations, and refinement guidance.
4. Expose an HTTP contract that mirrors the LangGraph lifecycle and makes every phase (and loop-back) explicit to the frontend.
5. Assemble the Final Report bundle (Markdown + artifacts + reproducible code stub).

Primary endpoints:

#### 1. `POST /session/init`

Multipart request payload:

```json
{
  "business_goal": "Understand which customers are likely to churn and why",
  "data_card": "Column notes…",
  "dataset": "<CSV file>"
}
```

FastAPI will:

* Load the CSV into memory, register a `session_id`, and cache the raw `DataFrame`.
* Run fast schema diagnostics (columns, dtypes, missingness, unique counts, target candidates).
* Ship business_goal + data_card + schema snapshot to LangGraph’s **Business Understanding** entry point.

LangGraph responds with `objective_type`, `business_context`, and the recommended next phase. FastAPI persists those in `session_state` and returns:

```json
{
  "session_id": "abc123",
  "schema_summary": {...},
  "objective_type": "classification",
  "business_context": "...",
  "agent_next_step": {
    "phase": "DataUnderstanding",
    "rationale": "We need to quantify churn relationships before modeling."
  }
}
```

#### 2. `POST /session/{session_id}/run_phase`

This unified endpoint advances one LangGraph phase at a time (BusinessUnderstanding, DataUnderstanding, DataPreparation, Modeling, Evaluation, FinalReport) and supports refinement loops by accepting overrides.

Request body:

```json
{
  "phase": "DataPreparation",
  "parameters": {
    "target_col": "churn",
    "imputation_strategy": "median"
  },
  "refinement_reason": "High leakage flagged during evaluation"
}
```

FastAPI workflow:

* Rehydrate session artifacts so deterministic tools can run with the latest context.
* Execute the Python tooling mapped to the requested phase (profiling for DataUnderstanding, feature engineering for DataPreparation, model training for Modeling, etc.).
* Package the raw outputs alongside user-specified parameters and feed them to the corresponding LangGraph node.
* Receive structured agent outputs (e.g., `data_profile`, `prep_advice`, `model_outputs`, `eval_summary`, `needs_refinement`) plus the recommended next phase.
* Update `session_state` with the tooling artifacts, LangGraph narrative, and refinement flag.

Response shape:

```json
{
  "phase": "DataPreparation",
  "tool_outputs": {
    "prep_log": "...",
    "prepared_data_handle": "s3://..."
  },
  "agent_summary": {
    "prep_advice": [...],
    "next_step": {
      "phase": "Modeling",
      "rationale": "Prepared features are ready for supervised training."
    },
    "needs_refinement": false
  },
  "visuals": [
    {"label": "Missingness heatmap", "image_b64": "..."}
  ]
}
```

If `needs_refinement` is true, the frontend can call the same endpoint with `phase="DataPreparation"` again, optionally passing adjusted parameters. FastAPI keeps a `refinement_history` so LangGraph can cite prior attempts.

#### 3. `GET /session/{session_id}/state`

Lightweight polling endpoint for React to refresh without re-running phases. Returns the cached agent state (`current_phase`, last narratives, stored plots, refinement history, report readiness flag).

#### 4. `POST /session/{session_id}/final_report`

Invoked once the Evaluation phase reports `needs_refinement == false`. FastAPI:

* Gathers accumulated artifacts (schema summary, EDA findings, prep log, model metrics, evaluation commentary).
* Calls LangGraph’s **Final Report** node with the full context.
* Receives `final_report`, `recommended_actions`, and a `final_code_bundle` handle.
* Builds the downloadable payload (Markdown doc + zipped plots + code starter).

Response:

```json
{
  "final_report": "...",
  "recommended_actions": [...],
  "artifacts": [
    {"filename": "churn_vs_contract.png", "image_b64": "..."}
  ],
  "code_bundle": {"filename": "mini_analyze_notebook.ipynb", "blob_b64": "..."}
}
```

React then toggles the “Download Report” call-to-action.


## C. LangGraph Agent

LangGraph is **not** the whole server. It is a sub-module called by FastAPI. [(More details)](LangGraph.md)

### 🔁 Loop Logic

```
BusinessUnderstanding → DataUnderstanding → DataPreparation → Modeling → Evaluation
      ↳ if needs_refinement == True → go back to DataPreparation
      ↳ else → Stop (Final Report)
```

### **1. Business Understanding**

**Input:**

* Dataset (CSV or DataFrame)
* Business objective (e.g., “predict customer churn,” “segment users”)
* Data card (column-by-column description)

**Process:**

* Interpret the business goal → identify objective type
  *(classification, regression, forecasting, clustering, anomaly detection, prescriptive)*
* Document business context and success criteria.

**Output:**

* `objective_type`
* `business_context`

### **2. Data Understanding**

**Input:** Dataset + data card

**Process:**

* Inspect schema, data types, and missingness.
* Compute basic statistics (mean, std, min, max, unique counts).
* Flag quality issues (missing > 20%, outliers, skewed features).
* If **descriptive** task → perform exploratory analysis:

  * Univariate plots (histograms, boxplots)
  * Bivariate plots (correlation, target vs features)
  * Detect relationships and key insights.
* Recommend data-preparation actions (imputation, encoding, scaling, balancing, etc.).

**Output:**

* `data_profile` (schema, missingness, distributions)
* `eda_insights` (key patterns, correlations)
* `prep_advice` (list of recommended cleaning/encoding steps)


### **3. Data Preparation**

**Input:** Data + `prep_advice`

**Process:**

* Apply imputations (mean/median/fill).
* Encode categorical variables (one-hot or label encoding).
* Scale numeric features.
* Engineer features (lags, aggregates, text embeddings, etc.).
* Split train/test or time-based validation.

**Output:**

* `prepared_data_handle` (clean dataset)
* `prep_log` (record of transformations)


### **4. Modeling**

**Input:** Prepared data + objective type

**Process:**

* Select model type based on objective:

  * Classification → Random Forest, XGBoost
  * Regression → Linear, GBM
  * Forecasting → ARIMA, LSTM
  * Clustering → K-Means, DBSCAN
  * Anomaly detection → Isolation Forest
* Train and evaluate candidate models.
* Store metrics and best model description.

**Output:**

* `model_outputs` (model summary + metrics)

### **5. Evaluation**

**Input:** Model metrics + business objective

**Process:**

* Interpret results in business terms.
* Check thresholds (F1 > 0.75, R² > 0.8, MAPE < 0.15, etc.).
* If performance unacceptable → loop back to **Data Preparation** for refinement.

**Output:**

* `eval_summary` (business interpretation)
* `needs_refinement` (True/False)


### **6. Stop / Final Report**

**Input:** All prior results

**Process:**

* Assemble complete summary:

  * Business context
  * Data understanding & EDA
  * Preparation steps
  * Model results
  * Evaluation interpretation
  * Recommended deployment plan
* Generate reproducible **code bundle** (data → model → evaluation).

**Output:**

* `final_report` (narrative summary)
* `final_code_bundle` (Python notebook or script template)
---
title: AI Data Scientist Agent
emoji: 📊
sdk: streamlit
app_file: app.py
pinned: false
license: mit
sdk_version: 1.49.1
---


---



# 🤖 AI Data Scientist Agent

Mini Analyze is an end-to-end Streamlit workspace that guides non-technical users through exploratory data analysis, feature preparation, classical ML modeling, and automated reporting—augmented by a dataset-aware LangChain agent you can chat with at every step.

---

## ✨ Key Features
- **Guided workflow:** Five Streamlit pages walk through schema review, visualization, preparation, modeling, and reporting.
- **Self-service cleaning:** Apply de-duplication, missing value handling, renaming, one-hot encoding, and column drops with live previews.
- **Model experimentation:** Train Linear/Logistic Regression, Random Forest, SVM, or run K-means with auto-encoded features and metric summaries.
- **PDF report generation:** Export dataset stats, best model metrics, and correlation heatmaps with ReportLab.
- **Embedded AI assistant:** Sidebar chatbot (LangChain + OpenAI GPT-5) answers dataset-specific questions grounded in the uploaded data.

---

## 🧱 Architecture Overview
- `Home.py` – Landing page, file uploader, navigation shortcuts, and session bootstrap.
- `pages/01_📂_Upload_and_Schema.py` – Dataset metrics, editable data card metadata, and preview.
- `pages/02_📊_Data_Visualization.py` – Numeric and categorical profiling, correlation, optional VIF analysis, and agent summary stub.
- `pages/03_Data_preparation.py` – Cleaning/encoding/drop-column tools backed by `utils.py`.
- `pages/04_🤖_Modeling_and_Evaluation.py` – Target selection, algorithm choice, execution via scikit-learn helpers, and result caching.
- `pages/05_📑_Report.py` – PDF export using session artifacts captured across the workflow.
- `chatbot.py` – LangChain `ChatOpenAI` powered sidebar assistant (requires `OPENAI_API_KEY`).
- `utils.py` – Shared helpers for data profiling, feature engineering, and modeling routines.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+ (3.11 recommended)
- An OpenAI API key with access to the GPT-5 model
- Optional: `statsmodels` to enable VIF calculations (install with `pip install statsmodels`)

### Installation
```bash
cd /.../mini-analyze
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment variables
Create a `.env` file at the project root with:
```
OPENAI_API_KEY=sk-...
```

---

## ▶️ Run the Streamlit App
```bash
streamlit run streamlit_app/Home.py
```

Streamlit will open a browser tab. Upload a CSV to unlock navigation links and chatbot insights. A sample dataset lives in `data/airbnb_df.csv` if you want to explore quickly.

---

## 🧭 Usage Flow
- **Step 1 · Upload & Schema:** Review dataset shape, edit the auto-generated data card, and confirm column semantics.
- **Step 2 · Visualization:** Inspect descriptive stats, histograms/boxplots, categorical summaries, correlations, and (optionally) VIF scores.
- **Step 3 · Preparation:** Apply cleaning rules, feature encodings, and column drops. Download the prepared dataset at any time.
- **Step 4 · Modeling:** Select a target (if supervised), pick an algorithm, and review ranked model metrics and supporting artifacts.
- **Step 5 · Report:** Export a polished PDF that captures dataset overview, descriptive statistics, best model summary, and correlation heatmaps.
- **Chatbot (sidebar):** Ask follow-up questions; the agent references the current dataset, data card, and context captured in session state.

---

## 🧰 Tips & Troubleshooting
- Large CSVs: prefer <50 MB for smoother pandas/Streamlit performance.
- After structural changes, use **Reset to Original Dataset** in Data Preparation to revert to the raw upload.
- VIF warnings: install `statsmodels` and ensure numeric columns have variance; constant columns are skipped automatically.
- OpenAI errors: confirm `OPENAI_API_KEY` is loaded (restart Streamlit after updating `.env`).

---

## 📁 Project Structure
```
mini-analyze/
├── requirements.txt    # Runtime dependencies
├── streamlit_app/
│   ├── Home.py
│   ├── chatbot.py
│   ├── utils.py
│   └── pages/          # Streamlit multipage workflow
└── mini_analyze.md     # LangChain agent design notes
```

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for details.

# AGENTS.md

## Scope

- Applies to the entire repository rooted here.
- For human contributors and AI coding agents.

## Project Purpose

- Mini-Analyze is an AI data scientist that:
  - Accepts a CSV, a business question, and columns definition.
  - Runs a workflow: Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Final Report.
  - Possible human-in-the-loop and refinement loops in future, will start with a simple workflow for now.
  - Explains findings in business language and recommends next actions for user approval.

## Architecture Overview

- LangGraph agent: Reasoning, step planning, narratives, recommendations, loop control.

## Expected Repo Layout
```
mini-analyze/
├── agent # all project code lies within here
│   ├── utils # utilities for your graph
│   │   ├── __init__.py
│   │   ├── tools.py # tools for your graph
│   │   ├── nodes.py # node functions for your graph
│   │   └── state.py # state definition of your graph
│   ├── __init__.py
│   └── agent.py # code for constructing your graph
├── .env # environment variables
├── requirements.txt # package dependencies
└── langgraph.json # configuration file for LangGraph
```


## Security and Data Handling

- Do not log raw data; log schema, shapes, and sample statistics only.
- Treat CSVs as untrusted input:
  - Enforce file size/type limits; sanitize headers; safe dtype downcasts.
- Secrets
  - No secrets in code; use `.env` and `python-dotenv`/Vite envs.
- Network
  - LangGraph should not call external tools by default; computations are local.
- PII
  - Warn if columns appear to be PII; offer to exclude or hash.

## Observability

- Structured logs per phase: summarized inputs, decisions, outputs.
- Persist `refinement_history` so recommendations can cite prior attempts.
- Attach `parameters` used in each run to `prep_log` and `model_outputs`.

## Contribution Workflow

- Before changes
  - Keep changes minimal and scoped; avoid unrelated refactors.
- During changes
  - Update docs and sample payloads if endpoint shapes change.
- After changes
  - Run backend and frontend tests.
  - Validate `/session/{id}/run_phase` including one refinement pass.
- Style
  - Python: black, ruff; type hints; Pydantic models.
  - TS/React: Prettier, ESLint; function components; hooks for state/data fetching.

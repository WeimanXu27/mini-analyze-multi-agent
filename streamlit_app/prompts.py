from __future__ import annotations


_BASE_PROMPT = """
You are a professional data scientist tasked with understanding a business objective and its supporting data.

Business Objective: {business_objective}

Preview:
{df}

Data Card:
{data_card}
""".strip()

_VISUALIZATION_SUFFIX = """
Please analyze the context and recommend visualizations aligned with the business objective.

Output Format:
# Summary: 2-3 sentences summarizing the most important takeaways from the visualizations.
# Recommendations: 2-3 bullet points describing the charts that should be generated and why they matter.
""".strip()

_DATA_PREP_SUFFIX = """
Please analyze the context and design a data-preparation plan aligned with the business objective.

Output Format:
# Summary: 2-3 sentences summarizing the state of the data and preparation priorities.
# Recommendations: 2-3 bullet points describing the transformations or engineered features that should be implemented.
""".strip()


def visualization_prompt(*, business_objective: str, df: str, data_card: str) -> str:
    """Return the formatted visualization prompt for the LLM."""
    return f"{_BASE_PROMPT.format(business_objective=business_objective, df=df, data_card=data_card)}\n\n{_VISUALIZATION_SUFFIX}"


def data_preparation_prompt(*, business_objective: str, df: str, data_card: str) -> str:
    """Return the formatted data-preparation prompt for the LLM."""
    return f"{_BASE_PROMPT.format(business_objective=business_objective, df=df, data_card=data_card)}\n\n{_DATA_PREP_SUFFIX}"

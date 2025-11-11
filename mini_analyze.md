# Langchain for MiniAnalyze
[reference](https://docs.langchain.com/oss/python/langchain/supervisor)

MiniAnalyze is designed in the supervisor pattern with multi-agent architechture where a central supervisor agent coordinates specialized worker agents. This approach excels when tasks require different types of expertise. Rather than building one agent that manages tool selection across domains, you create focused specialists coordinated by a supervisor who understands the overall workflow.

## Workflow & Model
Use openai, gpt-5 model as the main Langchain model
The system will coordinate two specialists with fundamentally different responsibilities:
- A **Data Visualization agent** that helps summarize the result of exploratory data analysis and give visualization recommendation or code.
- A **Data Modeling agent** that decide which modeling method should be used and evaluation of modeling result.

We will also incorporate [human-in-the-loop review](https://docs.langchain.com/oss/python/langchain/human-in-the-loop) to allow users to approve, edit, and reject actions (such as outbound emails) as desired.

### Model
```python
model = ChatOpenAI(model="gpt-4.1")
```


### 1. Define tools (Example code)
```python
from langchain_core.tools import tool

@tool
def create_calendar_event(
    title: str,
    start_time: str,       # ISO format: "2024-01-15T14:00:00"
    end_time: str,         # ISO format: "2024-01-15T15:00:00"
    attendees: list[str],  # email addresses
    location: str = ""
) -> str:
    """Create a calendar event. Requires exact ISO datetime format."""
    # Stub: In practice, this would call Google Calendar API, Outlook API, etc.
    return f"Event created: {title} from {start_time} to {end_time} with {len(attendees)} attendees"


@tool
def send_email(
    to: list[str],  # email addresses
    subject: str,
    body: str,
    cc: list[str] = []
) -> str:
    """Send an email via email API. Requires properly formatted addresses."""
    # Stub: In practice, this would call SendGrid, Gmail API, etc.
    return f"Email sent to {', '.join(to)} - Subject: {subject}"


@tool
def get_available_time_slots(
    attendees: list[str],
    date: str,  # ISO format: "2024-01-15"
    duration_minutes: int
) -> list[str]:
    """Check calendar availability for given attendees on a specific date."""
    # Stub: In practice, this would query calendar APIs
    return ["09:00", "14:00", "16:00"]
```

### 2. Create specialized sub-agents
Next, we’ll create specialized sub-agents that handle each domain.
### Data Visualization agent
The Data Visualization agent understand the data, capable of explaining the visualization. It handles data visualization, explanation of statistical analysis on each column and recommendation of visualization on univariate and bivariate analysis.

```python
# Data Visualization Agent
viz_agent = create_agent(
    model=model,
    tools=[exploratory_summary, recommend_visualizations, generate_visualization_code],
    name="data_visualization_agent",
    system_prompt="You are a data visualization expert. You understand the dataset and provide statistical summaries, visualization recommendations, and code."
)
```
#### Input Fields:
* Dataframe: `st.session_state['dataset']`, should only take first five row
* Data card: `st.session_state['data_card]`
* Statistical analysis: `st.session_state["scipy_stats"]`
* Correlatin analysis: `st.session_state["correlation_matrix"]`
* VIF analysis: `st.session_state["vif_df"]`

#### OutputFields:
* Summary of Visualization report: `str`
* analysis on each column: `json`
* ... not limited to this


### Data modeling agent
The data modeling agent can identify the best method of data modeling that fits the business objective the user pre-defined, evaluate the model performance and give summarization
```python
# Data Modeling Agent
model_agent = create_agent(
    model=model,
    tools=[choose_modeling_method, evaluate_model],
    name="data_modeling_agent",
    system_prompt="You are a data modeling expert. Given the cleaned data and objective you choose methods, train, evaluate and summarise."
)
```
#### Input Fields:
* Dataframe: `st.session_state['dataset']`, should only take first five row
* Data card: `st.session_state['data_card]`
* Visualization result: output result from data visualization agent

#### Output Fields: 
* Model selection: `[Linear Regressions, Logistic Regressions, Random Forest, SVM, K-means clustering]`

### Modeling Evaluation agent
```python
evaluation_agent= create_agent(
    model=model,
    tools=[choose_modeling_method, evaluate_model],
    name="data_modeling_agent",
    system_prompt="You are a data modeling expert. Given the cleaned data and objective you choose methods, train, evaluate and summarise."
)
```
#### Input Fields:
* Dataframe: `st.session_state['dataset']`, should only take first five row
* Data card: `st.session_state['data_card]`
* Model result: model key metrics and coefficient...

#### Output Fields: 
* Model Evaluation and recommendation: `str`

### 3. Wrap sub-agents as tools
Now wrap each sub-agent as a tool that the supervisor can invoke. This is the key architectural step that creates the layered system. The supervisor will see high-level tools like “schedule_event”, not low-level tools like “create_calendar_event”. (Example code)
```python
@tool
def schedule_event(request: str) -> str:
    """Schedule calendar events using natural language.

    Use this when the user wants to create, modify, or check calendar appointments.
    Handles date/time parsing, availability checking, and event creation.

    Input: Natural language scheduling request (e.g., 'meeting with design team
    next Tuesday at 2pm')
    """
    result = calendar_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text


@tool
def manage_email(request: str) -> str:
    """Send emails using natural language.

    Use this when the user wants to send notifications, reminders, or any email
    communication. Handles recipient extraction, subject generation, and email
    composition.

    Input: Natural language email request (e.g., 'send them a reminder about
    the meeting')
    """
    result = email_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text
```

### 4. Create the supervisor agent
Now create the supervisor that orchestrates the sub-agents. The supervisor only sees high-level tools and makes routing decisions at the domain level, not the individual API level.
```
SUPERVISOR_PROMPT = (
    "You are a helpful personal assistant. "
    "You can schedule calendar events and send emails. "
    "Break down user requests into appropriate tool calls and coordinate the results. "
    "When a request involves multiple actions, use multiple tools in sequence."
)

supervisor_agent = create_agent(
    model,
    tools=[schedule_event, manage_email],
    system_prompt=SUPERVISOR_PROMPT,
)
```

## Langchain - Future improvement
* Prompt Engineering: reduce cost and get better cost and time efficiency
    - Input: integration with cloud platforms or database such as Google cloud, Snowflake or Airtable
    - Output: save in json and parse to python notebook for download

## Reference
https://docs.langchain.com/oss/python/langchain/supervisor#2-create-specialized-sub-agents
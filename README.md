# Mini-Analyze

An AI data scientist agent that analyzes CSV data and generates comprehensive reports.

## Features

- 📊 **Data Understanding**: Automated EDA with quality checks
- 🧹 **Data Preparation**: Intelligent cleaning and transformation
- 🤖 **Modeling**: Automated model selection and training
- 📈 **Evaluation**: Performance metrics and visualizations
- 📝 **Report Generation**: Complete markdown report with code

## Installation

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd mini-analyze
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**:
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

Get your OpenAI API key from: https://platform.openai.com/api-keys

## Usage

### Option 1: Run with example script

```bash
python run_agent.py
```

This will use the sample data in `data/airbnb_df.csv` with a predefined objective.

### Option 2: Use in your own Python code

```python
from agent.agent import agent
from agent.utils.tools import load_data

# Load your CSV
df = load_data("path/to/your/data.csv")

# Define your business objective
objective = "Your business question here"

# Describe your columns
data_card = """
- column1: Description of column1
- column2: Description of column2
"""

# Run the agent
result = agent.invoke({
    "df": df,
    "objective": objective,
    "data_card": data_card,
})

# Access the final report
report = result["final_report"]["notebook_markdown"]
print(report)
```

### Option 3: Use with LangGraph Studio

1. Install LangGraph Studio:
```bash
pip install langgraph-studio
```

2. Run:
```bash
langgraph dev
```

This will start a local server where you can interact with your agent through a web UI.

## Workflow

The agent follows this workflow:

```
START → Business Understanding → Data Understanding → Data Preparation 
→ Modeling → Evaluation → Report Generation → END
```

Each step builds on the previous one, creating a complete analysis pipeline.

## Project Structure

```
mini-analyze/
├── agent/
│   ├── agent.py          # Graph definition
│   └── utils/
│       ├── nodes.py      # Node functions
│       ├── state.py      # State schema
│       ├── tools.py      # Utility functions
│       └── prompts.py    # LLM prompts
├── data/                 # CSV files
├── run_agent.py          # Example runner script
├── langgraph.json        # LangGraph configuration
└── requirements.txt      # Dependencies
```

## Requirements

- Python 3.9+
- OpenAI API key
- See `requirements.txt` for full dependency list

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please make sure to update tests as appropriate.

## License

[MIT](https://choosealicense.com/licenses/mit/)

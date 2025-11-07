# Mini-Analyze

An AI-powered data science assistant built with Streamlit that helps you analyze CSV data, clean datasets, train machine learning models, and generate comprehensive reports.

## Features

- 📂 **Upload & Schema**: Upload CSV files and explore dataset structure
- 🧹 **Data Preparation**: Intelligent data cleaning and transformation with AI assistance
- 📊 **Data Visualization**: Generate interactive charts and explore correlations
- 🤖 **Modeling & Evaluation**: Automated model selection, training, and performance evaluation
- 📝 **Report Generation**: Download automated PDF reports with insights and code
- 💬 **AI Chatbot**: Interactive AI assistant in the sidebar to help with dataset-specific questions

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

3. **Set up environment variables** (optional, for AI features):
```bash
# Create a .env file in the root directory
# Add your OPENAI_API_KEY (if using OpenAI models)
OPENAI_API_KEY=your_api_key_here
```

Get your OpenAI API key from: https://platform.openai.com/api-keys

## Usage

### Run the Streamlit App

1. **Navigate to the streamlit_app directory**:
```bash
cd streamlit_app
```

2. **Launch the app**:
```bash
streamlit run streamlit_app.py
```

3. **Use the app**:
   - Upload a CSV file from the home page
   - Navigate through the steps using the sidebar or cards:
     - **Step 1**: Upload & Schema - Explore your dataset structure
     - **Step 2**: Data Visualization - Generate interactive charts and correlations
     - **Step 3**: Data Preparation - Handle missing values, duplicates, and outliers
     - **Step 4**: Modeling & Evaluation - Train ML models and evaluate performance
     - **Step 5**: Report - Download automated PDF reports with insights
   - Use the AI chatbot in the sidebar (click `>>` to open) to ask dataset-specific questions

## Workflow

The application guides you through a comprehensive data science workflow:

```
1. Upload & Schema → 2. Data Visualization → 3. Data Preparation 
→ 4. Modeling & Evaluation → 5. Report Generation
```

Each step builds on the previous one, creating a complete analysis pipeline. You can navigate between steps using the sidebar or the interactive cards on the home page.

## Project Structure

```
mini-analyze/
├── streamlit_app/
│   ├── streamlit_app.py           # Main Streamlit app
│   ├── chatbot.py                 # AI chatbot implementation
│   ├── utils.py                   # Utility functions
│   ├── prompts.py                 # LLM prompts
│   └── pages/
│       ├── 01_📂_Upload_and_Schema.py      # Upload & schema page
│       ├── 02_📊_Data_Visualization.py     # Visualization page
│       ├── 03_Data_preparation.py          # Data cleaning page
│       ├── 04_🤖_Modeling_and_Evaluation.py # Modeling page
│       └── 05_📑_Report.py                 # Report generation page
├── data/                          # Sample CSV files
├── mini_analyze.md                # Project documentation
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Requirements

- Python 3.9+
- OpenAI API key (optional, for AI chatbot features)
- See `requirements.txt` for full dependency list

## Key Technologies

- **Streamlit**: Interactive web application framework
- **LangChain**: LLM integration and chatbot functionality
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning models
- **Matplotlib/Seaborn**: Data visualization
- **ReportLab**: PDF report generation

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please make sure to update tests as appropriate.

## License

[MIT](https://choosealicense.com/licenses/mit/)

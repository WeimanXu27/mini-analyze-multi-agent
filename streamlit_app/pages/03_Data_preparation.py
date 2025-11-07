'''
Feature Engineering and Data Preparation
'''

import streamlit as st
import pandas as pd
import prompts
import chatbot

from chatbot import chatbot_sidebar

st.session_state["page_name"] = "Data Preparation"

st.title("🔍 Data Preparation")

# Check if dataset exists in session_state
if "dataset" not in st.session_state:
    st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")
    st.stop()



st.subheader("🤖 Agent Summary Report")

if "dataset" in st.session_state:
    df = st.session_state["dataset"]
    data_card = st.session_state["data_card"]

    # Initialize agent report in session state if not exists
    if "agent_prep_report" not in st.session_state:
        st.session_state["agent_prep_report"] = chatbot.ds_agent(prompt=prompts.data_preparation_prompt(business_objective="predict the price of the Airbnb listings", df=df.head(5).to_string(), data_card=data_card.to_string()))

        agent_report = st.text_area(
            "Agent's analysis and recommendations will appear here:",
            value=st.session_state["agent_prep_report"],
            height=200,
            key="agent_report_text",
            help="This section will contain the AI agent's summary of the visualizations and recommendations."
        )

else:
    st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")

chatbot_sidebar()
import os
import streamlit as st
from dotenv import load_dotenv

# Try to import LLM factory
try:
    from llm_factory import create_llm
except ImportError:
    try:
        from streamlit_app.llm_factory import create_llm
    except ImportError:
        # Fallback to ChatOpenAI if factory not available
        from langchain_openai import ChatOpenAI
        def create_llm(provider=None, model_name=None, temperature=0, api_key=None):
            return ChatOpenAI(model=model_name or "gpt-4o", temperature=temperature, api_key=api_key or os.getenv("OPENAI_API_KEY"))

import utils
from ui_components import render_llm_selector_sidebar

load_dotenv()

def chatbot_sidebar():
    st.sidebar.markdown("## 🤖 Chat with AI Data Scientist!")

    if "dataset" not in st.session_state:
        st.sidebar.warning("⚠️ Please upload a dataset first.")
        return

    df = st.session_state["dataset"]
    data_card = utils.ensure_data_card(st.session_state, df)

    # Use LLM from factory (based on user selection)
    try:
        llm = create_llm(temperature=0, from_session_state=st.session_state)
    except Exception as e:
        st.sidebar.error(f"⚠️ Error creating LLM: {e}")
        return

    user_input = st.sidebar.text_area("💬 Ask me about your dataset:")
    if user_input:
        try:
            prompt = f"""
            You are a professional data scientist. Analyze the DataFrame `df` below:

            Preview:
            {df.head(5).to_string()}

            Schema:
            {data_card.to_string()}

            Now answer the user’s question in plain English, based on the full dataset—not code experiments.

            User: {user_input}
            """

            response = llm.invoke(prompt)
            st.sidebar.write("🤖:", response.content.strip())

        except Exception as e:
            st.sidebar.error(f"⚠️ Error: {e}")
    
    # Add LLM selector at the bottom of sidebar
    render_llm_selector_sidebar()

def ds_agent(prompt, session_state=None):
    """
    Data science agent that uses the selected LLM from the factory.
    
    Args:
        prompt: The prompt to send to the LLM
        session_state: Optional session state dict (e.g., st.session_state) to read LLM selection
        
    Returns:
        Response content as string
    """
    try:
        # Try to get session state from streamlit if not provided
        if session_state is None:
            try:
                import streamlit as st
                session_state = st.session_state
            except (ImportError, RuntimeError):
                # Not in Streamlit context, use defaults
                session_state = None
        
        llm = create_llm(temperature=0, from_session_state=session_state)
        response = llm.invoke(prompt)
        return response.content.strip()
    except Exception as e:
        return f"Error: {str(e)}"
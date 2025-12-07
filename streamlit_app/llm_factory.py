"""
LLM Factory for creating language model instances.

This module provides a unified interface for creating LLM instances from different
providers (OpenAI, Gemini) based on user selection stored in Streamlit session state.
"""

import os
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# Try to import Gemini, but handle gracefully if not installed
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    ChatGoogleGenerativeAI = None

# Model definitions
OPENAI_MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
]

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-3-pro",
]

DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-4o"


def get_available_providers() -> list[str]:
    """Get list of available LLM providers."""
    # Always show both providers - handle availability errors when creating LLM
    return ["openai", "gemini"]


def get_models_for_provider(provider: str) -> list[str]:
    """Get list of available models for a given provider."""
    if provider == "openai":
        return OPENAI_MODELS
    elif provider == "gemini":
        # Always return Gemini models - availability check happens when creating LLM
        return GEMINI_MODELS
    else:
        return []


def get_api_key(provider: str, from_session_state: Optional[dict] = None) -> Optional[str]:
    """
    Get API key for the specified provider.
    
    Priority:
    1. Session state (if provided)
    2. Environment variable:
       - OpenAI: OPENAI_API_KEY
       - Gemini: GOOGLE_API_KEY or GEMINI_API_KEY
    
    Args:
        provider: Provider name ("openai" or "gemini")
        from_session_state: Optional dict (e.g., st.session_state) to check for API keys
        
    Returns:
        API key string or None if not found
    """
    if from_session_state:
        key_name = f"{provider}_api_key"
        if key_name in from_session_state and from_session_state[key_name]:
            return from_session_state[key_name]
    
    # Fall back to environment variables
    if provider == "openai":
        return os.getenv("OPENAI_API_KEY")
    elif provider == "gemini":
        # Check for GOOGLE_API_KEY or GEMINI_API_KEY environment variables
        return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    
    return None


def create_llm(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0,
    from_session_state: Optional[dict] = None,
) -> BaseChatModel:
    """
    Create an LLM instance based on provider and model selection.
    
    Args:
        provider: Provider name ("openai" or "gemini"). If None, reads from session state or uses default.
        model_name: Model name (e.g., "gpt-4o", "gemini-pro"). If None, reads from session state or uses default.
        temperature: Temperature setting for the model (default: 0)
        from_session_state: Optional dict (e.g., st.session_state) to read provider/model selection
        
    Returns:
        BaseChatModel instance
        
    Raises:
        ValueError: If provider is not supported or API key is missing
        ImportError: If Gemini is requested but not installed
    """
    # Get provider from session state if not provided
    if provider is None:
        if from_session_state and "llm_provider" in from_session_state:
            provider = from_session_state["llm_provider"]
        else:
            provider = DEFAULT_PROVIDER
    
    # Get model from session state if not provided
    if model_name is None:
        if from_session_state and "llm_model" in from_session_state:
            model_name = from_session_state["llm_model"]
        else:
            model_name = DEFAULT_MODEL
    
    # Normalize provider name
    provider = provider.lower()
    
    # Get API key
    api_key = get_api_key(provider, from_session_state)
    
    # Create LLM instance based on provider
    if provider == "openai":
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable "
                "or provide it in the sidebar."
            )
        
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
        )
    
    elif provider == "gemini":
        if not GEMINI_AVAILABLE:
            raise ImportError(
                "Gemini support is not available. Please install langchain-google-genai: "
                "pip install langchain-google-genai"
            )
        
        if not api_key:
            raise ValueError(
                "Gemini API key not found. Please provide it in the sidebar."
            )
        
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=api_key,
        )
    
    else:
        raise ValueError(f"Unsupported provider: {provider}. Supported providers: {get_available_providers()}")

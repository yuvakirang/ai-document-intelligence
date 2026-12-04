import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def create_llm(
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> ChatGroq:
    """
    Create a Groq-hosted language model.
    """
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    return ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
    )
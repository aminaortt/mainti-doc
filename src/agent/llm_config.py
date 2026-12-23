import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

def get_llm():
    model_name = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    print("=== Modèle utilisé :", model_name)
    return ChatOllama(
        model=model_name,
        temperature=0.1,
        base_url=base_url,
    )
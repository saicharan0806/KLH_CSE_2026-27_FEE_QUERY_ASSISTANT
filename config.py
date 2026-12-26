import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the project (E:\Fee_Query_Assistant)
BASE_DIR = Path(__file__).resolve().parent

# Load secret variables from the .env file in the project root
load_dotenv(BASE_DIR / ".env")

# API keys and LLM settings (loaded from .env, never hardcoded here)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()

# Folder paths for data, prompts, experiments, and vector database
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
PROCESSED_DIR = DATA_DIR / "processed"
PROMPTS_DIR = BASE_DIR / "prompts"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# Languages supported by the assistant
SUPPORTED_LANGUAGES = ["English", "Telugu", "Hindi"]


if __name__ == "__main__":
    print("=== Fee Query Assistant Configuration ===")
    print(f"BASE_DIR        : {BASE_DIR} (exists: {BASE_DIR.exists()})")
    print(f"DATA_DIR        : {DATA_DIR} (exists: {DATA_DIR.exists()})")
    print(f"DOCUMENTS_DIR   : {DOCUMENTS_DIR} (exists: {DOCUMENTS_DIR.exists()})")
    print(f"PROCESSED_DIR   : {PROCESSED_DIR} (exists: {PROCESSED_DIR.exists()})")
    print(f"PROMPTS_DIR     : {PROMPTS_DIR} (exists: {PROMPTS_DIR.exists()})")
    print(f"EXPERIMENTS_DIR : {EXPERIMENTS_DIR} (exists: {EXPERIMENTS_DIR.exists()})")
    print(f"CHROMA_DB_DIR   : {CHROMA_DB_DIR} (exists: {CHROMA_DB_DIR.exists()})")
    print(f"LANGUAGES       : {SUPPORTED_LANGUAGES}")
    print(f"GEMINI_API_KEY  : {'SET' if GEMINI_API_KEY else 'NOT SET'}")

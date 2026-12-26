from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from config import GEMINI_API_KEY, GEMINI_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL


def extract_text(content) -> str:
    """Safely convert LangChain response content into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(parts).strip()
    return str(content).strip()


def generate_with_gemini(prompt: str) -> str:
    """Generate an answer using the Gemini API (primary LLM)."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in .env.")

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
    )
    response = llm.invoke(prompt)
    return extract_text(response.content)


def generate_with_ollama(prompt: str) -> str:
    """Generate an answer using a local Ollama model (fallback LLM)."""
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
    )
    response = llm.invoke(prompt)
    return extract_text(response.content)


def generate_answer(prompt: str) -> tuple[str, str]:
    """Try Gemini first; fall back to Ollama if Gemini fails."""
    try:
        answer = generate_with_gemini(prompt)
        return answer, f"Gemini ({GEMINI_MODEL})"
    except Exception as gemini_error:
        print(f"[Warning] Gemini failed: {gemini_error}")
        print(f"[Fallback] Switching to local Ollama ({OLLAMA_MODEL})...")

    try:
        answer = generate_with_ollama(prompt)
        return answer, f"Ollama ({OLLAMA_MODEL})"
    except Exception as ollama_error:
        raise RuntimeError(
            f"Both Gemini and Ollama failed.\n"
            f"Ollama error: {ollama_error}"
        ) from ollama_error


if __name__ == "__main__":
    print("=== LLM Connection Test ===")
    test_prompt = "Reply with one short sentence confirming you are ready to answer college fee questions."
    answer, provider = generate_answer(test_prompt)
    print(f"\nProvider : {provider}")
    print(f"Answer   : {answer}")

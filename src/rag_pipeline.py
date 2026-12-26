import sys

from prompts.rag_prompt import build_rag_prompt
from src.embedder import load_embedding_model
from src.llm import generate_answer
from src.retriever import retrieve_relevant_chunks
from src.vector_store import get_chroma_collection


def load_rag_resources():
    """Load the embedding model and ChromaDB collection once for reuse."""
    model = load_embedding_model()
    collection = get_chroma_collection()
    return model, collection


def answer_question(
    question: str,
    model,
    collection,
    top_k: int = 4,
    min_similarity: float = 0.20,
) -> dict:
    """Run the full RAG flow: Retrieve -> Build Prompt -> Generate Answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return {
            "question": question,
            "answer": "Please enter a valid fee-related question.",
            "provider": "None",
            "sources": [],
        }

    # 1. Retrieve the most relevant chunks from ChromaDB
    retrieved_chunks = retrieve_relevant_chunks(
        cleaned_question,
        model=model,
        collection=collection,
        top_k=top_k,
    )

    # 2. Gentle similarity guard for completely unrelated questions
    top_similarity = retrieved_chunks[0]["similarity"] if retrieved_chunks else 0.0
    if not retrieved_chunks or top_similarity < min_similarity:
        return {
            "question": cleaned_question,
            "answer": (
                "I could not find relevant information in the uploaded official "
                "college fee documents to answer your question."
            ),
            "provider": "Guardrail (No matching context)",
            "sources": [],
        }

    # 3. Build the grounded, anti-hallucination prompt
    prompt = build_rag_prompt(cleaned_question, retrieved_chunks)

    # 4. Generate answer using Gemini (primary) or Ollama (fallback)
    answer, provider = generate_answer(prompt)

    # 5. Collect clean source references for display
    sources = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "section": chunk["section"],
            "similarity": chunk["similarity"],
        }
        for chunk in retrieved_chunks
    ]

    return {
        "question": cleaned_question,
        "answer": answer,
        "provider": provider,
        "sources": sources,
    }


if __name__ == "__main__":
    # Ensure Telugu and Hindi characters print cleanly in Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== End-to-End Multilingual RAG Pipeline Test ===")
    model, collection = load_rag_resources()

    test_questions = [
        ("English", "What is the B.Tech CSE fee per semester at Vijayawada campus?"),
        ("Telugu", "విజయవాడ క్యాంపస్‌లో బీటెక్ CSE సెమిస్టర్ ఫీజు ఎంత?"),
        ("Hindi", "विजयवाड़ा कैंपस में बीटेक CSE की प्रति सेमेस्टर फीस कितनी है?"),
        ("Unsupported", "What is the hostel fee at SASTRA University?"),
    ]

    for label, question in test_questions:
        print(f"\n{'=' * 75}")
        print(f"[{label}] Question: {question}")
        print("=" * 75)

        result = answer_question(question, model, collection)
        print(f"\nProvider: {result['provider']}")
        print(f"\nAnswer:\n{result['answer']}")

        print("\nSupporting Sources:")
        if not result["sources"]:
            print("  (none)")
        for src in result["sources"]:
            print(
                f"  - {src['source']} | Page {src['page']} | "
                f"{src['section']} (similarity: {src['similarity']:.4f})"
            )

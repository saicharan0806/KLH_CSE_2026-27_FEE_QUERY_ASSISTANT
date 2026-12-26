RAG_PROMPT_TEMPLATE = """You are a helpful, accurate college fee enquiry assistant.

STRICT RULES (Follow every rule):
1. Answer the user's question using ONLY the information given in the CONTEXT below.
2. Do NOT use outside knowledge, internet memory, or guesses.
3. If the answer, program, campus, or university (for example, another college not in the documents) is NOT clearly stated in the CONTEXT, reply clearly that this information is not available in the uploaded official college fee documents.
4. Keep all fee amounts, currency (Rs.), durations, and scholarship rules EXACTLY as written in the CONTEXT. Do not confuse per-semester fees with per-year fees.
5. Mention the campus name clearly whenever campus-specific fees or scholarships are discussed.
6. Reply in the SAME language as the user's question (English, Telugu, or Hindi). Keep program codes (like B.Tech CSE) and Rs. amounts clear.
7. At the end of your answer, mention the supporting source file name and page number(s) from the CONTEXT.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:"""


def format_context(retrieved_chunks: list[dict]) -> str:
    """Format retrieved chunks with source, page, and section labels for the LLM."""
    if not retrieved_chunks:
        return "No relevant documents found."

    formatted_blocks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        header = (
            f"[Source {index}: {chunk['source']} | "
            f"Page {chunk['page']} | Section: {chunk['section']}]"
        )
        formatted_blocks.append(f"{header}\n{chunk['text']}")

    return "\n\n---\n\n".join(formatted_blocks)


def build_rag_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """Build the complete grounded prompt sent to Gemini or Ollama."""
    context = format_context(retrieved_chunks)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


if __name__ == "__main__":
    print("=== RAG Prompt Template Preview ===")
    sample_chunks = [
        {
            "source": "kl-university-fee-details-2026-27.pdf",
            "page": 2,
            "section": "Fee Particulars for Vijayawada Campus",
            "text": "B.Tech - Computer Science & Engineering 4 Yrs Rs. 1,47,500",
        }
    ]
    sample_question = "What is the B.Tech CSE fee per semester at Vijayawada campus?"
    print(build_rag_prompt(sample_question, sample_chunks))

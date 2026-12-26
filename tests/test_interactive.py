import sys

from src.rag_pipeline import answer_question, load_rag_resources

# Support English, Telugu, and Hindi input/output cleanly in Windows terminals
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


if __name__ == "__main__":
    print("=== Interactive Fee Query Tester ===")
    print("Type your question in English, Telugu, or Hindi (type 'exit' to quit).\n")

    model, collection = load_rag_resources()
    print("\nReady! Ask any question about KL University 2026-27 fees.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = answer_question(question, model, collection)

        print(f"\nProvider : {result['provider']}")
        print(f"Answer   :\n{result['answer']}")
        print("\nSources:")
        if not result["sources"]:
            print("  (none)")
        for src in result["sources"]:
            print(
                f"  - {src['source']} | Page {src['page']} | "
                f"{src['section']} (similarity: {src['similarity']:.4f})"
            )

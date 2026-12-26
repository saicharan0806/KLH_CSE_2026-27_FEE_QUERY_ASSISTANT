import re
import sys

from src.embedder import generate_embeddings, load_embedding_model
from src.vector_store import get_chroma_collection

# Campus aliases across English, Telugu, and Hindi
CAMPUS_ALIASES = {
    "vijayawada": ["vijayawada", "విజయవాడ", "विजयवाड़ा"],
    "aziz nagar": ["aziz nagar", "aziznagar", "అజీజ్", "अज़ीज़", "अजीज"],
    "bowrampet": ["bowrampet", "బౌరంపేట", "బౌరం", "बौरामपेट"],
}

# Common program abbreviations mapped to full names found in the PDF
PROGRAM_ALIASES = {
    "cse": ["cse", "computer science"],
    "ai & ds": ["ai&ds", "ai & ds", "aids", "artificial intelligence"],
    "ai & ml": ["ai&ml", "ai & ml", "aiml", "machine learning"],
    "ece": ["ece", "electronics"],
    "eee": ["eee", "electrical"],
    "csit": ["csit", "information technology"],
    "iot": ["iot", "internet of things"],
    "mechanical": ["mechanical"],
    "civil": ["civil"],
    "biotech": ["bio technology", "biotech", "biotechnology"],
    "bba": ["bba"],
    "bca": ["bca"],
    "mba": ["mba"],
    "mca": ["mca", "m.c.a"],
    "llb": ["llb", "law"],
}


def has_term(text: str, term: str) -> bool:
    """Check if a term appears in text (use word boundaries for short ASCII acronyms)."""
    if term.isascii() and term.isalpha() and len(term) <= 3:
        return bool(re.search(rf"\b{re.escape(term)}\b", text))
    return term in text


def compute_keyword_boost(query: str, chunk_text: str, section: str) -> float:
    """Compute a small hybrid boost using campus, program, and intent keywords."""
    q = query.lower()
    text_l = chunk_text.lower()
    section_l = section.lower()
    boost = 0.0

    # 1. Campus matching (biggest signal for multi-campus fee tables)
    mentioned_campuses = [
        campus for campus, aliases in CAMPUS_ALIASES.items()
        if any(has_term(q, alias) for alias in aliases)
    ]
    if mentioned_campuses:
        chunk_campuses = [
            campus for campus, aliases in CAMPUS_ALIASES.items()
            if any(has_term(section_l, alias) for alias in aliases)
        ]
        if any(c in chunk_campuses for c in mentioned_campuses):
            boost += 0.30
        elif any(has_term(text_l, alias) for c in mentioned_campuses for alias in CAMPUS_ALIASES[c]):
            boost += 0.15
        elif chunk_campuses:
            # Penalize chunks clearly belonging to a DIFFERENT campus
            boost -= 0.10

    # 2. Program matching (handles acronyms like CSE -> Computer Science and Engineering)
    for aliases in PROGRAM_ALIASES.values():
        if any(has_term(q, alias) for alias in aliases):
            if any(has_term(text_l, alias) for alias in aliases):
                boost += 0.15

    # 3. Intent matching (fee tables vs scholarships vs lateral entry)
    asking_scholarship = any(
        word in q for word in ["scholarship", "concession", "స్కాలర్", "छात्रवृत्ति"]
    )
    asking_fee = any(
        word in q for word in ["fee", "fees", "cost", "tuition", "ఫీజు", "फीस"]
    )
    asking_lateral = "lateral" in q

    if asking_scholarship and "scholarship" in section_l:
        boost += 0.15
    elif asking_fee and not asking_scholarship and section_l.startswith("fee particulars"):
        boost += 0.12
    elif asking_fee and not asking_scholarship and "scholarship" in section_l:
        boost -= 0.05

    if asking_lateral and "lateral" in text_l:
        boost += 0.15

    # 4. Slightly push down the Page 1 table-of-contents overview chunk
    if section_l == "document overview":
        boost -= 0.10

    return boost


def retrieve_relevant_chunks(
    query: str,
    model,
    collection,
    top_k: int = 3,
) -> list[dict]:
    """Hybrid retrieval: combine ChromaDB vector similarity with keyword boosting."""
    query_embedding = generate_embeddings(model, [query])[0].tolist()
    candidate_count = min(collection.count(), 50)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_count,
        include=["documents", "metadatas", "distances"],
    )

    ranked = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, distance in zip(documents, metadatas, distances):
        vector_similarity = 1 - distance
        boost = compute_keyword_boost(query, doc, meta["section"])
        hybrid_score = vector_similarity + boost

        ranked.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "section": meta["section"],
            "similarity": round(vector_similarity, 4),
            "hybrid_score": round(hybrid_score, 4),
        })

    ranked.sort(key=lambda item: item["hybrid_score"], reverse=True)
    return ranked[:top_k]


if __name__ == "__main__":
    # Ensure Telugu and Hindi characters print cleanly in Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Hybrid Retrieval Test ===")
    model = load_embedding_model()
    collection = get_chroma_collection()

    test_queries = [
        ("Bowrampet EN", "what is the CSE annual fee at kl bowrampet campus"),
        ("Vijayawada EN", "What is the B.Tech CSE fee per semester at Vijayawada campus?"),
        ("Telugu", "విజయవాడ క్యాంపస్‌లో బీటెక్ CSE సెమిస్టర్ ఫీజు ఎంత?"),
        ("Hindi", "विजयवाड़ा कैंपस में बीटेक CSE की प्रति सेमेस्टर फीस कितनी है?"),
        ("Unsupported", "What is the hostel fee at SASTRA University?"),
    ]

    for label, question in test_queries:
        print(f"\n{'=' * 70}")
        print(f"[{label}] Question: {question}")
        print("=" * 70)

        chunks = retrieve_relevant_chunks(question, model, collection, top_k=3)
        for rank, item in enumerate(chunks, start=1):
            print(
                f"\n  #{rank} | Hybrid: {item['hybrid_score']:.4f} "
                f"(Vector: {item['similarity']:.4f}) | "
                f"{item['source']} (Page {item['page']})"
            )
            print(f"      Section : {item['section']}")
            print(f"      Preview : {item['text'][:160].replace(chr(10), ' ')}...")

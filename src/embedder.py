import sys
import numpy as np
from sentence_transformers import SentenceTransformer

# Pretrained multilingual model (supports English, Telugu, Hindi in one vector space)
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the multilingual Sentence Transformer model."""
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def generate_embeddings(
    model: SentenceTransformer,
    texts: list[str],
) -> np.ndarray:
    """Convert a list of texts into normalized embedding vectors."""
    return model.encode(texts, normalize_embeddings=True)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity for two already-normalized vectors."""
    return float(np.dot(vec_a, vec_b))


if __name__ == "__main__":
    # Ensure Telugu and Hindi characters print cleanly in Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Multilingual Embedding Test ===")
    model = load_embedding_model()

    # One real fee line from our PDF + a same-meaning question in 3 languages + an unrelated sentence
    sample_texts = [
        "Fee Particulars for Vijayawada Campus: B.Tech - Computer Science & Engineering 4 Yrs Rs. 1,47,500",
        "What is the B.Tech CSE fee per semester at Vijayawada campus?",
        "విజయవాడ క్యాంపస్‌లో బీటెక్ CSE సెమిస్టర్ ఫీజు ఎంత?",
        "विजयवाड़ा कैंपस में बीटेक CSE की प्रति सेमेस्टर फीस कितनी है?",
        "Today's weather in Delhi is sunny and warm.",
    ]

    embeddings = generate_embeddings(model, sample_texts)
    print(f"\nEmbedding matrix shape: {embeddings.shape}")
    print(f"Each text becomes a vector of {embeddings.shape[1]} numbers.")

    # Compare every text against the English PDF fee line (index 0)
    fee_line_vec = embeddings[0]
    print("\n--- Similarity to the Vijayawada B.Tech CSE Fee Line ---")
    for text, vec in zip(sample_texts[1:], embeddings[1:]):
        score = cosine_similarity(fee_line_vec, vec)
        print(f"Score: {score:.4f} | {text}")

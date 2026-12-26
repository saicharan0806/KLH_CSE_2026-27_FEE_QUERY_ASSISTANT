import json
from pathlib import Path
import chromadb

from config import CHROMA_DB_DIR, PROCESSED_DIR
from src.embedder import generate_embeddings, load_embedding_model

COLLECTION_NAME = "fee_documents"


def load_chunks(chunks_path: Path) -> list[dict]:
    """Load chunk dictionaries from JSON."""
    with open(chunks_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_chroma_collection(
    db_dir: Path = CHROMA_DB_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """Open (or create) a persistent ChromaDB collection using cosine distance."""
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_store(
    chunks_path: Path = PROCESSED_DIR / "chunks.json",
    db_dir: Path = CHROMA_DB_DIR,
) -> int:
    """Embed all chunks and save them into ChromaDB."""
    chunks = load_chunks(chunks_path)
    if not chunks:
        print("No chunks found to index.")
        return 0

    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

    model = load_embedding_model()
    texts = [chunk["text"] for chunk in chunks]
    print("Generating embeddings for all chunks...")
    embeddings = generate_embeddings(model, texts)

    ids = [chunk["chunk_id"] for chunk in chunks]
    metadatas = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "section": chunk["section"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in chunks
    ]

    collection = get_chroma_collection(db_dir=db_dir)
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    return collection.count()


if __name__ == "__main__":
    print("=== ChromaDB Vector Store Builder ===")
    chunks_file = PROCESSED_DIR / "chunks.json"

    if not chunks_file.exists():
        print(f"File not found: {chunks_file}")
        print("Please run 'python -m src.chunker' first.")
    else:
        total_stored = build_vector_store(chunks_path=chunks_file)
        print(f"\nCollection name       : {COLLECTION_NAME}")
        print(f"Database saved to     : {CHROMA_DB_DIR}")
        print(f"Total vectors stored  : {total_stored}")

import json
import sys
import sentencepiece as spm

from config import EXPERIMENTS_DIR, PROCESSED_DIR

# Ensure Telugu and Hindi characters print cleanly in Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SAMPLE_QUESTIONS = {
    "English": "What is the B.Tech CSE fee per semester at Vijayawada campus?",
    "Telugu": "విజయవాడ క్యాంపస్‌లో బీటెక్ CSE సెమిస్టర్ ఫీజు ఎంత?",
    "Hindi": "विजयवाड़ा कैंपस में बीटेक CSE की प्रति सेमेस्टर फीस कितनी है?",
}


def build_corpus(cleaned_pages_path, corpus_path) -> int:
    """Write all cleaned PDF pages into a single plain-text file for training."""
    with open(cleaned_pages_path, "r", encoding="utf-8") as file:
        pages = json.load(file)

    full_text = "\n".join(page["text"] for page in pages)
    with open(corpus_path, "w", encoding="utf-8") as file:
        file.write(full_text)

    return len(full_text.splitlines())


def train_sentencepiece(corpus_path, model_prefix, vocab_size: int = 400) -> None:
    """Train a small custom Unigram SentencePiece tokenizer on our fee corpus."""
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0,
    )


def test_tokenizer(model_path, samples: dict[str, str]) -> None:
    """Load the trained SentencePiece model and test it on all 3 languages."""
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    unk_id = sp.unk_id()

    print(f"\nLoaded custom vocab size: {sp.get_piece_size()}")

    for language, text in samples.items():
        pieces = sp.encode_as_pieces(text)
        ids = sp.encode_as_ids(text)
        unk_count = ids.count(unk_id)

        print(f"\n[{language}]")
        print(f"  Token count : {len(pieces)}")
        print(f"  Unknown IDs : {unk_count}")
        print(f"  Pieces      : {pieces}")


if __name__ == "__main__":
    print("=== Custom SentencePiece Tokenizer Experiment ===")
    cleaned_file = PROCESSED_DIR / "cleaned_pages.json"
    corpus_file = EXPERIMENTS_DIR / "sp_corpus.txt"
    model_prefix = EXPERIMENTS_DIR / "kl_fee_sp"
    model_file = EXPERIMENTS_DIR / "kl_fee_sp.model"

    if not cleaned_file.exists():
        print(f"Missing {cleaned_file}. Run 'python -m src.text_cleaner' first.")
    else:
        line_count = build_corpus(cleaned_file, corpus_file)
        print(f"Prepared training corpus: {line_count} lines -> {corpus_file}")

        train_sentencepiece(corpus_file, model_prefix, vocab_size=400)
        print(f"Trained model saved to : {model_file}")

        test_tokenizer(model_file, SAMPLE_QUESTIONS)

        print("\nTip: Open experiments/kl_fee_sp.vocab to see all 400 learned tokens!")

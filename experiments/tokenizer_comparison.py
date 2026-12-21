import sys
from transformers import AutoTokenizer

# Ensure Telugu and Hindi characters print cleanly in Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Same college fee question in English, Telugu, and Hindi
SAMPLE_QUESTIONS = {
    "English": "What is the B.Tech CSE fee per semester at Vijayawada campus?",
    "Telugu": "విజయవాడ క్యాంపస్‌లో బీటెక్ CSE సెమిస్టర్ ఫీజు ఎంత?",
    "Hindi": "विजयवाड़ा कैंपस में बीटेक CSE की प्रति सेमेस्टर फीस कितनी है?",
}

# Compare an English-only tokenizer vs. a Multilingual SentencePiece tokenizer
TOKENIZERS = {
    "English-only (BERT WordPiece)": "bert-base-uncased",
    "Multilingual (XLM-R SentencePiece)": "xlm-roberta-base",
}


def inspect_tokenizer(label: str, model_name: str, samples: dict[str, str]) -> None:
    """Load one tokenizer and print token statistics for each language."""
    print(f"\n{'=' * 70}")
    print(f"Tokenizer : {label}")
    print(f"Model ID  : {model_name}")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    unk_token = tokenizer.unk_token

    for language, text in samples.items():
        tokens = tokenizer.tokenize(text)
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        word_count = len(text.split())
        unk_count = tokens.count(unk_token) if unk_token else 0
        tokens_per_word = len(tokens) / word_count

        print(f"\n[{language}]")
        print(f"  Text            : {text}")
        print(f"  Characters      : {len(text)}")
        print(f"  Words           : {word_count}")
        print(f"  Token count     : {len(tokens)}")
        print(f"  Tokens per word : {tokens_per_word:.2f}")
        print(f"  Unknown [UNK]   : {unk_count}")
        print(f"  Sample tokens   : {tokens[:15]}")
        print(f"  Sample IDs      : {token_ids[:15]}")


if __name__ == "__main__":
    print("=== Multilingual Tokenization Comparison ===")
    for label, model_name in TOKENIZERS.items():
        inspect_tokenizer(label, model_name, SAMPLE_QUESTIONS)

    print("\nDone! Compare the Token count and Unknown [UNK] values across languages.")

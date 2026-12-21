import json
import re
from pathlib import Path

from config import PROCESSED_DIR
from src.document_loader import load_all_pdfs


def clean_text(text: str) -> str:
    """Clean raw extracted PDF text while preserving table rows and key symbols."""
    # 1. Normalize line endings and non-breaking spaces
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    # 2. Remove repeated PDF footer lines ending with "Page X of Y"
    text = re.sub(r"^.*Page\s+\d+\s+of\s+\d+\s*$", "", text, flags=re.MULTILINE)

    # 3. Clean each line individually so table rows stay on separate lines
    cleaned_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = re.sub(r"\s+([.,;:])", r"\1", line)
        if line:
            cleaned_lines.append(line)

    # 4. Join cleaned lines back with a single newline
    return "\n".join(cleaned_lines)


def clean_pages(pages: list[dict]) -> list[dict]:
    """Clean the text inside every loaded page dictionary."""
    cleaned_pages = []

    for page in pages:
        cleaned = clean_text(page["text"])
        if cleaned:
            cleaned_pages.append({
                "source": page["source"],
                "page": page["page"],
                "text": cleaned,
            })

    return cleaned_pages


def save_processed_pages(pages: list[dict], output_path: Path) -> None:
    """Save cleaned page data to a UTF-8 JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(pages, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    print("=== Text Cleaner ===")
    raw_pages = load_all_pdfs()

    if raw_pages:
        raw_chars = sum(len(page["text"]) for page in raw_pages)
        cleaned_pages = clean_pages(raw_pages)
        clean_chars = sum(len(page["text"]) for page in cleaned_pages)

        output_file = PROCESSED_DIR / "cleaned_pages.json"
        save_processed_pages(cleaned_pages, output_file)

        print(f"\nPages before cleaning : {len(raw_pages)}")
        print(f"Pages after cleaning  : {len(cleaned_pages)}")
        print(f"Characters before     : {raw_chars}")
        print(f"Characters after      : {clean_chars}")
        print(f"Saved cleaned data to : {output_file}")

        if len(cleaned_pages) >= 2:
            print(f"\n--- Sample: {cleaned_pages[1]['source']} (Page {cleaned_pages[1]['page']}) ---")
            print(cleaned_pages[1]["text"][:400])

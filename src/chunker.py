import json
from pathlib import Path

from config import PROCESSED_DIR


def load_cleaned_pages(input_path: Path) -> list[dict]:
    """Load cleaned pages from JSON."""
    with open(input_path, "r", encoding="utf-8") as file:
        return json.load(file)


def detect_section_header(line: str) -> str | None:
    """Return the line if it looks like a major campus or section heading."""
    lower = line.lower()

    # Skip long descriptive sentences and table rows containing rupee fees
    if len(line) > 85 or "rs." in lower:
        return None

    is_heading = (
        lower.startswith("fee particulars")
        or ("scholarships" in lower and ("campus" in lower or "hyd" in lower))
        or lower.startswith("kl business school")
        or "single girl child" in lower
        or lower == "general rules:"
    )

    if is_heading:
        return line.rstrip(":*").strip()

    return None


def create_chunks(
    pages: list[dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Split pages into overlapping chunks while preserving campus/section context."""
    all_chunks = []
    current_section = "Document Overview"

    for page in pages:
        lines = page["text"].split("\n")
        current_lines = []
        current_length = 0
        chunk_index = 1

        def save_current_chunk() -> None:
            nonlocal chunk_index
            if not current_lines:
                return
            body = "\n".join(current_lines)
            chunk_text = f"[Section: {current_section}]\n{body}"
            all_chunks.append({
                "chunk_id": f"{page['source']}_p{page['page']}_c{chunk_index}",
                "source": page["source"],
                "page": page["page"],
                "section": current_section,
                "chunk_index": chunk_index,
                "text": chunk_text,
            })
            chunk_index += 1

        for line in lines:
            # If a new campus/section heading appears, close the previous chunk first
            new_section = detect_section_header(line)
            if new_section and new_section != current_section:
                save_current_chunk()
                current_lines = []
                current_length = 0
                current_section = new_section

            line_length = len(line) + 1  # +1 for the newline character

            # If adding this line would exceed chunk_size, save and keep overlap
            if current_lines and current_length + line_length > chunk_size:
                save_current_chunk()

                overlap_lines = []
                overlap_length = 0
                for prev_line in reversed(current_lines):
                    if overlap_length + len(prev_line) + 1 > chunk_overlap:
                        break
                    overlap_lines.insert(0, prev_line)
                    overlap_length += len(prev_line) + 1

                current_lines = overlap_lines
                current_length = overlap_length

            current_lines.append(line)
            current_length += line_length

        # Save remaining lines at the end of the page
        save_current_chunk()

    return all_chunks


def save_chunks(chunks: list[dict], output_path: Path) -> None:
    """Save chunks to a UTF-8 JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    print("=== Section-Aware Document Chunker ===")
    input_file = PROCESSED_DIR / "cleaned_pages.json"

    if not input_file.exists():
        print(f"File not found: {input_file}")
        print("Please run 'python -m src.text_cleaner' first.")
    else:
        pages = load_cleaned_pages(input_file)
        chunks = create_chunks(pages, chunk_size=800, chunk_overlap=150)

        output_file = PROCESSED_DIR / "chunks.json"
        save_chunks(chunks, output_file)

        lengths = [len(chunk["text"]) for chunk in chunks]
        print(f"Pages loaded          : {len(pages)}")
        print(f"Total chunks created  : {len(chunks)}")
        print(f"Min / Avg / Max chars : {min(lengths)} / {sum(lengths) // len(lengths)} / {max(lengths)}")
        print(f"Saved chunks to       : {output_file}")

        # Print key chunks to verify campus/section inheritance
        sample_pages = [2, 6, 12]
        for p in sample_pages:
            matches = [c for c in chunks if c["page"] == p]
            target = matches[1] if p == 2 and len(matches) > 1 else matches[0]
            print(f"\n--- {target['chunk_id']} | Section: {target['section']} ---")
            print(target["text"][:350])

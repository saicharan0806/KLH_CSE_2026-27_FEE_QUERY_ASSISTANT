from pathlib import Path
from pypdf import PdfReader

from config import DOCUMENTS_DIR


def load_pdf(pdf_path: Path) -> list[dict]:
    """Read a single PDF file and return extracted text page by page."""
    reader = PdfReader(pdf_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({
            "source": pdf_path.name,
            "page": page_number,
            "text": text,
        })

    return pages


def load_all_pdfs(documents_dir: Path = DOCUMENTS_DIR) -> list[dict]:
    """Load all PDF files from the documents directory."""
    pdf_files = sorted(documents_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {documents_dir}")
        print("Please add at least one official college fee PDF to data/documents/.")
        return []

    all_pages = []
    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")
        pdf_pages = load_pdf(pdf_path)
        print(f"  -> Extracted {len(pdf_pages)} page(s)")
        all_pages.extend(pdf_pages)

    return all_pages


if __name__ == "__main__":
    print("=== PDF Document Loader ===")
    pages = load_all_pdfs()

    if pages:
        print(f"\nTotal pages loaded: {len(pages)}")
        first = pages[0]
        print(f"\n--- Preview: {first['source']} (Page {first['page']}) ---")
        print(first["text"][:400])
        if not first["text"].strip():
            print("[Note: Page 1 has no selectable text. This PDF may be scanned/image-based.]")

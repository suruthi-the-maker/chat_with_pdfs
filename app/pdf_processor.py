import re
from pathlib import Path
from typing import List, Dict

import fitz


def extract_pdf(file_path: str) -> tuple[int, List[Dict]]:
    path = Path(file_path)
    document = fitz.open(path)
    page_count = document.page_count
    pages: List[Dict] = []
    try:
        for page_number in range(document.page_count):
            page = document.load_page(page_number)
            text = page.get_text("text")
            cleaned = re.sub(r"[ \t]+", " ", text)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
            if cleaned:
                pages.append({"page": page_number + 1, "text": cleaned})
    finally:
        document.close()
    return page_count, pages


def chunk_pages(pages: List[Dict], chunk_size: int = 900, overlap: int = 150) -> List[Dict]:
    chunks: List[Dict] = []
    for page in pages:
        text = page["text"]
        if len(text) <= chunk_size:
            chunks.append({"page": page["page"], "text": text})
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                next_boundary = text.rfind(". ", start, end)
                if next_boundary > start + chunk_size // 2:
                    end = next_boundary + 1
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page": page["page"], "text": chunk_text})
            if end >= len(text):
                break
            start = max(0, end - overlap)
    return chunks

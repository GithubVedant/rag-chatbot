# loader.py — Load documents from PDF, TXT, DOCX, URL
import fitz  # pymupdf
import docx
import requests
from bs4 import BeautifulSoup
from pathlib import Path


def load_pdf(filepath: str) -> list[dict]:
    """Extract text from PDF page by page."""
    doc = fitz.open(filepath)
    chunks = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            chunks.append({
                "source": Path(filepath).name,
                "page": i + 1,
                "text": text
            })
    return chunks


def load_txt(filepath: str) -> list[dict]:
    """Extract text from plain text file."""
    text = Path(filepath).read_text(encoding="utf-8", errors="ignore")
    # Split into chunks of ~500 words
    words = text.split()
    chunk_size = 500
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append({
            "source": Path(filepath).name,
            "page": i // chunk_size + 1,
            "text": chunk
        })
    return chunks


def load_docx(filepath: str) -> list[dict]:
    """Extract text from Word document."""
    doc = docx.Document(filepath)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    # Group into chunks
    chunks = []
    current, chunk_num = [], 1
    for para in paragraphs:
        current.append(para)
        if len(" ".join(current).split()) >= 400:
            chunks.append({
                "source": Path(filepath).name,
                "page": chunk_num,
                "text": " ".join(current)
            })
            current = []
            chunk_num += 1
    if current:
        chunks.append({
            "source": Path(filepath).name,
            "page": chunk_num,
            "text": " ".join(current)
        })
    return chunks


def load_url(url: str) -> list[dict]:
    """Scrape and extract text from a website URL."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=10)
    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove scripts and styles
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    words = text.split()

    chunks = []
    chunk_size = 500
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append({
            "source": url,
            "page": i // chunk_size + 1,
            "text": chunk
        })
    return chunks


def load_file(filepath: str) -> list[dict]:
    """Auto-detect file type and load."""
    ext = Path(filepath).suffix.lower()
    if ext == ".pdf":
        return load_pdf(filepath)
    elif ext == ".txt":
        return load_txt(filepath)
    elif ext in [".docx", ".doc"]:
        return load_docx(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

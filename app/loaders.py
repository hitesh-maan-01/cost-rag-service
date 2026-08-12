import os
from pathlib import Path
from pypdf import PdfReader
from bs4 import BeautifulSoup


def load_document(path: str) -> list[dict]:
    """Returns list of {text, page, source} — one entry per page/section."""
    ext = Path(path).suffix.lower()
    source = os.path.basename(path)

    if ext == ".pdf":
        return _load_pdf(path, source)
    elif ext in (".html", ".htm"):
        return _load_html(path, source)
    elif ext == ".md":
        return _load_md(path, source)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _load_pdf(path: str, source: str) -> list[dict]:
    reader = PdfReader(path)
    out = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            out.append({"text": text, "page": i + 1, "source": source, "doc_type": "pdf"})
    return out


def _load_html(path: str, source: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return [{"text": text, "page": 1, "source": source, "doc_type": "html"}]


def _load_md(path: str, source: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return [{"text": text, "page": 1, "source": source, "doc_type": "md"}]
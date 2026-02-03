from pathlib import Path
from typing import List

from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.ingestion.cleaner import clean_text
from app.ingestion.metadata import Document, build_doc_id, file_metadata


SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".txt"}


def load_text_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_html_file(path: str) -> str:
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")
    return soup.get_text(" ", strip=True)


def load_pdf_file(path: str) -> str:
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_document(path: str) -> Document:
    ext = Path(path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {ext}")
    if ext == ".pdf":
        text = load_pdf_file(path)
    elif ext in {".html", ".htm"}:
        text = load_html_file(path)
    else:
        text = load_text_file(path)
    text = clean_text(text)
    doc_id = build_doc_id(path)
    metadata = file_metadata(path)
    return Document(doc_id=doc_id, source=str(path), text=text, metadata=metadata)


def load_documents(path: str) -> List[Document]:
    p = Path(path)
    docs: List[Document] = []
    if p.is_file():
        docs.append(load_document(str(p)))
        return docs
    for file_path in p.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_document(str(file_path)))
    return docs

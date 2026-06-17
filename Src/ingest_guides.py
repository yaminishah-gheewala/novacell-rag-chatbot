"""Ingest the telecom guide PDF into the `guides` collection (FR-06, FR-16).

The PDF is chunked at 600 characters with 100-character overlap before
embedding. The PDF is built by `data/build_guide_pdf.py`; run that first if
`telecom_guide.pdf` is missing.
"""

from __future__ import annotations

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_GUIDES, GUIDE_PDF
from vectorstore import reset_collection


def load_guide_documents() -> list[Document]:
    if not GUIDE_PDF.exists():
        raise FileNotFoundError(
            f"{GUIDE_PDF} not found. Build it first:  python data/build_guide_pdf.py"
        )

    pages = PyPDFLoader(str(GUIDE_PDF)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for chunk in chunks:
        chunk.metadata["source"] = COLLECTION_GUIDES
    return chunks


def main() -> None:
    documents = load_guide_documents()
    store = reset_collection(COLLECTION_GUIDES)
    store.add_documents(documents)
    print(f"[guides] ingested {len(documents)} guide chunks into '{COLLECTION_GUIDES}'.")


if __name__ == "__main__":
    main()

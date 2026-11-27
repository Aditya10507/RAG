# ============================================================
# FILE: Backend/ingest.py
# PURPOSE: Ingest Resume and Education PDFs into Qdrant.
# ============================================================
#
# This file uses the shared backend modules:
# 1. config.py       -> reads .env settings
# 2. embeddings.py   -> converts text chunks into Jina vectors
# 3. vector_store.py -> saves/searches Qdrant
#
# GitHub data is NOT ingested here.
# GitHub project data is fetched live later using github_tool.py.
#
# IMPORTANT:
# All print statements are ASCII-only because this file may later run
# beside a FastAPI/uvicorn server on Windows, where emoji can sometimes
# cause cp1252 UnicodeEncodeError issues.
# ============================================================


# ============================================================
# PART 1 — IMPORTS
# ============================================================

import time
import argparse
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any

# PDF text extraction library
from pypdf import PdfReader

# Shared configuration
try:
    from Backend.config import (
        ROOT_DIR,
        JINA_API_KEY,
        COLLECTION_NAME,
        EMBED_DIM,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
except ImportError:
    from config import (
        ROOT_DIR,
        JINA_API_KEY,
        COLLECTION_NAME,
        EMBED_DIM,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )

# Embedding + Qdrant helpers
try:
    from Backend.embeddings import get_embeddings
    from Backend.vector_store import client, ensure_collection_exists, save_to_database
except ImportError:
    from embeddings import get_embeddings
    from vector_store import client, ensure_collection_exists, save_to_database


# ============================================================
# PART 2 — PATHS AND SMALL CONSTANTS
# ============================================================

# Your Data folder is in the project root:
# RAG/Data/
DATA_DIR = ROOT_DIR / "Data"

# Expected folders:
# RAG/Data/resume/
# RAG/Data/education/
RESUME_FOLDER = DATA_DIR / "resume"
EDUCATION_FOLDER = DATA_DIR / "education"

# How many chunks to send to Jina in one API request.
# Smaller batches are safer for free tiers.
BATCH_SIZE = 8

# Small pause between batches to avoid rate limits.
SLEEP_SECONDS = 0.25

# Safety check:
# Chunk overlap must always be smaller than chunk size.
if CHUNK_OVERLAP >= CHUNK_SIZE:
    CHUNK_OVERLAP = max(1, CHUNK_SIZE // 5)


# ============================================================
# PART 3 — CREATE DATA FOLDERS IF MISSING
# ============================================================

def ensure_data_folders() -> None:
    """
    Creates Data/resume and Data/education folders if they do not exist.

    This helps beginners avoid path errors.
    """

    RESUME_FOLDER.mkdir(parents=True, exist_ok=True)
    EDUCATION_FOLDER.mkdir(parents=True, exist_ok=True)

    print("[ingest] Data folders checked:")
    print(f"  Resume folder: {RESUME_FOLDER}")
    print(f"  Education folder: {EDUCATION_FOLDER}")


# ============================================================
# PART 4 — FIND PDF FILES
# ============================================================

def get_pdf_files() -> List[Path]:
    """
    Finds PDF files from:
    1. Data/resume/
    2. Data/education/
    3. Data/ directly

    Returns a unique sorted list of PDF paths.
    """

    pdf_files: List[Path] = []

    if RESUME_FOLDER.exists():
        pdf_files.extend(RESUME_FOLDER.glob("*.pdf"))

    if EDUCATION_FOLDER.exists():
        pdf_files.extend(EDUCATION_FOLDER.glob("*.pdf"))

    if DATA_DIR.exists():
        pdf_files.extend(DATA_DIR.glob("*.pdf"))

    # Remove duplicate paths
    unique_files: List[Path] = []
    seen = set()

    for file in pdf_files:
        resolved = file.resolve()

        if resolved not in seen:
            seen.add(resolved)
            unique_files.append(resolved)

    # Stable order
    return sorted(unique_files, key=lambda x: str(x))


# ============================================================
# PART 5 — DECIDE DOCUMENT CATEGORY
# ============================================================

def get_category(pdf_path: Path) -> str:
    """
    Decides whether a PDF is resume, education, or general document.

    Examples:
    Data/resume/Aditya_Singh_Resume.pdf -> resume
    Data/education/Education.pdf       -> education
    Data/random.pdf                    -> personal_document
    """

    folder_name = pdf_path.parent.name.lower()

    if folder_name == "resume":
        return "resume"

    if folder_name == "education":
        return "education"

    return "personal_document"


# ============================================================
# PART 6 — EXTRACT TEXT FROM PDF
# ============================================================

def extract_pdf_text(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Extracts text page by page from a PDF.

    Returns:
    [
        {"page": 1, "text": "..."},
        {"page": 2, "text": "..."}
    ]

    This works for normal selectable-text PDFs.
    If a page is a scanned image, pypdf may return empty text.
    """

    pages: List[Dict[str, Any]] = []

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as error:
        print(f"[ingest] Could not open PDF {pdf_path.name}: {error}")
        return pages

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as error:
            print(f"[ingest] Could not read page {page_number} in {pdf_path.name}: {error}")
            text = ""

        # Clean extra spaces/newlines
        text = " ".join(text.split()).strip()

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )
        else:
            print(
                f"[ingest] Warning: Page {page_number} in {pdf_path.name} "
                f"has no selectable text. If this is scanned, OCR will be needed."
            )

    return pages


# ============================================================
# PART 7 — SPLIT TEXT INTO CHUNKS
# ============================================================

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Splits long text into smaller chunks.

    Why chunking is needed:
    Vector databases work better with smaller meaningful pieces of text.
    If we store the whole resume as one giant text, retrieval becomes weaker.

    Example:
    text = "ABCDEFGH"
    chunk_size = 4
    chunk_overlap = 1

    Chunks:
    "ABCD"
    "DEFG"
    "GH"
    """

    text = text.strip()

    if not text:
        return []

    # If text is already small, keep it as one chunk
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when we reach the end
        if end == len(text):
            break

        # Move forward, but keep overlap
        start = max(end - chunk_overlap, start + 1)

    return chunks


# ============================================================
# PART 8 — BUILD CHUNKS AND METADATA FROM ONE PDF
# ============================================================

def build_chunks_from_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Converts one PDF into chunks with metadata.

    Each chunk looks like:

    {
        "text": "Actual chunk text",
        "payload": {
            "text": "Actual chunk text",
            "source_file": "resume.pdf",
            "source_path": "Data/resume/resume.pdf",
            "category": "resume",
            "page": 1,
            "chunk_index_on_page": 0,
            "global_chunk_index": 0,
            "data_source": "local_pdf",
            "ingested_at": "2026-..."
        }
    }

    Metadata is important because later the chatbot can say:
    "This information came from resume.pdf, page 1."
    """

    category = get_category(pdf_path)
    pages = extract_pdf_text(pdf_path)

    chunks: List[Dict[str, Any]] = []
    global_chunk_index = 0

    # Try to store a clean relative path instead of full Windows path
    try:
        source_path = str(pdf_path.relative_to(ROOT_DIR))
    except ValueError:
        source_path = str(pdf_path)

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]

        page_chunks = chunk_text(
            text=page_text,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        for chunk_index_on_page, chunk in enumerate(page_chunks):
            payload = {
                "text": chunk,

                "source_file": pdf_path.name,
                "source_path": source_path,

                "category": category,

                "page": page_number,
                "chunk_index_on_page": chunk_index_on_page,
                "global_chunk_index": global_chunk_index,

                # This is local PDF data.
                # GitHub data will later have data_source = "github_tool".
                "data_source": "local_pdf",

                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }

            chunks.append(
                {
                    "text": chunk,
                    "payload": payload,
                }
            )

            global_chunk_index += 1

    return chunks


# ============================================================
# PART 9 — INGEST ONE PDF FILE
# ============================================================

def ingest_pdf(pdf_path: Path) -> int:
    """
    Ingests one PDF file into Qdrant.

    Steps:
    1. Build chunks from PDF
    2. Send chunks to Jina in small batches
    3. Save vectors + metadata into Qdrant

    Returns:
    Number of chunks saved.
    """

    print(f"\n[ingest] Processing PDF: {pdf_path.name}")

    chunks = build_chunks_from_pdf(pdf_path)

    if not chunks:
        print(f"[ingest] No text found in {pdf_path.name}. Skipped.")
        return 0

    print(f"[ingest] Found {len(chunks)} text chunks in {pdf_path.name}.")

    total_saved = 0

    # Process in batches to protect free-tier API limits
    for start_index in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start_index:start_index + BATCH_SIZE]

        texts = [item["text"] for item in batch]
        metadatas = [item["payload"] for item in batch]

        # Get embeddings from Jina
        embeddings = get_embeddings(texts)

        if not embeddings:
            print(f"[ingest] Jina returned no embeddings for batch starting at {start_index}.")
            break

        # Safety check: embedding dimension must match Qdrant collection dimension
        if len(embeddings[0]) != EMBED_DIM:
            print(
                f"[ingest] Dimension mismatch: Jina returned {len(embeddings[0])}, "
                f"but EMBED_DIM={EMBED_DIM}. "
                f"Update .env and run: python ingest.py --reset"
            )
            break

        # Save this batch into Qdrant
        save_to_database(texts, embeddings, metadatas)

        total_saved += len(texts)

        print(f"[ingest] Saved {total_saved}/{len(chunks)} chunks from {pdf_path.name}")

        # Small delay between batches
        if SLEEP_SECONDS > 0:
            time.sleep(SLEEP_SECONDS)

    return total_saved


# ============================================================
# PART 10 — COMMAND LINE OPTIONS
# ============================================================

def parse_args():
    """
    Allows optional command line flags.

    Normal run:
    python ingest.py

    Reset collection and ingest again:
    python ingest.py --reset
    """

    parser = argparse.ArgumentParser(
        description="Ingest resume and education PDFs into Qdrant."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the Qdrant collection before ingesting.",
    )

    return parser.parse_args()


# ============================================================
# PART 11 — MAIN FUNCTION
# ============================================================

def main() -> None:
    """
    Main entry point of the ingestion script.
    """

    args = parse_args()

    print("=" * 60)
    print("PERSONAL RAG ASSISTANT - PDF INGESTION")
    print("=" * 60)

    print("This script ingests only local PDF data.")
    print("It stores Resume and Education data into Qdrant.")
    print("GitHub project data will be fetched live using github_tool.py.")

    # Check Jina API key
    if not JINA_API_KEY:
        raise SystemExit(
            "[ingest] Missing JINA_API_KEY. "
            "Please add your Jina API key to the .env file."
        )

    # Create Data folders if missing
    ensure_data_folders()

    # Find all PDF files
    pdf_files = get_pdf_files()

    if not pdf_files:
        print("\n[ingest] No PDF files found.")
        print(f"Please put resume PDFs inside: {RESUME_FOLDER}")
        print(f"Please put education PDFs inside: {EDUCATION_FOLDER}")
        return

    print("\n[ingest] PDF files found:")
    for pdf_file in pdf_files:
        print(f"  - {pdf_file}")

    # Optional reset
    if args.reset:
        print(f"\n[ingest] Resetting collection: {COLLECTION_NAME}")

        try:
            client.delete_collection(COLLECTION_NAME)
            print("[ingest] Existing collection deleted.")
        except Exception as error:
            print(f"[ingest] Could not delete collection: {error}")

    # Make sure Qdrant collection exists
    ensure_collection_exists()

    total_chunks_saved = 0

    # Ingest each PDF
    for pdf_file in pdf_files:
        try:
            saved_count = ingest_pdf(pdf_file)
            total_chunks_saved += saved_count

        except Exception as error:
            print(f"[ingest] Failed to ingest {pdf_file.name}: {error}")

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"[ingest] Total chunks saved: {total_chunks_saved}")
    print(f"[ingest] Qdrant collection: {COLLECTION_NAME}")

    if total_chunks_saved == 0:
        print("\n[warning] No chunks were saved.")
        print("Possible reasons:")
        print("1. PDFs have no selectable text.")
        print("2. Jina API key is invalid.")
        print("3. Qdrant collection dimension mismatch.")
        print("Try: python ingest.py --reset")
    else:
        print("\nNext step:")
        print("Run: python vector_store.py")
        print("You should now see points in database greater than 0.")


# ============================================================
# PART 12 — RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()
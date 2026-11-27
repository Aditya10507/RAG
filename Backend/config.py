# ============================================================
# FILE: Backend/config.py
# PURPOSE: Central hub for all settings and API keys.
# ============================================================

# ============================================================
# PART 1 — IMPORTS AND ENVIRONMENT SETUP
# ============================================================

import os
from pathlib import Path
from dotenv import load_dotenv

# __file__ is the current file (config.py).
# .parent goes up one level (Backend folder).
# .parent goes up again (Root folder where .env lives).
ROOT_DIR = Path(__file__).resolve().parent.parent

# Loads all the secret keys and variables from the .env file into memory
load_dotenv(ROOT_DIR / ".env")

# ============================================================
# PART 2 — JINA SETTINGS (EMBEDDINGS & RERANKER)
# ============================================================

# Your secret API key from Jina AI
JINA_API_KEY = os.getenv("JINA_API_KEY", "")

# The specific AI models we will use for converting text to numbers and ranking them
JINA_EMBED_MODEL = os.getenv("JINA_EMBED_MODEL", "jina-embeddings-v3")
JINA_RERANK_MODEL = os.getenv("JINA_RERANK_MODEL", "jina-reranker-v2-base-multilingual")

# Jina v3 creates vectors of 1024 numbers (dimensions) by default
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

# ============================================================
# PART 3 — QDRANT SETTINGS (VECTOR DATABASE)
# ============================================================

# The web address where your Qdrant database is running
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# Secret key if you are using Qdrant Cloud (leave empty for local docker)
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

# The name of the "folder" (collection) inside Qdrant where data is saved
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "personal_rag_data")

# ============================================================
# PART 4 — GROQ SETTINGS (THE BRAIN / LLM)
# ============================================================

# Your secret API key from Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# The fast LLM model provided by Groq
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip()
# ============================================================
# PART 5 — GITHUB SETTINGS (FOR LIVE TOOL CALLS)
# ============================================================

# Your exact GitHub username so the bot knows where to look
GITHUB_USERNAME = os.getenv("GITHUB_USERNAME", "your-username-here")

# Optional: GitHub token for higher API rate limits (good to have)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

# ============================================================
# PART 6 — CHUNKING SETTINGS (TEXT SPLITTING FOR INGESTION)
# ============================================================

# Maximum number of characters in one piece of text (chunk)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))

# Number of overlapping characters between chunks so context isn't lost abruptly
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
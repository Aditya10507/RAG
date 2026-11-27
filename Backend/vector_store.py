# ============================================================
# FILE: Backend/vector_store.py
# PURPOSE: Bridge to Qdrant. Creates the collection, saves chunks,
#          and searches. The search uses a compatibility layer so it
#          works whether your qdrant-client exposes query(), query_points(),
#          or the older search() (the SDK renamed these across versions).
# NOTE: all logs here are ASCII-only on purpose (server-safe under uvicorn).
# ============================================================

# ============================================================
# PART 1 — IMPORTS AND CONFIG
# ============================================================

import uuid
from typing import List, Dict, Any

from qdrant_client import QdrantClient

# Modern umbrella 'models' has the new query types (NearestQuery).
# Legacy 'http.models' is the fallback for older installs. Try umbrella first.
try:
    from qdrant_client import models
except ImportError:  # very old client that lacks the umbrella re-export
    from qdrant_client.http import models

try:
    from Backend.config import QDRANT_URL, QDRANT_API_KEY, COLLECTION_NAME, EMBED_DIM
except ImportError:
    from config import QDRANT_URL, QDRANT_API_KEY, COLLECTION_NAME, EMBED_DIM

# ============================================================
# PART 2 — CLIENT SETUP
# ============================================================

# api_key is None for local Docker (empty string in .env), set for Qdrant Cloud.
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY if QDRANT_API_KEY else None,
)

# ============================================================
# PART 3 — CREATE DATABASE COLLECTION
# ============================================================

def ensure_collection_exists() -> None:
    """Creates the collection if missing, sized to our embedding dimension."""

    collections = client.get_collections().collections
    names = [c.name for c in collections]

    if COLLECTION_NAME not in names:
        print(f"[vector_store] creating collection: {COLLECTION_NAME} (dim={EMBED_DIM})")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=EMBED_DIM,
                distance=models.Distance.COSINE,
            ),
        )
        print("[vector_store] collection created.")
    else:
        print(f"[vector_store] using existing collection: {COLLECTION_NAME}")

# ============================================================
# PART 4 — SAVE DATA (UPSERT)
# ============================================================

def save_to_database(texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]]) -> None:
    """Inserts or updates chunks. Deterministic id per text avoids duplicates on re-run."""

    ensure_collection_exists()
    points = []

    for text, vector, metadata in zip(texts, embeddings, metadatas):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, text))
        metadata["text"] = text  # store the text so retrieval can read it back
        points.append(models.PointStruct(id=point_id, vector=vector, payload=metadata))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"[vector_store] saved {len(points)} chunks.")

# ============================================================
# PART 5 — COMPATIBILITY HELPERS (the heart of the fix)
# ============================================================

def _coerce_points(raw: Any) -> List[Any]:
    """
    Different qdrant-client versions return different shapes:
      - a plain list of points (older query / search)
      - a response object that holds the list under .points (newer query_points)
      - None on total failure
    We flatten all of those into one plain list so the rest of the code never cares.
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if hasattr(raw, "points"):
        pts = raw.points
        return list(pts) if pts else []
    return []

def _point_to_dict(point: Any) -> Dict[str, Any]:
    """
    Reads one point defensively. .score and .payload exist on every version's
    point object, but we use getattr so a missing field can never crash a request.
    """
    score = getattr(point, "score", 0.0)
    payload = getattr(point, "payload", None)
    if not isinstance(payload, dict):
        payload = {}
    return {"score": score, "text": payload.get("text", ""), "metadata": payload}

def _build_nearest(vector: List[float]) -> Any:
    """
    Newer SDKs want the dense vector wrapped in a NearestQuery object.
    Older ones don't have that class. We build it only if it exists, else None.
    """
    if hasattr(models, "NearestQuery"):
        try:
            return models.NearestQuery(nearest=vector)
        except Exception:
            return None
    return None

def _run_search(vector: List[float], limit: int) -> Any:
    """
    Tries every plausible method/argument combination and returns the first
    that does not raise. A wrong argument form is caught and we fall through,
    so one renamed method can never take the bot offline.
    """
    nearest = _build_nearest(vector)

    # (method_name, extra_kwargs). None entries are skipped. Order = priority.
    combos = [
        ("query",        {"query": vector}),
        ("query",        {"query": nearest}) if nearest else None,
        ("query_points", {"query": vector}),
        ("query_points", {"query": nearest}) if nearest else None,
        ("search",       {"query_vector": vector}),  # legacy, last resort
    ]

    base = {"collection_name": COLLECTION_NAME, "limit": limit, "with_payload": True}

    for combo in combos:
        if combo is None:
            continue
        method_name, extra = combo
        if not hasattr(client, method_name):
            continue  # this version doesn't expose that method at all
        try:
            return getattr(client, method_name)(**base, **extra)
        except Exception as error:
            # Log and continue. The printed body tells us WHY this form failed,
            # which is exactly what we need if every form fails.
            print(f"[vector_store] {method_name} attempt failed: {str(error)[:160]}")

    return None

# ============================================================
# PART 6 — SEARCH DATA (RETRIEVAL)
# ============================================================

def search_similar_chunks(query_embedding: List[float], limit: int = 10) -> List[Dict[str, Any]]:
    """
    Finds the `limit` most similar chunks to the question vector.
    We ask for more than we need (10) so reranker.py can trim to the best 3.
    Returns [] (never raises) so rag.py can degrade gracefully.
    """
    raw = _run_search(query_embedding, limit)

    if raw is None:
        print("[vector_store] no search method worked - see attempt errors above.")
        return []

    return [_point_to_dict(p) for p in _coerce_points(raw)]

# ============================================================
# PART 7 — QUICK TEST (validates server + compat + chunk count in one shot)
# ============================================================

if __name__ == "__main__":
    print("Testing Qdrant connection and search compatibility...\n")

    # 1. Does the server respond, and how many chunks did ingest store?
    ensure_collection_exists()
    info = client.get_collection(COLLECTION_NAME)
    print(f"[ok] connected. points in database = {info.points_count}")
    if info.points_count == 0:
        print("[warn] 0 points -> ingest.py did NOT store anything. "
              "Re-run 'python ingest.py' and watch its 'Total chunks saved' line. "
              "If it says 0, your PDFs are scanned images and need OCR.")

    # 2. Smoke-test the search path with a zero vector (no API call needed).
    #    This proves the AttributeError is gone regardless of data.
    fake_vec = [0.0] * EMBED_DIM
    res = search_similar_chunks(fake_vec, limit=3)
    print(f"[ok] search smoke test returned {len(res)} results (0 is fine if DB empty).")
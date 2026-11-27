# ============================================================
# FILE: Backend/embeddings.py
# PURPOSE: Converts text into numerical vectors using Jina AI.
# ============================================================

# ============================================================
# PART 1 — IMPORTS AND ENVIRONMENT
# ============================================================

import requests
from typing import List

# Try importing from Backend.config (if run from root), fallback to config (if run inside Backend folder)
try:
    from Backend.config import JINA_API_KEY, JINA_EMBED_MODEL, EMBED_DIM
except ImportError:
    from config import JINA_API_KEY, JINA_EMBED_MODEL, EMBED_DIM

# ============================================================
# PART 2 — API CONFIGURATION
# ============================================================

# The official Jina endpoint for creating embeddings
JINA_URL = "https://api.jina.ai/v1/embeddings"

# Headers authenticate our request using our secret API key
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {JINA_API_KEY}"
}

# ============================================================
# PART 3 — THE CORE EMBEDDING FUNCTION
# ============================================================

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Takes a list of text strings, sends them to Jina AI, 
    and returns a list of numerical vectors (embeddings).
    
    Example Input: ["Hello world", "Python is fun"]
    Example Output: [[0.12, -0.34, ...], [0.55, 0.89, ...]]
    """
    
    # Safety check: if no text is provided, return empty list
    if not texts:
        return []

    # The data payload we send to Jina
    payload = {
        "model": JINA_EMBED_MODEL,
        "input": texts
    }

    try:
        # Send the POST request to Jina
        response = requests.post(JINA_URL, headers=HEADERS, json=payload, timeout=30)
        
        # Automatically raise an error if the API returns a bad status code (like 401 Unauthorized)
        response.raise_for_status()
        
        # Parse the JSON response
        result = response.json()
        
        # Jina returns data with an 'index' key. 
        # We sort by index to ensure the output order exactly matches the input order.
        embeddings = [item["embedding"] for item in sorted(result["data"], key=lambda x: x["index"])]
        
        return embeddings

    except requests.exceptions.RequestException as e:
        # Catch any network or API errors and print them clearly for debugging
        print(f"❌ Error fetching embeddings from Jina: {e}")
        return []

# ============================================================
# PART 4 — QUICK TEST (Runs only if you execute this file directly)
# ============================================================

if __name__ == "__main__":
    print("Testing Jina Embeddings...")
    
    # Sample texts to test
    test_texts = [
        "Aditya is a software engineer.",
        "He knows Python and FastAPI."
    ]
    
    # Call our function
    vectors = get_embeddings(test_texts)
    
    # Print the results
    if vectors:
        print(f"✅ Success! Generated {len(vectors)} vectors.")
        print(f"Vector dimension for first text: {len(vectors[0])} (Expected: {EMBED_DIM})")
    else:
        print("❌ Failed to generate vectors. Check your JINA_API_KEY in .env")
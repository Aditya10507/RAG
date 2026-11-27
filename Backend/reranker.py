# ============================================================
# FILE: Backend/reranker.py
# PURPOSE: Re-scores retrieved documents to find the true best matches.
# ============================================================

# ============================================================
# PART 1 — IMPORTS AND ENVIRONMENT
# ============================================================

import requests
from typing import List, Dict, Any

# Import our central settings
try:
    from Backend.config import JINA_API_KEY, JINA_RERANK_MODEL
except ImportError:
    from config import JINA_API_KEY, JINA_RERANK_MODEL

# ============================================================
# PART 2 — API CONFIGURATION
# ============================================================

# The official Jina endpoint for reranking
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"

# Headers authenticate our request
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {JINA_API_KEY}"
}

# ============================================================
# PART 3 — THE CORE RERANKING FUNCTION
# ============================================================

def rerank_documents(query: str, documents: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
    """
    Takes a user query and a list of candidate documents (from vector search),
    asks Jina Reranker to score them, and returns the top N best matches.
    
    Why do we need this?
    Vector search (Cosine similarity) is fast but sometimes misses nuance.
    Reranking is slower but much more accurate because it reads the query 
    and document together (Cross-Encoder) to understand context.
    """
    
    # Safety check: if no documents, return empty list
    if not documents:
        return []

    # Extract just the text content for the API
    # The API expects a list of strings for the 'documents' field
    doc_texts = [doc["text"] for doc in documents]

    # The data payload we send to Jina
    payload = {
        "model": JINA_RERANK_MODEL,
        "query": query,
        "documents": doc_texts,
        "top_n": top_n  # Ask API to only return the best N results
    }

    try:
        # Send the POST request
        response = requests.post(JINA_RERANK_URL, headers=HEADERS, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        
        # The API returns a list of results with 'index' and 'relevance_score'
        # We need to map these back to our original document objects
        
        reranked_results = []
        
        for item in result.get("results", []):
            # Get the original document using the index returned by Jina
            original_index = item["index"]
            original_doc = documents[original_index]
            
            # Update the score to the new, more accurate relevance score
            original_doc["score"] = item["relevance_score"]
            
            reranked_results.append(original_doc)
            
        return reranked_results

    except requests.exceptions.RequestException as e:
        print(f"❌ Error reranking documents: {e}")
        # Fallback: if reranking fails, just return the original top N from vector search
        return documents[:top_n]

# ============================================================
# PART 4 — QUICK TEST
# ============================================================

if __name__ == "__main__":
    print("Testing Jina Reranker...")
    
    # Simulate a query and some dummy retrieved docs
    test_query = "What projects has Aditya worked on?"
    
    test_docs = [
        {"text": "Aditya likes pizza.", "metadata": {"source": "bio"}},
        {"text": "Aditya built a RAG assistant using Python and Qdrant.", "metadata": {"source": "project"}},
        {"text": "The weather is sunny today.", "metadata": {"source": "news"}}
    ]
    
    # Call function
    best_docs = rerank_documents(test_query, test_docs, top_n=1)
    
    if best_docs:
        print(f"✅ Success! Top result: {best_docs[0]['text']}")
        print(f"Relevance Score: {best_docs[0]['score']}")
    else:
        print("❌ Failed to rerank.")
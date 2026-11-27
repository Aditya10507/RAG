# ============================================================
# FILE: Backend/rag.py
# PURPOSE: Defines tools and runs the agent loop.
# ============================================================

from typing import Dict, Any, List

try:
    from Backend.embeddings import get_embeddings
    from Backend.vector_store import search_similar_chunks
    from Backend.reranker import rerank_documents
    from Backend.github_tool import get_github_bundle, get_project_details
    from Backend.prompts import SYSTEM_PROMPT
    from Backend.llm import chat_with_tools
except ImportError:
    from embeddings import get_embeddings
    from vector_store import search_similar_chunks
    from reranker import rerank_documents
    from github_tool import get_github_bundle, get_project_details
    from prompts import SYSTEM_PROMPT
    from llm import chat_with_tools

# --- 1. Tool Schemas (OpenAI/Groq format) ---
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_resume",
            "description": "Searches Aditya's resume and education records for background, skills, and experience.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_github_info",
            "description": "Fetches live GitHub data including profile README, recent repositories, and latest commits.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_repo_details",
            "description": "Fetches deep details (README, languages) for a specific repository.",
            "parameters": {"type": "object", "properties": {"repo_name": {"type": "string"}}, "required": ["repo_name"]}
        }
    }
]

# --- 2. Tool Executors & Tracker ---
# We track which tools are actually called so we can report accurate sources.
executed_tools: List[str] = []

def track(name: str, func):
    """Wraps a tool function to record when it is called."""
    def wrapper(args: Dict[str, Any]) -> Any:
        if name not in executed_tools:
            executed_tools.append(name)
        return func(args)
    return wrapper

def exec_search_resume(args: Dict[str, Any]) -> Dict[str, str]:
    query = args.get("query", "")
    emb = get_embeddings([query])
    if not emb: return {"error": "Embedding failed"}
    
    docs = search_similar_chunks(emb[0], limit=5)
    top_docs = rerank_documents(query, docs, top_n=3)
    
    return {"context": "\n".join([
        f"[{d.get('metadata', {}).get('category', 'doc')}] {d.get('text', '')}" 
        for d in top_docs
    ])}

def exec_get_github_info(args: Dict[str, Any]) -> Dict[str, Any]:
    return get_github_bundle()

def exec_get_repo_details(args: Dict[str, Any]) -> Dict[str, Any]:
    return get_project_details(args.get("repo_name", ""))

TOOL_EXECUTOR = {
    "search_resume": track("search_resume", exec_search_resume),
    "get_github_info": track("get_github_info", exec_get_github_info),
    "get_repo_details": track("get_repo_details", exec_get_repo_details),
}

# --- 3. Main Pipeline ---
def answer_question(question: str) -> Dict[str, Any]:
    executed_tools.clear() # Reset for this specific question

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    answer = chat_with_tools(messages=messages, tools=TOOLS, tool_executor=TOOL_EXECUTOR)

    # Derive sources and used_github from the ACTUAL tools called
    sources = []
    used_github = False

    if "search_resume" in executed_tools:
        sources.append("resume & education")
    if "get_github_info" in executed_tools or "get_repo_details" in executed_tools:
        sources.append("GitHub (live fetch)")
        used_github = True

    return {
        "answer": answer,
        "sources": sources,
        "used_github": used_github
    }

if __name__ == "__main__":
    print("Testing RAG pipeline with tool calling...\n")
    for q in ["What is Aditya's CGPA?", "What is his most recent project?"]:
        print(f"Q: {q}")
        res = answer_question(q)
        print(f"Answer: {res['answer'][:100]}...")
        print(f"Sources: {res['sources']} | Used GitHub: {res['used_github']}\n")
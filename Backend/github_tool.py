# ============================================================
# FILE: Backend/github_tool.py
# PURPOSE: Fetch live GitHub data for the tool-calling agent.
# ============================================================

import requests
from typing import Dict, Any, List

try:
    from Backend.config import GITHUB_USERNAME, GITHUB_TOKEN
except ImportError:
    from config import GITHUB_USERNAME, GITHUB_TOKEN

GITHUB_API_URL = "https://api.github.com"
HEADERS = {"Accept": "application/vnd.github+json"}
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

def _get_json(url: str) -> Any:
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        print(f"[github] error: {e}")
        return None

def _short_date(val: str) -> str:
    return (val or "")[:10]

def _get_readme(repo: str) -> str:
    try:
        r = requests.get(f"{GITHUB_API_URL}/repos/{GITHUB_USERNAME}/{repo}/readme", 
                         headers={**HEADERS, "Accept": "application/vnd.github.raw"}, timeout=15)
        return r.text[:2000] if r.status_code == 200 else "No README."
    except:
        return "No README."

def get_github_bundle() -> Dict[str, Any]:
    """Fetches profile README, top repos, and latest commit."""
    repos = _get_json(f"{GITHUB_API_URL}/users/{GITHUB_USERNAME}/repos?per_page=5&sort=pushed&direction=desc") or []
    
    projects = []
    for repo in repos:
        if repo.get("fork"): continue
        projects.append({
            "name": repo["name"],
            "description": repo.get("description") or "No description.",
            "language": repo.get("language") or "Unknown",
            "pushed_at": _short_date(repo.get("pushed_at")),
            "url": repo["html_url"]
        })
        
    latest_commit = {}
    if projects:
        commits = _get_json(f"{GITHUB_API_URL}/repos/{GITHUB_USERNAME}/{projects[0]['name']}/commits?per_page=1")
        if commits and isinstance(commits, list):
            c = commits[0].get("commit", {}).get("author", {})
            latest_commit = {"date": _short_date(c.get("date")), "message": commits[0]["commit"]["message"].split("\n")[0][:100]}

    profile_readme = _get_readme(GITHUB_USERNAME)

    return {
        "profile_readme": profile_readme,
        "repositories": projects[:5],
        "latest_commit": latest_commit
    }

def get_project_details(repo_name: str) -> Dict[str, Any]:
    """Fetches deep details for one specific repo."""
    meta = _get_json(f"{GITHUB_API_URL}/repos/{GITHUB_USERNAME}/{repo_name}") or {}
    return {
        "name": repo_name,
        "description": meta.get("description", ""),
        "language": meta.get("language", ""),
        "pushed_at": _short_date(meta.get("pushed_at")),
        "readme": _get_readme(repo_name),
        "languages": _get_json(f"{GITHUB_API_URL}/repos/{GITHUB_USERNAME}/{repo_name}/languages") or {}
    }
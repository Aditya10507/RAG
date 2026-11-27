# ============================================================
# FILE: Backend/llm.py
# PURPOSE: Groq LLM layer with native tool-calling support.
# ============================================================
#
# This file does NOT decide which tool to use.
# It only provides the mechanism:
#
#   1. Send messages + available tools to Groq.
#   2. If Groq asks for a tool, execute that tool.
#   3. Send the tool result back to Groq.
#   4. Let Groq generate the final natural answer.
#
# Important design choice:
# We are NOT using LangChain here.
# We are using Groq's OpenAI-compatible tool-calling API directly.
# This keeps the system lightweight, explainable, and debuggable.
#
# All logs are ASCII-only because this file may run inside uvicorn
# on Windows, where emoji can cause encoding issues.
# ============================================================


# ============================================================
# PART 1 — IMPORTS AND CONFIG
# ============================================================

import json
import requests

from typing import Any, Callable, Dict, List, Optional

# Load shared settings from config.py
try:
    from Backend.config import GROQ_API_KEY, GROQ_MODEL
except ImportError:
    from config import GROQ_API_KEY, GROQ_MODEL


# ============================================================
# PART 2 — GROQ API SETUP
# ============================================================

# Groq uses an OpenAI-compatible chat endpoint.
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Authorization header using the secret API key.
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {GROQ_API_KEY}",
}


# ============================================================
# PART 3 — MODEL CHAIN
# ============================================================

def _clean_model_name(value: str) -> str:
    """
    Defensive helper.

    If someone accidentally writes:
        GROQ_MODEL=GROQ_MODEL=openai/gpt-oss-120b

    this extracts only:
        openai/gpt-oss-120b

    This prevents one .env typo from poisoning the whole LLM layer.
    """
    value = (value or "").strip()

    if "=" in value:
        value = value.split("=")[-1].strip()

    return value


# Preferred tool-capable models.
# The model from .env is tried first, then known good fallbacks.
PREFERRED_MODELS = [
    GROQ_MODEL,
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

# Build a clean, duplicate-free model chain.
MODEL_CHAIN: List[str] = []

for raw_model in PREFERRED_MODELS:
    model = _clean_model_name(raw_model)

    if not model:
        continue

    if model not in MODEL_CHAIN:
        MODEL_CHAIN.append(model)

# Final safety fallback.
if not MODEL_CHAIN:
    MODEL_CHAIN = ["openai/gpt-oss-20b"]


# ============================================================
# PART 4 — TOOL-CALLING LIMITS
# ============================================================

# Maximum number of tool rounds.
# One round means:
#   model asks for tool -> we execute tool -> we send result back.
#
# 3 is enough for normal assistant behaviour:
#   example:
#   1. search resume
#   2. get GitHub snapshot
#   3. final answer
MAX_TOOL_ROUNDS = 3

# Tool results can become large.
# We cap them so the LLM context does not explode.
MAX_TOOL_RESULT_CHARS = 6000

# Temperature for tool-use reliability.
# Lower than normal chat because we want stable tool arguments.
TOOL_TEMPERATURE = 0.4

# Temperature for final natural answer.
ANSWER_TEMPERATURE = 0.6

# Max output tokens.
MAX_TOKENS = 2048


# ============================================================
# PART 5 — LOW-LEVEL GROQ REQUEST HELPER
# ============================================================

def _post_to_groq(payload: Dict[str, Any]) -> Optional[requests.Response]:
    """
    Sends one payload to Groq and returns the response object.

    Returns None only if the request itself fails, for example:
    - no internet
    - DNS failure
    - timeout
    """

    try:
        response = requests.post(
            GROQ_CHAT_URL,
            headers=HEADERS,
            json=payload,
            timeout=60,
        )

        return response

    except Exception as error:
        print(f"[llm] request exception: {error}")
        return None


def _extract_content(response_json: Dict[str, Any]) -> str:
    """
    Extracts normal text content from a Groq response.

    Groq/OpenAI format:
    {
        "choices": [
            {
                "message": {
                    "content": "..."
                }
            }
        ]
    }
    """

    choices = response_json.get("choices", [])

    if not choices:
        return ""

    message = choices[0].get("message", {})
    content = message.get("content", "")

    return (content or "").strip()


def _extract_tool_calls(response_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extracts tool calls from a Groq response.

    If the model decided to use a tool, the response contains:

    {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "...",
                            "type": "function",
                            "function": {
                                "name": "...",
                                "arguments": "{...}"
                            }
                        }
                    ]
                }
            }
        ]
    }
    """

    choices = response_json.get("choices", [])

    if not choices:
        return []

    message = choices[0].get("message", {})
    tool_calls = message.get("tool_calls") or []

    return tool_calls


def _extract_assistant_message(response_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns the full assistant message object.

    We need this because when the model asks for tools,
    we must append the assistant message back into the conversation
    before adding tool results.
    """

    choices = response_json.get("choices", [])

    if not choices:
        return {}

    return choices[0].get("message", {}) or {}


# ============================================================
# PART 6 — SIMPLE CHAT WITHOUT TOOLS
# ============================================================

def _chat_without_tools(messages: List[Dict[str, str]]) -> str:
    """
    Simple fallback chat path.

    Used when no tools are provided.
    This keeps generate_answer() working for basic tests.
    """

    if not GROQ_API_KEY:
        return "Authentication failed. Check GROQ_API_KEY in .env."

    for model in MODEL_CHAIN:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": ANSWER_TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        }

        print(f"[llm] trying model without tools: {model}")

        response = _post_to_groq(payload)

        if response is None:
            continue

        if response.status_code == 200:
            answer = _extract_content(response.json())

            if answer:
                print(f"[llm] model answered: {model}")
                return answer

            print(f"[llm] model {model} returned empty content.")
            continue

        if response.status_code == 401:
            print(f"[llm] 401 unauthorized: {response.text[:300]}")
            return "Authentication failed. Check GROQ_API_KEY in .env."

        print(
            f"[llm] model {model} failed with status {response.status_code}: "
            f"{response.text[:300]}"
        )

    return "I am temporarily unable to respond. Please try again in a moment."


# ============================================================
# PART 7 — TOOL EXECUTION
# ============================================================

def _execute_tool_call(
    tool_call: Dict[str, Any],
    tool_executor: Dict[str, Callable[[Dict[str, Any]], Any]],
) -> Dict[str, Any]:
    """
    Executes one tool call requested by the model.

    A tool_call looks like:

    {
        "id": "call_abc123",
        "type": "function",
        "function": {
            "name": "get_github_snapshot",
            "arguments": "{}"
        }
    }

    The arguments field is a JSON string, not a Python dict.
    So we parse it using json.loads().
    """

    function_object = tool_call.get("function", {})
    tool_name = function_object.get("name", "")
    arguments_raw = function_object.get("arguments") or "{}"

    # Parse arguments safely.
    try:
        arguments = json.loads(arguments_raw)
    except Exception as error:
        print(f"[llm] invalid JSON arguments for {tool_name}: {error}")
        arguments = {}

    # Find the Python function that implements this tool.
    executor = tool_executor.get(tool_name)

    if executor is None:
        return {
            "error": f"Tool '{tool_name}' is not available."
        }

    # Execute the tool.
    try:
        result = executor(arguments)
        return result

    except Exception as error:
        print(f"[llm] tool {tool_name} raised an error: {error}")
        return {
            "error": f"Tool '{tool_name}' failed: {error}"
        }


def _tool_result_to_message(
    tool_call: Dict[str, Any],
    result: Any,
) -> Dict[str, str]:
    """
    Converts a tool result into the message format Groq expects.

    Groq/OpenAI tool result format:

    {
        "role": "tool",
        "tool_call_id": "call_abc123",
        "name": "tool_name",
        "content": "JSON string result"
    }
    """

    function_object = tool_call.get("function", {})
    tool_name = function_object.get("name", "")
    tool_call_id = tool_call.get("id", "")

    # Convert result to JSON text.
    try:
        content = json.dumps(result, ensure_ascii=False)
    except Exception:
        content = str(result)

    # Cap size so large GitHub READMEs do not overwhelm the context.
    if len(content) > MAX_TOOL_RESULT_CHARS:
        content = content[:MAX_TOOL_RESULT_CHARS] + "... [truncated]"

    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": tool_name,
        "content": content,
    }


# ============================================================
# PART 8 — ONE MODEL ATTEMPT WITH TOOLS
# ============================================================

def _try_model_with_tools(
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_executor: Dict[str, Callable[[Dict[str, Any]], Any]],
) -> Dict[str, Any]:
    """
    Attempts the full tool-calling loop using one model.

    Returns:
    {
        "status": "answer",
        "answer": "..."
    }

    or:
    {
        "status": "auth_error"
    }

    or:
    {
        "status": "model_error"
    }
    """

    # Work on a copy so we do not mutate the caller's message list.
    working_messages = list(messages)

    for round_index in range(MAX_TOOL_ROUNDS):
        payload = {
            "model": model,
            "messages": working_messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": TOOL_TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        }

        print(f"[llm] round {round_index + 1}: asking {model} with tools")

        response = _post_to_groq(payload)

        if response is None:
            return {"status": "model_error"}

        # Success response.
        if response.status_code == 200:
            response_json = response.json()
            assistant_message = _extract_assistant_message(response_json)
            tool_calls = assistant_message.get("tool_calls") or []

            # Case 1: model gave a final answer, no tool needed.
            if not tool_calls:
                answer = _extract_content(response_json)

                if answer:
                    print(f"[llm] {model} produced final answer.")
                    return {
                        "status": "answer",
                        "answer": answer,
                    }

                print(f"[llm] {model} returned empty final answer.")
                return {"status": "model_error"}

            # Case 2: model requested one or more tools.
            #
            # We must append the assistant message containing tool_calls
            # before appending tool results. This preserves conversation
            # structure required by OpenAI/Groq format.
            working_messages.append({
                "role": "assistant",
                "content": assistant_message.get("content"),
                "tool_calls": tool_calls,
            })

            print(f"[llm] {model} requested {len(tool_calls)} tool call(s).")

            for tool_call in tool_calls:
                function_name = tool_call.get("function", {}).get("name", "")
                print(f"[llm] executing tool: {function_name}")

                result = _execute_tool_call(tool_call, tool_executor)
                tool_message = _tool_result_to_message(tool_call, result)

                working_messages.append(tool_message)

            # Continue loop so model can answer using tool results,
            # or request another tool if needed.
            continue

        # True authentication failure. No point trying other models.
        if response.status_code == 401:
            print(f"[llm] 401 unauthorized: {response.text[:300]}")
            return {"status": "auth_error"}

        # Other errors: 403 model not allowed, 404 model not found,
        # 429 rate limit, 5xx server issue.
        # Let caller try next model.
        print(
            f"[llm] {model} failed with status {response.status_code}: "
            f"{response.text[:300]}"
        )
        return {"status": "model_error"}

    # If we used all tool rounds but still did not get a final answer,
    # make one final request without tools.
    #
    # This is useful if the model keeps requesting tools.
    # The final call forces it to answer from the tool results already
    # present in working_messages.
    print(f"[llm] max tool rounds reached for {model}; asking final answer")

    final_payload = {
        "model": model,
        "messages": working_messages,
        "temperature": ANSWER_TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }

    response = _post_to_groq(final_payload)

    if response is not None and response.status_code == 200:
        answer = _extract_content(response.json())

        if answer:
            print(f"[llm] {model} produced final answer after tool rounds.")
            return {
                "status": "answer",
                "answer": answer,
            }

    return {"status": "model_error"}


# ============================================================
# PART 9 — MAIN TOOL-CALLING FUNCTION
# ============================================================

def chat_with_tools(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_executor: Dict[str, Callable[[Dict[str, Any]], Any]],
) -> str:
    """
    Main entry point for tool-capable LLM conversation.

    Parameters:
    messages:
        Normal chat messages:
        [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."}
        ]

    tools:
        Groq/OpenAI-style tool schemas.
        Example:
        [
            {
                "type": "function",
                "function": {
                    "name": "get_github_snapshot",
                    "description": "...",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
        ]

    tool_executor:
        Python functions mapped by tool name.
        Example:
        {
            "get_github_snapshot": lambda args: github_tool.get_github_bundle()
        }

    Returns:
        Final answer string.
    """

    if not GROQ_API_KEY:
        return "Authentication failed. Check GROQ_API_KEY in .env."

    # If no tools are provided, use simple chat.
    if not tools:
        return _chat_without_tools(messages)

    # Try each model until one produces a final answer.
    for model in MODEL_CHAIN:
        print(f"[llm] attempting tool-calling model: {model}")

        outcome = _try_model_with_tools(
            model=model,
            messages=messages,
            tools=tools,
            tool_executor=tool_executor,
        )

        if outcome["status"] == "answer":
            return outcome["answer"]

        if outcome["status"] == "auth_error":
            return "Authentication failed. Check GROQ_API_KEY in .env."

        # model_error -> try next model.

    return "I am temporarily unable to respond. Please try again in a moment."


# ============================================================
# PART 10 — BACKWARD-COMPATIBLE SIMPLE ANSWER FUNCTION
# ============================================================

def generate_answer(messages: List[Dict[str, str]]) -> str:
    """
    Simple non-tool answer generator.

    This keeps older test code working.
    The new RAG pipeline will use chat_with_tools() instead.
    """

    return _chat_without_tools(messages)


# ============================================================
# PART 11 — QUICK TEST
# ============================================================

if __name__ == "__main__":
    print("Testing Groq LLM with native tool calling...\n")

    print(f"Key loaded : {'YES' if GROQ_API_KEY else 'NO'}")
    print(f".env model : '{GROQ_MODEL}'")
    print(f"Model chain: {MODEL_CHAIN}")
    print("-" * 50)

    # Define one tiny test tool.
    # This tool is not part of the real assistant.
    # It only proves that Groq can request a tool and we can execute it.
    test_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_date",
                "description": "Returns the current date. Use this when the answer needs today's date.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        }
    ]

    def get_current_date(args: Dict[str, Any]) -> Dict[str, str]:
        """
        Dummy tool for testing.
        Returns a fixed date so the test does not depend on system clock.
        """
        return {
            "date": "2026-11-27"
        }

    test_executor = {
        "get_current_date": get_current_date,
    }

    test_messages = [
        {
            "role": "system",
            "content": "You are a test assistant. Use available tools when needed. Answer naturally.",
        },
        {
            "role": "user",
            "content": "What is today's date? Use the available tool if helpful.",
        },
    ]

    answer = chat_with_tools(
        messages=test_messages,
        tools=test_tools,
        tool_executor=test_executor,
    )

    print("\nFinal test answer:")
    print(f"[llm] {answer}")
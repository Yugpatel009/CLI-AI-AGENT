import os

import ollama
from ollama import Client
from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception):
    pass


def _normalize_host(host):
    host = (host or "http://localhost:11434").strip().strip("\"'")

    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"

    if "0.0.0.0" in host:
        host = host.replace("0.0.0.0", "127.0.0.1")

    return host


OLLAMA_HOST = _normalize_host(os.getenv("OLLAMA_HOST", "http://localhost:11434"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip().strip("\"'")

client = Client(
    host=OLLAMA_HOST,
)


def _message_to_dict(message):
    """Convert an Ollama message response to a plain serializable dict."""
    result = {"role": "assistant"}

    # Handle both dict-like and attribute access (ollama lib versions vary)
    if isinstance(message, dict):
        content = message.get("content", "")
        tool_calls_raw = message.get("tool_calls", None)
    else:
        content = getattr(message, "content", "")
        tool_calls_raw = getattr(message, "tool_calls", None)

    result["content"] = content or ""

    if tool_calls_raw:
        tool_calls = []
        for tc in tool_calls_raw:
            if isinstance(tc, dict):
                tc_id = tc.get("id") or f"call_{len(tool_calls)}"
                func = tc.get("function", {})
                tool_calls.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": func.get("name", ""),
                        "arguments": func.get("arguments", {})
                    }
                })
            else:
                tc_id = getattr(tc, "id", None) or f"call_{len(tool_calls)}"
                func = getattr(tc, "function", None)
                if func is None:
                    continue
                if isinstance(func, dict):
                    func_name = func.get("name", "")
                    func_args = func.get("arguments", {})
                else:
                    func_name = getattr(func, "name", "")
                    func_args = getattr(func, "arguments", {})
                if not isinstance(func_args, dict):
                    func_args = dict(func_args)
                tool_calls.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": func_name,
                        "arguments": func_args,
                    }
                })
        if tool_calls:
            result["tool_calls"] = tool_calls

    return result


def generate(messages, tools=None):
    """
    Send messages to the LLM and return the response as a plain dict.

    Args:
        messages: List of message dicts with 'role' and 'content'.
        tools: Optional list of tool schemas for function calling.

    Returns:
        dict with keys: "role", "content", and optionally "tool_calls".
        Each tool_call is: {"function": {"name": str, "arguments": dict}}
    """
    if not OLLAMA_MODEL:
        raise LLMError("OLLAMA_MODEL is not set. Add it to .env, for example: OLLAMA_MODEL=llama3.1:8b")

    if OLLAMA_MODEL.startswith("claude"):
        from llm.anthropic_client import generate_anthropic
        return generate_anthropic(OLLAMA_MODEL, messages, tools)

    try:
        kwargs = {"model": OLLAMA_MODEL, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        response = client.chat(**kwargs)
        return _message_to_dict(response["message"])
    except ollama.ResponseError as e:
        raise LLMError(f"Ollama returned an error for model '{OLLAMA_MODEL}': {e.error}")
    except ollama.RequestError as e:
        raise LLMError(
            f"Failed to connect to Ollama at {OLLAMA_HOST}. Start Ollama, then try again. Details: {e}"
        )
    except ConnectionError as e:
        raise LLMError(
            f"Failed to connect to Ollama at {OLLAMA_HOST}. Start Ollama, then try again. Details: {e}"
        )
    except Exception as e:
        raise LLMError(f"LLM generation failed: {str(e)}")

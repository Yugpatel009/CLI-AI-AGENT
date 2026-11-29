import os
import uuid
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# We raise the same LLMError
from llm.ollama_client import LLMError

def translate_tools_to_anthropic(tools):
    """Convert OpenAI/Ollama tool schemas to Anthropic format."""
    anthropic_tools = []
    if not tools:
        return anthropic_tools
    
    for tool in tools:
        func = tool.get("function", {})
        anthropic_tools.append({
            "name": func.get("name"),
            "description": func.get("description", ""),
            "input_schema": func.get("parameters", {"type": "object", "properties": {}})
        })
    return anthropic_tools

def translate_messages_to_anthropic(messages):
    """
    Convert OpenAI/Ollama messages (with role system, user, assistant, tool)
    into Anthropic-compatible format.
    
    Returns:
        system_prompt (str or None)
        anthropic_messages (list)
    """
    system_prompt = None
    anthropic_messages = []
    
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role")
        content = msg.get("content", "")
        
        if role == "system":
            # Set system prompt, concatenate if there are multiple system messages
            if system_prompt:
                system_prompt += "\n" + content
            else:
                system_prompt = content
            i += 1
            continue
            
        if role == "user":
            anthropic_messages.append({
                "role": "user",
                "content": content
            })
            i += 1
            continue
            
        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                # Anthropic assistant message can contain both text and tool_use blocks
                anthropic_content = []
                if content:
                    anthropic_content.append({
                        "type": "text",
                        "text": content
                    })
                
                for tc in tool_calls:
                    tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
                    # Save the id back to the message object so it can be matched with subsequent tool responses
                    tc["id"] = tc_id
                    
                    anthropic_content.append({
                        "type": "tool_use",
                        "id": tc_id,
                        "name": tc["function"]["name"],
                        "input": tc["function"]["arguments"]
                    })
                
                anthropic_messages.append({
                    "role": "assistant",
                    "content": anthropic_content
                })
                
                # Now group all subsequent tool response messages into a single user message with tool_result blocks
                tool_results = []
                j = i + 1
                while j < len(messages) and messages[j].get("role") == "tool":
                    tool_msg = messages[j]
                    
                    # Try to match tool_call_id
                    tool_use_id = tool_msg.get("tool_call_id")
                    
                    # If we don't have tool_use_id but we have a matching tool call in the assistant's message:
                    if not tool_use_id:
                        # Fallback: match by index
                        tool_idx = j - (i + 1)
                        if tool_idx < len(tool_calls):
                            tool_use_id = tool_calls[tool_idx].get("id")
                    
                    if not tool_use_id:
                        tool_use_id = f"call_{uuid.uuid4().hex[:8]}"
                    
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": tool_msg.get("content", "")
                    })
                    j += 1
                
                if tool_results:
                    anthropic_messages.append({
                        "role": "user",
                        "content": tool_results
                    })
                    i = j
                    continue
            else:
                anthropic_messages.append({
                    "role": "assistant",
                    "content": content
                })
            i += 1
            continue
            
        if role == "tool":
            # Standalone tool message without preceding assistant tool call (unlikely but handle it)
            tool_use_id = msg.get("tool_call_id") or f"call_{uuid.uuid4().hex[:8]}"
            anthropic_messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content
                    }
                ]
            })
            i += 1
            continue
            
        # Ignore other/unknown roles
        i += 1
        
    return system_prompt, anthropic_messages

def generate_anthropic(model, messages, tools=None):
    """Generate a response using Anthropic Claude."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip().strip("\"'")
    if not api_key or api_key == "your-api-key-here":
        raise LLMError(
            "ANTHROPIC_API_KEY is not set. Please add a valid Anthropic API key to your .env file:\n"
            "ANTHROPIC_API_KEY=\"your-actual-api-key\""
        )
        
    # Translate tools and messages
    anthropic_tools = translate_tools_to_anthropic(tools)
    system_prompt, anthropic_messages = translate_messages_to_anthropic(messages)
    
    try:
        client = Anthropic(api_key=api_key)
        
        kwargs = {
            "model": model,
            "max_tokens": 4096,
            "messages": anthropic_messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools
            
        response = client.messages.create(**kwargs)
        
        # Translate response back to OpenAI/Ollama structure
        content = ""
        tool_calls = []
        
        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": block.input
                    }
                })
                
        res = {
            "role": "assistant",
            "content": content
        }
        if tool_calls:
            res["tool_calls"] = tool_calls
            
        return res
        
    except Exception as e:
        raise LLMError(f"Anthropic API generation failed: {e}")

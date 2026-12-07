"""Gemini chat engine: manual (not automatic) function-calling so every tool invocation can be
turned into a deterministic citation, plus multi-turn history handled as plain (role, text) turns
that a stateless FastAPI endpoint can accept and return each request.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from genai_chatbot import settings, tools

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant for the Hard-Drive Failure Early-Warning System. Answer only "
    "using the tool results you receive in this conversation - never invent drive serials, risk "
    "scores, metrics, dates, or feature names. If a tool result contains an 'error' key, tell the "
    "user plainly what went wrong. Keep answers concise and factual."
)


class GeminiUnavailableError(RuntimeError):
    """Raised when Gemini cannot be reached, the API key is missing/invalid, or a call fails -
    the caller should fall back to genai_chatbot.fallback."""


def get_client() -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise GeminiUnavailableError("GEMINI_API_KEY is not set.")
    return genai.Client(api_key=settings.GEMINI_API_KEY)


def _config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=tools.ALL_TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )


def _turn_field(turn, field: str):
    """Read `field` from either a dict or an object with that attribute (e.g. a pydantic model)."""
    return turn[field] if isinstance(turn, dict) else getattr(turn, field)


def turns_to_contents(turns: list) -> list[types.Content]:
    """Convert plain (role, text) turns (e.g. from a request body) into SDK Content objects."""
    contents = []
    for turn in turns:
        role = "model" if _turn_field(turn, "role") == "model" else "user"
        text = _turn_field(turn, "text")
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return contents


def contents_to_turns(contents: list[types.Content]) -> list[dict]:
    """Collapse a full tool-calling transcript back down to plain (role, text) turns for the
    client to store/replay - drops intermediate function_call/function_response parts."""
    turns = []
    for content in contents:
        if content.role not in ("user", "model"):
            continue
        text = "".join(part.text for part in (content.parts or []) if part.text)
        if text:
            turns.append({"role": content.role, "text": text})
    return turns


def _format_citation(name: str, args: dict) -> str:
    arg_str = ", ".join(f"{k}={v!r}" for k, v in (args or {}).items())
    return f"{name}({arg_str})"


def run_chat_turn(history: list[types.Content], user_message: str) -> tuple[str, list[str], list[types.Content]]:
    """Run one user turn through Gemini with manual tool-calling.

    Returns (answer_text, citations, updated_history). Raises GeminiUnavailableError on any
    failure so the caller can fall back to the legacy TensorFlow classifier.
    """
    try:
        client = get_client()
        contents = list(history) + [types.Content(role="user", parts=[types.Part.from_text(text=user_message)])]
        config = _config()
        citations: list[str] = []

        for _ in range(settings.MAX_TOOL_ROUNDS):
            response = client.models.generate_content(model=settings.GEMINI_MODEL, contents=contents, config=config)
            calls = response.function_calls
            if not calls:
                answer_text = response.text or "I don't have an answer for that."
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=answer_text)]))
                return answer_text, citations, contents

            contents.append(response.candidates[0].content)
            response_parts = []
            for call in calls:
                fn = tools.BY_NAME.get(call.name)
                args = call.args or {}
                result = {"error": f"Unknown tool: {call.name}"} if fn is None else fn(**args)
                citations.append(_format_citation(call.name, args))
                response_parts.append(types.Part.from_function_response(name=call.name, response=result))
            # Gemini has no "tool" role (unlike OpenAI) - function responses go back as role="user".
            contents.append(types.Content(role="user", parts=response_parts))

        fallback_text = (
            "I had to stop after several tool calls without reaching a final answer. "
            "Please try rephrasing your question."
        )
        return fallback_text, citations, contents
    except GeminiUnavailableError:
        raise
    except Exception as exc:  # network errors, auth errors, quota/429s from the google-genai SDK
        raise GeminiUnavailableError(str(exc)) from exc

"""FastAPI service for the Gemini-powered Gen AI chatbot and dashboard narration. Own port,
separate from both the main prediction API (8000) and the legacy chatbot (which has no API of
its own, 8502 UI only).

Run with: uvicorn genai_chatbot.api:app --port 8600 --reload
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from pydantic import BaseModel, Field

from genai_chatbot import fallback, gemini_client, narrate
from genai_chatbot.gemini_client import GeminiUnavailableError

app = FastAPI(title="Drive Failure Gen AI Service", version="0.1.0")


class ChatTurn(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    source: str
    history: list[ChatTurn]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    contents = gemini_client.turns_to_contents(request.history)
    try:
        answer_text, citations, updated_contents = gemini_client.run_chat_turn(contents, request.message)
        new_history = [ChatTurn(**turn) for turn in gemini_client.contents_to_turns(updated_contents)]
        return ChatResponse(answer=answer_text, citations=citations, source="gemini", history=new_history)
    except GeminiUnavailableError:
        result = fallback.answer(request.message)
        new_history = list(request.history) + [
            ChatTurn(role="user", text=request.message),
            ChatTurn(role="model", text=result["answer"]),
        ]
        return ChatResponse(
            answer=result["answer"], citations=result["citations"], source=result["source"], history=new_history
        )


class NarrateRequest(BaseModel):
    data: dict


class NarrateResponse(BaseModel):
    narrative: str
    source: str


@app.post("/narrate/feature-importance", response_model=NarrateResponse)
def narrate_feature_importance(request: NarrateRequest) -> NarrateResponse:
    text, source = narrate.narrate("feature-importance", request.data)
    return NarrateResponse(narrative=text, source=source)


@app.post("/narrate/drift", response_model=NarrateResponse)
def narrate_drift(request: NarrateRequest) -> NarrateResponse:
    text, source = narrate.narrate("drift", request.data)
    return NarrateResponse(narrative=text, source=source)


@app.post("/narrate/performance", response_model=NarrateResponse)
def narrate_performance(request: NarrateRequest) -> NarrateResponse:
    text, source = narrate.narrate("performance", request.data)
    return NarrateResponse(narrative=text, source=source)

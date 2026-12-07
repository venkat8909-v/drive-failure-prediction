"""True fallback path: when Gemini is unavailable, answer using the EXISTING TensorFlow intent
classifier + dialogue manager + template responses from chatbot/ (imported read-only, unmodified).
Every fallback answer carries an explicit citation so the caller/UI can show the user that an LLM
did NOT produce this particular answer.
"""

from __future__ import annotations

from chatbot import dialogue_manager, entities as entity_extractor, nlu, responses
from chatbot.settings import DEFAULT_CONFIDENCE_THRESHOLD

from genai_chatbot import settings

FALLBACK_CITATION = (
    "\u26a0\ufe0f Gemini was unavailable - this answer was produced by the legacy TensorFlow "
    "intent classifier (chatbot/nlu.py, variant={variant}), not by an LLM."
)
NO_MODEL_MESSAGE = (
    "Gemini is unavailable and no trained legacy chatbot model was found either "
    "(run `python chatbot/train.py` first). Please try again later."
)


def answer(user_message: str, variant: str = "simple") -> dict:
    """Run the legacy classify -> extract -> handle -> render pipeline for one message.

    Always returns an envelope with `source` set to 'fallback' (or 'fallback_unavailable' if the
    legacy model itself isn't trained) and a citation stating the fallback was used.
    """
    if not nlu.artifacts_available():
        return {
            "answer": NO_MODEL_MESSAGE,
            "citations": [FALLBACK_CITATION.format(variant=variant) + " (no trained model artifacts found)"],
            "source": "fallback_unavailable",
        }

    intent, confidence = nlu.predict_intent(user_message, variant=variant)
    if confidence < DEFAULT_CONFIDENCE_THRESHOLD:
        text = responses.render("fallback", {})
    else:
        entities = entity_extractor.extract_entities(user_message)
        context = dialogue_manager.handle(intent, entities, settings.DEFAULT_MAIN_API_URL)
        text = responses.render(intent, context)

    return {
        "answer": text,
        "citations": [FALLBACK_CITATION.format(variant=variant)],
        "source": "fallback",
        "intent": intent,
        "confidence": confidence,
    }

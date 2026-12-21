"""Prompts for every method, the target format, and the output parser."""

import json
import re

from .taxonomy import INTENT_TO_QUEUE, QUEUES

# The fine-tuned model gets no label list: the taxonomy lives in the adapter weights.
FT_SYSTEM = (
    "You route banking support tickets. "
    'Reply with one JSON object: {"queue": "...", "intent": "..."}.'
)


def target_json(intent: str) -> str:
    return json.dumps({"queue": INTENT_TO_QUEUE[intent], "intent": intent})


def taxonomy_block() -> str:
    return "\n".join(f"{queue}: {', '.join(intents)}" for queue, intents in QUEUES.items())


def prompted_system(examples: list[dict] | None = None) -> str:
    """System prompt for the un-tuned model: instructions, the full taxonomy, optional examples."""
    parts = [
        "You route banking support tickets. Pick the single intent that best matches "
        "the customer's message, and the queue that intent belongs to.",
        "Queues and their intents (queue: intent, intent, ...):",
        taxonomy_block(),
        "Reply with one JSON object and nothing else, copying the names exactly:\n"
        '{"queue": "<queue>", "intent": "<intent>"}',
    ]
    if examples:
        parts.append("Examples:\n" + format_examples(examples))
    return "\n\n".join(parts)


def format_examples(examples: list[dict]) -> str:
    return "\n".join(f"Ticket: {e['text']}\n{target_json(e['intent'])}" for e in examples)


def ft_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": FT_SYSTEM}, {"role": "user", "content": text}]


def prompted_messages(text: str, system: str, retrieved: list[dict] | None = None) -> list[dict]:
    user = text
    if retrieved:
        user = (
            "Similar tickets that were already routed:\n"
            + format_examples(retrieved)
            + f"\n\nNow route this ticket: {text}"
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def parse_output(raw: str) -> dict:
    """Extract {"queue", "intent"} from model output. Missing or malformed -> empty strings."""
    result = {"queue": "", "intent": "", "valid_json": False}
    match = _JSON_RE.search(raw)
    if not match:
        return result
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return result
    if not isinstance(obj, dict):
        return result
    result["valid_json"] = isinstance(obj.get("queue"), str) and isinstance(obj.get("intent"), str)
    for key in ("queue", "intent"):
        if isinstance(obj.get(key), str):
            result[key] = obj[key].strip().lower()
    return result

import json
import re
from typing import TypeVar

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, trim_messages
from loguru import logger
from pydantic import BaseModel, Field

STRUCTURED_OUTPUT_ERROR = "Sorry, the narrator failed to respond. Please try again."
_OBJECT_CREATED = "SYSTEM_EVENT: OBJECT_CREATED: "
WORLD_CREATED = _OBJECT_CREATED + "World"

T = TypeVar("T", bound=BaseModel)

_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_TOKEN_ENCODING = tiktoken.get_encoding("cl100k_base")


def print_message(message: str) -> None:
    print("\n--- Response ---")
    print(message)
    print("--- End Response ---\n")


def split_thinking(text: str) -> tuple[str | None, str]:
    """Return (thinking, visible_text).  thinking is None when no block is found."""
    if not isinstance(text, str):
        return None, str(text) if text else ""
    thinking = "\n\n".join(m.group(1).strip() for m in _RE.finditer(text)) or None
    visible = _RE.sub("", text).strip()
    return thinking, visible


def strip_thinking(text: str) -> str:
    return _RE.sub("", text).strip() if isinstance(text, str) else (str(text) if text else "")


def message_text(msg) -> str:
    """Extract plain text from a message."""
    return getattr(msg, "content", "") or ""


async def invoke_structured(
    llm,
    schema: type[T],
    messages,
    *,
    retries: int = 1,
) -> T:
    """Call with_structured_output with retries; re-raise on failure."""
    structured = llm.with_structured_output(schema)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await structured.ainvoke(messages)
        except Exception as e:
            last_error = e
            logger.error(f"Structured output failed (attempt {attempt + 1}/{retries + 1}): {e}")
    raise last_error  # type: ignore[misc]


def visible_response(messages: list) -> str:
    """Extract user-visible text from the last AIMessage."""
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue
        return strip_thinking(message_text(msg))
    return ""


def count_tokens(messages: list) -> int:
    """Count tokens using cl100k_base (GPT-4 family encoding) as a safe fallback."""
    return sum(4 + len(_TOKEN_ENCODING.encode(getattr(m, "content", ""))) for m in messages)


def _model_message(message: BaseMessage) -> BaseMessage:
    """Keep the live world authoritative without rewriting older transcripts."""
    if not isinstance(message, SystemMessage) or not isinstance(message.content, str):
        return message
    if not message.content.startswith(_OBJECT_CREATED + "{"):
        return message
    # Older saves used the same prefix for both world and character snapshots.
    try:
        payload = json.loads(message.content.removeprefix(_OBJECT_CREATED))
    except json.JSONDecodeError:
        return message
    if isinstance(payload, dict) and "world" in payload:
        return message.model_copy(update={"content": WORLD_CREATED})
    return message


def trim_history(
    messages: list,
    max_tokens: int,
    *,
    include_system: bool = False,
) -> list:
    """Keep the newest messages that fit in ``max_tokens``."""
    return trim_messages(
        [_model_message(message) for message in messages],
        max_tokens=max_tokens,
        token_counter=count_tokens,
        strategy="last",
        start_on="human",
        include_system=include_system,
    )


class EventResponse(BaseModel):
    """Combined archive response: rolling summary plus optional key-event recording."""

    summary: str = Field(
        description=(
            "A neutral 2-5 sentence summary of the story so far. "
            "Include only events from the transcript; do not add new information or continue the narrative."
        )
    )
    title: str = Field(
        description="A title for the story so far. It must be short and enthralling.",
        default="Untitled",
    )
    event: str = Field(
        default="",
        description="Concise one-sentence description of the key event. Empty string when no event to record.",
    )


class StoryResponse(BaseModel):
    """Structured response from story narrator."""

    response: str = Field(description="Narrative or reply (always fill this)")
    character_commands: list[str] = Field(
        default_factory=list,
        description=(
            "One plain-language line per character newly introduced or changed this turn "
            "(e.g. 'Introduce a blacksmith named Gareth' or 'Odysseus just picked up a bow'). "
            "Always name the character explicitly. No ids needed — just describe what happened."
        ),
    )
    add_event: bool = Field(
        default=False,
        description="True if an event worth archiving occurred this turn.",
    )

"""Disk persistence for storyteLLer saves."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

from app.history import user_messages
from app.state.schemas import Story, StoryStep


def save_story(
    story: Story,
    messages: list[BaseMessage],
    phase: str,
    thread_id: str,
    saves_dir: str | Path,
) -> Path:
    """Serialize current session to <saves_dir>/<story_id>.json (overwrites on each turn)."""
    saves_path = Path(saves_dir)
    saves_path.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "save_id": str(uuid.uuid4()),
        "story_id": story.story_id,
        "title": story.title,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "phase": phase,
        "turn": len(user_messages(messages)),
        "story": story.model_dump(mode="json"),
        "messages": [message_to_dict(m) for m in messages],
    }

    file_path = saves_path / f"{story.story_id}.json"
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=saves_path, suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
        temporary_path.replace(file_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return file_path


def load_story(save_path: str | Path) -> dict[str, Any]:
    """Load and return a raw save dict from disk."""
    return json.loads(Path(save_path).read_text(encoding="utf-8"))


def saved_phase(data: dict[str, Any]) -> StoryStep:
    """Infer a missing phase from the world, including a world with only defaults."""
    phase = data.get("phase")
    if phase in ("world", "story"):
        return phase
    story = data.get("story") or {}
    world = story.world if isinstance(story, Story) else story.get("world")
    return "story" if world is not None else "world"


def list_saves(saves_dir: str | Path) -> list[dict[str, Any]]:
    """Return save metadata for all worlds, sorted newest-first."""
    saves_path = Path(saves_dir)
    if not saves_path.exists():
        return []

    saves: list[dict[str, Any]] = []
    for file in saves_path.glob("*.json"):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            saves.append(
                {
                    "story_id": data.get("story_id", ""),
                    "title": data.get("title", "Untitled"),
                    "saved_at": data.get("saved_at", ""),
                    "phase": saved_phase(data),
                    "turn": len(user_messages(reconstruct_messages(data.get("messages", [])))),
                    "path": str(file),
                }
            )
        except Exception:
            continue

    saves.sort(key=lambda s: s["saved_at"], reverse=True)
    return saves


def find_save(saves_dir: str | Path, story_id: str) -> Path | None:
    """Return the save file for story_id, or None. Only matches files list_saves knows about."""
    for save in list_saves(saves_dir):
        if save["story_id"] == story_id:
            return Path(save["path"])
    return None


def reconstruct_messages(raw_messages: list[dict]) -> list:
    """Deserialize a list of message dicts back into LangChain message objects."""
    return messages_from_dict(raw_messages)

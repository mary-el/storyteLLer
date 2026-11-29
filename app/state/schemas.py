import uuid
from typing import Annotated, Any, Literal, NotRequired, Optional, TypeVar

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


class BaseObject(BaseModel):
    object_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class Character(BaseModel):
    """A character in the story. Do not add nonexistent fields."""

    name: str = Field("Unknown", description="The name of the character")
    appearance: str = Field("Unknown", description="The appearance of the character")
    personality: str = Field("Unknown", description="The personality of the character")
    backstory: str = Field("Unknown", description="The backstory of the character")
    goals: str = Field("Unknown", description="The goals of the character")
    abilities: str = Field("Unknown", description="The abilities of the character")
    inventory: str = Field("Empty", description="The inventory of the character")
    relationships: str = Field("Unknown", description="The relationships of the character")
    state: str = Field("Unknown", description="Current state of the character")


class World(BaseModel):
    """A world in the story. Do not add nonexistent fields."""

    name: str = Field("Unknown", description="The name of the world")
    description: str = Field("Unknown", description="The description of the world")
    history: str = Field("Unknown", description="The history of the world")
    culture: str = Field("Unknown", description="The culture of the world")
    technology: str = Field("Unknown", description="The technology of the world")
    politics: str = Field("Unknown", description="The politics of the world")
    economy: str = Field("Unknown", description="The economy of the world")


class CharacterObject(BaseObject):
    character: Character = Field(default_factory=Character)
    locked_fields: list[str] = Field(default_factory=list)


class WorldObject(BaseObject):
    world: World = Field(default_factory=World)


StoryStep = Literal["world", "story"]


class StoryEvent(BaseModel):
    """A key event; turn is its producing user message's one-based position."""

    turn: int
    event: str


class TurnSummary(BaseModel):
    """Summary after a user message, numbered by its one-based position."""

    turn: int
    summary: str
    title: str
    user_message_id: str = ""


class Story(BaseModel):
    """One world, multiple characters, running summary."""

    story_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field("Untitled")
    world: Optional[World] = None
    world_locked_fields: list[str] = Field(default_factory=list)
    characters: list[CharacterObject] = Field(default_factory=list)
    summary: str = Field("None")
    events: list[StoryEvent] = Field(default_factory=list)
    turn_summaries: list[TurnSummary] = Field(default_factory=list)

    def add_character(
        self,
        character: Optional[Character] = None,
        locked_fields: Optional[list[str]] = None,
    ) -> "Story":
        """Return a copy with a new character appended. A new id is always assigned."""
        added = CharacterObject(
            character=character if character is not None else Character(),
            locked_fields=list(locked_fields or []),
        )
        return self.model_copy(update={"characters": [*self.characters, added]})

    def update_character(
        self,
        object_id: str,
        character: Character,
        locked_fields: Optional[list[str]] = None,
    ) -> "Story":
        """Return a copy with that character and its locks replaced. Order is kept."""
        if not any(existing.object_id == object_id for existing in self.characters):
            raise KeyError(object_id)
        replacement = CharacterObject(
            object_id=object_id,
            character=character,
            locked_fields=list(locked_fields or []),
        )
        return self.model_copy(
            update={
                "characters": [
                    replacement if existing.object_id == object_id else existing
                    for existing in self.characters
                ]
            }
        )

    def remove_character(self, object_id: str) -> "Story":
        """Return a copy without the character with this id. Order of the rest is kept."""
        if not any(character.object_id == object_id for character in self.characters):
            raise KeyError(object_id)
        return self.model_copy(
            update={
                "characters": [
                    character for character in self.characters if character.object_id != object_id
                ]
            }
        )


ModelT = TypeVar("ModelT", bound=BaseModel)


def apply_locks(old: ModelT, new: ModelT, locked: list[str]) -> ModelT:
    """Return `new` with every locked field restored from `old`."""
    kept = {f: getattr(old, f) for f in locked if f in type(new).model_fields}
    return new.model_copy(update=kept) if kept else new


def coerce_story(raw: Any) -> Optional[Story]:
    """Normalize checkpoint / wire values into a Story model."""
    if raw is None:
        return None
    if isinstance(raw, Story):
        return raw
    if isinstance(raw, dict):
        return Story.model_validate(raw)
    return None


def _story_reducer(current: Any, update: Any) -> Optional[Story]:
    """Last-write-wins reducer that always coerces to a Story instance."""
    return coerce_story(update if update is not None else current)


class State(MessagesState):
    """State for ObjectGenerator subgraphs and Storyteller graph"""

    status: NotRequired[Literal["created", "in_progress", "extraction_failed"] | None]
    user_id: NotRequired[str]
    generated_object: NotRequired[BaseObject | None]


class StorytellerState(State):
    """Top-level graph state: running story aggregate + pipeline phase."""

    story: NotRequired[Annotated[Optional[Story], _story_reducer]]
    phase: NotRequired[StoryStep]
    # Ephemeral routing metadata written by story_node, read by routing functions
    # and sibling nodes; cleared after each turn.
    _pending_response: NotRequired[str]
    _pending_character_commands: NotRequired[list[str]]
    _pending_add_event: NotRequired[bool]
    # Ephemeral fan-in fields written by archive_node, merged by finalize_turn_node.
    _turn_summary: NotRequired[str]
    _turn_title: NotRequired[str]
    _new_event: NotRequired[Optional[StoryEvent]]

import uuid
from typing import Annotated, Any, Literal, NotRequired, Optional, TypeVar

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema


class BaseObject(BaseModel):
    object_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


def _known(text: str) -> str | None:
    """Return stripped text, or None when blank or the schema's `Unknown` default."""
    text = text.strip()
    return None if not text or text.casefold() == "unknown" else text


def _image_subject(model: BaseModel, required_field: str) -> str | None:
    """List every known text field as `Label: value`, or None without `required_field`."""
    if _known(getattr(model, required_field)) is None:
        return None
    lines = []
    for field in type(model).model_fields:
        value = getattr(model, field)
        if field != "image" and isinstance(value, str) and (known := _known(value)):
            lines.append(f"{field.replace('_', ' ').capitalize()}: {known}")
    return "\n".join(lines)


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
    image: SkipJsonSchema[str | None] = None

    def image_description(self) -> str | None:
        """Known fields as text for image generation; None without an appearance."""
        return _image_subject(self, "appearance")


class World(BaseModel):
    """A world in the story. Do not add nonexistent fields."""

    name: str = Field("Unknown", description="The name of the world")
    description: str = Field("Unknown", description="The description of the world")
    history: str = Field("Unknown", description="The history of the world")
    culture: str = Field("Unknown", description="The culture of the world")
    technology: str = Field("Unknown", description="The technology of the world")
    politics: str = Field("Unknown", description="The politics of the world")
    economy: str = Field("Unknown", description="The economy of the world")
    image: SkipJsonSchema[str | None] = None

    def image_description(self) -> str | None:
        """Known fields as text for image generation; None without a description."""
        return _image_subject(self, "description")


def validate_lock_fields(names: list[str], model: type[World | Character]) -> list[str]:
    """Only editable text fields may be locked."""
    unknown = [name for name in names if name == "image" or name not in model.model_fields]
    if unknown:
        raise ValueError(f"Unknown lock fields: {', '.join(unknown)}")
    return list(names)


class WorldNotFound(ValueError):
    """The story does not yet have a world to edit."""


class CharacterNotFound(KeyError):
    def __init__(self, object_id: str) -> None:
        self.object_id = object_id
        super().__init__(object_id)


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

    def update_world(
        self,
        world: World,
        locked_fields: list[str] | None = None,
        *,
        replace_image: bool = False,
    ) -> "Story":
        """Replace text and locks, keeping the attachment unless explicitly edited."""
        if self.world is None:
            raise WorldNotFound("No world yet. Create one in Chat first.")
        if not replace_image:
            world = world.model_copy(update={"image": self.world.image})
        return self.model_copy(
            update={
                "world": world,
                "world_locked_fields": validate_lock_fields(locked_fields or [], World),
            }
        )

    def find_character(self, object_id: str) -> CharacterObject | None:
        return next((entry for entry in self.characters if entry.object_id == object_id), None)

    def image_target(self, object_id: str | None = None) -> World | Character:
        """Return the world, or the character with `object_id`, that an image belongs to."""
        if self.world is None:
            raise WorldNotFound("No world yet. Create one in Chat first.")
        if object_id is None:
            return self.world
        entry = self.find_character(object_id)
        if entry is None:
            raise CharacterNotFound(object_id)
        return entry.character

    def with_image(self, filename: str | None, object_id: str | None = None) -> "Story":
        """Return a copy with one record's attachment replaced, or cleared with None."""
        record = self.image_target(object_id).model_copy(update={"image": filename})
        if object_id is None:
            return self.model_copy(update={"world": record})
        return self.model_copy(
            update={
                "characters": [
                    (
                        entry.model_copy(update={"character": record})
                        if entry.object_id == object_id
                        else entry
                    )
                    for entry in self.characters
                ]
            }
        )

    def add_character(
        self,
        character: Optional[Character] = None,
        locked_fields: Optional[list[str]] = None,
    ) -> "Story":
        """Return a copy with a new character appended. A new id is always assigned."""
        added = CharacterObject(
            character=character.model_copy(update={"image": None}) if character else Character(),
            locked_fields=list(locked_fields or []),
        )
        return self.model_copy(update={"characters": [*self.characters, added]})

    def update_character(
        self,
        object_id: str,
        character: Character,
        locked_fields: Optional[list[str]] = None,
        *,
        replace_image: bool = False,
    ) -> "Story":
        """Return a copy preserving the character's position and any unedited image."""
        current = self.find_character(object_id)
        if current is None:
            raise CharacterNotFound(object_id)
        if not replace_image:
            character = character.model_copy(update={"image": current.character.image})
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
        if self.find_character(object_id) is None:
            raise CharacterNotFound(object_id)
        return self.model_copy(
            update={
                "characters": [
                    character for character in self.characters if character.object_id != object_id
                ]
            }
        )


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    id: str


class SessionView(BaseModel):
    """Display state for one thread, including any paused world wizard."""

    phase: StoryStep
    turn: int
    story: Story | None
    awaiting_feedback: bool
    pending_prompt: str | None
    messages: list[ChatMessage]


class MutationResult(BaseModel):
    """The committed in-memory view and any warning from saving it to disk."""

    view: SessionView
    save_warning: str | None = None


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


class WorldWizardState(MessagesState):
    """Channels shared with the world wizard."""

    world_status: NotRequired[Literal["approved", "drafting", "extraction_failed"] | None]
    pending_world_input: NotRequired[str | None]
    draft_failed: NotRequired[bool]
    generated_world: NotRequired[World | None]


class StorytellerState(WorldWizardState):
    """Top-level graph state: running story aggregate + pipeline phase."""

    user_id: NotRequired[str]
    story: NotRequired[Annotated[Optional[Story], _story_reducer]]
    phase: NotRequired[StoryStep]
    # Routing metadata written by each attempt to narrate a turn.
    _narration_failed: NotRequired[bool]
    _pending_character_commands: NotRequired[list[str]]
    _pending_add_event: NotRequired[bool]
    # Ephemeral fan-in fields written by archive_node, merged by finalize_turn_node.
    _turn_summary: NotRequired[str]
    _turn_title: NotRequired[str]
    _new_event: NotRequired[Optional[StoryEvent]]

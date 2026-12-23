"""Storyteller session operations backed by a LangGraph checkpoint."""

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot, StreamMode
from pydantic import BaseModel
from pydantic_core import from_json

from app import image_generation, images, persistence
from app.agents.character_agent import CharacterAgent
from app.agents.world_gen import WorldGenerator
from app.config import AppConfig, load_app_config
from app.history import rewound_story, user_messages
from app.state.schemas import (
    Character,
    CharacterNotFound,
    ChatMessage,
    MutationResult,
    SessionView,
    Story,
    World,
    WorldNotFound,
    coerce_story,
    validate_lock_fields,
)
from app.story_workflow import FINALIZE_TURN, build_story_graph
from app.story_workflow import finalize_turn_node as _finalize_turn_node
from app.utils import (
    STRUCTURED_OUTPUT_ERROR,
    invoke_structured,
    logger,
    message_text,
    strip_thinking,
    visible_response,
)


class ThreadNotFound(KeyError):
    """The requested thread has no checkpoint."""


class EditPending(RuntimeError):
    """A chat step needs feedback before the story can be edited."""


def _thread_config(user_id: str, thread_id: str | None) -> RunnableConfig:
    return {"configurable": {"user_id": user_id, "thread_id": thread_id or user_id}}


def _checkpoint_messages(snapshot: StateSnapshot) -> list[BaseMessage]:
    if snapshot.interrupts:
        for task in snapshot.tasks:
            if task.name == "generate_world" and isinstance(task.state, StateSnapshot):
                return task.state.values.get("messages", [])
    return snapshot.values.get("messages", [])


def _reply_preview(node: str, text: str) -> str:
    if node == "story":
        try:
            output = from_json(text, allow_partial="trailing-strings")
        except ValueError:
            return ""
        text = output.get("response") if isinstance(output, dict) else None
        if not isinstance(text, str):
            return ""

    visible = text.strip()
    # The world wizard can return an approval command in place of a draft.
    if node == "generate_description" and "done".startswith(visible.casefold()):
        return ""
    return visible


class Storyteller:
    def __init__(
        self,
        langdev: bool = False,
        config: AppConfig | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.saves_dir = Path(self.config.saves_dir) if self.config.saves_dir else None
        self.llm = ChatOpenAI(**self.config.llm)
        self.checkpointer = MemorySaver() if not langdev else None
        self.langdev = langdev
        self.character_agent = CharacterAgent(
            self.llm,
            app_config=self.config,
        )
        self.world_generator = WorldGenerator(
            self.llm,
            self.checkpointer,
            app_config=self.config,
        )
        self.graph = self.build_graph()
        self.waiting_for_feedback = False

    finalize_turn_node = staticmethod(_finalize_turn_node)

    async def _invoke_story_model[
        Response: BaseModel
    ](self, schema: type[Response], messages: list[BaseMessage]) -> Response:
        return await invoke_structured(self.llm, schema, messages)

    def build_graph(self) -> CompiledStateGraph:
        return build_story_graph(
            config=self.config,
            invoke=self._invoke_story_model,
            world_graph=self.world_generator.graph,
            character_node=self.character_agent.run,
            checkpointer=self.checkpointer,
        )

    async def init(self, user_id: str, thread_id: str | None = None) -> str:
        """Emit the fixed greeting for a fresh session; must be called before the first tell()."""
        config = _thread_config(user_id, thread_id)
        result = await self.graph.ainvoke({"user_id": user_id}, config)
        return visible_response(result.get("messages", []))

    async def arun(self, query: str | Command, user_id: str, thread_id: str | None = None) -> dict:
        """Invoke the graph with a user message or a resume Command."""
        if isinstance(query, Command):
            input_data = query
        else:
            input_data = {"messages": [HumanMessage(content=query)], "user_id": user_id}
        return await self.graph.ainvoke(input_data, _thread_config(user_id, thread_id))

    def _auto_save(self, values: dict, config: RunnableConfig) -> str | None:
        """Persist current state and return a warning if the save fails."""
        if not self.saves_dir:
            return None
        story = values.get("story")
        if story is None or story.world is None:
            return None
        messages = values.get("messages", [])
        phase = values.get("phase", "world")
        thread_id = config["configurable"]["thread_id"]
        try:
            path = persistence.save_story(story, messages, phase, thread_id, self.saves_dir)
            logger.debug(f"Auto-saved to {path}")
        except Exception as e:
            logger.error(f"Auto-save failed: {e}")
            return "Autosave failed. Your changes are in memory only."
        return None

    @staticmethod
    def _reply_text(values: dict, interrupts) -> str:
        """Return the pending prompt or the latest visible reply."""
        if not interrupts:
            return visible_response(values.get("messages", []))
        if not isinstance(interrupts, (list, tuple)):
            return str(interrupts)

        first = interrupts[0]
        value = getattr(first, "value", first)
        if not isinstance(value, dict):
            return str(value) if value is not None else ""
        prompt = value.get("draft") or value.get("hint") or ""
        return strip_thinking(prompt.strip()) or str(value)

    async def tell_stream(
        self, query: str, user_id: str, thread_id: str | None = None, *, stream_text: bool = False
    ) -> AsyncIterator[dict]:
        """Stream node events and optional reply previews, then a message or error."""
        # Check checkpoint for pending interrupts — avoids stale in-memory flag sending
        # normal story turns as Command(resume) into the object generator subgraph.
        config = _thread_config(user_id, thread_id)
        try:
            snap = await self.graph.aget_state(config)
            story = snap.values.get("story")
            if snap.interrupts:
                logger.info(f"Sending command: {query}")
                input_data = Command(resume=query)
            elif story is None or story.world is None:
                # The wizard commits the input and its draft together.
                input_data = {"pending_world_input": query, "user_id": user_id}
            else:
                input_data = {"messages": [HumanMessage(content=query)], "user_id": user_id}
            modes: list[StreamMode] = ["updates", "messages"] if stream_text else ["updates"]
            active_reply = None
            reply = preview = ""
            async for _namespace, mode, data in self.graph.astream(
                input_data, config, stream_mode=modes, subgraphs=True
            ):
                if mode == "updates":
                    for node in data:
                        if node != "__interrupt__":
                            yield {"type": "node", "node": node}
                    continue

                chunk, metadata = data
                node = metadata.get("langgraph_node")
                if node not in ("story", "generate_description") or not isinstance(
                    chunk, AIMessageChunk
                ):
                    continue
                part = chunk.text
                if node == "story" and chunk.tool_call_chunks:
                    part = "".join(call["args"] or "" for call in chunk.tool_call_chunks)
                if not part:
                    continue
                if (node, chunk.id) != active_reply:
                    # Structured output retries start a new model run.
                    active_reply = (node, chunk.id)
                    reply = ""
                reply += part
                visible = _reply_preview(node, reply)
                if visible != preview:
                    preview = visible
                    yield {"type": "preview", "text": visible}
            snap = await self.graph.aget_state(config)
            awaiting_feedback = bool(snap.interrupts)
            self.waiting_for_feedback = awaiting_feedback
            draft_failed = any(
                isinstance(item.value, dict) and item.value.get("draft_failed")
                for item in snap.interrupts
            )
            if not draft_failed and not snap.values.get("_narration_failed"):
                save_warning = self._auto_save(snap.values, config)
                event = {
                    "type": "message",
                    "text": self._reply_text(snap.values, snap.interrupts),
                    "awaiting_feedback": awaiting_feedback,
                }
                if save_warning:
                    event["save_warning"] = save_warning
                yield event
                return
        except Exception as e:
            logger.error(f"tell() failed: {e}")
        yield {"type": "error", "text": STRUCTURED_OUTPUT_ERROR}

    async def tell_result(self, query: str, user_id: str, thread_id: str | None = None) -> dict:
        """Run a turn and return its terminal message or error event."""
        result = {"type": "error", "text": STRUCTURED_OUTPUT_ERROR}
        async for event in self.tell_stream(query, user_id, thread_id):
            if event["type"] in ("message", "error"):
                result = event
        return result

    async def tell(self, query: str, user_id: str, thread_id: str | None = None) -> str:
        return (await self.tell_result(query, user_id, thread_id))["text"]

    def _session_view(self, snap: StateSnapshot, *, include_raw_text: bool = False) -> SessionView:
        values = snap.values
        messages = _checkpoint_messages(snap)
        history: list[ChatMessage] = []
        for message in messages:
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue
            content = message_text(message)
            text = str(content) if include_raw_text else strip_thinking(content)
            if text:
                history.append(ChatMessage(role=role, content=text, id=message.id or ""))
        return SessionView(
            phase=values.get("phase", "world"),
            turn=len(user_messages(messages)),
            story=coerce_story(values.get("story")),
            awaiting_feedback=bool(snap.interrupts),
            pending_prompt=self._reply_text(values, snap.interrupts) if snap.interrupts else None,
            messages=history,
        )

    async def get_session_view(
        self, user_id: str, thread_id: str | None = None, *, include_raw_text: bool = False
    ) -> SessionView | None:
        """Return the thread for display, or None if it has never run."""
        snap = await self.graph.aget_state(_thread_config(user_id, thread_id), subgraphs=True)
        if not snap.values:
            return None
        return self._session_view(snap, include_raw_text=include_raw_text)

    async def get_state(
        self, user_id: str, thread_id: str | None = None, *, include_raw_text: bool = False
    ) -> dict | None:
        """Return the JSON-compatible representation of the session view."""
        view = await self.get_session_view(user_id, thread_id, include_raw_text=include_raw_text)
        return view.model_dump(mode="json") if view is not None else None

    async def load(self, save_data: dict, user_id: str, thread_id: str | None = None) -> None:
        """Restore a saved session into this Storyteller, replacing in-memory state."""
        config = _thread_config(user_id, thread_id)
        story = Story.model_validate(save_data["story"])
        messages = persistence.reconstruct_messages(save_data.get("messages", []))
        phase = persistence.saved_phase(save_data)

        # Reset only this thread so no old state bleeds in; other threads stay intact.
        if self.checkpointer is not None:
            await self.checkpointer.adelete_thread(config["configurable"]["thread_id"])

        await self.graph.aupdate_state(
            config,
            {
                "messages": messages,
                "story": story,
                "phase": phase,
                "user_id": user_id,
            },
        )
        logger.info(
            f"Loaded save '{story.title}' (phase={phase}, turn={len(user_messages(messages))})"
        )

    async def _update_and_save(
        self, config: RunnableConfig, update: dict
    ) -> tuple[StateSnapshot, str | None]:
        # Apply edits as a finished turn so the next message starts from START.
        committed = await self.graph.aupdate_state(config, update, as_node=FINALIZE_TURN)
        snap = await self.graph.aget_state(committed)
        return snap, self._auto_save(snap.values, config)

    async def update_story(
        self, story: Story, user_id: str, thread_id: str | None = None
    ) -> str | None:
        """Apply a manual edit and return any save warning."""
        config = _thread_config(user_id, thread_id)
        _, warning = await self._update_and_save(config, {"story": story})
        return warning

    async def _commit_mutation(self, config: RunnableConfig, update: dict) -> MutationResult:
        committed, warning = await self._update_and_save(config, update)
        return MutationResult(view=self._session_view(committed), save_warning=warning)

    async def _edit_story(
        self, user_id: str, thread_id: str | None, edit: Callable[[Story], Story]
    ) -> MutationResult:
        config = _thread_config(user_id, thread_id)
        snap = await self.graph.aget_state(config)
        if not snap.values:
            raise ThreadNotFound(thread_id or user_id)
        if snap.interrupts:
            raise EditPending("Finish the current step in Chat before editing.")
        story = coerce_story(snap.values.get("story"))
        if story is None or story.world is None:
            raise WorldNotFound("No world yet. Create one in Chat first.")
        return await self._commit_mutation(config, {"story": edit(story)})

    async def update_world(
        self,
        world: World,
        user_id: str,
        thread_id: str | None = None,
        *,
        locked_fields: list[str] | None = None,
        replace_image: bool = False,
    ) -> MutationResult:
        """Commit a world edit, including an optional staged attachment change."""
        return await self._edit_story(
            user_id,
            thread_id,
            lambda story: story.update_world(world, locked_fields, replace_image=replace_image),
        )

    async def add_character(
        self,
        user_id: str,
        thread_id: str | None = None,
        *,
        character: Character | None = None,
        locked_fields: list[str] | None = None,
    ) -> MutationResult:
        locks = validate_lock_fields(locked_fields or [], Character)
        return await self._edit_story(
            user_id, thread_id, lambda story: story.add_character(character, locks)
        )

    async def update_character(
        self,
        object_id: str,
        character: Character,
        user_id: str,
        thread_id: str | None = None,
        *,
        locked_fields: list[str] | None = None,
        replace_image: bool = False,
    ) -> MutationResult:
        locks = validate_lock_fields(locked_fields or [], Character)
        return await self._edit_story(
            user_id,
            thread_id,
            lambda story: story.update_character(
                object_id, character, locks, replace_image=replace_image
            ),
        )

    async def remove_character(
        self, object_id: str, user_id: str, thread_id: str | None = None
    ) -> MutationResult:
        return await self._edit_story(
            user_id, thread_id, lambda story: story.remove_character(object_id)
        )

    def _image_settings(self):
        """Return the image generation settings, or raise when generation is unavailable."""
        settings = self.config.image_generation
        if settings is None:
            raise image_generation.ImageGenerationUnavailable("Image generation is not enabled.")
        if self.saves_dir is None:
            raise image_generation.ImageGenerationUnavailable(
                "Image generation requires a save directory."
            )
        return settings

    def compose_image_prompt(self, subject: World | Character) -> str:
        """Return the default prompt used to generate an image of `subject`.

        Raises ImageGenerationUnavailable when generation is unavailable and
        MissingImageDescription when the subject has no description to draw from.
        """
        settings = self._image_settings()
        description = subject.image_description()
        if description is None:
            raise image_generation.MissingImageDescription(
                "Add a description before generating an image."
            )
        if isinstance(subject, World):
            return settings.world_prompt.format(world=description)
        return settings.character_prompt.format(character=description)

    async def _generate_image_file(
        self, story_id: str, subject: World | Character, prompt: str | None = None
    ) -> str:
        """Generate one image for `subject` and store it, returning the attachment filename.

        `prompt` replaces the composed prompt for this generation only and is used as
        given. Checks prerequisites before any provider call. Raises ImageGenerationError
        subclasses for unavailable configuration, a missing description or prompt, or
        provider and output failures. OSError propagates when the file cannot be written.
        """
        settings = self._image_settings()
        if prompt is None:
            prompt = self.compose_image_prompt(subject)
        elif not prompt.strip():
            raise image_generation.MissingImageDescription("Enter a prompt before generating.")
        data = await image_generation.generate_image(model=settings.model, prompt=prompt)
        try:
            return await asyncio.to_thread(images.save_image, self.saves_dir, story_id, data)
        except images.InvalidImage as exc:
            raise image_generation.InvalidImageResult(str(exc)) from exc

    async def generate_world_image(self, story: Story, *, prompt: str | None = None) -> Story:
        """Return a copy of `story` whose world has a newly generated image attached.

        The caller applies it with `update_story` and handles any save warning.
        """
        if story.world is None:
            raise ValueError("Story has no world.")
        filename = await self._generate_image_file(story.story_id, story.world, prompt)
        world = story.world.model_copy(update={"image": filename})
        return story.model_copy(update={"world": world})

    async def generate_character_image(
        self, story: Story, object_id: str, *, prompt: str | None = None
    ) -> Story:
        """Return a copy of `story` with a generated image on one character.

        Raises KeyError for an unknown `object_id`. Other characters are unchanged.
        """
        entry = story.find_character(object_id)
        if entry is None:
            raise CharacterNotFound(object_id)
        filename = await self._generate_image_file(story.story_id, entry.character, prompt)
        character = entry.character.model_copy(update={"image": filename})
        updated = entry.model_copy(update={"character": character})
        return story.model_copy(
            update={"characters": [updated if c is entry else c for c in story.characters]}
        )

    async def rewind_to_user_message(
        self, user_id: str, thread_id: str | None, user_message_id: str
    ) -> MutationResult:
        """Drop a user message and everything after it, returning the committed view.

        Raises ThreadNotFound for an unknown thread or KeyError for a missing user message.
        """
        config = _thread_config(user_id, thread_id)
        snap = await self.graph.aget_state(config, subgraphs=True)
        if not snap.values:
            raise ThreadNotFound(thread_id or user_id)
        messages = _checkpoint_messages(snap)
        cut = next(
            (
                index
                for index, message in enumerate(messages)
                if isinstance(message, HumanMessage) and message.id == user_message_id
            ),
            None,
        )
        if cut is None:
            raise KeyError(user_message_id)

        cut_turn = len(user_messages(messages[:cut])) + 1
        story = coerce_story(snap.values.get("story"))
        update: dict = {
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages[:cut]],
        }
        if story is not None:
            update["story"] = rewound_story(story, cut_turn)
        return await self._commit_mutation(config, update)

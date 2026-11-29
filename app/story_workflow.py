"""LangGraph workflow for world creation and story turns."""

from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from app.config import AppConfig
from app.history import user_messages
from app.state.schemas import Story, StoryEvent, StorytellerState, TurnSummary
from app.utils import EventResponse, StoryResponse, logger, message_text, trim_history

FINALIZE_TURN = "finalize_turn"


class _InvokeStoryModel(Protocol):
    async def __call__[
        Response: BaseModel
    ](self, schema: type[Response], messages: list[BaseMessage], /) -> Response: ...


def build_story_graph(
    *,
    config: AppConfig,
    invoke: _InvokeStoryModel,
    world_graph: CompiledStateGraph,
    character_node: Callable[[StorytellerState], Awaitable[StorytellerState]],
    checkpointer: MemorySaver | None,
) -> CompiledStateGraph:
    nodes = _StoryNodes(config, invoke)
    graph = StateGraph(StorytellerState)
    graph.add_node("greeting", nodes.greeting_node)
    graph.add_node("story", nodes.story_node)
    graph.add_node("archive", nodes.archive_node)
    graph.add_node("character_agent", character_node)
    graph.add_node("generate_world", world_graph)
    graph.add_node("finalize_world", finalize_world_node)
    graph.add_node(FINALIZE_TURN, finalize_turn_node)

    graph.add_conditional_edges(START, next_after_start, ["greeting", "generate_world", "story"])
    graph.add_edge("greeting", END)
    graph.add_edge("generate_world", "finalize_world")
    graph.add_conditional_edges("finalize_world", after_finalize_world, ["story", "generate_world"])

    graph.add_conditional_edges(
        "story", route_from_story, ["archive", "character_agent", FINALIZE_TURN, END]
    )
    graph.add_edge("archive", FINALIZE_TURN)
    graph.add_edge("character_agent", FINALIZE_TURN)
    graph.add_edge(FINALIZE_TURN, END)
    return graph.compile(checkpointer=checkpointer)


def next_after_start(state: StorytellerState) -> Literal["greeting", "generate_world", "story"]:
    story = state.get("story")
    if story is not None and story.world is not None:
        return "story"
    return "generate_world" if state.get("messages") else "greeting"


def after_finalize_world(state: StorytellerState) -> Literal["story", "generate_world"]:
    """Return to the wizard if a turn ended before it produced a world."""
    story = state.get("story")
    if story is None or story.world is None:
        logger.warning(
            "after_finalize_world: no world in state yet; routing back to generate_world "
            "instead of entering story"
        )
        return "generate_world"
    return "story"


def route_from_story(state: StorytellerState) -> list[str]:
    if state.get("_narration_failed"):
        return [END]
    commands = state.get("_pending_character_commands") or []
    add_event = state.get("_pending_add_event") or False
    logger.debug(f"route_from_story: commands={commands}, add_event={add_event}")
    branches = []
    if commands:
        branches.append("character_agent")
    if add_event:
        branches.append("archive")
    return branches or [FINALIZE_TURN]


def finalize_world_node(state: StorytellerState) -> StorytellerState:
    """Merge the generated world into the story and enter the story phase."""
    logger.debug("Finalizing world generation")
    generated_object = state.get("generated_object")
    if not generated_object:
        return {}
    story = state.get("story") or Story()
    return {
        "messages": [
            SystemMessage(
                content=f"SYSTEM_EVENT: OBJECT_CREATED: {generated_object.model_dump_json()}"
            )
        ],
        "generated_object": None,
        "story": story.model_copy(update={"world": generated_object.world}),
        "phase": "story",
    }


async def finalize_turn_node(state: StorytellerState) -> StorytellerState:
    """Stamp the archive and summary snapshot with the current user-message position."""
    updates: dict = {"_turn_summary": None, "_turn_title": None, "_new_event": None}
    story = state.get("story")
    if not story:
        return updates

    messages = user_messages(state.get("messages") or [])
    turn = len(messages)
    user_message_id = (messages[-1].id or "") if messages else ""

    patch: dict = {}
    turn_summary = state.get("_turn_summary")
    if turn_summary:
        summary = turn_summary
        title = state.get("_turn_title") or story.title
        patch.update(summary=summary, title=title)
        logger.debug("finalize_turn_node: merged _turn_summary into story.summary")
    else:
        summary, title = story.summary, story.title

    patch["turn_summaries"] = [
        *story.turn_summaries,
        TurnSummary(turn=turn, summary=summary, title=title, user_message_id=user_message_id),
    ]
    new_event = state.get("_new_event")
    if new_event:
        stamped = StoryEvent(turn=turn, event=new_event.event)
        patch["events"] = [*story.events, stamped]
        logger.debug(f"finalize_turn_node: archived event at turn {turn}: {stamped.event!r}")

    updates["story"] = story.model_copy(update=patch)
    return updates


class _StoryNodes:
    def __init__(self, config: AppConfig, invoke: _InvokeStoryModel) -> None:
        self.config = config
        self.invoke = invoke
        self.narrator_max_tokens = config.story_narrator.max_trim_tokens

    def _format_previous_events(self, story: Story) -> str:
        if not story.events:
            return "None yet."
        limit = self.config.story_narrator.max_previous_events
        return "\n".join(f"- (turn {event.turn}) {event.event}" for event in story.events[-limit:])

    def _get_story_context(self, story: Story) -> str:
        characters = "\n".join(
            f"Character ({character.object_id}):\n{character.model_dump_json(indent=2)}"
            for character in story.characters
        )
        return self.config.story_narrator.system_prompt.format(
            world=story.world.model_dump_json(indent=2),
            story_summary=story.summary,
            characters=characters,
            events=self._format_previous_events(story),
        )

    def greeting_node(self, state: StorytellerState) -> StorytellerState:
        return {"messages": [AIMessage(content=self.config.greeting)]}

    async def story_node(self, state: StorytellerState) -> StorytellerState:
        history = state["messages"]
        try:
            context = self._get_story_context(state.get("story"))
            messages = trim_history(history, self.narrator_max_tokens, include_system=True)
            logger.debug("routing to story narrator")
            response = await self.invoke(StoryResponse, [SystemMessage(content=context), *messages])
            return {
                "messages": [AIMessage(content=response.response)],
                "_narration_failed": False,
                "_pending_character_commands": response.character_commands,
                "_pending_add_event": response.add_event,
                "phase": "story",
                "status": None,
            }
        except Exception as e:
            logger.error(f"story_node failed: {e}")
            # World finalization can append a system message after the approval input.
            submission = next(
                (
                    message
                    for message in reversed(history)
                    if not isinstance(message, SystemMessage)
                ),
                None,
            )
            return {
                "messages": (
                    [RemoveMessage(id=submission.id)]
                    if isinstance(submission, HumanMessage) and submission.id
                    else []
                ),
                "_narration_failed": True,
            }

    async def archive_node(self, state: StorytellerState) -> StorytellerState:
        """Generate a summary and queue a key event if the narrator requested one."""
        story = state.get("story")
        if not story:
            return {}

        archive_config = self.config.story_update
        messages = trim_history(state.get("messages", []), archive_config.max_trim_tokens)
        transcript_lines: list[str] = []
        for message in messages:
            text = message_text(message).strip()
            if text:
                role = "User" if isinstance(message, HumanMessage) else "Narrator"
                transcript_lines.append(f"{role}: {text}")

        archive_prompt = archive_config.archive_prompt.format(
            previous_summary=story.summary,
            previous_events=self._format_previous_events(story),
            transcript="\n".join(transcript_lines),
            title=story.title,
        )
        try:
            response = await self.invoke(EventResponse, [SystemMessage(content=archive_prompt)])
        except Exception as e:
            logger.error(f"archive_node failed: {e}")
            return {}

        new_event = None
        event_text = response.event.strip() if state.get("_pending_add_event") else ""
        if event_text:
            new_event = StoryEvent(turn=0, event=event_text)  # Turn stamped by finalize_turn.
            logger.debug(f"archive_node: queued event: {event_text!r}")

        logger.debug("archive_node: queued summary update")
        return {
            "_turn_summary": response.summary.strip(),
            "_turn_title": response.title,
            "_new_event": new_event,
        }

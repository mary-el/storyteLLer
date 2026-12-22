"""Interactive world drafting and extraction."""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from trustcall import create_extractor

from app.config.schema import AppConfig
from app.state.schemas import World, WorldWizardState
from app.utils import logger, strip_thinking, trim_history


class WorldGenerator:
    def __init__(
        self,
        llm: ChatOpenAI,
        checkpointer: MemorySaver | None = None,
        *,
        app_config: AppConfig,
    ) -> None:
        self.llm = llm
        self.prompts = app_config.agents.world
        self.max_trim_tokens = app_config.object_generator.max_trim_tokens
        self.trustcall_extractor = self._create_extractor()
        self.graph = self._build_graph(checkpointer)

    def _create_extractor(self):
        return create_extractor(
            self.llm, tools=[World], tool_choice="required", enable_inserts=False
        )

    @staticmethod
    async def initialize_world(state: WorldWizardState) -> WorldWizardState:
        return {"generated_world": None, "world_status": None, "draft_failed": False}

    async def extract(self, state: WorldWizardState) -> WorldWizardState:
        try:
            result = await self.trustcall_extractor.ainvoke(
                {
                    "messages": self._trimmed_history(state.get("messages", []))
                    + [SystemMessage(content=self.prompts.extraction_instructions)],
                    "existing": {World.__name__: World().model_dump(exclude={"image"})},
                }
            )
            responses = result.get("responses")
            if responses:
                world = World.model_validate(responses[0])
                return {"generated_world": world.model_copy(update={"image": None})}
            logger.warning("World extraction returned no responses")
        except Exception as e:
            logger.error(f"Error extracting world: {e}")
        return {"generated_world": None, "world_status": "extraction_failed"}

    async def human_feedback(self, state: WorldWizardState) -> WorldWizardState:
        if state.get("world_status") == "extraction_failed":
            hint = (
                "Couldn't finish creating the world. "
                "Type 'done' to retry, or describe what you'd like to change."
            )
            draft = None
        else:
            hint = "Add detail, or type 'done' to approve the draft."
            draft = next(
                (
                    strip_thinking(message.content)
                    for message in reversed(state.get("messages", []))
                    if isinstance(message, AIMessage)
                    and isinstance(message.content, str)
                    and message.content.strip()
                ),
                None,
            )
        prompt = {"hint": hint, "draft": draft}
        if state.get("draft_failed"):
            prompt["draft_failed"] = True
        feedback = interrupt(prompt)
        logger.info(f"Received feedback from interrupt: {feedback}")
        if feedback.strip().casefold() == "done":
            return {
                "messages": [HumanMessage(content=feedback)],
                "world_status": "approved",
                "draft_failed": False,
            }
        return {"pending_world_input": feedback}

    @staticmethod
    def should_extract(state: WorldWizardState) -> bool:
        return state.get("world_status") == "approved"

    async def generate_description(self, state: WorldWizardState) -> WorldWizardState:
        pending = state.get("pending_world_input")
        additions: list[BaseMessage] = []
        if pending is not None:
            additions.append(HumanMessage(content=pending))
        try:
            messages = self._trimmed_history([*state.get("messages", []), *additions])
            answer = await self.llm.ainvoke(
                messages + [SystemMessage(content=self.prompts.generation_instructions)]
            )
            draft = strip_thinking(answer.content)
        except Exception as exc:
            # The first request has no interrupted wizard to resume.
            if state.get("world_status") is None:
                raise
            # A failed revision must pause again at the previous prompt. Otherwise
            # LangGraph replays it before consuming the player's next submission.
            logger.error(f"World revision failed: {exc}")
            return {"pending_world_input": None, "draft_failed": True}
        logger.debug(f"Generated world description: {draft}")
        approved = draft.casefold() == "done"
        if not approved:
            additions.append(AIMessage(content=draft, response_metadata=answer.response_metadata))
        return {
            "messages": additions,
            "world_status": "approved" if approved else "drafting",
            "pending_world_input": None,
            "draft_failed": False,
        }

    def _trimmed_history(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        cleaned = [
            (
                AIMessage(content=strip_thinking(message.content))
                if isinstance(message, AIMessage)
                else message
            )
            for message in messages
        ]
        return trim_history(cleaned, self.max_trim_tokens)

    def _build_graph(self, checkpointer: MemorySaver | None) -> CompiledStateGraph:
        builder = StateGraph(WorldWizardState)
        builder.add_node("initialize_object", self.initialize_world)
        builder.add_node("human_feedback", self.human_feedback)
        builder.add_node("generate_description", self.generate_description)
        builder.add_node("extract", self.extract)

        builder.add_edge(START, "initialize_object")
        builder.add_edge("initialize_object", "generate_description")
        builder.add_conditional_edges(
            "human_feedback", self.should_extract, {True: "extract", False: "generate_description"}
        )
        builder.add_conditional_edges(
            "generate_description", self.should_extract, {True: "extract", False: "human_feedback"}
        )
        builder.add_conditional_edges(
            "extract",
            lambda state: state.get("generated_world") is not None,
            {True: END, False: "human_feedback"},
        )
        return builder.compile(checkpointer=checkpointer)

import time
from abc import ABC, abstractmethod
from typing import Optional

import dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt
from trustcall import create_extractor

from app.config.schema import AppConfig, ObjectAgentConfig
from app.state.schemas import StorytellerState
from app.utils import logger, split_thinking, strip_thinking, trim_history

dotenv.load_dotenv()


def _last_assistant_text(messages: list) -> str | None:
    """Latest non-empty AIMessage string in this subgraph (reliable before interrupt)."""
    for msg in reversed(messages or []):
        if not isinstance(msg, AIMessage):
            continue
        c = msg.content
        if isinstance(c, str) and c.strip():
            return strip_thinking(c)
    return None


class ObjectGenerator(ABC):
    @classmethod
    @abstractmethod
    def _agent_prompts(cls, app_config: AppConfig) -> ObjectAgentConfig:
        """Agent-specific prompts from the shared app config."""

    def __init__(
        self,
        llm: ChatOpenAI,
        checkpointer: Optional[MemorySaver] = None,
        langdev: bool = False,
        *,
        app_config: AppConfig,
    ):
        self.app_config = app_config
        agent = type(self)._agent_prompts(app_config)
        og = app_config.object_generator
        self.llm = llm
        self.checkpointer = checkpointer
        self.langdev = langdev
        self.generation_instructions = agent.generation_instructions
        self.extraction_instructions = agent.extraction_instructions
        self.max_trim_tokens = og.max_trim_tokens
        # Create extractor using the object class
        self.trustcall_extractor = self._create_extractor()
        self.graph = self.build_graph()

    def _create_extractor(self):
        """Create the trustcall extractor using the object class"""
        return create_extractor(
            self.llm, tools=[self.entity_class], tool_choice="required", enable_inserts=False
        )

    @property
    @abstractmethod
    def object_class(self):
        """Return the object class (e.g., CharacterObject, WorldObject)"""
        raise NotImplementedError("Subclasses must implement this property")

    @property
    @abstractmethod
    def entity_class(self):
        """Return the entity class (e.g., Character, World)"""
        raise NotImplementedError("Subclasses must implement this property")

    @property
    @abstractmethod
    def object_field_name(self):
        """Return the field name in state (e.g., 'character', 'world')"""
        raise NotImplementedError("Subclasses must implement this property")

    async def initialize_object_node(self, state: StorytellerState) -> StorytellerState:
        """Start a wizard run with no extracted object."""
        return {"generated_object": None, "status": "in_progress"}

    async def extract(self, state: StorytellerState) -> StorytellerState:
        """Extract and validate an object before publishing it to graph state."""
        entity_class = self.entity_class
        try:
            result = await self.trustcall_extractor.ainvoke(
                {
                    "messages": self.trim_messages(state.get("messages", []))
                    + [SystemMessage(content=self.extraction_instructions)],
                    "existing": {entity_class.__name__: entity_class().model_dump()},
                }
            )
            responses = result.get("responses")
            if responses:
                entity = entity_class.model_validate(responses[0])
                return {"generated_object": self.object_class(**{self.object_field_name: entity})}
            logger.warning("Object extraction returned no responses")
        except Exception as e:
            logger.error(f"Error extracting object: {e}")
        return {"generated_object": None, "status": "extraction_failed"}

    async def human_feedback(self, state: StorytellerState) -> StorytellerState:
        """Wait for the player to approve or revise the draft."""
        if state.get("status") == "extraction_failed":
            hint = (
                f"Couldn't finish creating the {self.object_field_name}. "
                "Type 'done' to retry, or describe what you'd like to change."
            )
            draft = None
        else:
            hint = "Add detail, or type 'done' to approve the draft."
            draft = _last_assistant_text(state.get("messages", []))
        feedback = interrupt({"hint": hint, "draft": draft})
        logger.info(f"Received feedback from interrupt: {feedback}")
        return {
            "messages": [HumanMessage(content=feedback)],
            "status": "created" if feedback.strip().casefold() == "done" else "in_progress",
        }

    @staticmethod
    def should_extract(state: StorytellerState) -> bool:
        return state.get("status") == "created"

    async def generate_description(self, state: StorytellerState):
        """Generate a description of the object."""
        messages = self.trim_messages(state.get("messages", []))
        start_time = time.time()
        logger.debug(
            f"Generating description: {messages + [SystemMessage(content=self.generation_instructions)]}"
        )
        answer = await self.llm.ainvoke(
            messages + [SystemMessage(content=self.generation_instructions)]
        )
        thinking, visible = split_thinking(answer.content)
        logger.debug(f"Generated description: {visible}")
        if thinking:
            logger.debug(f"Model thinking ({len(thinking)} chars)")
        end_time = time.time()
        logger.debug(f"Time taken: {end_time - start_time} seconds")
        if visible.lower().strip() == "done":
            logger.debug("Draft approved")
            return {"status": "created"}
        return {
            "messages": [AIMessage(content=visible, response_metadata=answer.response_metadata)]
        }

    def trim_messages(self, messages: list[BaseMessage]):
        """Trim the messages to the token budget, stripping model thinking from AIMessages."""
        cleaned = [
            AIMessage(content=strip_thinking(m.content)) if isinstance(m, AIMessage) else m
            for m in messages
        ]
        return trim_history(cleaned, self.max_trim_tokens)

    def build_graph(self):
        """Build the graph"""
        logger.debug("Building graph for ObjectGenerator")
        builder = StateGraph(StorytellerState)
        builder.add_node("initialize_object", self.initialize_object_node)
        builder.add_node("human_feedback", self.human_feedback)
        builder.set_entry_point("initialize_object")
        builder.add_node("generate_description", self.generate_description)
        builder.add_node("extract", self.extract)

        # Run generation on the first user message immediately; interrupt only after a draft exists.
        builder.add_edge("initialize_object", "generate_description")
        builder.add_conditional_edges(
            "human_feedback", self.should_extract, {True: "extract", False: "generate_description"}
        )
        builder.add_conditional_edges(
            "generate_description", self.should_extract, {True: "extract", False: "human_feedback"}
        )
        builder.add_conditional_edges(
            "extract",
            lambda state: state.get("generated_object") is not None,
            {True: END, False: "human_feedback"},
        )
        # Compile with checkpoint saver
        # NodeInterrupt in human_feedback will propagate to parent graph automatically
        self.graph = builder.compile(checkpointer=self.checkpointer)
        logger.debug("Graph built successfully")
        return self.graph

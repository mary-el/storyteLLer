import asyncio

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from app import persistence
from app.agents.character_agent import CharacterAgent
from app.agents.world_gen import WorldGenerator
from app.config import load_app_config
from app.graph import Storyteller
from app.state.schemas import Character, Story, World
from app.utils import EventResponse, StoryResponse


def test_world_wizard_resumes_and_enters_story_play(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    world_replies = iter(["<think>Drafting.</think>A misty island takes shape.", "done"])

    async def describe_world(self, messages):
        return AIMessage(content=next(world_replies))

    class WorldExtractor:
        async def ainvoke(self, request):
            return {"responses": [World(name="Misty Island")]}

    async def narrate(llm, schema, messages):
        return StoryResponse(response="You step ashore.", character_commands=[], add_event=False)

    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)
    monkeypatch.setattr(WorldGenerator, "_create_extractor", lambda self: WorldExtractor())
    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    config = load_app_config().model_copy(update={"saves_dir": ""})
    storyteller = Storyteller(config=config)

    async def play():
        assert await storyteller.init("player") == config.greeting.strip()
        draft = [event async for event in storyteller.tell_stream("A misty island", "player")]
        assert draft[-1] == {
            "type": "message",
            "text": "A misty island takes shape.",
            "awaiting_feedback": True,
        }
        assert (await storyteller.get_state("player"))["pending_prompt"] == draft[-1]["text"]

        assert await storyteller.tell("Done", "player") == "You step ashore."
        return await storyteller.get_state("player")

    state = asyncio.run(play())
    assert state["phase"] == "story"
    assert state["awaiting_feedback"] is False
    assert state["pending_prompt"] is None
    assert state["story"]["world"]["name"] == "Misty Island"
    assert state["turn"] == 2
    assert [message["content"] for message in state["messages"] if message["role"] == "user"] == [
        "A misty island",
        "Done",
    ]


def test_character_and_archive_branches_finalize_once(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    async def narrate_or_archive(llm, schema, messages):
        if schema is StoryResponse:
            return StoryResponse(
                response="Ada guides you to shore.",
                character_commands=["Introduce Ada, the guide"],
                add_event=True,
            )
        assert schema is EventResponse
        return EventResponse(summary="Ada led you ashore.", title="Landfall", event="Reached land.")

    async def extract_character(self, messages, existing):
        return Character(name="Ada"), None

    monkeypatch.setattr("app.graph.invoke_structured", narrate_or_archive)
    monkeypatch.setattr(CharacterAgent, "_extract_one", extract_character)
    config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
    storyteller = Storyteller(config=config)
    story = Story(world=World(name="The Isles"))

    async def play():
        save = {"story": story.model_dump(mode="json"), "phase": "story"}
        await storyteller.load(save, "player", "voyage")
        updates = [
            event async for event in storyteller.tell_stream("Go ashore", "player", "voyage")
        ]
        return updates, await storyteller.get_state("player", "voyage")

    updates, state = asyncio.run(play())
    nodes = [event["node"] for event in updates if event["type"] == "node"]
    assert nodes[0] == "story"
    assert sorted(nodes[1:-1]) == ["archive", "character_agent"]
    assert nodes[-1] == "finalize_turn"
    assert updates[-1]["text"] == "Ada guides you to shore."

    saved = persistence.load_story(tmp_path / f"{story.story_id}.json")
    assert saved["thread_id"] == "voyage"
    assert saved["story"] == state["story"]
    assert [entry["character"]["name"] for entry in saved["story"]["characters"]] == ["Ada"]
    assert saved["story"]["events"] == [{"turn": 1, "event": "Reached land."}]
    assert saved["story"]["turn_summaries"] == [
        {
            "turn": 1,
            "summary": "Ada led you ashore.",
            "title": "Landfall",
            "user_message_id": state["messages"][0]["id"],
        }
    ]

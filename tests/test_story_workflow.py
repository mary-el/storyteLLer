import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app import persistence
from app.agents.character_agent import CharacterAgent
from app.agents.world_gen import WorldGenerator
from app.config import load_app_config
from app.graph import Storyteller
from app.main import interactive_conversation, process_single_message
from app.state.schemas import Character, CharacterObject, Story, World
from app.utils import STRUCTURED_OUTPUT_ERROR, EventResponse, StoryResponse


@pytest.mark.parametrize("revision", [False, True], ids=["first-draft", "revision"])
@pytest.mark.parametrize("retry", ["A harbor", "A lighthouse"], ids=["retry", "change"])
def test_failed_world_draft_does_not_commit_input(monkeypatch, tmp_path, revision, retry):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    requests = []
    outcomes = iter((["An island."] if revision else []) + [None, "New draft."])

    async def describe_world(self, messages):
        requests.append([m.content for m in messages if isinstance(m, HumanMessage)])
        answer = next(outcomes)
        if answer is None:
            raise RuntimeError("draft unavailable")
        return AIMessage(content=answer)

    class WorldExtractor:
        async def ainvoke(self, request):
            return {"responses": [World(name="Island")]}

    async def narrate(llm, schema, messages):
        return StoryResponse(response="You arrive.")

    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)
    monkeypatch.setattr(WorldGenerator, "_create_extractor", lambda self: WorldExtractor())
    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
    storyteller = Storyteller(config=config)

    async def play():
        await storyteller.init("player")
        if revision:
            assert await storyteller.tell("An island", "player") == "An island."
        before = await storyteller.get_state("player")
        result = await storyteller.tell_result("A harbor", "player")
        assert result["type"] == "error"
        assert await storyteller.get_state("player") == before
        assert not list(tmp_path.glob("*.json"))

        assert await storyteller.tell(retry, "player") == "New draft."
        after = await storyteller.get_state("player")
        assert after["turn"] == before["turn"] + 1
        assert after["messages"][:-2] == before["messages"]
        assert [m["content"] for m in after["messages"][-2:]] == [retry, "New draft."]
        assert after["pending_prompt"] == "New draft."
        assert await storyteller.tell("done", "player") == "You arrive."
        return await storyteller.get_state("player")

    state = asyncio.run(play())
    prefix = ["An island"] if revision else []
    assert requests == ([prefix] if revision else []) + [prefix + ["A harbor"], prefix + [retry]]
    users = [m["content"] for m in state["messages"] if m["role"] == "user"]
    assert users == [*prefix, retry, "done"]


@pytest.mark.parametrize("opening_fails", [False, True], ids=["success", "retry"])
def test_world_wizard_resumes_and_enters_story_play(monkeypatch, tmp_path, opening_fails):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    world_replies = iter(["<think>Drafting.</think>A misty island takes shape.", "done"])
    fail_next = opening_fails
    extraction_seeds = []
    narrator_context = []

    async def describe_world(self, messages):
        return AIMessage(content=next(world_replies))

    class WorldExtractor:
        async def ainvoke(self, request):
            extraction_seeds.append(request["existing"]["World"])
            return {"responses": [World(name="Misty Island", image="suggested.png")]}

    async def narrate(llm, schema, messages):
        nonlocal fail_next
        narrator_context.extend(m.content for m in messages if isinstance(m, SystemMessage))
        if fail_next:
            fail_next = False
            raise RuntimeError("provider unavailable")
        return StoryResponse(response="You step ashore.", character_commands=[], add_event=False)

    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)
    monkeypatch.setattr(WorldGenerator, "_create_extractor", lambda self: WorldExtractor())
    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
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

        if opening_fails:
            failure = [
                event async for event in storyteller.tell_stream("That draft looks good.", "player")
            ]
            assert failure[-1] == {"type": "error", "text": STRUCTURED_OUTPUT_ERROR}
            opened = await storyteller.get_state("player")
            assert opened["phase"] == "story"
            assert opened["awaiting_feedback"] is False
            assert opened["story"]["world"]["name"] == "Misty Island"
            assert opened["story"]["turn_summaries"] == []
            assert opened["turn"] == 1
            assert not list(tmp_path.glob("*.json"))

        assert await storyteller.tell("That draft looks good.", "player") == "You step ashore."
        return await storyteller.get_state("player")

    state = asyncio.run(play())
    assert state["phase"] == "story"
    assert state["awaiting_feedback"] is False
    assert state["pending_prompt"] is None
    assert state["story"]["world"]["name"] == "Misty Island"
    assert state["story"]["world"]["image"] is None
    (extraction_seed,) = extraction_seeds
    assert "image" not in extraction_seed
    assert "SYSTEM_EVENT: OBJECT_CREATED: World" in narrator_context
    saved = persistence.load_story(tmp_path / f"{state['story']['story_id']}.json")
    system_messages = [
        m.content
        for m in persistence.reconstruct_messages(saved["messages"])
        if isinstance(m, SystemMessage)
    ]
    assert system_messages == ["SYSTEM_EVENT: OBJECT_CREATED: World"]
    assert all('"image"' not in prompt for prompt in narrator_context)
    assert state["turn"] == 2
    assert [message["content"] for message in state["messages"] if message["role"] == "user"] == [
        "A misty island",
        "That draft looks good.",
    ]


def test_legacy_world_snapshot_is_only_removed_from_model_context(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    prefix = "SYSTEM_EVENT: OBJECT_CREATED: "
    old_world = prefix + '{"object_id":"1","world":{"name":"Old Isle"}}'
    character = prefix + '{"object_id":"2","character":{"name":"Ada"}}'
    player_text = prefix + '{"world":{"name":"A quoted example"}}'
    story = Story(world=World(name="Old Isle"))
    messages = [
        HumanMessage(content=player_text),
        SystemMessage(content=old_world, id="creation"),
        SystemMessage(content=character),
    ]
    path = persistence.save_story(story, messages, "story", "old", tmp_path)
    prompts = {}

    async def invoke(llm, schema, messages):
        prompts[schema] = "\n".join(m.content for m in messages)
        if schema is StoryResponse:
            return StoryResponse(response="You land.", add_event=True)
        return EventResponse(summary="Arrived.")

    monkeypatch.setattr("app.graph.invoke_structured", invoke)
    config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
    storyteller = Storyteller(config=config)

    async def play():
        await storyteller.load(persistence.load_story(path), "player")
        result = await storyteller.update_world(World(name="New Isle"), "player")
        assert result.view.story.world.name == "New Isle"
        assert result.save_warning is None
        assert await storyteller.tell("Land", "player") == "You land."

    asyncio.run(play())
    assert "New Isle" in prompts[StoryResponse]
    for prompt in (prompts[StoryResponse], prompts[EventResponse]):
        assert "Old Isle" not in prompt
        assert "SYSTEM_EVENT: OBJECT_CREATED: World" in prompt
        assert character in prompt
        assert player_text in prompt
    saved = persistence.reconstruct_messages(persistence.load_story(path)["messages"])
    assert next(m.content for m in saved if m.id == "creation") == old_world


@pytest.mark.parametrize(
    ("failed_extraction", "revise_draft"),
    [
        pytest.param({"responses": []}, False, id="empty"),
        pytest.param({"responses": [{"name": None}]}, True, id="invalid"),
        pytest.param(RuntimeError("extractor unavailable"), False, id="raised"),
    ],
)
def test_world_extraction_failure_can_be_retried(
    monkeypatch, tmp_path, failed_extraction, revise_draft
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    draft = "A misty island takes shape."
    revision = "An island with a harbor takes shape."
    draft_replies = iter([draft, revision])
    draft_requests = []
    narrations = []
    results = iter([failed_extraction, {"responses": [World(name="Misty Island")]}])

    async def describe_world(self, messages):
        latest = next(
            message.content for message in reversed(messages) if isinstance(message, HumanMessage)
        )
        draft_requests.append(latest)
        return AIMessage(content="done" if latest.casefold() == "done" else next(draft_replies))

    class WorldExtractor:
        async def ainvoke(self, request):
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result

    async def narrate(llm, schema, messages):
        narrations.append("You step ashore.")
        return StoryResponse(response=narrations[-1])

    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)
    monkeypatch.setattr(WorldGenerator, "_create_extractor", lambda self: WorldExtractor())
    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
    storyteller = Storyteller(config=config)

    async def play():
        await storyteller.init("player")
        assert await storyteller.tell("A misty island", "player") == draft

        events = [event async for event in storyteller.tell_stream("Done", "player")]
        prompt = events[-1]
        assert prompt["type"] == "message"
        assert prompt["awaiting_feedback"] is True
        assert "retry" in prompt["text"].lower()
        paused = await storyteller.get_state("player")
        assert paused["phase"] == "world"
        assert paused["story"] is None
        assert paused["pending_prompt"] == prompt["text"]
        assert not narrations
        assert not list(tmp_path.glob("*.json"))

        if revise_draft:
            assert await storyteller.tell("Add a harbor", "player") == revision
            assert (await storyteller.get_state("player"))["pending_prompt"] == revision
            assert not narrations

        assert await storyteller.tell("dOnE", "player") == "You step ashore."
        return await storyteller.get_state("player")

    state = asyncio.run(play())
    assert state["phase"] == "story"
    assert state["awaiting_feedback"] is False
    assert state["story"]["world"]["name"] == "Misty Island"
    assert narrations == ["You step ashore."]
    expected_requests = ["A misty island", "Add a harbor"] if revise_draft else ["A misty island"]
    assert draft_requests == expected_requests
    assert draft in [message["content"] for message in state["messages"]]
    assert len(state["story"]["turn_summaries"]) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("opening_fails", [False, True], ids=["success", "retry"])
def test_cli_done_approves_a_waiting_draft_and_exits_story(monkeypatch, capsys, opening_fails):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    submitted = ["A misty island", "dOnE", "done"]
    if opening_fails:
        submitted.append("done")
    inputs = iter(submitted)
    fail_next = opening_fails

    async def describe_world(self, messages):
        return AIMessage(content="A misty island takes shape.")

    class WorldExtractor:
        async def ainvoke(self, request):
            return {"responses": [World(name="Misty Island")]}

    async def narrate(llm, schema, messages):
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("provider unavailable")
        return StoryResponse(response="You step ashore.")

    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs, "exit"))
    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)
    monkeypatch.setattr(WorldGenerator, "_create_extractor", lambda self: WorldExtractor())
    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    config = load_app_config().model_copy(update={"saves_dir": ""})
    storyteller = Storyteller(config=config)

    async def play():
        await interactive_conversation(storyteller, "player")
        return await storyteller.get_state("player")

    state = asyncio.run(play())
    assert state["phase"] == "story"
    assert state["turn"] == 2
    output = capsys.readouterr().out
    assert output.count("You step ashore.") == 1
    assert (STRUCTURED_OUTPUT_ERROR in output) == opening_fails
    assert list(inputs) == []


def test_cli_prints_reply_and_save_warning(capsys):
    storyteller = AsyncMock(spec=Storyteller)
    storyteller.tell_result.return_value = {
        "type": "message",
        "text": "You step ashore.",
        "save_warning": "Autosave failed. Your changes are in memory only.",
    }

    assert asyncio.run(process_single_message(storyteller, "go ashore", "player"))
    output = capsys.readouterr().out
    assert "You step ashore." in output
    assert "Your changes are in memory only." in output


def test_character_and_archive_branches_finalize_once(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    narrator_context = []

    async def narrate_or_archive(llm, schema, messages):
        if schema is StoryResponse:
            narrator_context.append(messages[0].content)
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
    story = Story(
        world=World(name="The Isles", image="isles.png"),
        characters=[CharacterObject(character=Character(name="Mira", image="mira.png"))],
    )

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
    (prompt,) = narrator_context
    assert "The Isles" in prompt and "Mira" in prompt
    assert '"image"' not in prompt

    saved = persistence.load_story(tmp_path / f"{story.story_id}.json")
    assert saved["thread_id"] == "voyage"
    assert saved["story"] == state["story"]
    assert [entry["character"]["name"] for entry in saved["story"]["characters"]] == ["Mira", "Ada"]
    assert saved["story"]["events"] == [{"turn": 1, "event": "Reached land."}]
    assert saved["story"]["turn_summaries"] == [
        {
            "turn": 1,
            "summary": "Ada led you ashore.",
            "title": "Landfall",
            "user_message_id": state["messages"][0]["id"],
        }
    ]

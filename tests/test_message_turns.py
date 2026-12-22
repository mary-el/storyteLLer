import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, message_to_dict

from app import persistence
from app.config import load_app_config
from app.graph import Storyteller
from app.state.schemas import Story, StoryEvent, TurnSummary, World
from app.utils import EventResponse, StoryResponse


@pytest.fixture
def storyteller(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    async def narrator(llm, schema, messages, *args, **kwargs):
        if schema is StoryResponse:
            return StoryResponse(response="Onward", character_commands=[], add_event=True)
        return EventResponse(summary="New summary", title="Voyage", event="New event")

    monkeypatch.setattr("app.graph.invoke_structured", narrator)
    return Storyteller(config=load_app_config().model_copy(update={"saves_dir": str(tmp_path)}))


def save_data(story=None):
    return {
        "story": (story or Story(world=World(name="Sea"))).model_dump(mode="json"),
        "phase": "story",
        "turn": 99,
        "messages": [
            message_to_dict(m)
            for m in [
                AIMessage(content="Hello", id="greeting"),
                HumanMessage(content="A sea world", id="setup"),
                SystemMessage(content="SYSTEM_EVENT: OBJECT_CREATED: {}", id="world"),
                HumanMessage(content="Look around", id="look"),
                AIMessage(content="A ship", id="reply"),
            ]
        ],
    }


def test_turns_follow_user_positions_through_repeated_rewrites(storyteller):
    async def run():
        story = Story(
            world=World(name="Sea"),
            summary="A ship",
            events=[StoryEvent(turn=2, event="Found a ship")],
            turn_summaries=[
                TurnSummary(turn=2, summary="A ship", title="Sea", user_message_id="look")
            ],
        )
        await storyteller.load(save_data(story), "1", "t")
        assert (await storyteller.get_state("1", "t"))["turn"] == 2
        await storyteller.tell("Sail", "1", "t")
        for text in ["Row", "Swim"]:
            state = await storyteller.get_state("1", "t")
            assert state["turn"] == 3
            assert [e["turn"] for e in state["story"]["events"]] == [2, 3]
            await storyteller.rewind_to_user_message("1", "t", state["messages"][-2]["id"])
            assert (await storyteller.get_state("1", "t"))["turn"] == 2
            await storyteller.tell(text, "1", "t")
        saved = persistence.load_story(storyteller.saves_dir / f"{state['story']['story_id']}.json")
        await storyteller.load(saved, "1", "reloaded")
        assert (await storyteller.get_state("1", "reloaded"))["turn"] == 3

    asyncio.run(run())


@pytest.mark.parametrize(
    ("world", "phase", "expected"),
    [
        ({"name": "Sea"}, None, "story"),
        ({}, None, "story"),
        (None, None, "world"),
        ({"name": "Sea"}, "world", "world"),
        ({"name": "Sea"}, "story", "story"),
    ],
)
def test_list_and_resume_agree_on_saved_phase(storyteller, tmp_path, world, phase, expected):
    data = save_data()
    data["story"]["world"] = world
    if phase is None:
        del data["phase"]
    else:
        data["phase"] = phase
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    async def resume():
        await storyteller.load(persistence.load_story(path), "1", "t")
        return await storyteller.get_state("1", "t")

    [listed] = persistence.list_saves(tmp_path)
    resumed = asyncio.run(resume())
    assert listed["phase"] == resumed["phase"] == expected
    assert listed["turn"] == resumed["turn"] == 2
    assert persistence.load_story(path) == data


@pytest.mark.parametrize("counter", [None, 0, 99])
def test_load_uses_messages_and_preserves_records(storyteller, counter):
    story = Story(
        world=World(),
        summary="Old summary",
        events=[StoryEvent(turn=2, event="Ship")],
        turn_summaries=[
            TurnSummary(turn=2, summary="Old summary", title="Sea", user_message_id="look")
        ],
    )

    async def run():
        data = save_data(story)
        if counter is None:
            data.pop("turn")
        else:
            data["turn"] = counter
        await storyteller.load(data, "1", "t")
        state = await storyteller.get_state("1", "t")
        assert state["turn"] == 2
        assert state["story"]["events"][0]["turn"] == 2
        await storyteller.tell("Sail", "1", "t")
        path = storyteller.saves_dir / f"{story.story_id}.json"
        saved = persistence.load_story(path)
        await storyteller.load(saved, "1", "t")
        assert (await storyteller.get_state("1", "t"))["story"] == saved["story"]
        await storyteller.rewind_to_user_message("1", "t", "look")
        assert (await storyteller.get_state("1", "t"))["story"]["events"] == []

    asyncio.run(run())


def test_rewrite_without_snapshot_keeps_earlier_events(storyteller):
    story = Story(
        world=World(),
        summary="Context",
        title="Voyage",
        events=[
            StoryEvent(turn=1, event="First event"),
            StoryEvent(turn=2, event="Replaced event"),
        ],
    )

    async def run():
        await storyteller.load(save_data(story), "1", "t")
        path = storyteller.saves_dir / f"{story.story_id}.json"
        assert not path.exists()
        await storyteller.rewind_to_user_message("1", "t", "look")
        state = await storyteller.get_state("1", "t")
        assert state["turn"] == 1
        assert state["story"]["events"] == [{"turn": 1, "event": "First event"}]
        await storyteller.tell("Sail", "1", "t")
        await storyteller.load(persistence.load_story(path), "1", "t")
        state = await storyteller.get_state("1", "t")
        assert state["turn"] == 2
        assert state["story"]["events"] == [
            {"turn": 1, "event": "First event"},
            {"turn": 2, "event": "New event"},
        ]

    asyncio.run(run())


def test_turns_without_events_still_count(storyteller, monkeypatch):
    add_event = iter([False, True])

    async def narrator(llm, schema, messages, *args, **kwargs):
        if schema is StoryResponse:
            return StoryResponse(
                response="Onward", character_commands=[], add_event=next(add_event)
            )
        return EventResponse(summary="A discovery", title="Sea", event="Found land")

    monkeypatch.setattr("app.graph.invoke_structured", narrator)

    async def run():
        await storyteller.load(save_data(), "1", "t")
        await storyteller.tell("Wait", "1", "t")
        await storyteller.tell("Explore", "1", "t")
        state = await storyteller.get_state("1", "t")
        assert state["turn"] == 4
        assert state["story"]["events"] == [{"turn": 4, "event": "Found land"}]
        assert [s["turn"] for s in state["story"]["turn_summaries"]] == [3, 4]

    asyncio.run(run())

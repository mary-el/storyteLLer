import asyncio
from io import BytesIO

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, message_to_dict
from langchain_openai import ChatOpenAI
from PIL import Image

from app import images, persistence
from app.config import load_app_config
from app.config.schema import ImageGenerationConfig
from app.graph import Storyteller
from app.history import rewound_story
from app.state.schemas import (
    Character,
    CharacterNotFound,
    CharacterObject,
    Story,
    StoryEvent,
    TurnSummary,
    World,
)
from app.story_workflow import finalize_turn_node
from app.utils import EventResponse, StoryResponse


@pytest.fixture
def storyteller(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_app_config().model_copy(update={"saves_dir": None})
    return Storyteller(config=config)


def _save_data(title: str) -> dict:
    story = Story(title=title, world=World(name=title))
    messages = [HumanMessage(content="hi"), AIMessage(content=f"welcome to {title}")]
    return {
        "story": story.model_dump(mode="json"),
        "messages": [message_to_dict(m) for m in messages],
        "phase": "story",
        "turn": 2,
    }


class TestLoadIsolation:
    def test_load_keeps_other_threads(self, storyteller):
        async def run():
            await storyteller.load(_save_data("Alpha"), "1", "t1")
            await storyteller.load(_save_data("Beta"), "1", "t2")
            return (
                await storyteller.get_session_view("1", "t1"),
                await storyteller.get_session_view("1", "t2"),
            )

        first, second = asyncio.run(run())
        assert first.story.title == "Alpha"
        assert second.story.title == "Beta"

    def test_reload_same_thread_replaces_state(self, storyteller):
        async def run():
            await storyteller.load(_save_data("Alpha"), "1", "t1")
            await storyteller.load(_save_data("Beta"), "1", "t1")
            return await storyteller.get_session_view("1", "t1")

        view = asyncio.run(run())
        assert view.story.title == "Beta"
        assert len(view.messages) == 2


@pytest.fixture
def scripted_narrator(monkeypatch):
    async def fake_invoke_structured(llm, schema, messages, *args, **kwargs):
        return StoryResponse(response="The fog lifts.", character_commands=[], add_event=False)

    monkeypatch.setattr("app.graph.invoke_structured", fake_invoke_structured)


class TestTellStream:
    def test_streams_nodes_then_message(self, storyteller, scripted_narrator):
        async def run():
            await storyteller.load(_save_data("Alpha"), "1", "t1")
            return [e async for e in storyteller.tell_stream("look around", "1", "t1")]

        events = asyncio.run(run())
        nodes = [e["node"] for e in events if e["type"] == "node"]
        assert nodes == ["story", "finalize_turn"]
        assert events[-1] == {
            "type": "message",
            "text": "The fog lifts.",
            "awaiting_feedback": False,
        }

    def test_tell_returns_final_text(self, storyteller, scripted_narrator):
        async def run():
            await storyteller.load(_save_data("Alpha"), "1", "t1")
            return await storyteller.tell("look around", "1", "t1")

        assert asyncio.run(run()) == "The fog lifts."


class TestUpdateStory:
    def test_updates_state_and_next_turn_uses_it(self, storyteller, scripted_narrator):
        async def run():
            await storyteller.load(_save_data("Alpha"), "1", "t1")
            view = await storyteller.get_session_view("1", "t1")
            edited = view.story.model_copy(
                update={"world": World(name="Edited"), "world_locked_fields": ["name"]}
            )
            await storyteller.update_story(edited, "1", "t1")
            state = await storyteller.get_state("1", "t1")
            reply = await storyteller.tell("look around", "1", "t1")
            after = await storyteller.get_state("1", "t1")
            return state, reply, after

        state, reply, after = asyncio.run(run())
        assert state["story"]["world"]["name"] == "Edited"
        assert state["story"]["world_locked_fields"] == ["name"]
        assert reply == "The fog lifts."
        assert after["story"]["world"]["name"] == "Edited"
        assert after["turn"] == 2

    def test_writes_save_file(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
        st = Storyteller(config=config)

        async def run():
            await st.load(_save_data("Alpha"), "1", "t1")
            view = await st.get_session_view("1", "t1")
            edited = view.story.model_copy(update={"title": "Renamed"})
            await st.update_story(edited, "1", "t1")
            return edited.story_id

        story_id = asyncio.run(run())
        saved = persistence.load_story(tmp_path / f"{story_id}.json")
        assert saved["story"]["title"] == "Renamed"
        assert saved["thread_id"] == "t1"
        assert saved["turn"] == 1


def test_character_edits_return_the_committed_cast_and_protect_other_records(storyteller):
    async def run():
        await storyteller.load(_save_data("Alpha"), "1", "t1")
        added = await storyteller.add_character("1", "t1", character=Character(name="Mira"))
        [mira] = added.view.story.characters
        assert added.save_warning is None
        await storyteller.add_character("1", "t1")
        edited = await storyteller.update_character(
            mira.object_id,
            Character(name="Ada", image="ada.png"),
            "1",
            "t1",
            locked_fields=["name"],
            replace_image=True,
        )
        hero, other = edited.view.story.characters
        assert hero.object_id == mira.object_id
        assert hero.character == Character(name="Ada", image="ada.png")
        assert hero.locked_fields == ["name"]
        with pytest.raises(ValueError, match="Unknown lock fields"):
            await storyteller.update_character(
                mira.object_id, Character(), "1", "t1", locked_fields=["image"]
            )
        with pytest.raises(ValueError, match="Unknown lock fields"):
            await storyteller.add_character("1", "t1", locked_fields=["missing"])
        assert await storyteller.get_session_view("1", "t1") == edited.view
        removed = await storyteller.remove_character(mira.object_id, "1", "t1")
        assert removed.view.story.characters == [other]
        assert removed.view.messages == added.view.messages

    asyncio.run(run())


def test_image_operations_change_one_attachment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_app_config().model_copy(
        update={
            "saves_dir": str(tmp_path),
            "image_generation": ImageGenerationConfig(model="image-model"),
        }
    )
    storyteller = Storyteller(config=config)
    with Image.new("RGB", (2, 2), "red") as image, BytesIO() as output:
        image.save(output, format="PNG")
        data = output.getvalue()

    async def fake_generate(*, model, prompt, client=None):
        return data

    monkeypatch.setattr("app.image_generation.generate_image", fake_generate)

    async def run():
        await storyteller.load(_save_data("Alpha"), "1", "t1")
        added = await storyteller.add_character(
            "1", "t1", character=Character(name="Mira", appearance="Tall")
        )
        hero = added.view.story.characters[0].object_id

        uploaded = await storyteller.attach_image(data, "1", "t1")
        filename = uploaded.view.story.world.image
        assert images.read_image(tmp_path, added.view.story.story_id, filename)
        assert uploaded.view.story.characters == added.view.story.characters

        generated = await storyteller.generate_image("1", "t1", object_id=hero)
        assert generated.view.story.characters[0].character.image == filename
        assert generated.view.story.world == uploaded.view.story.world

        cleared = await storyteller.clear_image("1", "t1", object_id=hero)
        assert cleared.view.story == added.view.story.with_image(filename)
        assert images.read_image(tmp_path, cleared.view.story.story_id, filename)

        with pytest.raises(CharacterNotFound):
            await storyteller.attach_image(data, "1", "t1", object_id="nobody")
        with pytest.raises(images.ImageTooLarge):
            await storyteller.attach_image(bytes(images.MAX_IMAGE_BYTES + 1), "1", "t1")
        storyteller.saves_dir = None
        with pytest.raises(images.ImageStorageUnavailable):
            await storyteller.attach_image(data, "1", "t1")
        assert await storyteller.get_session_view("1", "t1") == cleared.view

    asyncio.run(run())


def test_feedback_and_replies_follow_the_active_thread(storyteller, scripted_narrator, monkeypatch):
    drafts = iter(["A misty world.", "A snowy world."])

    async def describe_world(self, messages):
        return AIMessage(content=next(drafts))

    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)

    async def run():
        await storyteller.init("1", "wizard")
        await storyteller.load(_save_data("Alpha"), "1", "play")
        draft = await storyteller.tell_result("An island", "1", "wizard")
        assert draft["awaiting_feedback"] and draft["text"] == "A misty world."

        reply = await storyteller.tell_result("Look around", "1", "play")
        assert not reply["awaiting_feedback"] and reply["text"] == "The fog lifts."
        paused = await storyteller.get_session_view("1", "wizard")
        assert paused.awaiting_feedback and paused.pending_prompt == draft["text"]

        assert await storyteller.tell("Add snow", "1", "wizard") == "A snowy world."
        playing = await storyteller.get_session_view("1", "play")
        assert not playing.awaiting_feedback and playing.pending_prompt is None
        assert playing.messages[-1].content == reply["text"]

    asyncio.run(run())


class TestGetState:
    def test_unknown_thread_is_none(self, storyteller):
        assert asyncio.run(storyteller.get_session_view("1", "nope")) is None
        assert asyncio.run(storyteller.get_state("1", "nope")) is None

    def test_typed_view_and_serialized_state_share_the_same_transcript(self, storyteller):
        data = _save_data("Alpha")
        raw = "<think>Planning.</think> Welcome to Alpha."
        data["messages"] = [
            message_to_dict(HumanMessage(content="Enter", id="enter")),
            message_to_dict(SystemMessage(content="Internal event", id="event")),
            message_to_dict(AIMessage(content=raw, id="reply")),
        ]

        async def run():
            await storyteller.load(data, "1", "t1")
            view = await storyteller.get_session_view("1", "t1")
            unfiltered = await storyteller.get_session_view("1", "t1", include_raw_text=True)
            assert await storyteller.get_state("1", "t1") == view.model_dump(mode="json")
            assert await storyteller.get_state("1", "t1", include_raw_text=True) == (
                unfiltered.model_dump(mode="json")
            )
            return view, unfiltered

        view, unfiltered = asyncio.run(run())
        assert view.phase == "story"
        assert view.turn == 1
        assert view.story.world.name == "Alpha"
        assert view.pending_prompt is None
        assert not view.awaiting_feedback
        assert [(m.id, m.role, m.content) for m in view.messages] == [
            ("enter", "user", "Enter"),
            ("reply", "assistant", "Welcome to Alpha."),
        ]
        assert unfiltered.messages[-1].content == raw

    def test_greeting_thread(self, storyteller):
        async def run():
            greeting = await storyteller.init("1", "t1")
            return greeting, await storyteller.get_state("1", "t1")

        greeting, state = asyncio.run(run())
        assert state["phase"] == "world"
        assert state["story"] is None
        [message] = state["messages"]
        assert message["role"] == "assistant"
        assert message["content"] == greeting
        assert message["id"]

    def test_loaded_thread(self, storyteller):
        async def run():
            await storyteller.load(_save_data("Alpha"), "1", "t1")
            return await storyteller.get_state("1", "t1")

        state = asyncio.run(run())
        assert state["phase"] == "story"
        assert state["turn"] == 1
        assert state["story"]["title"] == "Alpha"
        assert state["awaiting_feedback"] is False
        assert [m["role"] for m in state["messages"]] == ["user", "assistant"]


class TestTurnSummaries:
    def test_copies_summary_forward_when_archive_does_not_run(self):
        story = Story(
            title="Voyage",
            summary="A voyage",
            world=World(name="Ithaca"),
        )

        result = asyncio.run(
            finalize_turn_node(
                {
                    "messages": [
                        HumanMessage(content="look around", id="msg-1"),
                        AIMessage(content="The fog lifts."),
                    ],
                    "story": story,
                    "turn": 0,
                }
            )
        )

        updated = result["story"]
        assert updated.turn_summaries[-1].turn == 1
        assert updated.summary == "A voyage"
        assert updated.title == "Voyage"
        assert updated.world.name == "Ithaca"
        assert updated.turn_summaries == [
            TurnSummary(turn=1, summary="A voyage", title="Voyage", user_message_id="msg-1")
        ]

    def test_archive_summary_is_kept_and_copied_on_the_next_turn(self):
        story = Story(title="Voyage", summary="A voyage", world=World(name="Ithaca"))
        first = asyncio.run(
            finalize_turn_node(
                {
                    "messages": [HumanMessage(content="look", id="msg-1")],
                    "story": story,
                    "turn": 0,
                    "_turn_summary": "The fog lifts.",
                    "_turn_title": "Fog",
                    "_new_event": StoryEvent(turn=0, event="Fog rolled in."),
                }
            )
        )
        updated = first["story"]
        assert updated.summary == "The fog lifts."
        assert updated.title == "Fog"
        assert updated.events[0].turn == 1
        assert updated.events[0].event == "Fog rolled in."
        assert updated.turn_summaries == [
            TurnSummary(
                turn=1,
                summary="The fog lifts.",
                title="Fog",
                user_message_id="msg-1",
            )
        ]

        second = asyncio.run(
            finalize_turn_node(
                {
                    "messages": [
                        HumanMessage(content="look", id="msg-1"),
                        AIMessage(content="The fog lifts."),
                        HumanMessage(content="go north", id="msg-2"),
                    ],
                    "story": updated,
                }
            )
        )
        again = second["story"]
        assert again.turn_summaries[-1].turn == 2
        assert again.summary == "The fog lifts."
        assert again.title == "Fog"
        assert again.world.name == "Ithaca"
        assert again.events == updated.events
        assert again.turn_summaries == [
            TurnSummary(turn=1, summary="The fog lifts.", title="Fog", user_message_id="msg-1"),
            TurnSummary(turn=2, summary="The fog lifts.", title="Fog", user_message_id="msg-2"),
        ]


def _rewind_save() -> dict:
    story = Story(
        title="Fog",
        summary="The fog lifts.",
        world=World(name="Ithaca"),
        world_locked_fields=["name"],
        characters=[
            CharacterObject(
                object_id="hero",
                character=Character(name="Odysseus", state="lost"),
                locked_fields=["name"],
            )
        ],
        events=[
            StoryEvent(turn=2, event="Set sail."),
            StoryEvent(turn=3, event="Fog rolled in."),
        ],
        turn_summaries=[
            TurnSummary(turn=2, summary="A voyage", title="Voyage", user_message_id="msg-1"),
            TurnSummary(turn=3, summary="The fog lifts.", title="Fog", user_message_id="msg-2"),
        ],
    )
    messages = [
        AIMessage(content="Hello", id="greet"),
        HumanMessage(content="a misty island", id="msg-0"),
        HumanMessage(content="look", id="msg-1"),
        AIMessage(content="You look.", id="ai-1"),
        SystemMessage(content="SYSTEM_EVENT: note", id="sys-1"),
        HumanMessage(content="go north", id="msg-2"),
        AIMessage(content="The fog lifts.", id="ai-2"),
    ]
    return {
        "story": story.model_dump(mode="json"),
        "messages": [message_to_dict(m) for m in messages],
        "phase": "story",
        "turn": 2,
    }


def test_rewind_keeps_summary_prefix_and_earlier_events():
    story = Story(
        title="Fog",
        summary="Later",
        world=World(name="Ithaca"),
        events=[
            StoryEvent(turn=1, event="Set sail."),
            StoryEvent(turn=3, event="Fog rolled in."),
        ],
        turn_summaries=[
            TurnSummary(turn=1, summary="A voyage", title="Voyage", user_message_id="msg-1"),
            TurnSummary(turn=2, summary="A voyage", title="Voyage", user_message_id="msg-2"),
            TurnSummary(turn=3, summary="Later", title="Fog", user_message_id="msg-3"),
        ],
    )

    rewound = rewound_story(story, 3)

    assert [item.turn for item in rewound.turn_summaries] == [1, 2]
    assert rewound.summary == "A voyage"
    assert rewound.events == [StoryEvent(turn=1, event="Set sail.")]
    assert rewound.world.name == "Ithaca"


def test_rewrite_uses_position_even_without_a_summary_snapshot():
    story = Story(
        title="Forest",
        summary="They walk the wood.",
        world=World(name="Eldarion"),
        events=[
            StoryEvent(turn=1, event="Hoofprints at the cabin."),
            StoryEvent(turn=2, event="They leave the cabin."),
            StoryEvent(turn=3, event="The trees answer."),
        ],
    )
    rewound = rewound_story(story, 2)

    assert rewound.events == [StoryEvent(turn=1, event="Hoofprints at the cabin.")]
    assert rewound.summary == "None"
    assert rewound.title == "Untitled"
    assert rewound.world.name == "Eldarion"


class TestRewindToUserMessage:
    def test_restores_summary_from_the_last_kept_turn(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
        saving = Storyteller(config=config)

        async def run():
            await saving.load(_rewind_save(), "1", "t1")
            result = await saving.rewind_to_user_message("1", "t1", "msg-2")
            assert result.save_warning is None
            assert result.view == await saving.get_session_view("1", "t1")
            return result.view

        view = asyncio.run(run())
        story = view.story
        assert [m.id for m in view.messages] == ["greet", "msg-0", "msg-1", "ai-1"]
        assert view.turn == 2
        assert story.summary == "A voyage"
        assert story.title == "Voyage"
        assert story.events == [StoryEvent(turn=2, event="Set sail.")]
        assert story.turn_summaries == [
            TurnSummary(turn=2, summary="A voyage", title="Voyage", user_message_id="msg-1")
        ]
        assert story.world.name == "Ithaca"
        assert story.world_locked_fields == ["name"]
        assert story.characters[0].character.name == "Odysseus"
        assert story.characters[0].character.state == "lost"
        assert story.characters[0].locked_fields == ["name"]

        saved = persistence.load_story(tmp_path / f"{story.story_id}.json")
        assert saved["turn"] == 2
        assert saved["story"]["summary"] == "A voyage"
        assert [m["data"]["id"] for m in saved["messages"]] == [
            "greet",
            "msg-0",
            "msg-1",
            "ai-1",
            "sys-1",
        ]

    def test_message_without_snapshot_clears_events_and_summaries(self, storyteller):
        async def run():
            await storyteller.load(_rewind_save(), "1", "t1")
            return await storyteller.rewind_to_user_message("1", "t1", "msg-0")

        result = asyncio.run(run())
        assert result.save_warning is None
        story = result.view.story
        assert [m.id for m in result.view.messages] == ["greet"]
        assert result.view.turn == 0
        assert story.summary == "None"
        assert story.title == "Untitled"
        assert story.events == []
        assert story.turn_summaries == []
        assert story.world.name == "Ithaca"
        assert story.characters[0].character.name == "Odysseus"
        assert story.characters[0].locked_fields == ["name"]

    def test_unknown_or_non_user_message_raises(self, storyteller):
        async def run(message_id: str):
            await storyteller.load(_rewind_save(), "1", "t1")
            await storyteller.rewind_to_user_message("1", "t1", message_id)

        with pytest.raises(KeyError):
            asyncio.run(run("missing"))
        with pytest.raises(KeyError):
            asyncio.run(run("ai-2"))

    def test_rewrite_without_snapshot_uses_message_number(self, storyteller, monkeypatch):
        async def fake_invoke(llm, schema, messages, *args, **kwargs):
            if schema is StoryResponse:
                return StoryResponse(
                    response="The wood stirs.", character_commands=[], add_event=True
                )
            return EventResponse(summary="After", title="Forest", event="The trees answer.")

        monkeypatch.setattr("app.graph.invoke_structured", fake_invoke)
        story = Story(
            title="Forest",
            summary="They walk the wood.",
            world=World(name="Eldarion"),
            events=[
                StoryEvent(turn=1, event="Hoofprints at the cabin."),
                StoryEvent(turn=8, event="They leave the cabin."),
            ],
        )
        messages = [
            AIMessage(content="Hello", id="greet"),
            HumanMessage(content="a world", id="m0"),
            HumanMessage(content="ask the trees", id="m-late"),
            AIMessage(content="The wood is quiet.", id="a-late"),
        ]
        save = {
            "story": story.model_dump(mode="json"),
            "messages": [message_to_dict(m) for m in messages],
            "phase": "story",
            "turn": 8,
        }

        async def run():
            await storyteller.load(save, "1", "t1")
            await storyteller.rewind_to_user_message("1", "t1", "m-late")
            await storyteller.tell("ask the trees", "1", "t1")
            return await storyteller.get_state("1", "t1")

        state = asyncio.run(run())
        events = state["story"]["events"]
        assert [(event["turn"], event["event"]) for event in events] == [
            (1, "Hoofprints at the cabin."),
            (2, "The trees answer."),
        ]
        assert state["turn"] == 2
        assert state["story"]["world"]["name"] == "Eldarion"

    def test_rewrite_keeps_earlier_events_and_continues_the_turn(self, storyteller, monkeypatch):
        """Rewinding a later line, then narrating, must not reset the event list to Turn 1."""
        event_n = {"n": 0}

        async def fake_invoke(llm, schema, messages, *args, **kwargs):
            if schema is StoryResponse:
                return StoryResponse(response="Onward.", character_commands=[], add_event=True)
            event_n["n"] += 1
            return EventResponse(
                summary=f"Summary {event_n['n']}",
                title="Voyage",
                event=f"Event {event_n['n']}",
            )

        monkeypatch.setattr("app.graph.invoke_structured", fake_invoke)
        save = {
            "story": Story(world=World(name="Ithaca")).model_dump(mode="json"),
            "messages": [],
            "phase": "story",
            "turn": 0,
        }

        async def run():
            await storyteller.load(save, "1", "t1")
            await storyteller.tell("look", "1", "t1")
            await storyteller.tell("go north", "1", "t1")
            state = await storyteller.get_state("1", "t1")
            user_ids = [m["id"] for m in state["messages"] if m["role"] == "user"]
            summary_ids = [item["user_message_id"] for item in state["story"]["turn_summaries"]]
            await storyteller.rewind_to_user_message("1", "t1", user_ids[-1])
            kept = await storyteller.get_state("1", "t1")
            await storyteller.tell("go south", "1", "t1")
            after = await storyteller.get_state("1", "t1")
            return user_ids, summary_ids, state, kept, after

        user_ids, summary_ids, state, kept, after = asyncio.run(run())
        assert summary_ids == user_ids
        assert [event["turn"] for event in state["story"]["events"]] == [1, 2]
        assert [event["turn"] for event in kept["story"]["events"]] == [1]
        assert [event["event"] for event in after["story"]["events"]] == ["Event 1", "Event 3"]
        assert [event["turn"] for event in after["story"]["events"]] == [1, 2]

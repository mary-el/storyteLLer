import asyncio
import json
from io import BytesIO

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, message_to_dict
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
from PIL import Image
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from app import images, persistence
from app.config import load_app_config
from app.graph import Storyteller
from app.state.schemas import Character, CharacterObject, Story, StoryEvent, TurnSummary, World
from app.utils import STRUCTURED_OUTPUT_ERROR, EventResponse, StoryResponse


def _page():
    from app.ui import main

    main()


@pytest.fixture
def storyteller(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_app_config().model_copy(update={"saves_dir": None})
    return Storyteller(config=config)


def _transcript(at: AppTest) -> list[tuple[str, str]]:
    rows = []
    for message in at.chat_message:
        text = message.markdown[0].value if len(message.markdown) else ""
        rows.append((message.name, text))
    return rows


def _load_transcript(storyteller: Storyteller) -> None:
    story = Story(
        title="Fog",
        summary="The fog lifts.",
        world=World(name="Ithaca"),
        world_locked_fields=["name"],
        characters=[CharacterObject(character=Character(name="Odysseus"))],
        events=[StoryEvent(turn=1, event="Set sail.")],
        turn_summaries=[
            TurnSummary(turn=1, summary="A voyage", title="Voyage", user_message_id="msg-1")
        ],
    )
    messages = [
        AIMessage(content="Hello", id="greet"),
        HumanMessage(content="look", id="msg-1"),
        AIMessage(content="You look.", id="ai-1"),
        HumanMessage(content="go north", id="msg-2"),
        AIMessage(content="The fog lifts.", id="ai-2"),
    ]
    save = {
        "story": story.model_dump(mode="json"),
        "messages": [message_to_dict(m) for m in messages],
        "phase": "story",
        "turn": 1,
    }
    asyncio.run(storyteller.load(save, "1", "t1"))


def _app(storyteller: Storyteller) -> AppTest:
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state.storyteller = storyteller
    at.session_state.thread_id = "t1"
    return at


def _store_image(saves_dir, story_id: str, color: str) -> str:
    with Image.new("RGB", (2, 2), color) as image, BytesIO() as output:
        image.save(output, format="PNG")
        return images.save_image(saves_dir, story_id, output.getvalue())


@pytest.mark.parametrize("phase", ["world", "story"])
def test_chat_renders_live_reply_before_model_finishes(storyteller, monkeypatch, phase):
    if phase == "story":
        _load_transcript(storyteller)

    heading = '{"response":"' if phase == "story" else ""
    streamed = asyncio.Event()
    visible_when_live = []
    markdown = DeltaGenerator.markdown

    def record_markdown(self, body, *args, **kwargs):
        visible_when_live.append(body)
        if body == "A misty island":
            streamed.set()
        return markdown(self, body, *args, **kwargs)

    async def generate(self, messages, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=heading + "A misty"))
        yield ChatGenerationChunk(message=AIMessageChunk(content=" island"))
        await asyncio.wait_for(streamed.wait(), timeout=5)
        if phase == "story":
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=' appears.","add_event":false}')
            )
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    additional_kwargs={"parsed": {"response": "A misty island appears."}},
                )
            )
        else:
            yield ChatGenerationChunk(message=AIMessageChunk(content=" appears."))

    monkeypatch.setattr(DeltaGenerator, "markdown", record_markdown)
    monkeypatch.setattr(ChatOpenAI, "_astream", generate)
    at = _app(storyteller).run()
    prefix = _transcript(at)
    at.chat_input[0].set_value("Describe the island").run()

    assert not at.exception
    assert not at.error
    assert "A misty island" in visible_when_live
    assert all(not line.startswith("{") for line in visible_when_live)
    assert _transcript(at) == [
        *prefix,
        ("user", "Describe the island"),
        ("assistant", "A misty island appears."),
    ]


@pytest.mark.parametrize("image_state", ["saved", "missing", "unreadable", "unset"])
def test_world_image_appears_above_collapsed_details(storyteller, tmp_path, image_state):
    storyteller.saves_dir = tmp_path
    story = Story(world=World(name="Ithaca"))
    if image_state in ("saved", "unreadable"):
        story.world.image = _store_image(tmp_path, story.story_id, "blue")
        if image_state == "unreadable":
            path, _ = images.find_image(tmp_path, story.story_id, story.world.image)
            path.write_bytes(b"invalid image")
    elif image_state == "missing":
        story.world.image = f"{'0' * 64}.png"
    save = {"story": story.model_dump(mode="json", exclude_none=True), "phase": "story"}
    asyncio.run(storyteller.load(save, "1", "t1"))

    at = _app(storyteller).run()

    assert not at.exception
    details = at.sidebar.expander[0]
    assert details.label == "World details"
    assert not details.proto.expanded
    assert json.loads(details.json[0].value)["name"] == "Ithaca"
    previews = at.sidebar.get("imgs")
    if image_state == "saved":
        [preview] = previews
        elements = list(at.sidebar.children.values())
        assert elements[elements.index(details) - 1] is preview
    else:
        assert not previews


def test_character_images_follow_their_details_and_saved_edits(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    story = Story(
        world=World(name="Ithaca"),
        characters=[
            CharacterObject(character=Character(name="Odysseus")),
            CharacterObject(character=Character(name="Penelope")),
        ],
    )
    odysseus, penelope = [co.character for co in story.characters]
    odysseus.image = _store_image(tmp_path, story.story_id, "blue")
    penelope.image = _store_image(tmp_path, story.story_id, "green")
    save = {"story": story.model_dump(mode="json"), "phase": "story"}
    asyncio.run(storyteller.load(save, "1", "t1"))

    at = _app(storyteller).run()
    assert not at.exception
    details = at.sidebar.expander[1:3]
    assert [panel.label for panel in details] == ["Odysseus", "Penelope"]
    previews = at.sidebar.get("imgs")
    elements = list(at.sidebar.children.values())
    for preview, panel in zip(previews, details, strict=True):
        assert not panel.proto.expanded
        assert elements[elements.index(panel) - 1] is preview
    odysseus_url, penelope_url = [preview.proto.imgs[0].url for preview in previews]
    assert odysseus_url != penelope_url

    odysseus.image = _store_image(tmp_path, story.story_id, "red")
    assert asyncio.run(storyteller.update_story(story, "1", "t1")) is None
    at.run()
    assert not at.exception
    replacement, unchanged = at.sidebar.get("imgs")
    assert replacement.proto.imgs[0].url != odysseus_url
    assert unchanged.proto.imgs[0].url == penelope_url

    odysseus.image = None
    assert asyncio.run(storyteller.update_story(story, "1", "t1")) is None
    at.run()
    assert not at.exception
    [remaining] = at.sidebar.get("imgs")
    assert remaining.proto.imgs[0].url == penelope_url
    assert at.sidebar.expander[1].label == "Odysseus"


def test_rewrite_fills_composer_and_confirm_truncates_before_reply(storyteller, monkeypatch):
    _load_transcript(storyteller)
    seen = []

    async def narrate(llm, schema, messages):
        seen.extend(
            (message.type, message.content)
            for message in messages
            if isinstance(message, (AIMessage, HumanMessage))
        )
        return StoryResponse(response=json.dumps({"response": "A new reply."}))

    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    at = _app(storyteller).run()
    assert not at.exception

    for message in at.chat_message:
        labels = [button.label for button in message.button]
        if message.name == "assistant":
            assert "✍" not in labels
        else:
            assert labels == ["✍"]
            assert message.button[0].help == "Rewrite"
            assert message.button[0].proto.type == "tertiary"

    assert len(at.chat_input) == 1
    next(button for button in at.button if button.key == "rewrite_msg-1").click().run()
    assert not at.exception
    assert len(at.chat_input) == 0
    assert at.text_area[0].value == "look"

    at.text_area[0].set_value("look again")
    next(button for button in at.button if button.key == "send_rewrite").click().run()
    assert not at.exception
    assert any(
        "This message and everything after it will be removed, including later events."
        in caption.value
        for caption in at.caption
    )
    assert _transcript(at) == [("assistant", "Hello")]

    next(button for button in at.button if button.key == "confirm_rewrite").click().run()
    assert not at.exception
    assert seen == [("human", "look again")]
    expected = [
        ("assistant", "Hello"),
        ("user", "look again"),
        ("assistant", "A new reply."),
    ]
    assert _transcript(at) == expected
    assert len(at.chat_input) == 1

    view = asyncio.run(storyteller.get_session_view("1", "t1"))
    assert view.messages[0].id == "greet"
    assert view.story.world.name == "Ithaca"
    assert view.story.characters[0].character.name == "Odysseus"
    assert view.story.world_locked_fields == ["name"]


def test_cancel_rewrite_restores_chat_input(storyteller):
    _load_transcript(storyteller)
    at = _app(storyteller).run()
    next(button for button in at.button if button.key == "rewrite_msg-2").click().run()
    assert at.text_area[0].value == "go north"
    assert ("user", "go north") not in _transcript(at)
    assert ("assistant", "The fog lifts.") not in _transcript(at)
    assert ("user", "look") in _transcript(at)
    assert all(
        "✍" not in [button.label for button in message.button] for message in at.chat_message
    )

    next(button for button in at.button if button.key == "cancel_rewrite").click().run()
    assert not at.exception
    assert "rewrite_message_id" not in at.session_state
    assert len(at.chat_input) == 1
    assert ("user", "go north") in _transcript(at)
    assert ("assistant", "The fog lifts.") in _transcript(at)


def test_confirmed_rewrite_keeps_earlier_events_with_real_graph(storyteller, monkeypatch):
    async def narrator(llm, schema, messages, *args, **kwargs):
        if schema is StoryResponse:
            return StoryResponse(response="You sail south.", character_commands=[], add_event=True)
        return EventResponse(summary="Sailing south", title="Sea", event="Turned south")

    monkeypatch.setattr("app.graph.invoke_structured", narrator)
    _load_transcript(storyteller)
    at = _app(storyteller).run()
    next(b for b in at.button if b.key == "rewrite_msg-2").click().run()
    at.text_area[0].set_value("go south")
    next(b for b in at.button if b.key == "send_rewrite").click().run()
    next(b for b in at.button if b.key == "confirm_rewrite").click().run()
    assert not at.exception
    state = asyncio.run(storyteller.get_state("1", "t1"))
    assert state["turn"] == 2
    assert state["story"]["events"] == [
        {"turn": 1, "event": "Set sail."},
        {"turn": 2, "event": "Turned south"},
    ]
    assert [(m["role"], m["content"]) for m in state["messages"]][-2:] == [
        ("user", "go south"),
        ("assistant", "You sail south."),
    ]


@pytest.mark.parametrize("rewriting", [False, True], ids=["chat", "rewrite"])
def test_chat_retries_narration_without_showing_failed_turn_in_history(
    storyteller, monkeypatch, rewriting
):
    outcomes = iter(
        [RuntimeError("provider unavailable"), StoryResponse(response="You sail south.")]
    )

    async def narrate(llm, schema, messages):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    _load_transcript(storyteller)
    at = _app(storyteller).run()
    prefix = _transcript(at)
    if rewriting:
        prefix = prefix[:3]
        next(button for button in at.button if button.key == "rewrite_msg-2").click().run()
        at.text_area[0].set_value("go south")
        next(button for button in at.button if button.key == "send_rewrite").click().run()
        next(button for button in at.button if button.key == "confirm_rewrite").click().run()
    else:
        at.chat_input[0].set_value("go south").run()

    assert not at.exception
    assert [alert.value for alert in at.error] == [STRUCTURED_OUTPUT_ERROR]
    assert _transcript(at) == prefix

    next(button for button in at.button if button.key == "retry_turn").click().run()

    assert not at.exception
    assert not at.error
    assert _transcript(at) == [*prefix, ("user", "go south"), ("assistant", "You sail south.")]


def test_rewrite_keeps_rewind_warning_if_replacement_fails(storyteller, tmp_path, monkeypatch):
    async def narration_failure(llm, schema, messages):
        raise RuntimeError("provider unavailable")

    def disk_failure(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr("app.graph.invoke_structured", narration_failure)
    monkeypatch.setattr(persistence, "save_story", disk_failure)
    storyteller.saves_dir = tmp_path
    _load_transcript(storyteller)
    at = _app(storyteller).run()
    prefix = _transcript(at)[:3]
    next(button for button in at.button if button.key == "rewrite_msg-2").click().run()
    at.text_area[0].set_value("go south")
    next(button for button in at.button if button.key == "send_rewrite").click().run()
    next(button for button in at.button if button.key == "confirm_rewrite").click().run()

    assert not at.exception
    assert _transcript(at) == prefix
    assert "in memory only" in at.warning[0].value
    assert at.error[0].value == STRUCTURED_OUTPUT_ERROR


def test_chat_shows_save_warning_until_the_next_save(storyteller, tmp_path, monkeypatch):
    async def narrate(llm, schema, messages):
        return StoryResponse(response="You sail south.")

    def disk_failure(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    storyteller.saves_dir = tmp_path
    _load_transcript(storyteller)
    at = _app(storyteller).run()

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "save_story", disk_failure)
        at.chat_input[0].set_value("go south").run()

    assert "in memory only" in at.warning[0].value
    assert _transcript(at)[-2:] == [("user", "go south"), ("assistant", "You sail south.")]

    at.chat_input[0].set_value("go ashore").run()
    assert not at.warning
    [path] = tmp_path.glob("*.json")
    assert persistence.load_story(path)["turn"] == 4


def test_rewrite_second_feedback_while_the_world_wizard_is_paused(storyteller, monkeypatch):
    drafts = {
        "An island": "An island takes shape.",
        "Add a harbor": "The island now has a harbor.",
        "Add a lighthouse": "The island now has a lighthouse.",
    }
    requests = []

    async def describe_world(self, messages):
        latest = next(
            message.content for message in reversed(messages) if isinstance(message, HumanMessage)
        )
        requests.append(latest)
        return AIMessage(content=drafts[latest])

    monkeypatch.setattr(ChatOpenAI, "ainvoke", describe_world)
    at = _app(storyteller).run()
    at.chat_input[0].set_value("An island").run()
    first = asyncio.run(storyteller.get_session_view("1", "t1"))

    at.chat_input[0].set_value("Add a harbor").run()
    before = asyncio.run(storyteller.get_session_view("1", "t1"))
    assert before.turn == 2
    assert before.messages[:-2] == first.messages
    assert before.pending_prompt == drafts["Add a harbor"]
    removed_id = before.messages[-2].id

    next(button for button in at.button if button.key == f"rewrite_{removed_id}").click().run()
    assert at.text_area[0].value == "Add a harbor"
    at.text_area[0].set_value("Add a lighthouse")
    next(button for button in at.button if button.key == "send_rewrite").click().run()
    next(button for button in at.button if button.key == "confirm_rewrite").click().run()
    assert not at.exception

    after = asyncio.run(storyteller.get_session_view("1", "t1"))
    assert after.awaiting_feedback is True
    assert after.pending_prompt == drafts["Add a lighthouse"]
    assert after.turn == 2
    assert after.messages[:-2] == first.messages
    assert after.messages[-2].id != removed_id
    assert _transcript(at)[-2:] == [
        ("user", "Add a lighthouse"),
        ("assistant", "The island now has a lighthouse."),
    ]
    assert requests == ["An island", "Add a harbor", "Add a lighthouse"]

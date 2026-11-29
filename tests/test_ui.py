import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, message_to_dict
from streamlit.testing.v1 import AppTest

from app import persistence
from app.config import load_app_config
from app.graph import Storyteller
from app.state.schemas import Character, CharacterObject, Story, StoryEvent, TurnSummary, World
from app.utils import STRUCTURED_OUTPUT_ERROR, EventResponse, StoryResponse


def _page():
    from app.ui import chat_page

    chat_page()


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


def _load_transcript(storyteller: Storyteller) -> list[dict]:
    story = Story(
        title="Fog",
        summary="The fog lifts.",
        world=World(name="Ithaca"),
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
    return [
        {"role": "assistant", "content": "Hello", "thinking": None},
        {"role": "user", "content": "look"},
        {"role": "assistant", "content": "You look.", "thinking": None},
        {"role": "user", "content": "go north"},
        {"role": "assistant", "content": "The fog lifts.", "thinking": None},
    ]


def _app(storyteller: Storyteller, messages: list[dict], monkeypatch) -> AppTest:
    import streamlit as st

    from app import ui

    monkeypatch.setattr(ui.st, "page_link", lambda *args, **kwargs: None)
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state.storyteller = storyteller
    at.session_state.thread_id = "t1"
    at.session_state.messages = messages
    at.session_state.bootstrapped = True
    at.session_state.editor_page = st.Page(lambda: None, title="World", url_path="editor")
    return at


def test_rewrite_fills_composer_and_confirm_truncates_before_reply(storyteller, monkeypatch):
    messages = _load_transcript(storyteller)
    seen: dict = {}

    async def fake_tell_result(query, user_id, thread_id=None):
        import streamlit as st

        seen["query"] = query
        seen["messages"] = [(m["role"], m["content"]) for m in st.session_state.messages]
        return {
            "type": "message",
            "text": json.dumps({"response": "A new reply."}),
            "awaiting_feedback": False,
        }

    storyteller.tell_result = fake_tell_result
    at = _app(storyteller, messages, monkeypatch).run()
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
    assert seen["query"] == "look again"
    assert ("user", "go north") not in seen["messages"]
    assert ("assistant", "The fog lifts.") not in seen["messages"]
    assert ("assistant", "You look.") not in seen["messages"]
    assert ("user", "look again") not in seen["messages"]
    assert ("assistant", "A new reply.") not in seen["messages"]
    expected = [
        ("assistant", "Hello"),
        ("user", "look again"),
        ("assistant", "A new reply."),
    ]
    assert [(row["role"], row["content"]) for row in at.session_state.messages] == expected
    assert _transcript(at)[: len(expected)] == expected
    assert len(at.chat_input) == 1

    snap = asyncio.run(
        storyteller.graph.aget_state({"configurable": {"user_id": "1", "thread_id": "t1"}})
    )
    assert [message.id for message in snap.values["messages"]] == ["greet"]
    assert snap.values["story"].world.name == "Ithaca"
    assert snap.values["story"].characters[0].character.name == "Odysseus"


def test_cancel_rewrite_restores_chat_input(storyteller, monkeypatch):
    messages = _load_transcript(storyteller)
    at = _app(storyteller, messages, monkeypatch).run()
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
    messages = _load_transcript(storyteller)
    at = _app(storyteller, messages, monkeypatch).run()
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
    messages = _load_transcript(storyteller)
    at = _app(storyteller, messages, monkeypatch).run()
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


def test_chat_shows_save_warning_until_the_next_save(storyteller, tmp_path, monkeypatch):
    async def narrate(llm, schema, messages):
        return StoryResponse(response="You sail south.")

    def disk_failure(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    storyteller.saves_dir = tmp_path
    messages = _load_transcript(storyteller)
    at = _app(storyteller, messages, monkeypatch).run()

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "save_story", disk_failure)
        at.chat_input[0].set_value("go south").run()

    assert "in memory only" in at.warning[0].value
    assert _transcript(at)[-2:] == [("user", "go south"), ("assistant", "You sail south.")]

    at.chat_input[0].set_value("go ashore").run()
    assert not at.warning
    [path] = tmp_path.glob("*.json")
    assert persistence.load_story(path)["turn"] == 4

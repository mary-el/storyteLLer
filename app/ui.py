"""Streamlit chat UI for storyteLLer."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime

import streamlit as st

from app import persistence, ui_editor
from app.graph import Storyteller
from app.startup import startup
from app.state.schemas import coerce_story
from app.ui_images import render_saved_image
from app.utils import STRUCTURED_OUTPUT_ERROR, logger, split_thinking, strip_thinking

_USER_ID = "1"


# ── session init ──────────────────────────────────────────────────────────────


def _init_session() -> None:
    if "storyteller" not in st.session_state:
        st.session_state.storyteller = Storyteller()
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.user_id = _USER_ID


def _thread_id() -> str:
    return st.session_state.thread_id


_REWRITE_KEYS = ("rewrite_message_id", "rewrite_draft", "rewrite_confirm", "rewrite_scroll")


def _drop_rewrite_state() -> None:
    for key in _REWRITE_KEYS:
        st.session_state.pop(key, None)


def _consume_rewrite_clear() -> None:
    """Drop rewrite widgets before they are created, after send or cancel."""
    if st.session_state.pop("rewrite_clear", False):
        _drop_rewrite_state()


def _parse_response(raw: str) -> tuple[str, str | None]:
    thinking, visible = split_thinking(raw)
    try:
        parsed = json.loads(visible)
        response = parsed.get("response", visible) or visible
        return response, thinking
    except (json.JSONDecodeError, AttributeError):
        return visible, thinking


def _render_assistant_message(content: str, thinking: str | None = None) -> None:
    st.markdown(content)
    if thinking:
        with st.expander("Model reasoning", expanded=False):
            st.markdown(thinking)


# ── sidebar ───────────────────────────────────────────────────────────────────


def _load_save(save_meta: dict) -> None:
    """Load a save file into a fresh Storyteller and restore chat history."""
    save_data = persistence.load_story(save_meta["path"])
    active_thread_id = save_data.get("thread_id") or str(uuid.uuid4())
    new_storyteller = Storyteller()
    asyncio.run(new_storyteller.load(save_data, _USER_ID, active_thread_id))
    st.session_state.storyteller = new_storyteller
    st.session_state.thread_id = active_thread_id
    st.session_state.pop("failed_turn", None)
    st.session_state.pop("save_warning", None)
    _drop_rewrite_state()


def _new_story() -> None:
    """Start a fresh story on a new thread id."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.pop("failed_turn", None)
    st.session_state.pop("save_warning", None)
    _drop_rewrite_state()


def _render_load_section() -> None:
    saves_dir = st.session_state.storyteller.saves_dir
    saves = persistence.list_saves(saves_dir) if saves_dir else []
    with st.expander(f"Load a world ({len(saves)} saved)", expanded=False):
        if not saves:
            st.caption("No saved worlds yet. Play a turn to create one.")
            return
        for save in saves:
            saved_dt = save["saved_at"]
            try:
                saved_dt = datetime.fromisoformat(save["saved_at"]).strftime("%b %d %H:%M")
            except ValueError:
                pass
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{save['title']}**")
                st.caption(f"Phase: {save['phase']} · Turn {save['turn']} · {saved_dt}")
            with col2:
                if st.button("Resume", key=f"load_{save['story_id']}"):
                    with st.spinner(f"Loading {save['title']}…"):
                        _load_save(save)
                    st.rerun()


def _render_sidebar(story, phase: str) -> None:
    saves_dir = st.session_state.storyteller.saves_dir
    with st.sidebar:
        st.title("storyteLLer")
        if st.button("New Story", use_container_width=True):
            _new_story()
            st.rerun()

        phase_color = {"world": "🌍", "story": "📖"}.get(phase, "•")
        st.markdown(f"**Phase:** {phase_color} `{phase}`")

        st.divider()

        if story and story.world:
            st.markdown(f"**World:** {story.world.name}")
            render_saved_image(saves_dir, story.story_id, story.world.image)
            with st.expander("World details"):
                st.json(story.world.model_dump(exclude={"image"}), expanded=False)
        else:
            st.caption("No world yet.")

        st.divider()

        if story and story.characters:
            st.markdown(f"**Characters** ({len(story.characters)})")
            for co in story.characters:
                character = co.character
                render_saved_image(saves_dir, story.story_id, character.image)
                with st.expander(character.name):
                    st.json(character.model_dump(exclude={"image"}), expanded=False)
        else:
            st.caption("No characters yet.")

        if st.button("Edit world & characters"):
            st.session_state[ui_editor.EDITOR_OPEN] = True
            st.rerun()

        st.divider()

        if story and story.summary:
            st.markdown("**Story summary**")
            st.caption(story.summary)

        if story and story.events:
            with st.expander(f"Events ({len(story.events)})"):
                for ev in reversed(story.events):
                    st.markdown(f"- **Turn {ev.turn}:** {ev.event}")

        st.divider()
        _render_load_section()


# ── main ──────────────────────────────────────────────────────────────────────


def _render_history(messages: list[dict], pending_prompt: str | None) -> None:
    rewriting_id = st.session_state.get("rewrite_message_id")
    for msg in messages:
        message_id = msg["id"]
        if rewriting_id and message_id == rewriting_id:
            break
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_assistant_message(*_parse_response(msg["content"]))
                continue
            if not message_id or rewriting_id:
                st.markdown(msg["content"])
                continue
            text_col, rewrite_col = st.columns([15, 1], vertical_alignment="center")
            with text_col:
                st.markdown(msg["content"])
            with rewrite_col:
                if st.button(
                    "✍",
                    key=f"rewrite_{message_id}",
                    help="Rewrite",
                    type="tertiary",
                ):
                    st.session_state.rewrite_message_id = message_id
                    st.session_state.rewrite_draft = msg["content"]
                    st.session_state.rewrite_confirm = False
                    st.session_state.rewrite_scroll = True
                    st.rerun()

    if pending_prompt and not rewriting_id:
        last = messages[-1] if messages else None
        if not (
            last
            and last["role"] == "assistant"
            and strip_thinking(last["content"]) == pending_prompt
        ):
            st.info(pending_prompt)


def _submit_turn(user_input: str) -> None:
    reply = st.empty()
    reply.markdown("*Narrating…*")

    async def stream_reply() -> dict:
        result = {"type": "error", "text": STRUCTURED_OUTPUT_ERROR}
        async for event in st.session_state.storyteller.tell_stream(
            user_input, _USER_ID, _thread_id(), stream_text=True
        ):
            if event["type"] == "preview":
                reply.markdown(event["text"] or "*Narrating…*")
            elif event["type"] in ("message", "error"):
                result = event
        return result

    try:
        result = asyncio.run(stream_reply())
    except Exception as e:
        logger.error(f"UI tell failed: {e}")
        result = {"type": "error", "text": STRUCTURED_OUTPUT_ERROR}
    reply.empty()

    if result["type"] == "error":
        st.session_state.failed_turn = {"input": user_input, "error": result["text"]}
    else:
        st.session_state.pop("failed_turn", None)
        st.session_state.save_warning = result.get("save_warning")
    st.rerun()


def _commit_rewrite() -> None:
    text = str(st.session_state.get("rewrite_draft", "")).strip()
    if not text:
        return
    message_id = st.session_state.rewrite_message_id
    try:
        st.session_state.save_warning = asyncio.run(
            st.session_state.storyteller.rewind_to_user_message(_USER_ID, _thread_id(), message_id)
        )
    except KeyError:
        st.error("That message is no longer in the story.")
        return

    st.session_state.rewrite_clear = True
    _submit_turn(text)


_REWRITE_SCROLL_JS = """
<script>
const doc = window.parent.document;
let tries = 0;
function reveal() {
  const anchor = doc.getElementById("rewrite-anchor");
  if (!anchor) {
    if (tries++ < 20) setTimeout(reveal, 50);
    return;
  }
  anchor.scrollIntoView({behavior: "smooth", block: "center"});
  const area = doc.querySelector('textarea[aria-label="Your reply…"]');
  if (area) area.focus();
}
reveal();
</script>
"""


def _render_rewrite_composer() -> None:
    st.markdown('<div id="rewrite-anchor"></div>', unsafe_allow_html=True)
    if st.session_state.pop("rewrite_scroll", False):
        st.iframe(_REWRITE_SCROLL_JS, height=1)
    st.text_area("Your reply…", key="rewrite_draft", label_visibility="collapsed")
    if st.session_state.get("rewrite_confirm"):
        st.caption("This message and everything after it will be removed, including later events.")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button(
                "Confirm rewrite",
                key="confirm_rewrite",
                type="primary",
                use_container_width=True,
            ):
                _commit_rewrite()
        with cancel_col:
            if st.button("Cancel", key="cancel_rewrite", use_container_width=True):
                st.session_state.rewrite_clear = True
                st.rerun()
        return

    send_col, cancel_col = st.columns(2)
    with send_col:
        if st.button("Send", key="send_rewrite", type="primary", use_container_width=True):
            if str(st.session_state.get("rewrite_draft", "")).strip():
                st.session_state.rewrite_confirm = True
                st.rerun()
    with cancel_col:
        if st.button("Cancel", key="cancel_rewrite", use_container_width=True):
            st.session_state.rewrite_clear = True
            st.rerun()


def _render_composer() -> None:
    if st.session_state.get("rewrite_message_id"):
        _render_rewrite_composer()
        return
    if failed_turn := st.session_state.get("failed_turn"):
        st.error(failed_turn["error"])
        st.text(failed_turn["input"])
        if st.button("Retry", key="retry_turn"):
            _submit_turn(failed_turn["input"])
    if user_input := st.chat_input("Your reply…"):
        _submit_turn(user_input)


def chat_page() -> None:
    _consume_rewrite_clear()
    storyteller = st.session_state.storyteller
    thread_id = _thread_id()
    state = asyncio.run(storyteller.get_state(_USER_ID, thread_id, include_raw_text=True))
    if state is None:
        asyncio.run(storyteller.init(_USER_ID, thread_id))
        state = asyncio.run(storyteller.get_state(_USER_ID, thread_id, include_raw_text=True))
        assert state is not None

    _render_sidebar(coerce_story(state["story"]), state["phase"])

    st.header("storyteLLer", divider="gray")
    if warning := st.session_state.get("save_warning"):
        st.warning(warning)
    _render_history(state["messages"], state["pending_prompt"])
    _render_composer()


def main() -> None:
    startup()
    st.set_page_config(page_title="storyteLLer", page_icon="📖", layout="wide")
    _init_session()
    if st.session_state.get(ui_editor.EDITOR_OPEN):
        ui_editor.render()
    else:
        chat_page()


if __name__ == "__main__":
    main()

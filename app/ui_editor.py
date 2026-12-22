"""Streamlit view for editing the current story's world and characters."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import streamlit as st
from pydantic import BaseModel

from app import image_generation, images
from app.graph import EditPending, ThreadNotFound
from app.state.schemas import (
    Character,
    CharacterObject,
    MutationResult,
    Story,
    World,
    WorldNotFound,
)
from app.ui_images import render_downloadable_image

EDITOR_OPEN = "editor_open"
_GENERATION_NOTICE = "Your text and lock edits are still unsaved."
_EDITOR_NOTICE = "editor_notice"
_PENDING_DELETE = "pending_character_delete"
_PENDING_LEAVE = "pending_editor_leave"


def _finish_save(
    warning: str | None,
    success_message: str,
    *,
    image_revision: str | None = None,
    reset_prompt: bool = False,
) -> None:
    if image_revision is not None:
        st.session_state[image_revision] = st.session_state.get(image_revision, 0) + 1
        st.session_state.pop(f"{image_revision}:clear", None)
        if reset_prompt:
            prompt_revision = f"{image_revision}:prompt_revision"
            st.session_state[prompt_revision] = st.session_state.get(prompt_revision, 0) + 1
    st.session_state.save_warning = warning
    if warning is None:
        st.toast(success_message)
    st.rerun()


def _commit_edit(
    request: Coroutine[Any, Any, MutationResult],
    success_message: str,
    image_revision: str | None = None,
) -> None:
    try:
        result = asyncio.run(request)
    except ThreadNotFound:
        st.error("This story is no longer available.")
    except (EditPending, WorldNotFound) as exc:
        st.error(str(exc))
    else:
        _finish_save(result.save_warning, success_message, image_revision=image_revision)


def _save(
    story: Story,
    success_message: str,
    *,
    image_revision: str | None = None,
    reset_prompt: bool = False,
) -> None:
    warning = asyncio.run(
        st.session_state.storyteller.update_story(
            story, st.session_state.user_id, st.session_state.thread_id
        )
    )
    _finish_save(warning, success_message, image_revision=image_revision, reset_prompt=reset_prompt)


def _model_fields(
    model: BaseModel, locked: list[str], prefix: str, disabled: bool
) -> tuple[dict, list[str]]:
    """Render an input and lock checkbox for each editable text field."""
    values: dict = {}
    new_locked: list[str] = []
    for name, info in type(model).model_fields.items():
        if name == "image":
            continue
        current = getattr(model, name)
        is_locked = name in locked
        # Keys include the current value so widgets refresh when the narrator changes it.
        key = f"{prefix}_{name}_{hash((current, is_locked))}"
        label = name.replace("_", " ").capitalize()
        field_col, lock_col = st.columns([6, 1], vertical_alignment="center")
        with field_col:
            widget = st.text_input if name == "name" else st.text_area
            values[name] = widget(
                label, value=current, help=info.description, disabled=disabled, key=key
            )
        with lock_col:
            if st.checkbox(
                "Lock",
                value=is_locked,
                key=f"{key}_lock",
                disabled=disabled,
                help="Keep the narrator from changing this field",
            ):
                new_locked.append(name)
    return values, new_locked


def _toggle_image_clear(key: str, filename: str) -> None:
    if st.session_state.get(key) == filename:
        st.session_state.pop(key)
    else:
        st.session_state[key] = filename


def _draft_differs(
    record: World | Character, values: dict, saved_locked: list[str], new_locked: list[str]
) -> bool:
    """Return whether the submitted text or locks differ from the saved record."""
    if set(new_locked) != set(saved_locked):
        return True
    return any(value != getattr(record, name) for name, value in values.items())


def _reset_prompt(key: str, default: str) -> None:
    st.session_state[key] = default


def _prompt_editor(record: World | Character, key_prefix: str, disabled: bool) -> str | None:
    """Render the editable generation prompt and return it if it differs from the default.

    The prompt is prefilled from the last saved description and applies to the next
    generation only. Returns ``None`` when the default should be used.
    """
    try:
        default = st.session_state.storyteller.compose_image_prompt(record)
    except image_generation.ImageGenerationError:
        return None  # No saved description yet; generating reports the problem.
    # Refresh the widget after successful generation or a change to the saved description.
    revision = st.session_state.get(f"{key_prefix}:prompt_revision", 0)
    key = f"{key_prefix}:prompt:{revision}:{hash(default)}"
    with st.expander("Generation prompt"):
        prompt = st.text_area(
            "Prompt for the next generated image",
            value=default,
            height=200,
            disabled=disabled,
            key=key,
            help="Used for the next generation only and not saved with the story.",
        )
        st.form_submit_button(
            "Reset prompt",
            key=f"{key}:reset",
            disabled=disabled,
            on_click=_reset_prompt,
            args=(key, default),
        )
    return None if prompt == default else prompt


def _image_state_prefix(story_id: str) -> str:
    return f"image:{st.session_state.thread_id}:{story_id}:"


def _edit_fields(
    story_id: str,
    record: World | Character,
    locked: list[str],
    prefix: str,
    disabled: bool,
) -> tuple[bool, dict | None]:
    """Render a record and return its draft status and any requested action."""
    saves_dir = st.session_state.storyteller.saves_dir
    image_disabled = disabled or saves_dir is None
    generation_enabled = st.session_state.storyteller.config.image_generation is not None
    label = "world" if isinstance(record, World) else "character"
    revision_key = f"{_image_state_prefix(story_id)}{label}:{prefix}"
    widget_key = f"{revision_key}:{st.session_state.get(revision_key, 0)}"

    if record.image is not None and not render_downloadable_image(
        saves_dir, story_id, record.image, record.name
    ):
        st.caption("Saved image unavailable.")
    upload = st.file_uploader(
        f"{label.capitalize()} image",
        type=["png", "jpg", "jpeg", "webp"],
        max_upload_size=images.MAX_IMAGE_BYTES // (1024 * 1024),
        disabled=image_disabled,
        help="Configure a save directory to edit images." if saves_dir is None else None,
        key=widget_key,
    )
    clear_key = f"{revision_key}:clear"
    clear = record.image is not None and st.session_state.get(clear_key) == record.image

    values, new_locked = _model_fields(record, locked, revision_key, disabled)
    draft_differs = _draft_differs(record, values, locked, new_locked)
    dirty = draft_differs or upload is not None or clear

    with st.container(horizontal=True):
        submitted = st.form_submit_button(
            f"Save {label}", key=f"{revision_key}:save", disabled=disabled, type="primary"
        )
        generate = st.form_submit_button(
            "Generate image",
            key=f"{widget_key}:generate-button",
            disabled=image_disabled or not generation_enabled,
            help="The default prompt uses the last saved description.",
        )
        if record.image is not None:
            st.form_submit_button(
                "Undo clear" if clear else "Clear image",
                key=f"{widget_key}:clear-button",
                disabled=image_disabled,
                on_click=_toggle_image_clear,
                args=(clear_key, record.image),
            )
    if clear:
        st.caption("Image will be cleared when you save.")
    custom_prompt = None
    if generation_enabled and not image_disabled:
        custom_prompt = _prompt_editor(record, revision_key, disabled)

    if generate and not disabled:
        if upload is not None or clear:
            st.error("Resolve the staged image upload or clear before generating.")
            return dirty, None
        if custom_prompt is not None and not custom_prompt.strip():
            st.error("Enter a prompt before generating.")
            return dirty, None
        return dirty, {
            "action": "generate",
            "image_revision": revision_key,
            "prompt": custom_prompt,
            "warn_unsaved": draft_differs,
        }
    if not submitted or disabled:
        return dirty, None

    image_changed = not image_disabled and (upload is not None or clear)
    return dirty, {
        "action": "save",
        "values": values,
        "locked": new_locked,
        "upload": upload,
        "clear": clear,
        "image_revision": revision_key if image_changed else None,
    }


def _apply_edit(story: Story, edit: dict, character: CharacterObject | None = None) -> None:
    revision = edit["image_revision"]
    if edit["action"] == "generate":
        storyteller = st.session_state.storyteller
        if character is None:
            request = storyteller.generate_world_image(story, prompt=edit["prompt"])
            message = "World image generated"
        else:
            request = storyteller.generate_character_image(
                story, character.object_id, prompt=edit["prompt"]
            )
            message = f"{character.character.name} image generated"
        _generate_and_attach(request, message, revision, warn_unsaved=edit["warn_unsaved"])
        return

    values = edit["values"]
    if revision is not None and not _prepare_image(story.story_id, edit):
        return
    if character is None:
        request = st.session_state.storyteller.update_world(
            World(**values),
            st.session_state.user_id,
            st.session_state.thread_id,
            locked_fields=edit["locked"],
            replace_image=revision is not None,
        )
        _commit_edit(request, "World saved", revision)
        return
    else:
        replacement = Character(**values)
        updated = story.update_character(character.object_id, replacement, edit["locked"])
        if revision is not None:
            target = next(
                entry for entry in updated.characters if entry.object_id == character.object_id
            )
            target.character.image = replacement.image
        message = f"{replacement.name} saved"
    _save(updated, message, image_revision=revision)


def _prepare_image(story_id: str, edit: dict) -> bool:
    upload = edit["upload"]
    values = edit["values"]
    if edit["clear"] and upload is not None:
        st.error("Choose a replacement or clear the saved image.")
        return False
    if upload is None:
        values["image"] = None
    else:
        data = upload.getvalue()
        if len(data) > images.MAX_IMAGE_BYTES:
            st.error("Image exceeds 10 MiB.")
            return False
        try:
            values["image"] = images.save_image(
                st.session_state.storyteller.saves_dir, story_id, data
            )
        except images.InvalidImage as exc:
            st.error(str(exc))
            return False
        except OSError:
            st.error("Could not save the image. Try saving again.")
            return False
    return True


def _generate_and_attach(
    coro, success_message: str, revision_key: str, *, warn_unsaved: bool = False
) -> None:
    """Run a Storyteller image generation coroutine and attach the result, or show an error."""
    try:
        with st.spinner("Generating image…"):
            updated = asyncio.run(coro)
    except image_generation.MissingImageDescription:
        error = "Add a description and save it before generating an image."
    except image_generation.ImageTimeoutError:
        error = "Image generation timed out. Try again."
    except image_generation.ImageGenerationError as exc:
        error = str(exc) or "Image generation failed. Try again."
    except OSError:
        error = "Could not save the generated image. Try again."
    else:
        if warn_unsaved:
            st.session_state[_EDITOR_NOTICE] = _GENERATION_NOTICE
        _save(updated, success_message, image_revision=revision_key, reset_prompt=True)
        return
    if warn_unsaved:
        st.warning(_GENERATION_NOTICE)
    st.error(error)


def _confirm_delete(co: CharacterObject, disabled: bool) -> bool:
    """Ask before removing a character and return whether the user confirmed."""
    if st.session_state.get(_PENDING_DELETE) != co.object_id:
        st.form_submit_button(
            "Delete",
            key=f"delete_{co.object_id}",
            disabled=disabled,
            on_click=st.session_state.__setitem__,
            args=(_PENDING_DELETE, co.object_id),
        )
        return False
    st.caption(f"Delete {co.character.name}?")
    confirm_col, cancel_col = st.columns(2)
    with confirm_col:
        confirmed = st.form_submit_button(
            "Confirm delete",
            key=f"confirm_delete_{co.object_id}",
            disabled=disabled,
            type="primary",
        )
    with cancel_col:
        st.form_submit_button(
            "Cancel",
            key=f"cancel_delete_{co.object_id}",
            disabled=disabled,
            on_click=st.session_state.pop,
            args=(_PENDING_DELETE, None),
        )
    return confirmed


def _leave_editor(story_id: str | None = None) -> None:
    if story_id is not None:
        prefix = _image_state_prefix(story_id)
        for key in list(st.session_state):
            if key.startswith(prefix) and key.endswith(":clear"):
                st.session_state.pop(key)
    st.session_state.pop(_PENDING_DELETE, None)
    st.session_state.pop(_PENDING_LEAVE, None)
    st.session_state[EDITOR_OPEN] = False


@st.dialog("Unsaved changes", dismissible=False)
def _confirm_leave(story_id: str) -> None:
    st.write("Your unsaved edits will be discarded if you return to Chat.")
    with st.container(horizontal=True):
        if st.button(
            "Keep editing",
            type="primary",
            on_click=st.session_state.pop,
            args=(_PENDING_LEAVE, None),
        ):
            st.rerun()
        if st.button("Discard and leave", on_click=_leave_editor, args=(story_id,)):
            st.rerun()


def render() -> None:
    st.header("World & Characters", divider="gray")
    if warning := st.session_state.get("save_warning"):
        st.warning(warning)
    if notice := st.session_state.pop(_EDITOR_NOTICE, None):
        st.warning(notice)
    view = asyncio.run(
        st.session_state.storyteller.get_session_view(
            st.session_state.user_id, st.session_state.thread_id
        )
    )
    story = view.story if view else None
    if view is None or story is None or story.world is None:
        st.caption("No world yet. Create one in Chat first.")
        if st.button("Back to Chat"):
            _leave_editor(story.story_id if story is not None else None)
            st.rerun()
        return

    disabled = view.awaiting_feedback
    if disabled:
        st.info("Finish the current step in Chat before editing.")

    character_edit = None
    character_to_delete = None
    with st.form("story_editor", border=False, enter_to_submit=False):
        leave = st.form_submit_button("Back to Chat")
        st.subheader(f"World: {story.world.name}")
        with st.container(border=True):
            dirty, world_edit = _edit_fields(
                story.story_id, story.world, story.world_locked_fields, "world", disabled
            )
        st.divider()
        head_col, add_col = st.columns([6, 1], vertical_alignment="bottom")
        with head_col:
            st.subheader(f"Characters ({len(story.characters)})")
        with add_col:
            add_character = st.form_submit_button(
                "Add character", disabled=disabled, width="stretch"
            )
        if not story.characters:
            st.caption("No characters yet.")
        for co in story.characters:
            with st.expander(co.character.name):
                character_dirty, edit = _edit_fields(
                    story.story_id, co.character, co.locked_fields, co.object_id, disabled
                )
                dirty = dirty or character_dirty
                if edit is not None:
                    character_edit = (edit, co)
                if _confirm_delete(co, disabled):
                    character_to_delete = co

    # Render every record before a save can rerun and remove unseen widget state.
    if leave:
        if dirty:
            st.session_state[_PENDING_LEAVE] = True
        else:
            _leave_editor(story.story_id)
            st.rerun()
    elif world_edit is not None:
        _apply_edit(story, world_edit)
    elif character_edit is not None:
        _apply_edit(story, *character_edit)
    elif add_character:
        _save(story.add_character(), "Character added")
    elif character_to_delete is not None:
        st.session_state.pop(_PENDING_DELETE, None)
        _save(
            story.remove_character(character_to_delete.object_id),
            f"{character_to_delete.character.name} deleted",
        )
    if st.session_state.get(_PENDING_LEAVE):
        _confirm_leave(story.story_id)

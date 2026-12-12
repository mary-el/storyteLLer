"""Streamlit page for viewing and editing the current story's world and characters."""

from __future__ import annotations

import asyncio

import streamlit as st
from pydantic import BaseModel

from app import image_generation, images
from app.state.schemas import Character, CharacterObject, Story, World, coerce_story
from app.ui_images import render_downloadable_image


def _config() -> dict:
    return {
        "configurable": {
            "user_id": st.session_state.user_id,
            "thread_id": st.session_state.thread_id,
        }
    }


def _snapshot():
    return asyncio.run(st.session_state.storyteller.graph.aget_state(_config()))


def _save(story: Story, success_message: str, *, image_revision: str | None = None) -> None:
    warning = asyncio.run(
        st.session_state.storyteller.update_story(
            story, st.session_state.user_id, st.session_state.thread_id
        )
    )
    if image_revision is not None:
        st.session_state[image_revision] = st.session_state.get(image_revision, 0) + 1
        st.session_state.pop(f"{image_revision}:clear", None)
    st.session_state.save_warning = warning
    if warning is None:
        st.toast(success_message)
    st.rerun()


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
    # The key includes the default so the text refreshes when the saved description changes.
    key = f"{key_prefix}:prompt:{hash(default)}"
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


def _edit_fields(
    story_id: str,
    record: World | Character,
    locked: list[str],
    prefix: str,
    disabled: bool,
) -> dict | None:
    """Render a form's fields and return the requested action once ready.

    Returns a ``{"action": "save", ...}`` or ``{"action": "generate", ...}`` mapping,
    or ``None`` when nothing is submitted or the edit could not be prepared.
    """
    saves_dir = st.session_state.storyteller.saves_dir
    image_disabled = disabled or saves_dir is None
    generation_enabled = st.session_state.storyteller.config.image_generation is not None
    label = "world" if isinstance(record, World) else "character"
    revision_key = f"image:{st.session_state.thread_id}:{story_id}:{label}:{prefix}"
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

    values, locked = _model_fields(record, locked, prefix, disabled)

    with st.container(horizontal=True):
        submitted = st.form_submit_button(f"Save {label}", disabled=disabled, type="primary")
        generate = st.form_submit_button(
            "Generate image",
            key=f"{widget_key}:generate-button",
            disabled=image_disabled or not generation_enabled,
            help="Generation uses the last saved description.",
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
            return None
        if custom_prompt is not None and not custom_prompt.strip():
            st.error("Enter a prompt before generating.")
            return None
        return {"action": "generate", "image_revision": revision_key, "prompt": custom_prompt}
    if not submitted or disabled:
        return None

    values["image"] = record.image
    if saves_dir is None or (upload is None and not clear):
        return {"action": "save", "values": values, "locked": locked, "image_revision": None}
    if clear and upload is not None:
        st.error("Choose a replacement or clear the saved image.")
        return None
    if upload is None:
        values["image"] = None
    else:
        data = upload.getvalue()
        if len(data) > images.MAX_IMAGE_BYTES:
            st.error("Image exceeds 10 MiB.")
            return None
        try:
            values["image"] = images.save_image(saves_dir, story_id, data)
        except images.InvalidImage as exc:
            st.error(str(exc))
            return None
        except OSError:
            st.error("Could not save the image. Try saving again.")
            return None
    return {"action": "save", "values": values, "locked": locked, "image_revision": revision_key}


def _generate_and_attach(coro, success_message: str, revision_key: str) -> None:
    """Run a Storyteller image generation coroutine and attach the result, or show an error."""
    try:
        with st.spinner("Generating image…"):
            updated = asyncio.run(coro)
    except image_generation.MissingImageDescription:
        st.error("Add a description and save it before generating an image.")
    except image_generation.ImageTimeoutError:
        st.error("Image generation timed out. Try again.")
    except image_generation.ImageGenerationError as exc:
        st.error(str(exc) or "Image generation failed. Try again.")
    except OSError:
        st.error("Could not save the generated image. Try again.")
    else:
        _save(updated, success_message, image_revision=revision_key)


def _render_world(story: Story, disabled: bool) -> None:
    world = story.world
    assert world is not None
    st.subheader(f"World: {world.name}")
    with st.form("world_form", border=True):
        edit = _edit_fields(story.story_id, world, story.world_locked_fields, "world", disabled)
        if edit is not None and edit["action"] == "generate":
            _generate_and_attach(
                st.session_state.storyteller.generate_world_image(story, prompt=edit["prompt"]),
                "World image generated",
                edit["image_revision"],
            )
        elif edit is not None:
            edited = World(**edit["values"])
            _save(
                story.model_copy(update={"world": edited, "world_locked_fields": edit["locked"]}),
                "World saved",
                image_revision=edit["image_revision"],
            )


_PENDING_DELETE = "pending_character_delete"


def _delete_character(story: Story, co: CharacterObject, disabled: bool) -> None:
    """Ask before removing a character. The first click only opens the prompt."""
    if st.session_state.get(_PENDING_DELETE) == co.object_id:
        st.caption(f"Delete {co.character.name}?")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button(
                "Confirm delete",
                key=f"confirm_delete_{co.object_id}",
                disabled=disabled,
                type="primary",
                use_container_width=True,
            ):
                st.session_state.pop(_PENDING_DELETE, None)
                _save(story.remove_character(co.object_id), f"{co.character.name} deleted")
        with cancel_col:
            if st.button(
                "Cancel",
                key=f"cancel_delete_{co.object_id}",
                disabled=disabled,
                use_container_width=True,
            ):
                st.session_state.pop(_PENDING_DELETE, None)
                st.rerun()
        return

    if st.button("Delete", key=f"delete_{co.object_id}", disabled=disabled):
        st.session_state[_PENDING_DELETE] = co.object_id
        st.rerun()


def _render_characters(story: Story, disabled: bool) -> None:
    head_col, add_col = st.columns([6, 1], vertical_alignment="bottom")
    with head_col:
        st.subheader(f"Characters ({len(story.characters)})")
    with add_col:
        if st.button("Add character", disabled=disabled, use_container_width=True):
            _save(story.add_character(), "Character added")

    if not story.characters:
        st.caption("No characters yet.")
        return

    for co in story.characters:
        with st.expander(co.character.name):
            with st.form(f"character_form_{co.object_id}", border=False):
                edit = _edit_fields(
                    story.story_id, co.character, co.locked_fields, co.object_id, disabled
                )
                if edit is not None and edit["action"] == "generate":
                    _generate_and_attach(
                        st.session_state.storyteller.generate_character_image(
                            story, co.object_id, prompt=edit["prompt"]
                        ),
                        f"{co.character.name} image generated",
                        edit["image_revision"],
                    )
                elif edit is not None:
                    character = Character(**edit["values"])
                    updated = story.update_character(co.object_id, character, edit["locked"])
                    if edit["image_revision"] is not None:
                        target = next(
                            entry for entry in updated.characters if entry.object_id == co.object_id
                        )
                        target.character.image = character.image
                    _save(updated, f"{character.name} saved", image_revision=edit["image_revision"])
            _delete_character(story, co, disabled)


def render() -> None:
    st.header("World & Characters", divider="gray")
    if warning := st.session_state.get("save_warning"):
        st.warning(warning)
    snap = _snapshot()
    story = coerce_story((snap.values or {}).get("story"))
    if story is None or story.world is None:
        st.caption("No world yet. Create one in Chat first.")
        return

    disabled = bool(snap.interrupts)
    if disabled:
        st.info("Finish the current step in Chat before editing.")

    _render_world(story, disabled)
    st.divider()
    _render_characters(story, disabled)


if __name__ == "__main__":
    render()

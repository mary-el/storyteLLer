"""Render image attachments in Streamlit."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from app import images


def render_image_download(
    saves_dir: Path | None, story_id: str, filename: str | None, name: str, *, key: str
) -> None:
    """Show a download button for a saved image; render nothing if it is unavailable."""
    if saves_dir is None or filename is None:
        return
    loaded = images.read_image(saves_dir, story_id, filename)
    if loaded is None:
        return
    data, media_type = loaded
    slug = re.sub(r"[^\w-]+", "_", name, flags=re.UNICODE).strip("_") or "image"
    st.download_button(
        "Download image",
        data,
        file_name=f"{slug}.{filename.rpartition('.')[2]}",
        mime=media_type,
        key=key,
    )


def render_saved_image(saves_dir: Path | None, story_id: str, filename: str | None) -> bool:
    """Return whether the saved image was rendered."""
    if saves_dir is None or filename is None:
        return False
    asset = images.find_image(saves_dir, story_id, filename)
    if asset is None:
        return False
    try:
        st.image(asset[0].read_bytes(), width=240)
    except OSError:
        return False
    return True

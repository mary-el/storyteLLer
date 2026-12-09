"""Render image attachments in Streamlit."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app import images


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

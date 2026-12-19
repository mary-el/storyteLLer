"""Render image attachments in Streamlit."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

import streamlit as st

from app import images


def render_downloadable_image(
    saves_dir: Path | None, story_id: str, filename: str | None, name: str
) -> bool:
    """Render a saved image that downloads when clicked. Return whether it was rendered.

    Streamlit images are not clickable and download buttons are not allowed in forms,
    so the image is embedded in a small iframe as a link to its own data URI.
    """
    if saves_dir is None or filename is None:
        return False
    loaded = images.read_image(saves_dir, story_id, filename)
    if loaded is None:
        return False
    data, media_type = loaded
    slug = re.sub(r"[^\w-]+", "_", name, flags=re.UNICODE).strip("_") or "image"
    download_name = f"{slug}.{filename.rpartition('.')[2]}"
    uri = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
    st.iframe(
        "<style>body{margin:0}img{display:block;width:240px;max-width:100%;height:auto;"
        "cursor:pointer}</style>"
        f'<a id="l" download="{html.escape(download_name, quote=True)}" '
        'title="Click to download"><img id="i" alt=""></a>'
        f"<script>const u={json.dumps(uri)};"
        "document.getElementById('i').src=u;document.getElementById('l').href=u;</script>",
        width=240,
    )
    return True


def render_saved_image(saves_dir: Path | None, story_id: str, filename: str | None) -> bool:
    """Return whether the saved image was rendered."""
    if saves_dir is None or filename is None:
        return False
    loaded = images.read_image(saves_dir, story_id, filename)
    if loaded is None:
        return False
    data, _ = loaded
    try:
        st.image(data, width=240)
    except OSError:
        return False
    return True

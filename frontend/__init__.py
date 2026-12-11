"""Custom Streamlit drawing-canvas component (plain HTML/JS, no build step)."""
from pathlib import Path

import streamlit.components.v1 as components

_canvas = components.declare_component("digit_canvas", path=str(Path(__file__).parent / "canvas"))


def digit_canvas(live: bool = True, key: str | None = None):
    """Render the canvas. Returns None or {"image": <PNG data URL>, "action": str, "id": int}."""
    return _canvas(live=live, key=key, default=None)

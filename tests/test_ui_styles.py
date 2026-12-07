"""Regression tests for ui/styles.py and Streamlit app startup."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from ui.styles import build_css


def test_build_css_light_and_dark():
    for dark in (False, True):
        css = build_css(dark)
        assert css.startswith("<style>")
        assert css.strip().endswith("</style>")
        assert "unicode-bidi: plaintext;" in css
        assert css.count("{") == css.count("}")


def test_streamlit_apptest_smoke(monkeypatch):
    monkeypatch.setenv("CANDLE_MOCK", "1")
    monkeypatch.setenv("CANDLE_EMBEDDED", "1")
    monkeypatch.setenv("CANDLE_DISABLE_EMBEDDINGS", "1")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit raised exception: {at.exception}"
    # Toggle dark theme and verify rerun succeeds
    at.sidebar.toggle[0].set_value(True).run()
    assert not at.exception
    # Switch to Static Image mode and verify rerun succeeds
    at.sidebar.radio[0].set_value("🖼️ Static Image").run()
    assert not at.exception

"""Light / dark theme via dedicated static CSS + controlled CSS custom properties."""
from __future__ import annotations

from pathlib import Path
from string import Template

_CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"

_VAR_TEMPLATE = Template(
    "<style>\n"
    ":root {\n"
    "  --candle-bg: $bg;\n"
    "  --candle-panel: $panel;\n"
    "  --candle-text: $text;\n"
    "  --candle-muted: $muted;\n"
    "  --candle-border: $border;\n"
    "  --candle-alert-bg: $alert_bg;\n"
    "  --candle-alert-tx: $alert_tx;\n"
    "  --candle-warn-bg: $warn_bg;\n"
    "  --candle-warn-tx: $warn_tx;\n"
    "  --candle-ok-bg: $ok_bg;\n"
    "  --candle-ok-tx: $ok_tx;\n"
    "  --candle-err-bg: $err_bg;\n"
    "  --candle-err-tx: $err_tx;\n"
    "}\n"
    "$static_css\n"
    "</style>\n"
)


def build_css(dark: bool) -> str:
    """Return a valid <style> block for light or dark theme without fragile f-string braces."""
    if dark:
        palette = {
            "bg": "#080D14",
            "panel": "#111B28",
            "text": "#F1F5F9",
            "muted": "#8B9CAF",
            "border": "#233246",
            "alert_bg": "#1F2937",
            "alert_tx": "#FFB65C",
            "warn_bg": "#3A3118",
            "warn_tx": "#F2E4B5",
            "ok_bg": "#17331F",
            "ok_tx": "#BFE8C9",
            "err_bg": "#3D1F1F",
            "err_tx": "#F5C2C2",
        }
    else:
        palette = {
            "bg": "#F8FAFC",
            "panel": "#FFFFFF",
            "text": "#0F172A",
            "muted": "#475569",
            "border": "#E2E8F0",
            "alert_bg": "#FFF8E1",
            "alert_tx": "#5C4300",
            "warn_bg": "#FFF8E1",
            "warn_tx": "#5C4300",
            "ok_bg": "#E6F4EA",
            "ok_tx": "#1B5E20",
            "err_bg": "#FDECEA",
            "err_tx": "#8A1C1C",
        }
    static_css = _CSS_PATH.read_text(encoding="utf-8")
    return _VAR_TEMPLATE.substitute(**palette, static_css=static_css)

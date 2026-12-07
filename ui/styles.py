"""Light / dark theme via injected CSS (Streamlit cannot switch themes from code)."""


def build_css(dark: bool) -> str:
    if dark:
        bg, panel, text, muted, border = "#0E1117", "#1A1F2B", "#E8EAF0", "#9AA3B2", "#2C3342"
    else:
        bg, panel, text, muted, border = "#FFFFFF", "#F5F6FA", "#1B1F29", "#5B6475", "#E1E4EC"
    alert_bg, alert_tx = ("#2B2A1E", "#F2E4B5") if dark else ("#FFF8E1", "#5C4300")
    if dark:
        warn_bg, warn_tx, ok_bg, ok_tx, err_bg, err_tx = "#3A3118", "#F2E4B5", "#17331F", "#BFE8C9", "#3D1F1F", "#F5C2C2"
    else:
        warn_bg, warn_tx, ok_bg, ok_tx, err_bg, err_tx = "#FFF8E1", "#5C4300", "#E6F4EA", "#1B5E20", "#FDECEA", "#8A1C1C"
    return f"""
<style>
.stApp, [data-testid="stHeader"] {{ background: {bg}; }}
[data-testid="stSidebar"] > div:first-child {{ background: {panel}; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricLabel"], .stApp [data-baseweb="tab"] {{ color: {text}; }}
.stApp [data-testid="stCaptionContainer"] {{ color: {muted}; }}
[data-testid="stFileUploaderDropzone"], [data-testid="stCameraInput"] > div,
[data-testid="stExpander"], [data-testid="stChatInput"] > div {{
    background: {panel}; border-color: {border}; }}
[data-testid="stChatInput"] textarea {{ color: {text}; }}
[data-testid="stChatMessage"] {{ background: {panel}; border-radius: 12px; }}
[data-testid="stAlert"] {{ background: {alert_bg}; }}
[data-testid="stAlert"] * {{ color: {alert_tx} !important; }}
[data-testid="stFileUploaderDropzone"] button, [data-testid="stCameraInput"] button,
[data-testid="stCameraInput"] button * {{ background: {panel}; color: {text} !important; border-color: {border}; }}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderFile"] * {{ color: {muted} !important; }}
[data-testid="stChatInput"] textarea {{ background: transparent; -webkit-text-fill-color: {text}; }}
[data-testid="stChatInput"] textarea::placeholder {{ color: {muted}; -webkit-text-fill-color: {muted}; }}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{ color: {text} !important; }}
[data-testid="stJson"], [data-testid="stJson"] * {{ background: {panel}; }}
[data-testid="stChatMessage"] p {{ unicode-bidi: plaintext; text-align: start; }}  /* Arabic answers align right */
.candle-notice {{ padding:.75rem 1rem; border-radius:10px; font-size:.95rem; line-height:1.45; margin:.5rem 0; }}
.candle-notice, .candle-notice * {{ color: var(--nc) !important; }}
.candle-warn {{ background:{warn_bg}; --nc:{warn_tx}; }}
.candle-ok   {{ background:{ok_bg};   --nc:{ok_tx}; }}
.candle-err  {{ background:{err_bg};  --nc:{err_tx}; }}
.candle-badge {{ display:inline-block; padding:.45rem 1.1rem; border-radius:999px;
    font-weight:700; font-size:1.15rem; color:#fff; }}
.candle-fertile {{ background:#2E9E4F; }}
.candle-infertile {{ background:#E67E00; }}
.candle-none {{ background:#6B7280; }}
</style>
"""

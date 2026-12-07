"""Streamlit frontend.  Run from the repo root:   python -m streamlit run ui/app.py
Streamlit re-runs this whole file from top to bottom every time the user clicks something.
Anything we need to REMEMBER between clicks goes in st.session_state.
"""
import base64
import functools
import hashlib
import html
import os
import time

import requests
import streamlit as st

import backend
from styles import build_css

try:                                         # live streaming needs: pip install streamlit-webrtc av
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    import live
    LIVE_AVAILABLE = True
except Exception as _live_err:               # keep the rest of the app working if the library is missing
    LIVE_AVAILABLE, LIVE_ERROR = False, str(_live_err)

LOW_CONF = 0.60

st.set_page_config(page_title="Candle – Egg Fertility Scanner", page_icon="🥚", layout="wide")


def notice(kind: str, text_html: str):
    """Coloured message box that looks right in both themes. kind = warn | ok | err"""
    st.markdown(f'<div class="candle-notice candle-{kind}">{text_html}</div>', unsafe_allow_html=True)


# Talking to the model / chatbot is handled in backend.py (API mode or embedded mode).


# ----------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🥚 Candle")
    st.caption("AI candling for chicken-egg fertility")
    dark = st.toggle("🌙 Dark theme", value=False, key="dark")
    mode = st.radio("Input mode", ["🎥 Live Camera (streaming)", "📷 Camera Snapshot", "🖼️ Static Image"], key="mode")
    health = backend.health()
    if health is None:
        notice("err", "API offline. Start it with:<br><code>python -m uvicorn api.main:app --port 8000</code>")
    elif health["mode"] == "mock":
        notice("warn", "API online – DEMO mode (placeholder predictions, model weights not loaded).")
    else:
        notice("ok", "API online – model loaded.")
    if health:
        st.caption(f'📚 {health.get("knowledge_chunks", 0)} passages · AI writer: '
                   f'{"on ✅" if health.get("gemini_key") else "off ❌"}')

st.markdown(build_css(dark), unsafe_allow_html=True)


# ------------------------------------------------------------------ scan display
def scan(data: bytes, name: str):
    """Call /predict once per unique image (cached), remember the result for the chatbot."""
    cache = st.session_state.setdefault("scan_cache", {})
    key = hashlib.sha1(data).hexdigest()
    if key not in cache:
        with st.spinner("Analysing egg…"):
            try:
                cache[key] = backend.predict(data, name)
            except requests.ConnectionError:
                notice("err", "Cannot reach the API. Is it running? (see sidebar)")
                return None
            except Exception as exc:
                notice("err", f"Scan failed: {html.escape(str(exc))}")
                return None
    result = cache[key]
    st.session_state["last_scan"] = {
        "detected": result["detected"],
        "prediction": result["prediction"],
        "confidence": result["confidence"],
    }
    return result


def show_result(original: bytes, result: dict):
    left, right = st.columns(2)
    with left:
        st.subheader("Original")
        st.image(original)
    with right:
        st.subheader("AI result")
        st.image(base64.b64decode(result["annotated_image_b64"]))

    if not result["detected"]:
        st.markdown('<span class="candle-badge candle-none">No egg detected</span>', unsafe_allow_html=True)
        notice("warn", html.escape(result["message"]))
        return

    css = "candle-fertile" if result["prediction"] == "Fertile" else "candle-infertile"
    st.markdown(f'<span class="candle-badge {css}">{result["prediction"]}</span>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence", f'{result["confidence"] * 100:.0f}%')
    c2.metric("Inference time", f'{result["inference_ms"]:.0f} ms')
    c3.metric("Image size", f'{result["image_width"]}×{result["image_height"]}')
    if result["confidence"] < LOW_CONF:
        notice("warn", "Low confidence – retake the photo with a brighter light and the egg centred.")
    if result["mock"]:
        st.caption("⚠️ Placeholder prediction (demo mode) – not from the real model.")
    st.caption("AI estimate only – confirm important decisions by manual candling.")
    with st.expander("Raw JSON"):
        st.json({k: v for k, v in result.items() if k != "annotated_image_b64"})


@st.fragment(run_every=0.5)
def live_panel(ctx, is_mock: bool):
    """Re-runs twice a second on its own (without reloading the whole page) and shows the latest live result."""
    proc = ctx.video_processor if ctx is not None else None
    if ctx is None or not ctx.state.playing or proc is None:
        st.info("Press **START**, allow camera access, then hold the candled egg in front of the camera in a dark room.")
        return
    s = proc.snapshot()
    if s["state"] == "egg":
        css = "candle-fertile" if s["label"] == "Fertile" else "candle-infertile"
        st.markdown(f'<span class="candle-badge {css}">{s["label"]}</span>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Confidence", f'{s["confidence"] * 100:.0f}%')
        c2.metric("Model time per frame", f'{s["inference_ms"]:.0f} ms')
        if s["confidence"] < LOW_CONF:
            notice("warn", "Low confidence – hold the egg steady, centred, with a brighter light behind it.")
        st.session_state["last_scan"] = {"detected": True, "prediction": s["label"], "confidence": s["confidence"]}
    elif s["state"] == "too_bright":
        st.markdown('<span class="candle-badge candle-none">Too bright</span>', unsafe_allow_html=True)
        notice("warn", "This does not look like a candled egg (no dark background). Dim the room and put a bright light behind the egg.")
    else:
        st.markdown('<span class="candle-badge candle-none">Looking for an egg…</span>', unsafe_allow_html=True)
    if s.get("error"):
        notice("err", f'Model error: {html.escape(s["error"])}')
    if is_mock:
        st.caption("⚠️ Placeholder predictions (demo mode) – not from the real model.")
    st.caption("AI estimate only – confirm important decisions by manual candling. The label only changes when several "
               "consecutive frames agree.")


# --------------------------------------------------------------------------- tabs
tab_scan, tab_chat, tab_about = st.tabs(["🔍 Scanner", "💬 Candle Assistant", "ℹ️ About"])

with tab_scan:
    if mode.startswith("🎥"):
        if not LIVE_AVAILABLE:
            notice("err", "Live streaming needs extra packages: <code>pip install streamlit-webrtc av</code><br>"
                          f"({html.escape(LIVE_ERROR)}). You can still use <b>Camera Snapshot</b> or <b>Static Image</b>.")
        else:
            detector = backend.get_detector()            # model inside this Streamlit process (fast, no HTTP per frame)
            ctx = webrtc_streamer(
                key="candle-live",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=live.rtc_configuration(),
                media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                                                    "frameRate": {"ideal": 24}}, "audio": False},
                video_processor_factory=functools.partial(live.LiveProcessor, detector),
                async_processing=True,
            )
            live_panel(ctx, detector.mock)
    elif mode.startswith("📷"):
        st.write("Hold the candled egg in front of the camera in a dark room, then press the camera button.")
        shot = st.camera_input("Egg snapshot", label_visibility="collapsed")
        if shot is not None:
            data = shot.getvalue()
            res = scan(data, "snapshot.jpg")
            if res:
                show_result(data, res)
    else:
        up = st.file_uploader("Upload a candling image", type=["jpg", "jpeg", "png"])
        if up is not None:
            data = up.getvalue()
            res = scan(data, up.name)
            if res:
                show_result(data, res)

with tab_chat:
    st.subheader("Candle Assistant")
    ls = st.session_state.get("last_scan")
    if ls and ls["detected"]:
        st.caption(f'Using your latest scan: {ls["prediction"]} ({ls["confidence"] * 100:.0f}%)')
    else:
        st.caption("Tip: scan an egg first and I can explain the result.")
    msgs = st.session_state.setdefault("chat", [
        {"role": "assistant", "content": "Hi! Ask me about egg candling, incubation days, or how this system works."}
    ])
    chat_box = st.container()                       # messages go here, ABOVE the input box
    q = st.chat_input("Ask about candling… / اسأل عن فحص البيض…")
    with chat_box:
        for m in msgs:
            with st.chat_message(m["role"]):
                st.write(m["content"])
                if m.get("sources"):
                    st.caption("Sources: " + " · ".join(m["sources"]))
        if q:
            history = [{"role": m["role"], "content": m["content"]} for m in msgs]
            msgs.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking…"):
                        resp = backend.chat(q, history, ls)
                    answer, sources = resp["answer"], resp.get("sources", [])
                except Exception:
                    answer, sources = "Sorry, I cannot reach the server right now.", []
                st.write(answer)
                if sources:
                    st.caption("Sources: " + " · ".join(sources))
            msgs.append({"role": "assistant", "content": answer, "sources": sources})

with tab_about:
    st.markdown(
        """
**Candle** classifies chicken eggs as **Fertile** or **Infertile** from a candled RGB photo.

- Fertile eggs show a dark embryo shadow and branching blood vessels.
- Infertile ("clear") eggs glow evenly with no vessels or dark spot.
- Scope: fertility only – not shell cracks or freshness.

*DEPI graduation project.*
"""
    )

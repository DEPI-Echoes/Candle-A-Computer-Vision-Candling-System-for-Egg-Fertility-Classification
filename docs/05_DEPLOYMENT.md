# 05 – Deployment

Full step-by-step commands are in the repo-root `DEPLOY.md`. This page explains the choices and what has / has not been verified.

## 1. Constraints
- Browsers allow the webcam only on **HTTPS** pages (or localhost). Hosting must give HTTPS.
- GitHub Pages **cannot** host this app (static files only; no Python, no model, no safe place for the Gemini key).
- Hugging Face changed its rules in mid-2026: new free accounts generally cannot create **Docker Spaces** on the free CPU tier
  (PRO subscription or billing credits needed; some older accounts kept a free quota). **Check your own account first.**
- Streamlit Community Cloud is free but runs only Streamlit → we use **embedded mode** (model + chatbot inside Streamlit).

## 2. Options
| Option | Cost | Notes |
|---|---|---|
| A. Hugging Face Docker Space (`deploy/build_space.py --target space`) | free only if your account has quota; otherwise PRO (≈ $9/month per Google's summary – confirm on the pricing page) | API + UI in one container (`Dockerfile`, `start.sh`) |
| B. Streamlit Community Cloud (`--target streamlit`) | free | Needs a GitHub repo under your own account; bundle contains `streamlit_app.py` (entry), `requirements.txt`, `packages.txt`, weights |
| C. Laptop + Cloudflare quick tunnel | free | Demo-day insurance; only works while the laptop runs; UNVERIFIED here |

## 3. What `deploy/build_space.py` does
Copies only needed folders into a separate deploy folder (so training code/datasets are not shipped). For `--target streamlit` it
writes `streamlit_app.py` (sets `CANDLE_EMBEDDED=1` then runs `ui/app.py`), a trimmed `requirements.txt` (adds CPU-only PyTorch +
ultralytics only when `weights/best.pt` exists; otherwise the bundle runs in demo mode and installs quickly) and `packages.txt` (system libs).

## 4. Secrets
Never commit the key. Streamlit Cloud: app → Settings → Secrets: `GEMINI_API_KEY = "..."`, `GEMINI_MODEL = "..."`.
Docker Space: Settings → Variables and secrets. `ui/backend.py` copies these into environment variables at start-up.

## 5. Live camera over the internet (WebRTC)
Live video goes browser → server directly. Two helper kinds are involved:
- **STUN** (default: Google's free STUN server) works on most home networks.
- **TURN** relays video when direct connection is impossible (some university/company networks, strict NAT). If evaluators report that START
  does nothing, add a TURN server: get credentials from a TURN provider (check current free tiers yourself) and set
  `CANDLE_ICE_SERVERS_JSON` (secret) to e.g.
  `[{"urls":["stun:stun.l.google.com:19302"]},{"urls":["turn:HOST:3478"],"username":"USER","credential":"PASS"}]`.
- Hosted CPUs are slower than a laptop: expect fewer model updates per second (the video stays smooth; the label updates slower).
- Keep **Camera Snapshot** and **Static Image** modes as fallbacks (they use plain HTTPS and always work).

## 6. Verification status (be honest in reports)
| Item | Status |
|---|---|
| Live camera logic with synthetic frames, mock + real weights | Tested (pytest) |
| Live camera end-to-end in a real browser with a **fake** webcam (file-based), localhost | Tested once in headless Chromium: START → "Fertile 94%" on a class-1 image |
| Live camera with a **real** webcam on localhost | Tested by a team member (screenshots) |
| Live camera on a hosted URL / over TURN | **UNVERIFIED** |
| Streamlit Community Cloud build with PyTorch (memory/install time) | **UNVERIFIED** |
| Hugging Face Docker build | **UNVERIFIED** (Dockerfile never built) |
| Cloudflare tunnel | **UNVERIFIED** |
| Gemini free-tier limits at demo load | **UNVERIFIED** |
If the PyTorch build is too heavy for Streamlit Cloud, convert the model to ONNX and use `onnxruntime` (much lighter) – requires code in `src/pipeline/inference.py`.

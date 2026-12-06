# Hosting Candle – options (read the first section!)

## 0. Check what your Hugging Face account allows (2 minutes)
Hugging Face changed its rules in mid-2026: on many (new) free accounts, **Docker Spaces on the free CPU tier now require
a PRO subscription or billing credits**; some older accounts kept a free quota. Go to https://huggingface.co/new-space,
choose SDK **Docker**. If it is marked "Paid" or says it needs PRO/billing -> use option B or C below.

## A. Hugging Face Docker Space (only if step 0 says it is free for you, or you choose to pay)
```
cd ..
git clone https://huggingface.co/spaces/YOUR_USERNAME/candle candle-space
cd <your repo folder>
python deploy/build_space.py --target space --out ..\candle-space
cd ..\candle-space
git add . && git commit -m "Deploy Candle" && git push        (password = a Hugging Face WRITE token)
```
Space Settings -> Variables and secrets: secret `GEMINI_API_KEY`, variable `GEMINI_MODEL=gemini-3.5-flash-lite`.
Open the direct link `https://YOUR_USERNAME-candle.hf.space` (HTTPS, so the camera works).

## B. Streamlit Community Cloud (free, no Docker) <- recommended if A is blocked
It runs only Streamlit, so we use "embedded mode": the model and chatbot run inside the Streamlit app (no FastAPI).
1. Create an empty repo on YOUR OWN GitHub account (e.g. `candle-deploy`).
   (Streamlit Cloud deploys from the owner's workspace; the DEPI-Echoes organisation repo may need org-admin approval.)
2. Build the bundle and push it:
```
python deploy/build_space.py --target streamlit --out ..\candle-deploy
cd ..\candle-deploy
git init
git add .
git commit -m "Deploy Candle"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/candle-deploy.git
git push -u origin main
```
3. Go to https://share.streamlit.io -> sign in with GitHub -> **Create app** -> pick the repo, branch `main`,
   main file **`streamlit_app.py`**.
4. **Advanced settings:** Python **3.12**; Secrets (paste exactly, with your real key):
```
GEMINI_API_KEY = "your_key_here"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```
5. Deploy, then open your `https://<name>.streamlit.app` link and test the camera.
Notes: free apps sleep after a period without visitors (open it before the presentation); resources are limited
(Streamlit's docs say about 2.7 GB RAM, but limits can change); the bundle holds a small file of paper excerpts
(knowledge/index.json.gz) - make the GitHub repo private if you do not want that public.
No weights yet? The bundle automatically skips PyTorch and runs in DEMO mode, so you can test hosting TODAY.

## C. Last-resort demo insurance: share your laptop through a free tunnel
While the app runs on your laptop (`run_dev.bat`), a Cloudflare "quick tunnel" gives a public HTTPS link (so the webcam works):
```
winget install Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8501
```
It prints a `https://something.trycloudflare.com` link. It only works while your laptop is on and the command is running.
(Check Cloudflare's current terms; no account should be needed for quick tunnels.)

## Real model weights
Put Roqaya's file at `weights/best.pt`, run `build_space.py` again and push.

## Live camera (🎥) on a hosted site - read this
The live mode streams video with WebRTC. It works on localhost out of the box. On a hosted URL it needs STUN (default Google STUN
is already configured) and, on strict networks, a TURN server: set the secret `CANDLE_ICE_SERVERS_JSON` (see docs/05_DEPLOYMENT.md).
This has NOT been tested on a hosted site yet - test it from a phone on mobile data and from a different Wi-Fi before the demo.
"Camera Snapshot" and "Static Image" modes work everywhere and are your fallback. More background: docs/05_DEPLOYMENT.md.

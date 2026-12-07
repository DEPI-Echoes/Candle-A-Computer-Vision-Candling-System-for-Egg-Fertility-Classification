# Candle — User Guide

## 1. Starting the Application
From the repository root on Windows:
```bat
run_dev.bat
```
Then open `http://127.0.0.1:8000` in your browser.
- Switch between **Dark (Obsidian)** and **Light (Daylight)** themes using the moon/sun button in the top bar or in **Settings**.
- Switch between **English (LTR)** and **العربية (RTL)** using the language button in the top bar or in **Settings**.

## 2. Scanning an Egg (**Scan Studio**)
1. Choose **Upload Image** (`.jpg`, `.jpeg`, `.png`, up to 10 MB) or **Camera Snapshot** (browser webcam).
2. Take candling photos in a dark room with a bright focused LED light directly behind the egg, keeping the egg centered with minimal glare.
3. Click **Analyze Egg**.
4. Inspect the result panel:
   - Toggle **Detection Overlay** vs. **Original** and use **Zoom** / **Fullscreen**.
   - Check the **confidence ring** (`<60%` = low confidence, re-scan or verify manually).
   - Check **Real Model** vs. **Mock Mode** and the **Provisional Class Mapping** notice.
   - Click **Explain Result with AI** to send the scan directly to the assistant.

## 3. Using the **AI Assistant**
- Ask in English, Modern Standard Arabic, or Egyptian Arabic.
- Switch the attached scan using the **Active Scan Context** dropdown, or clear it to ask general questions.
- Expand **Supporting Evidence & Sources** below an answer to inspect whether evidence came from a `Research Paper` or `Project Doc`.
- Click **New Conversation** to reset chat memory without losing your scan history.

## 4. Scan History, Analytics & Model/Dataset
- **Scan History:** Search and filter scans from the current browser session, inspect JSON telemetry, reopen a scan in the assistant, or compare two scans side by side.
- **Analytics:** View live charts computed strictly from scans performed in your current session.
- **Model & Dataset:** Inspect verified YOLOv8n metadata, checkpoint SHA-256, `datasets_clean/test` metrics, confusion matrix, and Original (`4,396`) vs. Cleaned (`3,527`) dataset counts.

## 5. Troubleshooting
- **Port 8000 already in use:** Run `.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8008` and open `http://127.0.0.1:8008`.
- **Gemini offline / quota reached:** Dataset statistics, model evaluation summaries, and scan-context fallback answers still work without Gemini.
- **Live Camera WebRTC unavailable on Windows:** Use **Camera Snapshot** or **Upload Image** in **Scan Studio**.

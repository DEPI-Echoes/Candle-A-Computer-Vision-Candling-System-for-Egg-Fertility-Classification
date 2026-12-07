# Candle UI Redesign Report

## 1. Critical Bug Fixed First
The legacy Streamlit UI crashed immediately on load with:
`NameError: name 'unicode' is not defined` at `ui/styles.py:41` (`ui/app.py:103`).
- **Root cause:** Unescaped CSS `{ unicode-bidi: plaintext; text-align: start; }` inside a Python f-string in `build_css(dark)`.
- **Permanent fix:** Moved all static CSS into [ui/assets/styles.css](file:///C:/Projects/Candle/ui/assets/styles.css) and rewrote [ui/styles.py](file:///C:/Projects/Candle/ui/styles.py) to inject controlled CSS custom properties via `string.Template`. Wrapped `webrtc_streamer` in `try/except` in [ui/app.py](file:///C:/Projects/Candle/ui/app.py) so Windows `pylibsrtp` / `AppTest` errors never crash the app. Verified with `tests/test_ui_styles.py` (2/2 passed).

## 2. Frontend Technology Decision
- **Decision:** Built a focused **React 18 + TypeScript + Vite + Tailwind CSS v4** SPA (`frontend/`) served directly from FastAPI (`frontend/dist`), while preserving the stabilized Streamlit app (`ui/app.py`) as an optional embedded/Streamlit Cloud fallback.
- **Tradeoffs:**
  - *Why React + Vite over Streamlit-only:* Streamlit's top-to-bottom rerun model and widget DOM structure limit responsive multi-panel CV canvases (zoom, overlay toggle, non-rerunning animations), collapsible drawers, RTL/LTR layout switching, and seamless multi-workspace state sharing.
  - *How complexity was controlled:* Zero new backend services or databases; FastAPI serves `frontend/dist` at `/` so a single `uvicorn api.main:app --port 8000` command runs both the API and UI.

## 3. Brand Identity & Design System
- **Identity:** **Candle — Intelligence Through Light** (`frontend/src/components/CandleLogo.tsx` custom luminous egg + scanner vector mark + `frontend/public/favicon.svg`, replacing generic egg emojis).
- **Dark Theme (Primary):** `#080D14` main, `#0D1520` secondary, `#111B28` surface, `#162333` elevated, `#233246` border, `#F1F5F9` text, `#8B9CAF` muted, `#FFB65C` amber accent, `#2DD4BF` teal accent, `#34D399` success, `#FBBF24` warning, `#FB7185` error, `#60A5FA` info.
- **Light Theme:** Crafted `#F8FAFC` / `#FFFFFF` surfaces, `#0F172A` navy text, `#D97706` amber, `#0D9488` teal, `#E2E8F0` borders.
- **Typography:** `Inter` (English), `Cairo` (Arabic), `JetBrains Mono` (IDs/metrics), `tabular-nums` numeric alignment.
- **Bilingual RTL/LTR:** Dynamic `dir="rtl"` / `dir="ltr"` + `.bidi-auto` on chat/markdown and `.ltr-inline` for technical tokens.

## 4. Implemented Workspaces (7 Pages)
1. **Overview (`OverviewPage.tsx`):** Hero with custom candling SVG illustration, `Start New Scan` & `Ask Candle AI` actions, live session KPIs (distinguishing real vs. mock), recent scans, Recharts distribution pie, system readiness.
2. **Scan Studio (`ScanStudioPage.tsx`):** Mode selector (`Upload Image`, `Camera Snapshot`, `Live Camera` WebRTC notice), drag-and-drop validation, dark viewer canvas with working `Detection Overlay` / `Original` toggle, Zoom (`75%–250%`), Fit, Fullscreen modal, animated scanning-light beam during actual `/predict`, animated SVG confidence ring, raw class ID, provisional class-mapping disclosure, quality badge, `Explain Result with AI`, and `Export JSON`.
3. **AI Assistant (`AssistantPage.tsx`):** Welcome state with 4 categorized clickable prompt cards, active scan switcher/clear bar, Markdown + GFM table rendering (`react-markdown` + `remark-gfm`), Copy & Retry controls, collapsible Scientific Evidence Cards, real processing stage indicator, and New Conversation reset.
4. **Scan History (`HistoryPage.tsx`):** Search, prediction/mode/confidence filters, thumbnails, JSON detail modal, `Reopen in AI Assistant`, side-by-side two-scan comparison, clear with confirmation.
5. **Analytics (`AnalyticsPage.tsx`):** Real session-scoped Recharts charts (prediction distribution, confidence buckets, image quality, real vs. mock) with explicit scope disclaimer and empty states.
6. **Model & Dataset (`ModelDatasetPage.tsx`):** Live `/api/model-info` & `/api/dataset-info` telemetry: YOLOv8n specs, checkpoint SHA-256, `datasets_clean/test` metrics + 2×2 confusion matrix, Original (4,396) vs. Cleaned (3,527) bar chart, expandable Hybrid RAG architecture card.
7. **Settings (`SettingsPage.tsx`):** Dark/Light toggle, English/Arabic toggle, session ID, conversation/history resets, live `/health` diagnostics JSON (zero secrets exposed).

## 5. Motion System
Implemented via `framer-motion` wrapped in `<MotionConfig reducedMotion="user">`: page/card entrance (`180–280ms`), sidebar collapse/drawer transitions, scanning-light beam (`candle-scan-beam`) active only during real inference, animated SVG confidence ring, and toast notifications.

## 6. Browser Verification Status
- Production TypeScript + Vite build (`tsc -b && vite build`) succeeded with zero errors.
- Live HTTP verification of served SPA (`/`, `/favicon.svg`, `/health`, `/api/model-info`, `/api/dataset-info`, `/predict`, `/chat`, `/api/chat/reset`) succeeded.
- **Blocker:** Real Chrome browser inspection & screenshot capture via `chrome_devtools` MCP was blocked on this host because Chrome remote debugging was not active (`C:\Users\omari\AppData\Local\Google\Chrome\User Data\DevToolsActivePort (ENOENT)`). Therefore, browser console inspection and `docs/screenshots/` captures were not performed and are not claimed.

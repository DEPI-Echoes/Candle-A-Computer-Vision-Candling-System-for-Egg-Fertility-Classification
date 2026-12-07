"""Manual end-to-end test of the LIVE camera with a FAKE webcam (a video made from one image) in a real headless browser.

Setup once:   pip install playwright    then    playwright install chromium
Start the app in another window, from the repo root:
    set CANDLE_EMBEDDED=1            (or just run_dev.bat)
    python -m streamlit run ui\\app.py --server.headless true --server.port 8501
Run:   python tests\\e2e_live_browser.py --image path\\to\\candled_egg.jpg [--port 8501] [--expect Fertile]
Prints what the page shows after pressing START. Exit code 0 = a label with a confidence appeared.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def make_y4m(image_path: str, out: Path, w=640, h=480, frames=60):
    img = cv2.imread(image_path)
    assert img is not None, f"cannot read {image_path}"
    side = min(w, h)
    canvas = np.zeros((h, w, 3), np.uint8)
    x0 = (w - side) // 2
    canvas[:, x0:x0 + side] = cv2.resize(img, (side, side))
    yuv = cv2.cvtColor(canvas, cv2.COLOR_BGR2YUV_I420).tobytes()
    with open(out, "wb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg\n".encode())
        for _ in range(frames):
            f.write(b"FRAME\n" + yuv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--expect", choices=["Fertile", "Infertile"])
    ap.add_argument("--wait", type=int, default=40, help="seconds to wait for a result")
    a = ap.parse_args()

    from playwright.sync_api import sync_playwright
    y4m = Path(tempfile.gettempdir()) / "candle_fake_webcam.y4m"
    make_y4m(a.image, y4m)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                                    f"--use-file-for-fake-video-capture={y4m}",
                                    "--disable-features=WebRtcHideLocalIpsWithMdns", "--no-sandbox"])
        page = b.new_context(permissions=["camera"], viewport={"width": 1300, "height": 1000}).new_page()
        page.goto(f"http://localhost:{a.port}")
        frame = None
        for _ in range(30):                                # first load can be slow (model + knowledge base): wait up to ~60 s
            page.wait_for_timeout(2000)
            frame = next((f for f in page.frames if f.get_by_role("button", name="Start").count()), None)
            if frame is not None:
                break
        if frame is None:
            print("FAIL: START button not found (is the app in Live mode and running?)"); sys.exit(1)
        frame.get_by_role("button", name="Start").first.click()
        label = None
        for _ in range(a.wait // 2):
            page.wait_for_timeout(2000)
            text = page.inner_text("body")
            if "Confidence" in text:
                label = "Infertile" if "Infertile" in text else "Fertile" if "Fertile" in text else None
                break
        page.screenshot(path="e2e_live.png")
        b.close()
    print("label shown:", label, "| screenshot: e2e_live.png")
    if label is None or (a.expect and label != a.expect):
        sys.exit(1)


if __name__ == "__main__":
    main()

"""LIVE camera classification using streamlit-webrtc.

How it works (plain English):
  * The browser opens the webcam and streams video to this Python process over WebRTC (like a video call).
  * `LiveProcessor.recv()` is called for EVERY video frame (~30/s). It must be FAST: it only draws the latest result on the frame.
  * A separate background thread (`_worker`) takes the newest frame, runs the YOLO model (~100 ms on CPU) a few times per second,
    and stores the result. So the video stays smooth even though the model is slower than the camera.
  * Results are smoothed: the label only changes when the last few detections agree (no flickering Fertile/Infertile).
  * The Streamlit page reads `processor.snapshot()` twice a second to show the badge, confidence and tips.
"""
from __future__ import annotations

import collections
import json
import os
import threading
import time
from typing import Optional

import av
import cv2
from streamlit_webrtc import VideoProcessorBase

from src.pipeline.inference import Detection, EggDetector, annotate
from src.pipeline.service import looks_like_candling

WINDOW = 5        # how many recent model results we remember
MIN_VOTES = 3     # a label must win at least this many of the last WINDOW results to be shown


def rtc_configuration() -> dict:
    """ICE servers = helpers that let the browser and the server find each other through routers/firewalls.
    Default: Google's free STUN server (works on most home networks). Strict networks (some universities/companies)
    also need a TURN server: put a JSON list in CANDLE_ICE_SERVERS_JSON (env var or Streamlit secret), e.g.
      [{"urls": ["stun:stun.l.google.com:19302"]}, {"urls": ["turn:HOST:3478"], "username": "U", "credential": "P"}]
    """
    raw = os.environ.get("CANDLE_ICE_SERVERS_JSON", "").strip()
    if raw:
        try:
            return {"iceServers": json.loads(raw)}
        except json.JSONDecodeError:
            pass
    return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


class LiveProcessor(VideoProcessorBase):
    def __init__(self, detector: EggDetector, max_fps: float = 8.0):
        self.detector = detector
        self._min_dt = 1.0 / max_fps
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._history: collections.deque = collections.deque(maxlen=WINDOW)   # items: ("egg", Detection) | ("none"|"bright"|"error", None)
        self._ema_ms: Optional[float] = None
        self._state = {"state": "starting", "label": None, "confidence": None, "class_id": None, "box": None,
                       "inference_ms": None, "updated": time.time(), "error": None}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, name="candle-live", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- called by the page
    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def on_ended(self):                       # streamlit-webrtc calls this when the user presses STOP
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2)

    # ---------------------------------------------------------------- every video frame (must be fast)
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        with self._lock:
            self._frame, self._frame_id = img, self._frame_id + 1
            st = dict(self._state)
        return av.VideoFrame.from_ndarray(self._draw(img, st), format="bgr24")

    @staticmethod
    def _draw(img, st):
        if st["state"] == "egg" and st["box"] is not None:
            return annotate(img, Detection(st["label"], st["class_id"], st["confidence"], tuple(st["box"])))
        text = {"too_bright": "Too bright - dim the room", "starting": "Starting..."}.get(st["state"], "Looking for an egg...")
        out = img.copy()
        cv2.rectangle(out, (0, 0), (min(out.shape[1], 420), 34), (40, 40, 40), -1)
        cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    # ---------------------------------------------------------------- background model thread
    def _worker(self):
        last_id, last_t = -1, 0.0
        while not self._stop.is_set():
            with self._lock:
                img, fid = self._frame, self._frame_id
            if img is None or fid == last_id or time.time() - last_t < self._min_dt:
                time.sleep(0.02)
                continue
            last_id, last_t = fid, time.time()
            t0 = time.perf_counter()
            error = None
            try:
                if not looks_like_candling(img):
                    obs = ("bright", None)
                else:
                    det = self.detector.predict(img)
                    obs = ("egg", det) if det else ("none", None)
            except Exception as exc:          # never let the thread die (e.g. one bad frame)
                obs, error = ("error", None), str(exc)
            ms = (time.perf_counter() - t0) * 1000
            self._ema_ms = ms if self._ema_ms is None else 0.7 * self._ema_ms + 0.3 * ms
            self._update(obs, error)

    def _update(self, obs, error=None):
        self._history.append(obs)
        eggs = [d for kind, d in self._history if kind == "egg"]
        votes = collections.Counter(d.label for d in eggs)
        new = {"state": "searching", "label": None, "confidence": None, "class_id": None, "box": None,
               "inference_ms": round(self._ema_ms or 0, 1), "updated": time.time(), "error": error}
        if votes and votes.most_common(1)[0][1] >= MIN_VOTES:
            label = votes.most_common(1)[0][0]
            mine = [d for d in eggs if d.label == label]
            new.update(state="egg", label=label, class_id=mine[-1].class_id,
                       confidence=sum(d.confidence for d in mine) / len(mine), box=mine[-1].box_xyxy)
        elif obs[0] == "bright":
            new["state"] = "too_bright"
        with self._lock:
            self._state = new

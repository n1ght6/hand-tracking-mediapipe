"""
Hand detection and landmark estimation module.
Uses the MediaPipe Tasks API (mediapipe >= 0.10.21).
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from config import DetectorConfig

logger = logging.getLogger(__name__)

_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
_CACHE_DIR = Path.home() / ".cache" / "hand_tracker"
_MODEL_PATH = _CACHE_DIR / "hand_landmarker.task"

def _ensure_model() -> Path:
    if _MODEL_PATH.exists():
        return _MODEL_PATH
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Hand Tracker] Downloading model to {_MODEL_PATH} ...")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    return _MODEL_PATH

# --- Skeleton topology (hardcoded since mp.solutions is gone) ---
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm transversals
]

@dataclass
class Landmark:
    x: float
    y: float
    z: float

    def pixel(self, width: int, height: int) -> Tuple[int, int]:
        return int(self.x * width), int(self.y * height)

@dataclass
class HandResult:
    landmarks: List[Landmark]
    handedness: str
    handedness_score: float
    is_present: bool
    bbox: Tuple[int, int, int, int]

    @property
    def wrist(self) -> Landmark:
        return self.landmarks[0]

class HandDetector:
    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._landmarker: Optional[mp_vision.HandLandmarker] = None
        self._frame_idx: int = 0

    def __enter__(self) -> "HandDetector":
        model_path = _ensure_model()
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self._config.max_num_hands,
            min_hand_detection_confidence=self._config.min_detection_confidence,
            min_hand_presence_confidence=self._config.min_detection_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._frame_idx = 0
        return self

    def __exit__(self, *_) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def process(self, bgr_frame: np.ndarray, bbox_margin: float = 0.10) -> List[HandResult]:
        if self._landmarker is None:
            raise RuntimeError("HandDetector must be used as a context manager.")

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = self._frame_idx * 33
        self._frame_idx += 1

        raw = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not raw.hand_landmarks:
            return []

        results: List[HandResult] = []
        for mp_lm_list, mp_handedness_list in zip(raw.hand_landmarks, raw.handedness):
            landmarks = [Landmark(lm.x, lm.y, lm.z) for lm in mp_lm_list]
            cls = mp_handedness_list[0]
            handedness = cls.category_name
            handedness_score = cls.score

            xs = [lm.x for lm in landmarks]
            ys = [lm.y for lm in landmarks]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            mx, my = (x_max - x_min) * bbox_margin, (y_max - y_min) * bbox_margin

            bbox = (
                max(0, int((x_min - mx) * w)), max(0, int((y_min - my) * h)),
                min(w, int((x_max + mx) * w)), min(h, int((y_max + my) * h)),
            )

            results.append(HandResult(
                landmarks=landmarks,
                handedness=handedness,
                handedness_score=handedness_score,
                is_present=abs(landmarks[0].z) < 0.5,
                bbox=bbox,
            ))

        results.sort(key=lambda r: r.wrist.x)
        return results
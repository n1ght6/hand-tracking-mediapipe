"""
Visualisation module.
Draws hand-tracking annotations directly with OpenCV.
"""

from __future__ import annotations

import time
from collections import deque
from typing import List

import cv2
import numpy as np

from config import VisualizationConfig
from hand_detector import HandResult, HAND_CONNECTIONS

class FPSCounter:
    def __init__(self, window: int = 30) -> None:
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.perf_counter())
        if len(self._times) < 2: return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

class Visualizer:
    def __init__(self, config: VisualizationConfig) -> None:
        self._cfg = config
        self._fps = FPSCounter()

    def draw(self, frame: np.ndarray, hands: List[HandResult]) -> np.ndarray:
        fps = self._fps.tick()
        for hand in hands:
            self._draw_bbox(frame, hand)
            self._draw_skeleton(frame, hand)
            self._draw_landmarks(frame, hand)
            self._draw_info_panel(frame, hand)
        self._draw_stats(frame, fps, len(hands))
        return frame

    def _colors(self, hand: HandResult):
        cfg = self._cfg
        if hand.handedness == "Right":
            return cfg.landmark_color_right, cfg.connection_color_right, cfg.bbox_color_right
        return cfg.landmark_color_left, cfg.connection_color_left, cfg.bbox_color_left

    def _draw_bbox(self, frame: np.ndarray, hand: HandResult) -> None:
        cfg = self._cfg
        x1, y1, x2, y2 = hand.bbox
        _, _, bbox_color = self._colors(hand)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bbox_color, -1)
        cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, cfg.bbox_thickness)

    def _draw_skeleton(self, frame: np.ndarray, hand: HandResult) -> None:
        cfg = self._cfg
        h, w = frame.shape[:2]
        _, conn_color, _ = self._colors(hand)
        for start_idx, end_idx in HAND_CONNECTIONS:
            p1 = hand.landmarks[start_idx].pixel(w, h)
            p2 = hand.landmarks[end_idx].pixel(w, h)
            cv2.line(frame, p1, p2, conn_color, cfg.connection_thickness, cv2.LINE_AA)

    def _draw_landmarks(self, frame: np.ndarray, hand: HandResult) -> None:
        cfg = self._cfg
        h, w = frame.shape[:2]
        lm_color, _, _ = self._colors(hand)
        for idx, lm in enumerate(hand.landmarks):
            px, py = lm.pixel(w, h)
            t = float(np.clip((lm.z + 0.15) / 0.25, 0.0, 1.0))
            depth_color = (
                int(lm_color[0] * (1 - t)),
                int(lm_color[1] * (1 - t)),
                int(lm_color[2] * (1 - t) + 255 * t),
            )
            r = cfg.landmark_radius + (2 if idx in {4, 8, 12, 16, 20} else 0)
            cv2.circle(frame, (px, py), r + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), r, depth_color, -1, cv2.LINE_AA)

    def _draw_info_panel(self, frame: np.ndarray, hand: HandResult) -> None:
        cfg = self._cfg
        h, w = frame.shape[:2]
        x1, y1, _x2, _y2 = hand.bbox
        wrist_px = hand.wrist.pixel(w, h)
        lines = [
            f"{hand.handedness}  conf={hand.handedness_score:.2f}",
            f"present={'yes' if hand.is_present else 'no'}",
            f"wrist=({wrist_px[0]}, {wrist_px[1]})",
            f"wrist_z={hand.wrist.z:+.4f}",
        ]
        pad, line_h = 6, 18
        panel_h = len(lines) * line_h + 2 * pad
        py1, py2 = max(0, y1 - panel_h - 4), max(0, y1 - panel_h - 4) + panel_h
        px2 = min(w, x1 + 210)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, py1), (px2, py2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, cfg.panel_alpha, frame, 1 - cfg.panel_alpha, 0, frame)

        _, _, bbox_color = self._colors(hand)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (x1 + pad, py1 + pad + (i + 1) * line_h - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale, bbox_color, cfg.font_thickness, cv2.LINE_AA)

    def _draw_stats(self, frame: np.ndarray, fps: float, num_hands: int) -> None:
        cfg = self._cfg
        for i, text in enumerate([f"FPS: {fps:5.1f}", f"Hands: {num_hands}"]):
            y = 28 + i * 28
            cv2.putText(frame, text, (11, y + 1), cv2.FONT_HERSHEY_SIMPLEX, cfg.stats_font_scale, (0, 0, 0), cfg.stats_font_thickness + 1, cv2.LINE_AA)
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, cfg.stats_font_scale, (220, 220, 220), cfg.stats_font_thickness, cv2.LINE_AA)
"""
Camera abstraction module.

Wraps OpenCV VideoCapture and exposes a simple iterator interface so
the main application loop stays clean and free of OpenCV boilerplate.

"""

from __future__ import annotations

import logging
from typing import Generator, Optional

import cv2
import numpy as np

from config import CameraConfig

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or a frame cannot be read."""


class Camera:
    """
    Context-managed webcam wrapper.

    Parameters
    ----------
    config : CameraConfig
        Device index and desired resolution / FPS.
    """

    def __init__(self, config: CameraConfig) -> None:
        self._cfg = config
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "Camera":
        cap = cv2.VideoCapture(self._cfg.device_index)
        if not cap.isOpened():
            raise CameraError(
                f"Cannot open camera device {self._cfg.device_index}. "
                "Make sure the webcam is connected and not in use by another process."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            "Camera opened | device=%d resolution=%dx%d fps=%.1f",
            self._cfg.device_index, actual_w, actual_h, actual_fps,
        )

        self._cap = cap
        return self

    def __exit__(self, *_) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released.")

    # ------------------------------------------------------------------
    # Frame iterator
    # ------------------------------------------------------------------

    def frames(self) -> Generator[np.ndarray, None, None]:
        """
        Yield BGR frames indefinitely until the capture device stops
        or the generator is closed by the caller.

        Yields
        ------
        np.ndarray
            BGR frame as returned by cv2.VideoCapture.read().
        """
        if self._cap is None:
            raise CameraError(
                "Camera is not open. Use `with Camera(cfg) as cam:` first."
            )

        consecutive_failures = 0
        max_failures = 10

        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                logger.warning(
                    "Failed to read frame (%d/%d).",
                    consecutive_failures, max_failures,
                )
                if consecutive_failures >= max_failures:
                    logger.error("Too many consecutive read failures. Stopping.")
                    break
                continue

            consecutive_failures = 0
            yield frame

    @property
    def resolution(self):
        """Return actual (width, height) of the open capture."""
        if self._cap is None:
            return None
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

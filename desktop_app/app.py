"""
Main application module.

Wires together the Camera, HandDetector, and Visualizer into a
single-threaded real-time hand-tracking loop.

Architecture
------------
    ┌────────────┐     BGR frame      ┌───────────────┐
    │   Camera   │ ─────────────────► │  HandDetector │
    │ (webcam)   │                    │  (BlazePalm + │
    └────────────┘                    │  Landmarks)   │
                                      └───────┬───────┘
                                              │ List[HandResult]
                                      ┌───────▼───────┐
                                      │  Visualizer   │
                                      │  (OpenCV draw)│
                                      └───────┬───────┘
                                              │ annotated frame
                                      ┌───────▼───────┐
                                      │  cv2.imshow   │
                                      └───────────────┘

Key-bindings (while the window is focused)
------------------------------------------
  q / Esc   – quit
  m         – toggle mirror mode
  v         – toggle verbose landmark printing
  s         – save current annotated frame to disk
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2

from camera import Camera, CameraError
from config import AppConfig, DEFAULT_CONFIG
from hand_detector import HandDetector
from visualizer import Visualizer

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )


def _log_hands_verbose(hands, frame_idx: int) -> None:
    """Print structured landmark data to stdout (debug mode)."""
    for h_idx, hand in enumerate(hands):
        print(
            f"[frame {frame_idx:06d}] hand={h_idx} "
            f"side={hand.handedness} conf={hand.handedness_score:.3f} "
            f"present={hand.is_present}"
        )
        for lm_idx, lm in enumerate(hand.landmarks):
            print(f"  [{lm_idx:02d}] x={lm.x:.4f}  y={lm.y:.4f}  z={lm.z:+.4f}")


def run(config: AppConfig = DEFAULT_CONFIG) -> None:
    """
    Start the hand-tracking application.

    Parameters
    ----------
    config : AppConfig
        Full configuration object.  Defaults to DEFAULT_CONFIG which
        reads sensible values from config.py.
    """
    _configure_logging(config.verbose)
    logger.info("Starting Hand Tracker application…")

    mirror = config.mirror
    verbose = config.verbose
    frame_idx = 0

    visualizer = Visualizer(config.vis)

    try:
        with Camera(config.camera) as cam, HandDetector(config.detector) as det:
            logger.info(
                "Running. Camera resolution: %s. Press q/Esc to quit.",
                cam.resolution,
            )
            print("\n[Hand Tracker] Running – press q or Esc in the window to quit.\n")

            for frame in cam.frames():
                if mirror:
                    frame = cv2.flip(frame, 1)

                hands = det.process(frame, bbox_margin=config.vis.bbox_margin)

                if verbose and hands:
                    _log_hands_verbose(hands, frame_idx)

                annotated = visualizer.draw(frame, hands)

                cv2.imshow(config.window_title, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):          # q or Esc
                    logger.info("Quit key pressed.")
                    break
                elif key == ord("m"):              # toggle mirror
                    mirror = not mirror
                    logger.info("Mirror mode: %s", mirror)
                elif key == ord("v"):              # toggle verbose
                    verbose = not verbose
                    logger.info("Verbose mode: %s", verbose)
                elif key == ord("s"):              # save frame
                    ts = int(time.time())
                    out_path = Path(f"snapshot_{ts}.png")
                    cv2.imwrite(str(out_path), annotated)
                    logger.info("Snapshot saved → %s", out_path.resolve())
                    print(f"[Hand Tracker] Snapshot saved: {out_path.resolve()}")

                frame_idx += 1

    except CameraError as exc:
        logger.error("Camera error: %s", exc)
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    finally:
        cv2.destroyAllWindows()
        logger.info("Hand Tracker stopped. Processed %d frames.", frame_idx)
        print(f"\n[Hand Tracker] Stopped. Processed {frame_idx} frames.")


if __name__ == "__main__":
    run()

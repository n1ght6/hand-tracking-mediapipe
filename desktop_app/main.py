import argparse
from config import AppConfig, CameraConfig, DetectorConfig, VisualizationConfig
from app import run

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    cam = parser.add_argument_group("Camera")
    cam.add_argument("--device", type=int, default=0)
    cam.add_argument("--width", type=int, default=1280)
    cam.add_argument("--height", type=int, default=720)
    cam.add_argument("--fps", type=int, default=30)

    det = parser.add_argument_group("Detector")
    det.add_argument("--max-hands", type=int, default=2)
    det.add_argument("--det-conf", type=float, default=0.7)
    det.add_argument("--track-conf", type=float, default=0.6)

    app = parser.add_argument_group("Application")
    app.add_argument("--no-mirror", action="store_true")
    app.add_argument("--verbose", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = _parse_args()
    config = AppConfig(
        camera=CameraConfig(device_index=args.device, width=args.width, height=args.height, fps=args.fps),
        detector=DetectorConfig(max_num_hands=args.max_hands, min_detection_confidence=args.det_conf, min_tracking_confidence=args.track_conf),
        vis=VisualizationConfig(),
        mirror=not args.no_mirror,
        verbose=args.verbose,
    )
    run(config)

if __name__ == "__main__":
    main()
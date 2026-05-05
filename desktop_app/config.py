from dataclasses import dataclass, field
from typing import Tuple

@dataclass(frozen=True)
class CameraConfig:
    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30

@dataclass(frozen=True)
class DetectorConfig:
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6

@dataclass(frozen=True)
class VisualizationConfig:
    landmark_radius: int = 5
    landmark_color_right: Tuple[int, int, int] = (0, 255, 120)
    landmark_color_left: Tuple[int, int, int] = (255, 100, 0)
    connection_thickness: int = 2
    connection_color_right: Tuple[int, int, int] = (0, 200, 80)
    connection_color_left: Tuple[int, int, int] = (200, 80, 0)
    bbox_thickness: int = 2
    bbox_color_right: Tuple[int, int, int] = (0, 255, 120)
    bbox_color_left: Tuple[int, int, int] = (255, 100, 0)
    bbox_margin: float = 0.10
    font_scale: float = 0.55
    font_thickness: int = 1
    panel_alpha: float = 0.55
    stats_font_scale: float = 0.6
    stats_font_thickness: int = 2

@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    vis: VisualizationConfig = field(default_factory=VisualizationConfig)
    window_title: str = "Hand Tracker – MediaPipe | q/Esc to quit"
    mirror: bool = True
    verbose: bool = False

DEFAULT_CONFIG = AppConfig()
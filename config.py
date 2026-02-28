"""
Configuration constants for Driver Drowsiness Detection System.
All tunable parameters are centralized here — no magic numbers in logic code.
"""

# ─── Eye Aspect Ratio (EAR) ───────────────────────────────────────────────────
EAR_THRESHOLD: float = 0.20          # Below this value, eyes are considered closed (lowered for glasses)
CONSEC_FRAMES_LIMIT: int = 90        # Frames eyes must stay closed to trigger alarm (~3 sec at 30 FPS)

# ─── MediaPipe FaceMesh Eye Landmark Indices ──────────────────────────────────
# These correspond to the 6‑point polygon used for EAR calculation.
# See: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
LEFT_EYE_IDX: list[int] = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX: list[int] = [33, 160, 158, 133, 153, 144]

# ─── Camera / Frame Settings ──────────────────────────────────────────────────
CAMERA_INDEX: int = 0                 # Default webcam
FRAME_WIDTH: int = 640                # Resize width for processing
FRAME_HEIGHT: int = 480               # Resize height for processing

# ─── Display ──────────────────────────────────────────────────────────────────
FONT_SCALE: float = 0.7
FONT_THICKNESS: int = 2
COLOR_GREEN: tuple[int, int, int] = (0, 255, 0)
COLOR_RED: tuple[int, int, int] = (0, 0, 255)
COLOR_YELLOW: tuple[int, int, int] = (0, 255, 255)
COLOR_WHITE: tuple[int, int, int] = (255, 255, 255)

# ─── Alarm ────────────────────────────────────────────────────────────────────
ALARM_SOUND_PATH: str = "assets/alarm.wav"
ALARM_VOLUME: float = 0.8            # 0.0 – 1.0

# ─── MediaPipe ────────────────────────────────────────────────────────────────
FACE_LANDMARKER_MODEL_PATH: str = "assets/face_landmarker.task"
FACEMESH_MAX_FACES: int = 1
FACEMESH_MIN_DETECTION_CONFIDENCE: float = 0.5
FACEMESH_MIN_TRACKING_CONFIDENCE: float = 0.5

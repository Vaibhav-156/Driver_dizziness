"""
Driver Drowsiness Detection System — main entry point.

Pipeline:
  1. Capture frame from webcam.
  2. Resize & convert colour space.
  3. Run MediaPipe FaceLandmarker to obtain facial landmarks.
  4. Compute average Eye Aspect Ratio (EAR).
  5. Track consecutive low-EAR frames.
  6. Trigger / stop alarm accordingly.
  7. Overlay HUD (EAR, FPS, alert status).
"""

from __future__ import annotations

import time
import sys

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config
from utils.ear import compute_avg_ear
from utils.alarm import AlarmPlayer


class DrowsinessDetector:
    """Encapsulates detection state, camera loop, and HUD drawing."""

    def __init__(self) -> None:
        self.frame_counter: int = 0          # consecutive low-EAR frames
        self.alarm = AlarmPlayer(
            sound_path=config.ALARM_SOUND_PATH,
            volume=config.ALARM_VOLUME,
        )

        # ── MediaPipe FaceLandmarker (Tasks API) ──────────────────────────
        base_options = mp_python.BaseOptions(
            model_asset_path=config.FACE_LANDMARKER_MODEL_PATH,
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=config.FACEMESH_MAX_FACES,
            min_face_detection_confidence=config.FACEMESH_MIN_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.FACEMESH_MIN_TRACKING_CONFIDENCE,
            min_tracking_confidence=config.FACEMESH_MIN_TRACKING_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    # ── Main loop ─────────────────────────────────────────────────────────

    def run(self) -> None:
        """Open the webcam and run the detection loop until 'q' is pressed."""
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam. Check CAMERA_INDEX in config.py.")
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        prev_time = time.perf_counter()
        fps = 0.0
        frame_ts = 0  # monotonic timestamp in ms for VIDEO mode

        print("[INFO] Starting Drowsiness Detector — press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to grab frame.")
                    break

                # Resize for consistent processing speed
                frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

                # Convert BGR → RGB once (MediaPipe expects RGB)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Wrap in MediaPipe Image and detect
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                frame_ts += 33  # ~30 fps timestamp increment
                results = self.landmarker.detect_for_video(mp_image, frame_ts)

                drowsy = False

                if results.face_landmarks:
                    face_landmarks = results.face_landmarks[0]

                    # Convert normalised landmarks → pixel coordinates (vectorised)
                    h, w = frame.shape[:2]
                    landmarks = np.array(
                        [(lm.x * w, lm.y * h) for lm in face_landmarks],
                        dtype=np.float64,
                    )

                    avg_ear, left_eye, right_eye = compute_avg_ear(
                        landmarks,
                        config.LEFT_EYE_IDX,
                        config.RIGHT_EYE_IDX,
                    )

                    # Draw eye contours
                    self._draw_eye_contour(frame, left_eye, drowsy)
                    self._draw_eye_contour(frame, right_eye, drowsy)

                    # State machine: track consecutive closure frames
                    if avg_ear < config.EAR_THRESHOLD:
                        self.frame_counter += 1
                        if self.frame_counter >= config.CONSEC_FRAMES_LIMIT:
                            drowsy = True
                            self.alarm.start()
                            # Re-draw contours in red
                            self._draw_eye_contour(frame, left_eye, drowsy)
                            self._draw_eye_contour(frame, right_eye, drowsy)
                    else:
                        self.frame_counter = 0
                        self.alarm.stop()

                    # HUD — EAR value
                    ear_color = config.COLOR_RED if drowsy else config.COLOR_GREEN
                    cv2.putText(
                        frame,
                        f"EAR: {avg_ear:.2f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        config.FONT_SCALE,
                        ear_color,
                        config.FONT_THICKNESS,
                    )
                else:
                    # No face detected — reset counter
                    self.frame_counter = 0
                    self.alarm.stop()
                    cv2.putText(
                        frame,
                        "No face detected",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        config.FONT_SCALE,
                        config.COLOR_YELLOW,
                        config.FONT_THICKNESS,
                    )

                # Alert banner
                if drowsy:
                    cv2.putText(
                        frame,
                        "!! DROWSINESS DETECTED !!",
                        (config.FRAME_WIDTH // 2 - 200, config.FRAME_HEIGHT - 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        config.COLOR_RED,
                        3,
                    )

                # FPS counter
                curr_time = time.perf_counter()
                dt = curr_time - prev_time
                fps = 1.0 / dt if dt > 0 else 0.0
                prev_time = curr_time

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (config.FRAME_WIDTH - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    config.FONT_SCALE,
                    config.COLOR_WHITE,
                    config.FONT_THICKNESS,
                )

                cv2.imshow("Driver Drowsiness Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")
        finally:
            self._cleanup(cap)

    # ── Drawing helpers ───────────────────────────────────────────────────

    @staticmethod
    def _draw_eye_contour(
        frame: np.ndarray,
        eye: np.ndarray,
        drowsy: bool,
    ) -> None:
        """Draw a polyline around the eye landmarks."""
        color = config.COLOR_RED if drowsy else config.COLOR_GREEN
        pts = eye.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1)

    # ── Cleanup ───────────────────────────────────────────────────────────

    def _cleanup(self, cap: cv2.VideoCapture) -> None:
        """Release all resources."""
        print("[INFO] Shutting down…")
        self.alarm.cleanup()
        self.landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()

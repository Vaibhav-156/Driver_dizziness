"""
Eye Aspect Ratio (EAR) computation module.

The EAR formula measures how "open" an eye is using 6 landmark points:

        P2    P3
   P1 ──────────── P4
        P6    P5

   EAR = (‖P2−P6‖ + ‖P3−P5‖) / (2 · ‖P1−P4‖)

When the eye is open, EAR ≈ 0.3.  When closed, EAR → 0.
Reference: Soukupová & Čech, "Real-Time Eye Blink Detection using Facial Landmarks", 2016.
"""

from __future__ import annotations

import numpy as np


def compute_ear(eye_landmarks: np.ndarray) -> float:
    """
    Compute the Eye Aspect Ratio for a single eye.

    Args:
        eye_landmarks: NumPy array of shape (6, 2) containing
                       the (x, y) coordinates of the 6 eye landmarks
                       ordered as [P1, P2, P3, P4, P5, P6].

    Returns:
        Eye Aspect Ratio (float).
    """
    # Vertical distances: ‖P2−P6‖ and ‖P3−P5‖
    vertical_1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    vertical_2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])

    # Horizontal distance: ‖P1−P4‖
    horizontal = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])

    # Avoid division by zero
    if horizontal == 0.0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return float(ear)


def compute_avg_ear(
    landmarks: np.ndarray,
    left_indices: list[int],
    right_indices: list[int],
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute the average EAR across both eyes.

    Args:
        landmarks:     Full set of face landmarks as (N, 2) array.
        left_indices:  6 indices for the left eye.
        right_indices: 6 indices for the right eye.

    Returns:
        avg_ear:    Average EAR of both eyes.
        left_eye:   (6, 2) array of left eye landmarks.
        right_eye:  (6, 2) array of right eye landmarks.
    """
    left_eye = landmarks[left_indices]
    right_eye = landmarks[right_indices]

    left_ear = compute_ear(left_eye)
    right_ear = compute_ear(right_eye)

    avg_ear = (left_ear + right_ear) / 2.0
    return avg_ear, left_eye, right_eye

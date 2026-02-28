"""
Generate a simple alarm beep WAV file using pure Python (no external audio files needed).
Outputs assets/alarm.wav — a 1-second 880 Hz sine-wave tone.
"""

import math
import os
import struct
import wave

SAMPLE_RATE = 44100
DURATION = 1.0        # seconds
FREQUENCY = 880       # Hz (A5 — attention-grabbing)
AMPLITUDE = 0.8       # 0.0–1.0
OUTPUT_PATH = os.path.join("assets", "alarm.wav")


def generate_alarm() -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    n_samples = int(SAMPLE_RATE * DURATION)
    max_val = 32767  # 16-bit signed

    with wave.open(OUTPUT_PATH, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(SAMPLE_RATE)

        for i in range(n_samples):
            t = i / SAMPLE_RATE
            value = AMPLITUDE * math.sin(2.0 * math.pi * FREQUENCY * t)
            packed = struct.pack("<h", int(value * max_val))
            wf.writeframes(packed)

    print(f"[INFO] Alarm sound saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_alarm()

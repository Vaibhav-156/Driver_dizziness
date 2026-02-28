"""
Non-blocking alarm module using pygame.mixer.

Plays / stops an alarm WAV file without blocking the main detection loop.
Uses a dedicated thread for playback initiation and guards against
repeated restarts while the alarm is already active.
"""

from __future__ import annotations

import os
import threading

import pygame


class AlarmPlayer:
    """Thread-safe, non-blocking alarm sound player."""

    def __init__(self, sound_path: str, volume: float = 0.8) -> None:
        """
        Args:
            sound_path: Path to the .wav alarm file.
            volume:     Playback volume in [0.0, 1.0].
        """
        self._sound_path = sound_path
        self._volume = max(0.0, min(volume, 1.0))
        self._playing = False
        self._lock = threading.Lock()
        self._initialized = False

        self._init_mixer()

    # ── Internal helpers ──────────────────────────────────────────────────

    def _init_mixer(self) -> None:
        """Initialize the pygame mixer once."""
        try:
            pygame.mixer.init()
            if not os.path.isfile(self._sound_path):
                print(f"[WARN] Alarm file not found: {self._sound_path}")
                return
            self._sound = pygame.mixer.Sound(self._sound_path)
            self._sound.set_volume(self._volume)
            self._initialized = True
        except pygame.error as exc:
            print(f"[WARN] Could not initialize audio: {exc}")

    # ── Public API ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the alarm in a non-blocking fashion (no-op if already playing)."""
        if not self._initialized:
            return
        with self._lock:
            if self._playing:
                return
            self._playing = True
        # Fire-and-forget thread keeps the main loop fast
        threading.Thread(target=self._play_loop, daemon=True).start()

    def stop(self) -> None:
        """Stop the alarm immediately."""
        with self._lock:
            if not self._playing:
                return
            self._playing = False
        if self._initialized:
            self._sound.stop()

    def is_playing(self) -> bool:
        """Check whether the alarm is currently active."""
        with self._lock:
            return self._playing

    def cleanup(self) -> None:
        """Graceful shutdown of the mixer subsystem."""
        self.stop()
        try:
            pygame.mixer.quit()
        except Exception:
            pass

    # ── Private ───────────────────────────────────────────────────────────

    def _play_loop(self) -> None:
        """Loop the alarm sound until `stop()` is called."""
        try:
            self._sound.play(loops=-1)  # -1 = loop indefinitely
        except Exception:
            with self._lock:
                self._playing = False

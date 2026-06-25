"""Creepy background music — procedural generator + local library picker."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _generate_procedural_bgm(output_path: Path, duration: float = 600.0, sample_rate: int = 44100) -> Path:
    """Dark ambient drone + dissonant pads — royalty-free, generated on the fly."""
    import soundfile as sf

    n = int(duration * sample_rate)
    t = np.linspace(0, duration, n, dtype=np.float32)
    rng = np.random.default_rng(42)

    # Brown noise foundation
    white = rng.standard_normal(n).astype(np.float32)
    brown = np.cumsum(white)
    brown = brown / (np.max(np.abs(brown)) + 1e-6) * 0.08

    # Low drones (slightly detuned for unease)
    freqs = [55.0, 82.5, 110.0, 116.5]  # A1, E2, A2, detuned
    drone = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(freqs):
        mod = 1.0 + 0.003 * np.sin(2 * np.pi * 0.07 * t + i)
        drone += 0.04 * np.sin(2 * np.pi * f * mod * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.03 * t + i * 1.7))

    # Distant metallic resonance
    resonance = 0.02 * np.sin(2 * np.pi * 220 * t) * np.exp(-0.5 * ((t % 8.0) - 4.0) ** 2)

    # Occasional sub thump
    thump = np.zeros(n, dtype=np.float32)
    for hit in np.arange(3.0, duration, 11.0 + rng.random() * 6):
        idx = int(hit * sample_rate)
        if idx < n - 2000:
            env = np.exp(-np.arange(2000) / 400.0)
            thump[idx : idx + 2000] += 0.15 * env * np.sin(2 * np.pi * 40 * np.arange(2000) / sample_rate)

    # Wind texture (filtered noise)
    wind = rng.standard_normal(n).astype(np.float32) * 0.015
    wind = np.convolve(wind, np.ones(800) / 800, mode="same")

    mix = brown + drone + resonance + thump + wind
    mix = mix / (np.max(np.abs(mix)) + 1e-6) * 0.85

    # Slow fade in/out
    fade_samples = int(4 * sample_rate)
    fade = np.linspace(0, 1, fade_samples, dtype=np.float32)
    mix[:fade_samples] *= fade
    mix[-fade_samples:] *= fade[::-1]

    sf.write(str(output_path), mix, sample_rate)
    logger.info("Procedural BGM → %s (%.0fs)", output_path, duration)
    return output_path


def pick_or_generate_bgm(work_dir: Path, video_duration: float) -> Path:
    bgm_dir = Path(os.environ.get("BGM_DIR", "./assets/bgm"))
    tracks = list(bgm_dir.glob("*.mp3")) + list(bgm_dir.glob("*.wav")) if bgm_dir.exists() else []

    if tracks:
        chosen = random.choice(tracks)
        logger.info("Using library BGM: %s", chosen.name)
        return chosen

    bgm_path = work_dir / "bgm_ambient.wav"
    return _generate_procedural_bgm(bgm_path, duration=max(300.0, video_duration + 60))
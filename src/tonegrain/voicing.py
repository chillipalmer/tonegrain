"""Optional voicing controls applied on top of a profile.

Two independent, smooth, zero-phase adjustments to the profile's magnitude.
The filter is then redesigned in its own phase mode, so a minimum-phase
profile stays minimum phase and keeps ~0 latency.

quack cut   A broad bell cut (log-Gaussian, about 1.6 octaves wide at half
            depth) centred on the nasal, "quacky" upper-mid region typical of
            under-saddle piezo pickups. Default centre 1 kHz; small, high-tuned
            instruments may want it higher.
air         A gentle high shelf (half-gain point at the corner, about two
            octaves from start to full gain) that adds the open top end a
            microphone picks up and a piezo misses. Default corner 8 kHz.

Both are off unless asked for. They are taste controls, not part of the learned
pickup-to-mic match: expect them to move the evaluation score either way.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .fir import reshape_fir

QUACK_DEFAULT_HZ = 1000.0
AIR_DEFAULT_HZ = 8000.0
QUACK_SIGMA_OCT = 0.68  # half-depth width ~1.6 octaves
AIR_WIDTH_OCT = 0.5  # tanh width; ~10%-90% of the shelf spans about 2 octaves


@dataclass
class Voicing:
    quack_cut_db: float = 0.0
    quack_hz: float = QUACK_DEFAULT_HZ
    air_db: float = 0.0
    air_hz: float = AIR_DEFAULT_HZ

    def __post_init__(self) -> None:
        if self.quack_cut_db < 0 or self.air_db < 0:
            raise ValueError("quack cut and air amounts are given in positive dB")
        if self.quack_cut_db > 12 or self.air_db > 12:
            raise ValueError("quack cut and air are limited to 12 dB")
        if not 200 <= self.quack_hz <= 5000:
            raise ValueError("quack centre must be between 200 and 5000 Hz")
        if not 2000 <= self.air_hz <= 16000:
            raise ValueError("air corner must be between 2000 and 16000 Hz")

    @property
    def active(self) -> bool:
        return self.quack_cut_db > 0 or self.air_db > 0

    def gain_db(self, freqs: np.ndarray) -> np.ndarray:
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
        g = np.zeros_like(f)
        if self.quack_cut_db > 0:
            g -= self.quack_cut_db * np.exp(-0.5 * (np.log2(f / self.quack_hz) / QUACK_SIGMA_OCT) ** 2)
        if self.air_db > 0:
            g += self.air_db * 0.5 * (1 + np.tanh(np.log2(f / self.air_hz) / AIR_WIDTH_OCT))
        return g

    def to_dict(self) -> dict:
        d = {}
        if self.quack_cut_db > 0:
            d.update(quack_cut_db=self.quack_cut_db, quack_hz=self.quack_hz)
        if self.air_db > 0:
            d.update(air_db=self.air_db, air_hz=self.air_hz)
        return d

    @classmethod
    def from_args(cls, quack_cut=None, quack_hz=None, air=None, air_hz=None) -> "Voicing":
        return cls(float(quack_cut or 0.0), float(quack_hz or QUACK_DEFAULT_HZ),
                   float(air or 0.0), float(air_hz or AIR_DEFAULT_HZ))


def apply_voicing(h: np.ndarray, sample_rate: int, phase: str, latency_samples: float,
                  voicing: Voicing | None) -> tuple[np.ndarray, float]:
    """Return (taps, latency) of ``h`` with the voicing applied (unchanged if inactive)."""
    if voicing is None or not voicing.active:
        return h, latency_samples
    return reshape_fir(h, sample_rate, sample_rate, phase, latency_samples, voicing.gain_db)

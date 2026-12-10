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

strength    How much of the learned correction to use: its shape in dB is
            scaled about its overall level (0% = flat, 100% = as learned,
            up to 150%). Applies to every IR.

Stage shaping (``StageShaping``) only touches the stage IR: a narrow notch
for the body resonance that feeds back first, and a low-cut.

All are off (or 100%) unless asked for. They are taste controls, not part of the learned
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
    strength: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.5:
            raise ValueError("correction strength must be between 0% and 150%")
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
        return self.quack_cut_db > 0 or self.air_db > 0 or self.strength != 1.0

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
        if self.strength != 1.0:
            d.update(strength=self.strength)
        return d

    @classmethod
    def from_args(cls, quack_cut=None, quack_hz=None, air=None, air_hz=None, strength=None) -> "Voicing":
        return cls(float(quack_cut or 0.0), float(quack_hz or QUACK_DEFAULT_HZ),
                   float(air or 0.0), float(air_hz or AIR_DEFAULT_HZ),
                   1.0 if strength is None else float(strength))


def apply_voicing(h: np.ndarray, sample_rate: int, phase: str, latency_samples: float,
                  voicing: Voicing | None) -> tuple[np.ndarray, float]:
    """Return (taps, latency) of ``h`` with the voicing applied (unchanged if inactive)."""
    if voicing is None or not voicing.active:
        return h, latency_samples
    adjust = voicing.gain_db if (voicing.quack_cut_db > 0 or voicing.air_db > 0) else None
    return reshape_fir(h, sample_rate, sample_rate, phase, latency_samples, adjust, voicing.strength)


@dataclass
class StageShaping:
    """Extra shaping for the stage IR only: a body-resonance notch and a low-cut."""
    notch_hz: float | None = None
    notch_db: float = 6.0
    notch_q: float = 6.0
    low_cut_hz: float | None = None

    def __post_init__(self) -> None:
        if self.notch_hz is not None and not 50 <= self.notch_hz <= 1000:
            raise ValueError("the notch must be between 50 and 1000 Hz")
        if not 0 < self.notch_db <= 18:
            raise ValueError("the notch depth must be between 0 and 18 dB")
        if not 1 <= self.notch_q <= 20:
            raise ValueError("the notch Q must be between 1 and 20")
        if self.low_cut_hz is not None and not 20 <= self.low_cut_hz <= 400:
            raise ValueError("the stage low-cut must be between 20 and 400 Hz")

    @property
    def active(self) -> bool:
        return self.notch_hz is not None or self.low_cut_hz is not None

    def gain_db(self, freqs: np.ndarray) -> np.ndarray:
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1e-3)
        g = np.zeros_like(f)
        if self.notch_hz is not None:  # a peaking cut (analogue prototype), exactly -notch_db at the centre
            a = 10 ** (-self.notch_db / 40)
            w = f / self.notch_hz
            num = (1 - w**2) ** 2 + (w * a / self.notch_q) ** 2
            den = (1 - w**2) ** 2 + (w / (a * self.notch_q)) ** 2
            g += 10 * np.log10(num / den)
        if self.low_cut_hz is not None:  # 2nd-order Butterworth, 12 dB/octave
            r = (f / self.low_cut_hz) ** 2
            g += 10 * np.log10(r**2 / (1 + r**2))
        return g

    def to_dict(self) -> dict:
        d = {}
        if self.notch_hz is not None:
            d.update(notch_hz=round(self.notch_hz, 1), notch_db=self.notch_db, notch_q=self.notch_q)
        if self.low_cut_hz is not None:
            d.update(low_cut_hz=self.low_cut_hz)
        return d


def apply_stage_shaping(h: np.ndarray, sample_rate: int, phase: str, latency_samples: float,
                        shaping: StageShaping | None) -> tuple[np.ndarray, float]:
    if shaping is None or not shaping.active:
        return h, latency_samples
    return reshape_fir(h, sample_rate, sample_rate, phase, latency_samples, shaping.gain_db)


def suggest_notch_hz(h: np.ndarray, sample_rate: int, lo: float = 70.0, hi: float = 400.0,
                     min_prominence_db: float = 3.0) -> float | None:
    """The body resonance the IR boosts: the most prominent peak of the (studio)
    filter's response between ``lo`` and ``hi`` Hz.

    The filter boosts what the mic hears from the body and the pickup misses,
    so its main low peak sits on the body mode that a loud stage sound feeds
    back through first. A spectrum of the playing would find notes instead.
    ``None`` when there is no peak at least ``min_prominence_db`` high.
    """
    from scipy import signal

    from .fir import frequency_response_db

    f = np.geomspace(lo / 1.2, hi * 1.2, 600)
    g = frequency_response_db(np.asarray(h, dtype=np.float64), f, sample_rate)
    peaks, props = signal.find_peaks(g, prominence=min_prominence_db)
    keep = (f[peaks] >= lo) & (f[peaks] <= hi)
    if not keep.any():
        return None
    i = peaks[keep][int(np.argmax(props["prominences"][keep]))]
    return float(f[i])

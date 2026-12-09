"""Deterministic synthetic pickup/microphone pairs.

SYNTHETIC DATA ONLY. These signals validate the maths (that a known filter,
delay and polarity are recovered and that weak or silent regions are handled
safely). They say nothing about how convincing a profile sounds on a real
instrument; that needs real captures and listening tests.

Model
-----
A "string" source (Karplus-Strong plucks with varied pitch, velocity and
damping, plus a little broadband finger/body noise) drives two paths:

* pickup = source -> pickup colouration (piezo-like: low-cut, a presence
  peak and a top-end roll-off);
* mic    = source -> body response (damped modes) -> propagation delay
  (fractional) -> optional polarity flip -> + microphone self-noise.

The ideal pickup-to-mic filter is body / pickup colouration. For a clean
recovery test use ``scenario="known_fir"``, where mic = known FIR * pickup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .align import fractional_shift

SR = 48000

# (frequency Hz, decay time constant s, linear gain) -- a generic small-bodied resonator
BODY_MODES = ((98.0, 0.060, 1.8), (196.0, 0.045, 1.2), (232.0, 0.050, 0.9), (390.0, 0.030, 0.6),
              (520.0, 0.025, 0.4), (1100.0, 0.012, 0.25), (2400.0, 0.006, 0.18), (4300.0, 0.003, 0.12))


def body_ir(sample_rate: int = SR, length: int = 4096) -> np.ndarray:
    """A known body response: direct impulse plus decaying modes (no bulk delay)."""
    t = np.arange(length) / sample_rate
    h = np.zeros(length)
    h[0] = 1.0
    for f, tau, g in BODY_MODES:
        h += g * (2 * np.pi * f / sample_rate) * np.exp(-t / tau) * np.sin(2 * np.pi * f * t) * 3.0
    return h


def pickup_colouration(x: np.ndarray, sample_rate: int = SR) -> np.ndarray:
    sos = np.vstack([
        signal.butter(2, 70.0, "highpass", fs=sample_rate, output="sos"),
        signal.butter(4, 9000.0, "lowpass", fs=sample_rate, output="sos"),
    ])
    y = signal.sosfilt(sos, x)
    # presence peak around 3 kHz (peaking biquad, +6 dB, Q 2)
    b, a = _peaking(3000.0, 6.0, 2.0, sample_rate)
    return signal.lfilter(b, a, y)


def _peaking(f0: float, gain_db: float, q: float, fs: int) -> tuple[np.ndarray, np.ndarray]:
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return b / a[0], a / a[0]


def string_source(seed: int, duration_s: float, sample_rate: int = SR) -> np.ndarray:
    """Karplus-Strong plucks across a guitar-like range plus low-level broadband noise."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sample_rate)
    out = np.zeros(n)
    t = 0.0
    while t < duration_s - 0.3:
        voices = 1 if rng.random() < 0.6 else int(rng.integers(3, 6))  # single notes or chords
        vel = 10 ** (rng.uniform(-24, 0) / 20)
        for _ in range(voices):
            f0 = 82.4 * 2 ** (rng.integers(0, 30) / 12)
            period = sample_rate / f0
            p = int(period)
            frac = period - p
            length = min(int(rng.uniform(0.6, 2.5) * sample_rate), n - int(t * sample_rate))
            if length <= p + 2:
                continue
            brightness = rng.uniform(0.3, 1.0)
            buf = rng.uniform(-1, 1, p + 1)
            buf = signal.lfilter([brightness], [1, brightness - 1], buf)  # pluck tone
            damp = rng.uniform(0.990, 0.9995)
            # one-pole averaging loop with fractional tuning, as an IIR driven by the pluck burst
            a = np.zeros(p + 2)
            a[0] = 1.0
            a[p] -= damp * (1 - frac) * 0.5
            a[p + 1] -= damp * ((1 - frac) * 0.5 + frac)
            burst = np.zeros(length)
            burst[: p + 1] = buf
            y = signal.lfilter([1.0], a, burst)
            start = int(t * sample_rate) + int(rng.integers(0, 400))
            seg = y[: max(0, min(length, n - start))]
            out[start : start + len(seg)] += vel * seg / voices
        t += rng.uniform(0.15, 0.7)
    out += 10 ** (-55 / 20) * rng.standard_normal(n)  # finger/body noise keeps every band excited
    return 0.25 * out / (np.max(np.abs(out)) + 1e-12)


def pink_noise(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return 0.1 * x / np.std(x)


@dataclass
class SyntheticPair:
    pickup: np.ndarray
    mic: np.ndarray
    sample_rate: int
    delay_samples: float
    polarity: int
    true_ir: np.ndarray  # body IR scaled by the capture-gain ratio; exact pickup->mic filter only for 'known_fir'


def make_pair(seed: int = 1, duration_s: float = 20.0, scenario: str = "guitar", delay_samples: float = 57.3,
              polarity: int = 1, mic_noise_db: float = -80.0, sample_rate: int = SR) -> SyntheticPair:
    """Generate a deterministic pickup/mic pair. Same arguments, same samples."""
    rng = np.random.default_rng(seed + 1000)
    n = int(duration_s * sample_rate)
    h = body_ir(sample_rate)
    if scenario == "known_fir":
        pickup = pink_noise(seed, n)
        mic = signal.oaconvolve(pickup, h)[:n]
    elif scenario == "guitar":
        src = string_source(seed, duration_s, sample_rate)
        pickup = pickup_colouration(src, sample_rate)
        mic = signal.oaconvolve(src, h)[:n]
    else:
        raise ValueError("scenario must be 'guitar' or 'known_fir'")
    mic = polarity * fractional_shift(mic, delay_samples)
    mic = mic + 10 ** (mic_noise_db / 20) * rng.standard_normal(n)
    pickup = pickup + 10 ** ((mic_noise_db - 6) / 20) * rng.standard_normal(n)
    # independent capture gains, both peaking at -6 dBFS (well clear of full scale)
    gp = 10 ** (-6 / 20) / np.max(np.abs(pickup))
    gm = 10 ** (-6 / 20) / np.max(np.abs(mic))
    return SyntheticPair(pickup * gp, mic * gm, sample_rate, delay_samples, polarity, h * gm / gp)

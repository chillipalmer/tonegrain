"""Offline rendering: direct, FFT and uniformly partitioned FFT convolution.

All three produce the same result to within floating-point error. The
partitioned engine processes fixed blocks the way a real-time engine would
(uniformly partitioned overlap-save with a frequency-domain delay line), so
it doubles as a reference for later real-time ports.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import signal

METHODS = ("fft", "direct", "partitioned")


def convolve(x: np.ndarray, h: np.ndarray, method: str = "fft", block: int = 64,
             keep_tail: bool = False) -> np.ndarray:
    """Convolve ``x`` with FIR ``h`` in float64. Output is len(x) unless ``keep_tail``."""
    x = np.asarray(x, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    if method == "fft":
        y = signal.oaconvolve(x, h)
    elif method == "direct":
        y = np.convolve(x, h)
    elif method == "partitioned":
        y = partitioned_convolve(np.concatenate((x, np.zeros(len(h) - 1))), h, block)
    else:
        raise ValueError(f"method must be one of {METHODS}")
    return y if keep_tail else y[: len(x)]


def partitioned_convolve(x: np.ndarray, h: np.ndarray, block: int = 64) -> np.ndarray:
    """Uniformly partitioned overlap-save convolution; output has len(x) samples."""
    b = int(block)
    if b < 1 or b & (b - 1):
        raise ValueError("block must be a power of two")
    parts = int(np.ceil(len(h) / b))
    hp = np.zeros(parts * b)
    hp[: len(h)] = h
    H = np.fft.rfft(np.concatenate((hp.reshape(parts, b), np.zeros((parts, b))), axis=1), axis=1)
    fdl = np.zeros_like(H)
    n_blocks = int(np.ceil(len(x) / b))
    xp = np.zeros(n_blocks * b)
    xp[: len(x)] = x
    y = np.empty(n_blocks * b)
    window = np.zeros(2 * b)
    for i in range(n_blocks):
        window[:b] = window[b:]
        window[b:] = xp[i * b : (i + 1) * b]
        fdl = np.roll(fdl, 1, axis=0)
        fdl[0] = np.fft.rfft(window)
        y[i * b : (i + 1) * b] = np.fft.irfft(np.sum(fdl * H, axis=0), 2 * b)[b:]
    return y[: len(x)]


def benchmark(h: np.ndarray, sample_rate: int, seconds: float = 5.0, block: int = 64,
              seed: int = 0) -> list[dict]:
    """Time each method on noise; report real-time factor (lower is faster)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(seconds * sample_rate)) * 0.1
    out = []
    ref = None
    for m in METHODS:
        if m == "direct" and len(h) * len(x) > 2e10:
            continue
        t0 = time.perf_counter()
        y = convolve(x, h, m, block)
        dt = time.perf_counter() - t0
        if ref is None:
            ref = y
        out.append({
            "method": m,
            "block": block if m == "partitioned" else None,
            "seconds": round(dt, 4),
            "realtime_factor": round(dt / seconds, 5),
            "max_abs_diff_vs_fft": float(np.max(np.abs(y - ref))),
            "block_latency_ms": round(1000 * block / sample_rate, 3) if m == "partitioned" else None,
        })
    return out

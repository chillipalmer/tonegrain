"""Pickup preamp headroom check. SYNTHETIC data only."""

import numpy as np
from scipy import signal

from tonegrain.headroom import advice, check

SR = 48000


def _playing(seed=0, seconds=90.0):
    """Notes at levels spread over ~20 dB; the 'mic' is a filtered copy of the 'pickup'."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = np.zeros(n)
    t = 0
    while t < n - SR:
        length = int(rng.uniform(0.25, 0.8) * SR)
        f0 = rng.uniform(100, 600)
        k = np.arange(length) / SR
        note = sum(np.sin(2 * np.pi * f0 * h * k + rng.uniform(0, 6)) / h for h in range(1, 8))
        x[t:t + length] += 10 ** (-rng.uniform(0, 20) / 20) * note * np.exp(-k * 4)
        t += length
    x /= np.max(np.abs(x))
    b, a = signal.butter(2, [150, 6000], "bandpass", fs=SR)
    mic = signal.lfilter(b, a, x) + 1e-4 * rng.standard_normal(n)
    return 0.4 * x, mic


def _strained(x, th):
    """An onboard preamp running out on the positive half: a soft knee above ``th``."""
    y = x.copy()
    hi = y > th
    y[hi] = th + 0.3 * th * np.tanh((y[hi] - th) / (0.3 * th))
    return y


def test_clean_pickup_passes():
    p, m = _playing(1)
    r = check(p, m, SR)
    assert r is not None and not r["warn"] and abs(r["drop_db"]) < 1.0


def test_strained_preamp_is_flagged_with_its_step():
    p, m = _playing(2)
    spans = [{"title": "Single notes, soft", "start": 0.0, "end": 45.0}, {"title": "Chords, loud", "start": 45.0, "end": 90.0}]
    p, m = p.copy(), m.copy()
    p[: 45 * SR] *= 0.4  # the soft half is quieter, so the loudest playing is in "Chords, loud"
    m[: 45 * SR] *= 0.4
    assert not check(p, m, SR, spans)["warn"]
    r = check(_strained(p, 0.12), m, SR, spans)
    assert r["warn"] and r["drop_db"] <= -1.5 and r["flatter_half"] == "positive"
    assert r["step"] == "Chords, loud"
    assert "battery" in advice(r)


def test_too_little_playing_returns_none():
    p, m = _playing(3, seconds=3.0)
    assert check(p, m, SR) is None

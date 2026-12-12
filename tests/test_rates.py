"""Sample-rate conversion is transparent: the resampler, IR conversion, and the 96k-vs-48k proof."""

import numpy as np
import pytest
from scipy import signal

from tonegrain.audio import Signal, resample
from tonegrain.fir import reshape_fir
from tonegrain.pipeline import Take
from tonegrain.rateproof import filter_difference, run, settings_for_rate
from tonegrain.pipeline import TrainSettings


def _tone_gain_db(y, f, sr):
    """Level of the component at ``f`` in ``y`` (a least-squares sine fit over the steady middle)."""
    n = len(y)
    y = y[n // 4: 3 * n // 4]
    t = np.arange(len(y)) / sr
    basis = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)], 1)
    c, *_ = np.linalg.lstsq(basis, y, rcond=None)
    return 20 * np.log10(np.hypot(*c))


@pytest.mark.parametrize("a,b", [(48000, 96000), (96000, 48000), (44100, 48000), (48000, 44100)])
def test_resampler_is_flat_to_20k(a, b):
    t = np.arange(a) / a
    for f in (100.0, 5000.0, 20000.0):
        y = resample(np.sin(2 * np.pi * f * t), a, b)
        assert abs(_tone_gain_db(y, f, b)) < 1e-4


@pytest.mark.parametrize("f", [24500.0, 30000.0, 47000.0])
def test_downsampling_leaves_no_alias(f):
    t = np.arange(96000) / 96000
    y = resample(np.sin(2 * np.pi * f * t), 96000, 48000)
    mid = y[len(y) // 4: 3 * len(y) // 4]
    assert 20 * np.log10(np.sqrt(np.mean(mid**2)) * np.sqrt(2) + 1e-30) < -150


def test_ir_conversion_keeps_a_sharp_body_mode():
    sr, n = 48000, 16384
    t = np.arange(n) / sr
    h = np.zeros(n)
    h[0] = 1.0
    h += 0.01 * np.exp(-t / 0.05) * np.sin(2 * np.pi * 131.0 * t)  # a ringing low body mode (Q about 20, peak about +17 dB)
    h[-n // 4:] *= np.hanning(n // 2)[n // 4:]  # trained filters end with this fade
    h2, _ = reshape_fir(h, sr, 96000, "minimum")
    d = filter_difference(h, sr, h2, 96000)
    assert d["magnitude_worst_db"] < 0.01


def test_settings_scale_with_rate():
    s = settings_for_rate(TrainSettings(), 96000)
    assert s.fir.taps == 2 * TrainSettings().fir.taps
    assert s.estimate.nperseg == 2 * TrainSettings().estimate.nperseg


def test_native_and_converted_irs_match(tmp_path):
    sr, rng = 96000, np.random.default_rng(3)
    n = 24 * sr
    x = signal.lfilter([1.0], [1.0, -0.97], rng.standard_normal(n)) * 0.01
    t = np.arange(int(0.3 * sr)) / sr
    body = np.zeros(len(t))
    for f in (110.0, 220.0, 470.0, 1900.0, 7000.0, 30000.0):
        body += np.exp(-t * f / 40) * np.sin(2 * np.pi * f * t) / np.sqrt(f / 100)
    body[20] += 1.0
    mic = signal.fftconvolve(x, body)[:n] + 1e-5 * rng.standard_normal(n)
    r = run(Take(Signal(x, sr, "p", 0, ""), Signal(mic, sr, "m", 0, "")), log=lambda _m: None)["report"]
    assert r["conversion"]["magnitude_rms_db"] < 0.02
    assert r["null_db"]["native_vs_converted"] < -50
    assert abs(r["held_out_lsd_db"]["difference"]) < 0.02

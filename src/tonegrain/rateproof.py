"""Does recording at 48 kHz and converting the finished IR lose anything?

Compares two IRs for a high-rate pedal (for example 96 kHz), built from the same
high-rate take:

* **native**: trained at the high rate, with the filter length and analysis
  window doubled so they cover the same time and frequency resolution;
* **converted**: the same take resampled to 48 kHz, trained there as usual, and
  the finished filter converted to the high rate (exactly what an IR export for
  a 96 kHz pedal does).

It reports how far apart the two filters are (magnitude and phase up to
20 kHz), how deep the null is between the pickup played through each, and both
filters' scores against the mic on the part of the take neither was trained
on. As a yardstick it also trains two native filters on the two halves of the
training part: the difference between those is what ordinary playing
variation alone produces, so a conversion difference far below it cannot matter.
"""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import signal

from .audio import Signal, resample, write_wav
from .metrics import compare
from .pipeline import Take, TrainSettings, profile_at_rate, train
from .render import convolve

AUDIBLE_HZ = (20.0, 20000.0)


def settings_for_rate(base: TrainSettings, rate: int, base_rate: int = 48000) -> TrainSettings:
    """Scale every length that is set in samples, so a filter at ``rate`` covers the same time."""
    k = rate / base_rate
    est = replace(base.estimate, nperseg=int(round(base.estimate.nperseg * k)))
    fir = replace(base.fir, taps=int(round(base.fir.taps * k)), pre_delay=int(round(base.fir.pre_delay * k)))
    return replace(base, estimate=est, fir=fir)


def _response(h: np.ndarray, sr: int, grid: np.ndarray) -> np.ndarray:
    return signal.freqz(h, worN=grid, fs=sr)[1]


def filter_difference(h_a: np.ndarray, sr_a: int, h_b: np.ndarray, sr_b: int, fmin: float = AUDIBLE_HZ[0],
                      fmax: float = AUDIBLE_HZ[1]) -> dict:
    """Magnitude, phase and group-delay difference between two filters over ``fmin``-``fmax``.

    Both are level-matched first (the export normalises levels anyway). Only
    frequencies where the filter is within 40 dB of its peak count: the exact
    depth of a notch more than 40 dB down, or its phase, is inaudible.
    """
    grid = np.geomspace(fmin, fmax, 4000)
    a, b = _response(h_a, sr_a, grid), _response(h_b, sr_b, grid)
    ma, mb = 20 * np.log10(np.abs(a) + 1e-30), 20 * np.log10(np.abs(b) + 1e-30)
    live = ma > ma.max() - 40
    off = float(np.median((ma - mb)[live]))
    d = np.where(live, ma - mb - off, 0.0)
    ph = np.angle(a * np.conj(b))  # wrapped phase difference, radians
    gd = lambda r: -np.gradient(np.unwrap(np.angle(r)), 2 * np.pi * grid)
    dgd = (gd(a) - gd(b))[live]  # huge at sharp resonances, so the RMS is reported
    worst = int(np.argmax(np.abs(d)))
    return {"magnitude_rms_db": round(float(np.sqrt(np.mean(d[live] ** 2))), 4),
            "magnitude_worst_db": round(float(np.abs(d[worst])), 4),
            "magnitude_worst_hz": round(float(grid[worst]), 1),
            "phase_worst_deg": round(float(np.degrees(np.max(np.abs(ph[live] - np.median(ph[live]))))), 3),
            "group_delay_rms_us": round(float(1e6 * np.sqrt(np.mean(dgd**2))), 3)}


def audible_band(x: np.ndarray, sr: int) -> np.ndarray:
    """``x`` limited to 20 Hz-20 kHz with a zero-phase filter, for null tests."""
    sos = signal.butter(8, [AUDIBLE_HZ[0], min(AUDIBLE_HZ[1], 0.45 * sr)], "bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def null_depth_db(y_a: np.ndarray, y_b: np.ndarray, sr: int) -> float:
    """Level of the difference between two renders, relative to the first, within 20 Hz-20 kHz."""
    n = min(len(y_a), len(y_b))
    a, b = audible_band(y_a[:n], sr), audible_band(y_b[:n], sr)
    g = float(np.dot(a, b) / np.dot(b, b))  # level-match, as for every other comparison
    return round(float(10 * np.log10(np.sum((a - g * b) ** 2) / np.sum(a**2))), 2)


def _sub(t: Take, a: int, b: int) -> Take:
    p, m = t.pickup, t.mic
    return Take(Signal(np.ascontiguousarray(p.data[a:b]), p.sample_rate, p.source, p.channel, p.sha256),
                Signal(np.ascontiguousarray(m.data[a:b]), m.sample_rate, m.source, m.channel, m.sha256))


def _at(t: Take, rate: int) -> Take:
    return Take(*(Signal(resample(s.data, s.sample_rate, rate), rate, s.source, s.channel, s.sha256)
                  for s in (t.pickup, t.mic)))


def _studio(takes: list[Take], s: TrainSettings, name: str):
    return train(takes, s, name, {"source": "rate-proof"}, ("studio",), log=lambda _m: None)[0]


def run(take: Take, base_rate: int = 48000, train_fraction: float = 0.6,
        settings: TrainSettings | None = None, log=print) -> dict:
    """The full comparison on one high-rate take. Returns a report plus the two filters."""
    hi = take.pickup.sample_rate
    if hi <= base_rate:
        raise ValueError(f"the take is {hi} Hz; record above {base_rate} Hz (for example 96 kHz) for this test")
    base = settings or TrainSettings()
    s_hi = settings_for_rate(base, hi, base_rate)
    n = min(len(take.pickup.data), len(take.mic.data))
    cut = int(n * train_fraction)
    tr, held = _sub(take, 0, cut), _sub(take, cut, n)

    log(f"native: training at {hi} Hz ({s_hi.fir.taps} taps, {1000 * s_hi.fir.taps / hi:.0f} ms)")
    native = _studio([tr], s_hi, "native")
    h_nat = profile_at_rate(native, hi, allow_resample=False)[0]
    log(f"converted: resampling to {base_rate} Hz, training there, converting the filter to {hi} Hz")
    low = _studio([_at(tr, base_rate)], base, "converted")
    h_conv = profile_at_rate(low, hi, allow_resample=True)[0]
    log("yardstick: two native filters from the two halves of the training part")
    h1 = profile_at_rate(_studio([_sub(take, 0, cut // 2)], s_hi, "half 1"), hi, False)[0]
    h2 = profile_at_rate(_studio([_sub(take, cut // 2, cut)], s_hi, "half 2"), hi, False)[0]

    x, mic = held.pickup.data, held.mic.data
    from .align import apply_alignment, estimate_alignment
    mic = apply_alignment(mic, estimate_alignment(x, mic, hi))[: len(x)]
    y_nat, y_conv = convolve(x, h_nat)[: len(x)], convolve(x, h_conv)[: len(x)]
    y1, y2 = convolve(x, h1)[: len(x)], convolve(x, h2)[: len(x)]
    score = lambda y: float(compare(y, mic, hi, gate=x)["lsd_db"])
    report = {
        "rate_hz": hi, "base_rate_hz": base_rate, "seconds_trained": round(cut / hi, 1),
        "seconds_held_out": round((n - cut) / hi, 1),
        "conversion": filter_difference(h_nat, hi, h_conv, hi),
        "yardstick_halves": filter_difference(h1, hi, h2, hi),
        # the filter trained at the base rate against its own converted copy: the conversion step alone
        # the filter trained at the base rate against the native one, each at its own rate: training alone
        "training_rate_only": filter_difference(profile_at_rate(low, base_rate, False)[0], base_rate, h_nat, hi),
        "conversion_step_only": filter_difference(profile_at_rate(low, base_rate, False)[0], base_rate, h_conv, hi),
        "null_db": {"native_vs_converted": null_depth_db(y_nat, y_conv, hi),
                    "half1_vs_half2": null_depth_db(y1, y2, hi)},
        "held_out_lsd_db": {"raw_pickup": round(score(x), 3), "native": round(score(y_nat), 3),
                            "converted": round(score(y_conv), 3)},
    }
    report["held_out_lsd_db"]["difference"] = round(report["held_out_lsd_db"]["converted"]
                                                    - report["held_out_lsd_db"]["native"], 3)
    return {"report": report, "native": h_nat, "converted": h_conv, "held_out": held, "renders": (y_nat, y_conv)}


def write_abx(out_dir: Path, y_nat: np.ndarray, y_conv: np.ndarray, sr: int, trials: int = 8,
              seconds: float = 20.0, seed: int | None = None) -> dict:
    """An ABX listening set: A, B, and ``trials`` files X01.. that are each A or B at random.

    All files are the same excerpt at the same level, 24-bit with TPDF dither at
    the high rate, peaks under -1 dBFS by a clean gain change. Returns the key.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(y_nat), len(y_conv), int(seconds * sr))
    a, b = y_nat[:n], y_conv[:n]
    b = b * float(np.sqrt(np.sum(a**2) / np.sum(b**2)))  # same loudness
    fade = signal.windows.hann(2 * int(0.02 * sr))
    env = np.ones(n)
    env[: len(fade) // 2], env[-(len(fade) // 2):] = fade[: len(fade) // 2], fade[len(fade) // 2:]
    g = 10 ** (-1 / 20) / max(np.max(np.abs(a)), np.max(np.abs(b)))
    a, b = a * env * g, b * env * g
    rng = random.Random(seed)
    swap = rng.random() < 0.5  # A is not always the native one
    files = {"A": b if swap else a, "B": a if swap else b}
    key = {"A": "converted" if swap else "native", "B": "native" if swap else "converted"}
    for i in range(1, trials + 1):
        pick = rng.choice("AB")
        files[f"X{i:02d}"] = files[pick]
        key[f"X{i:02d}"] = pick
    for name, y in files.items():
        write_wav(out_dir / f"{name}.wav", y, sr, "PCM_24", protect_peak=False, dither=True)
    return key


__all__ = ["run", "write_abx", "settings_for_rate", "filter_difference", "null_depth_db"]

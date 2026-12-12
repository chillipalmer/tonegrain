"""Find the lowest note an instrument plays, from a few seconds of the player playing it.

The player plays their lowest note a few times. Each 0.2 s frame that is clearly
playing gets a pitch from the YIN method (the cumulative-mean-normalised difference
function), which follows the waveform's repeat period, so a weak fundamental (common
on low notes through a pickup) doesn't fool it into the octave above. The note is the
median of the frames' pitches, snapped to the nearest semitone (A4 = 440 Hz), and the
cents off that semitone are kept so a detuned instrument can be told apart.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .instrument import note_name

FMIN_HZ = 25.0      # below A0
FMAX_HZ = 1050.0    # above C6, so the picker's range (A0 to C5) is covered with room
FRAME_S = 0.2       # long enough for two periods of the lowest note
HOP_S = 0.05
THRESHOLD = 0.15    # YIN dip threshold
MIN_FRAMES = 4      # at least 0.35 s of steady pitch
PLAYING_DB = 25.0   # frames within this of the loudest frame count as playing


def _yin(frame: np.ndarray, rate: int, tau_min: int, tau_max: int) -> tuple[float, float] | None:
    """(f0 in Hz, dip depth) for one frame, or None when it has no clear period."""
    n = len(frame)
    w = n - tau_max  # the comparison window
    x = frame - frame.mean()
    # d(tau) = sum (x[j] - x[j+tau])^2 over j < w, via FFT correlation
    size = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, size)
    fw = np.fft.rfft(x[:w], size)
    corr = np.fft.irfft(np.conj(fw) * fx, size)[: tau_max + 1]
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    energy_lag = c2[np.arange(tau_max + 1) + w] - c2[np.arange(tau_max + 1)]
    d = c2[w] + energy_lag - 2.0 * corr
    d[0] = 0.0
    cum = np.cumsum(d[1:])
    dn = np.ones_like(d)
    dn[1:] = d[1:] * np.arange(1, tau_max + 1) / np.maximum(cum, 1e-20)
    below = np.nonzero(dn[tau_min: tau_max] < THRESHOLD)[0]
    if not len(below):
        return None
    t = int(below[0]) + tau_min
    while t + 1 < tau_max and dn[t + 1] < dn[t]:  # walk down to the bottom of the dip
        t += 1
    if 0 < t < tau_max:  # parabolic interpolation between samples
        a, b, c = dn[t - 1], dn[t], dn[t + 1]
        den = a - 2 * b + c
        shift = 0.5 * (a - c) / den if den > 0 else 0.0
    else:
        shift = 0.0
    return rate / (t + shift), float(dn[t])


def lowest_note(x: np.ndarray, rate: int) -> dict:
    """The note played in ``x``: ``{"ok", "hz", "note", "cents", "exact_hz", "frames"}``,
    or ``{"ok": False, "error": ...}`` when no steady note was found."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < int(rate * (FRAME_S + MIN_FRAMES * HOP_S)):
        return {"ok": False, "error": "Not enough audio: play the note for a few seconds."}
    sos = signal.butter(2, 20.0, "highpass", fs=rate, output="sos")
    x = signal.sosfiltfilt(sos, x)
    n, hop = int(rate * FRAME_S), int(rate * HOP_S)
    tau_min, tau_max = int(rate / FMAX_HZ), min(int(rate / FMIN_HZ), n // 2)
    starts = range(0, len(x) - n + 1, hop)
    rms = np.array([np.sqrt(np.mean(x[s: s + n] ** 2)) for s in starts])
    loud = rms.max() if len(rms) else 0.0
    if loud < 10 ** (-60 / 20):
        return {"ok": False, "error": "Nothing heard on the pickup. Check the input and play a little louder."}
    keep = rms >= loud * 10 ** (-PLAYING_DB / 20)
    f0s = []
    for s, k in zip(starts, keep):
        if k:
            r = _yin(x[s: s + n], rate, tau_min, tau_max)
            if r is not None:
                f0s.append(r[0])
    if len(f0s) < MIN_FRAMES:
        return {"ok": False, "error": "No steady note heard. Play just your lowest note, letting it ring, a few times."}
    f0s = np.array(f0s)
    # the lowest steady note: drop frames an octave or more above the lowest cluster (e.g. a
    # stray higher string), then take the median of what is left
    lo = np.percentile(f0s, 10)
    near = f0s[f0s < lo * 2 ** (6 / 12)]
    if len(near) < MIN_FRAMES:
        near = f0s
    hz = float(np.median(near))
    k = 12 * math.log2(hz / 440.0)
    snapped = 440.0 * 2 ** (round(k) / 12)
    return {"ok": True, "hz": round(snapped, 2), "note": note_name(snapped),
            "cents": int(round(100 * (k - round(k)))), "exact_hz": round(hz, 2), "frames": int(len(near))}

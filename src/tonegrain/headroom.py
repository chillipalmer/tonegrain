"""Does the pickup's onboard preamp run out of headroom on loud playing?

An onboard preamp that is short of supply voltage (a tired battery) or driven
too hard flattens the loudest peaks long before the interface clips, so the
recording shows no digital clipping. The microphone is a clean reference: a
healthy pickup's peaks keep the same relation to the mic's peaks from moderate
to loudest playing. A struggling preamp's peaks fall behind on the loudest
playing, usually on one half of the waveform first.

The mic is high-passed at 80 Hz (so handling thumps and rumble don't set its
peaks) and the pickup only at 20 Hz (a higher cut would reshape the two halves
of its waveform); both are cut into 50 ms blocks. Blocks are graded by the mic's peak
level below its loudest. For each block the pickup's positive and negative
peaks are taken relative to the mic's peak; the check compares the median of
that in the loudest 3 dB of playing with its median 6 to 15 dB further down.
On clean pickups the loudest playing stays within about 1.1 dB of the
moderate playing; preamps heard distorting fell 2.4 to 2.8 dB behind.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

BLOCK_S = 0.05
HPF_HZ = 80.0  # the mic: keeps handling thumps and rumble from setting its peaks
PICKUP_HPF_HZ = 20.0  # the pickup: only DC and subsonics, so its waveform's two halves aren't reshaped
MIN_TOP_BLOCKS = 20
MIN_REF_BLOCKS = 40
DROP_WARN_DB = 2.0  # loudest playing falls this far behind on either half
DROP_WITH_ASYM_DB = 1.5  # ...or this far, when the halves also drift apart by
ASYM_WARN_DB = 1.5


def _db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


def check(pickup: np.ndarray, mic: np.ndarray, rate: int, step_spans: list[dict] | None = None) -> dict | None:
    """How the pickup's loudest peaks keep up with the mic's. None if there's too little loud playing.

    Returns ``drop_db`` (the worse half-wave; 0 = keeps up, negative = falls behind),
    ``asymmetry_db`` (how far the halves drift apart), ``warn``, ``flatter_half`` and,
    with ``step_spans`` (title, start, end in seconds), the ``step`` holding most of the
    loudest playing.
    """
    sos = signal.butter(2, HPF_HZ, "highpass", fs=rate, output="sos")
    sos_p = signal.butter(2, PICKUP_HPF_HZ, "highpass", fs=rate, output="sos")
    n = int(BLOCK_S * rate)
    nb = min(len(pickup), len(mic)) // n
    if nb < MIN_TOP_BLOCKS + MIN_REF_BLOCKS:
        return None
    p = signal.sosfilt(sos_p, np.asarray(pickup[: nb * n], dtype=np.float64)).reshape(nb, n)
    m = signal.sosfilt(sos, np.asarray(mic[: nb * n], dtype=np.float64)).reshape(nb, n)
    pos, neg = _db(p.max(axis=1)), _db(-p.min(axis=1))
    mp = _db(np.abs(m).max(axis=1))
    top = float(np.percentile(mp, 99))
    below = top - mp
    loud, ref = below <= 3.0, (below >= 6.0) & (below <= 15.0)
    if np.count_nonzero(loud) < MIN_TOP_BLOCKS or np.count_nonzero(ref) < MIN_REF_BLOCKS:
        return None
    drop_pos = float(np.median((pos - mp)[loud]) - np.median((pos - mp)[ref]))
    drop_neg = float(np.median((neg - mp)[loud]) - np.median((neg - mp)[ref]))
    asym = float(np.median((pos - neg)[loud]) - np.median((pos - neg)[ref]))
    drop = min(drop_pos, drop_neg)
    out = {"drop_db": round(drop, 2), "asymmetry_db": round(abs(asym), 2),
           "flatter_half": "positive" if drop_pos < drop_neg else "negative",
           "warn": bool(drop <= -DROP_WARN_DB or (abs(asym) >= ASYM_WARN_DB and drop <= -DROP_WITH_ASYM_DB))}
    if step_spans:
        t = (np.flatnonzero(loud) + 0.5) * BLOCK_S
        counts = [(int(np.count_nonzero((t >= s["start"]) & (t < s["end"]))), s["title"]) for s in step_spans]
        c, title = max(counts) if counts else (0, None)
        if c:
            out["step"] = title
    return out


def advice(r: dict) -> str:
    where = f" in “{r['step']}”" if r.get("step") else " on your loudest playing"
    return (f"The pickup sounds strained{where}: on the loudest playing its peaks fell {abs(r['drop_db']):.1f} dB "
            "behind the mic's" + (f", more on one side of the waveform ({r['asymmetry_db']:.1f} dB)"
                                  if r["asymmetry_db"] >= ASYM_WARN_DB else "")
            + ". That is the instrument's own preamp running out of headroom (the interface isn't clipping). "
            "Try a fresh battery, or turn the instrument's volume down a little and add gain on the interface "
            "instead, then record again: IRs learn the flattened peaks along with the tone.")

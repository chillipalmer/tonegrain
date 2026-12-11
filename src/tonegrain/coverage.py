"""Live "how well has each frequency band been learned" tracking for a guided take.

The filter's magnitude comes from the mic-to-pickup power ratio, so a band is
learned once that ratio has settled. During the take every playing frame is
sent to one of two halves, alternating every few seconds, and each half keeps
its own banded pickup and mic power. If the two halves agree on a band's
ratio, more playing would hardly change it; half their difference (in dB) is
used as the band's uncertainty.

Bands where the mic has little energy (far below its strongest band) barely
affect the sound and are not asked for. Everything here is analysis only:
the recorded audio is never touched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_FFT = 4096
HOP = 2048
LOW_N_FFT = 16384           # used when the bands reach below LOW_N_FFT_BELOW_HZ: 2.9 Hz bins resolve the bottom octave
LOW_N_FFT_BELOW_HZ = 70.0
HALF_SECONDS = 3.0          # alternate halves every this many seconds of take time
LEARNED_DB = 1.0            # a band is learned when its uncertainty is at or below this
RELEVANT_RANGE_DB = 30.0    # bands this far below the mic's strongest band are not asked for
MIN_HALF_SECONDS = 2.0      # each half needs this much playing before a band is judged
BAND_LOW_HZ, BAND_HIGH_HZ = 80.0, 12000.0


def band_centres(low_hz: float = BAND_LOW_HZ) -> np.ndarray:
    """Third-octave centres from ``low_hz`` (the instrument's lowest band) to 12 kHz."""
    c = 1000.0 * 2.0 ** (np.arange(-18, 14) / 3.0)
    return c[(c >= low_hz) & (c <= BAND_HIGH_HZ)]


@dataclass(frozen=True)
class Region:
    key: str
    low_hz: float
    high_hz: float
    title: str
    detail: str


# What to play to feed each part of the spectrum, worded for any acoustic
# instrument (plucked, strummed or bowed).
REGIONS = (
    Region("low", 0, 250, "More low end",
           "Play your lowest notes, open strings and full chords. Let the body resonate."),
    Region("mid", 250, 1000, "More middle",
           "Notes and two-note shapes in the middle of your range, medium strength."),
    Region("high", 1000, 4000, "More brightness",
           "Play your higher notes firmly, closer to the bridge."),
    Region("air", 4000, 1e9, "More sparkle",
           "Crisp, hard attacks near the bridge: strums, a pick or a hard pluck, or bow strokes with bite."),
)


def region_of(hz: float) -> Region:
    for r in REGIONS:
        if r.low_hz <= hz < r.high_hz:
            return r
    return REGIONS[-1]


class BandCoverage:
    """Feed it the take as it is recorded; ask it which bands are still unsettled."""

    def __init__(self, rate: int = 48000, low_hz: float = BAND_LOW_HZ):
        self.rate = rate
        self.centres = band_centres(low_hz)
        self.n_fft = LOW_N_FFT if self.centres[0] < LOW_N_FFT_BELOW_HZ else N_FFT
        self.hop = self.n_fft // 2
        self.window = np.hanning(self.n_fft)
        freqs = np.fft.rfftfreq(self.n_fft, 1.0 / rate)
        self._bins = []
        for c in self.centres:
            b = np.flatnonzero((freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6)))
            self._bins.append(b if len(b) else np.array([int(np.argmin(np.abs(freqs - c)))]))
        nb = len(self.centres)
        self._pick = np.zeros((2, nb))
        self._mic = np.zeros((2, nb))
        self._frames = np.zeros(2, dtype=int)
        self._buf = np.zeros((0, 2))
        self._pos = 0  # take-time sample index of the start of _buf

    def feed(self, block: np.ndarray, active_rms: float | None) -> None:
        """Add recorded samples (``(n, 2)``: pickup, mic). Frames whose pickup RMS is below
        ``active_rms`` are skipped (pauses, noise); ``None`` skips everything (still measuring
        the noise floor) but keeps the timeline."""
        block = np.asarray(block, dtype=np.float64)
        self._buf = np.concatenate([self._buf, block]) if len(self._buf) else block
        while len(self._buf) >= self.n_fft:
            frame = self._buf[:self.n_fft]
            if active_rms is not None and np.sqrt(np.mean(frame[:, 0] ** 2)) >= active_rms:
                half = int((self._pos / self.rate) // HALF_SECONDS) % 2
                P = np.abs(np.fft.rfft(frame[:, 0] * self.window)) ** 2
                M = np.abs(np.fft.rfft(frame[:, 1] * self.window)) ** 2
                self._pick[half] += [P[b].sum() for b in self._bins]
                self._mic[half] += [M[b].sum() for b in self._bins]
                self._frames[half] += 1
            self._buf = self._buf[self.hop:]
            self._pos += self.hop

    @property
    def active_seconds(self) -> float:
        return float(self._frames.sum() * self.hop / self.rate)

    def bands(self) -> list[dict]:
        """Per band: centre, state (``learning``, ``ok``, ``weak`` or ``quiet``) and uncertainty."""
        enough = bool(np.all(self._frames * self.hop / self.rate >= MIN_HALF_SECONDS))
        mic = self._mic.sum(axis=0)
        top = mic.max() if mic.size else 0.0
        out = []
        for i, c in enumerate(self.centres):
            item = {"hz": float(round(c)), "state": "learning", "uncertainty_db": None}
            if top <= 0:
                out.append(item)
                continue
            if mic[i] < top * 10 ** (-RELEVANT_RANGE_DB / 10):
                item["state"] = "quiet"
            elif enough:
                eps = 1e-30
                ra = 10 * np.log10((self._mic[0, i] + eps) / (self._pick[0, i] + eps))
                rb = 10 * np.log10((self._mic[1, i] + eps) / (self._pick[1, i] + eps))
                u = abs(ra - rb) / 2
                item["uncertainty_db"] = round(float(u), 2)
                item["state"] = "ok" if u <= LEARNED_DB else "weak"
            out.append(item)
        return out

    def summary(self) -> dict:
        b = self.bands()
        asked = [x for x in b if x["state"] != "quiet"]
        weak = [x for x in asked if x["state"] != "ok"]
        return {"bands": b, "learned": len(asked) - len(weak), "needed": len(asked),
                "complete": bool(asked) and not weak,
                "weak_hz": [x["hz"] for x in weak], "active_seconds": round(self.active_seconds, 1)}

    def weakest_region(self) -> Region | None:
        """The part of the spectrum that most needs more playing, or None if all is learned."""
        score: dict[str, float] = {}
        for x in self.bands():
            if x["state"] in ("weak", "learning"):
                excess = (x["uncertainty_db"] - LEARNED_DB) if x["uncertainty_db"] is not None else 1.0
                key = region_of(x["hz"]).key
                score[key] = score.get(key, 0.0) + max(excess, 0.05)
        if not score:
            return None
        best = max(score, key=score.get)
        return next(r for r in REGIONS if r.key == best)

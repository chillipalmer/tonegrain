"""Regularised pickup-to-microphone transfer-function estimation.

With X the pickup and Y the (aligned) microphone:

    S_yx = E[Y conj(X)],  S_xx = E[|X|^2],  S_yy = E[|Y|^2]
    H(f) = S_yx(f) / (S_xx(f) + lambda(f))
    gamma^2(f) = |S_yx|^2 / (S_xx S_yy)      (magnitude-squared coherence)

lambda(f) has two parts:

* an absolute floor, ``lambda_rel * mean(S_xx)`` in the modelling band, which
  stops division by near-silent pickup bins;
* a coherence term, ``coherence_weight * S_xx * (1 - gamma^2) / gamma^2``,
  which shrinks the complex estimate where the microphone is poorly explained
  by the pickup (noise, room, non-linear or note-dependent behaviour). This
  shrunk estimate is used only for the measured phase.

Magnitude is handled differently. Where coherence is low, |S_yx| / S_xx
under-reads badly: the microphone still hears that energy (room, note-
dependent radiation), it just isn't linearly predictable from the pickup, and
a listener hears it as tone. The first real recordings had coherence of 0.1
to 0.3 above 2 kHz, and the shrunk estimate cut the treble by 10 dB or more,
scoring worse than the raw pickup. So the magnitude target is a cross-fade,
in dB and by (smoothed) coherence, between:

* the fine linear estimate |S_yx| / (S_xx + floor) where coherence is high, and
* the smoothed energy ratio sqrt(S_yy / S_xx) (``fallback_octaves`` wide)
  where coherence is low, which is what a well-fitted EQ would do there.

Finally the curve is smoothed, band-limited and gain-limited, and an optional
stage cap is applied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import signal


@dataclass
class EstimateSettings:
    nperseg: int = 32768  # Welch segment length: 0.68 s, 1.5 Hz bins at 48 kHz (must exceed body decay)
    overlap: float = 0.5
    activity_range_db: float | None = 40.0  # skip segments this far below the pickup's loud level
    window: str = "hann"
    lambda_rel: float = 1e-4  # absolute regularisation floor, relative to mean S_xx (-40 dB)
    coherence_weight: float = 1.0
    coherence_low: float = 0.3  # below: fully use the broad curve
    coherence_high: float = 0.7  # above: fully use the fine estimate
    fallback_octaves: float = 1.0 / 12.0  # smoothing of the energy-ratio fallback curve (narrow enough to keep body peaks in place)
    smoothing_octaves: float = 1.0 / 48.0  # fractional-octave smoothing; 0 disables
    fmin_hz: float = 40.0  # below: hold the gain at fmin
    fmax_hz: float = 18000.0  # above: hold the gain at fmax
    max_boost_db: float = 15.0  # relative to the reference level
    max_cut_db: float = 48.0  # cuts are safe (no noise or feedback risk), so allow deep ones
    # reference level = pickup-energy-weighted mean gain in this band (the loudness-neutral gain)
    reference_band_hz: tuple[float, float] = (40.0, 10000.0)
    # stage variant: limit boost in the feedback-prone low-mid region
    # optional low-cut (2nd-order high-pass shape) built into the profile; None disables.
    # Set it below the instrument's lowest note so pickup rumble and handling noise are removed.
    lowcut_hz: float | None = None
    stage_band_hz: tuple[float, float] = (80.0, 250.0)
    stage_max_boost_db: float = 3.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EstimateSettings":
        d = dict(d)
        for k in ("reference_band_hz", "stage_band_hz"):
            if k in d:
                d[k] = tuple(d[k])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class SpectralAccumulator:
    """Accumulates averaged cross/auto spectra over several takes, playing segments only.

    Segments where the pickup is near-silent (more than ``activity_range_db`` below
    the take's loud segments) are skipped. Otherwise microphone-only noise there
    (stand bumps, rustle, room noise between pieces) would be counted as tone by the
    energy-ratio part of the magnitude estimate.
    """

    nperseg: int
    sample_rate: int
    sxx: np.ndarray | None = None
    syy: np.ndarray | None = None
    syx: np.ndarray | None = None
    segments: int = 0
    skipped: int = 0

    def add(self, pickup: np.ndarray, mic: np.ndarray, settings: EstimateSettings) -> None:
        n = min(len(pickup), len(mic))
        if n < self.nperseg:
            raise ValueError(f"take too short: {n} samples < nperseg {self.nperseg}")
        x, y = pickup[:n], mic[:n]
        hop = self.nperseg - int(self.nperseg * settings.overlap)
        starts = np.arange(0, n - self.nperseg + 1, hop)
        frame_rms = np.array([np.sqrt(np.mean(x[s0 : s0 + self.nperseg] ** 2)) for s0 in starts])
        level = 20 * np.log10(frame_rms + 1e-12)
        loud = np.percentile(level, 90)
        if settings.activity_range_db is not None:
            keep = starts[level > loud - settings.activity_range_db]
        else:
            keep = starts
        if not len(keep):
            keep = starts
        self.skipped += len(starts) - len(keep)
        w = signal.get_window(settings.window, self.nperseg)
        scale = 2.0 / (self.sample_rate * np.sum(w**2))  # one-sided density, as Welch
        nb = self.nperseg // 2 + 1
        sxx, syy, syx = np.zeros(nb), np.zeros(nb), np.zeros(nb, complex)
        for i in range(0, len(keep), 32):
            idx = keep[i : i + 32, None] + np.arange(self.nperseg)
            X = np.fft.rfft(x[idx] * w, axis=1)
            Y = np.fft.rfft(y[idx] * w, axis=1)
            sxx += np.sum(np.abs(X) ** 2, axis=0)
            syy += np.sum(np.abs(Y) ** 2, axis=0)
            syx += np.sum(np.conj(X) * Y, axis=0)  # S_yx = E[Y conj(X)]
        sxx, syy, syx = sxx * scale, syy * scale, syx * scale
        if self.sxx is None:
            self.sxx, self.syy, self.syx = sxx, syy, syx
        else:
            self.sxx += sxx
            self.syy += syy
            self.syx += syx
        self.segments += len(keep)

    def spectra(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.segments:
            raise ValueError("no takes accumulated")
        freqs = np.fft.rfftfreq(self.nperseg, 1.0 / self.sample_rate)
        s = float(self.segments)
        return freqs, self.sxx / s, self.syy / s, self.syx / s


@dataclass
class TransferEstimate:
    freqs: np.ndarray
    h: np.ndarray  # regularised complex estimate (fine, coherence-shrunk; used for phase)
    coherence: np.ndarray
    sxx: np.ndarray
    syy: np.ndarray
    sample_rate: int
    syx: np.ndarray | None = None
    floor: float = 0.0


@dataclass
class DesignResponse:
    """The target response handed to FIR design (on the estimate's rfft grid)."""

    freqs: np.ndarray
    magnitude_db: np.ndarray
    phase: np.ndarray  # smoothed measured phase (radians), used only in 'measured' mode
    reliability: np.ndarray  # 0..1 weight; 0 means the fine estimate was not trusted
    reference_db: float
    variant: str
    sample_rate: int
    notes: list[str] = field(default_factory=list)


def estimate_transfer(acc: SpectralAccumulator, settings: EstimateSettings) -> TransferEstimate:
    freqs, sxx, syy, syx = acc.spectra()
    tiny = 1e-30
    coh = np.clip(np.abs(syx) ** 2 / (sxx * syy + tiny), 0.0, 1.0)
    band = (freqs >= settings.fmin_hz) & (freqs <= settings.fmax_hz)
    floor = settings.lambda_rel * float(np.mean(sxx[band] if band.any() else sxx))
    lam = floor + settings.coherence_weight * sxx * (1.0 - coh) / (coh + 1e-3)
    h = syx / (sxx + lam + tiny)
    return TransferEstimate(freqs, h, coh, sxx, syy, acc.sample_rate, syx, floor)


def fractional_octave_smooth(freqs: np.ndarray, values: np.ndarray, octaves: float,
                             weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted moving average over +/- octaves/2 around each bin (linear domain)."""
    if octaves <= 0:
        return values.copy()
    w = np.ones_like(freqs) if weights is None else weights
    cw = np.concatenate(([0.0], np.cumsum(w)))
    cv = np.concatenate(([0.0], np.cumsum(values * w)))
    half = 2.0 ** (octaves / 2.0)
    df = freqs[1] - freqs[0]
    lo = np.searchsorted(freqs, freqs / half, side="left")
    hi = np.searchsorted(freqs, freqs * half + 1e-9 * df, side="right")
    hi = np.maximum(hi, lo + 1)
    num = cv[hi] - cv[lo]
    den = cw[hi] - cw[lo]
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), values)
    return out


def _log_taper(freqs: np.ndarray, f_lo: float, f_hi: float, edge_octaves: float = 0.5) -> np.ndarray:
    """1 inside [f_lo, f_hi], raised-cosine down to 0 over ``edge_octaves`` outside."""
    lf = np.log2(np.maximum(freqs, 1e-3))
    lo, hi = np.log2(f_lo), np.log2(f_hi)
    t = np.zeros_like(freqs)
    t[(lf >= lo) & (lf <= hi)] = 1.0
    below = (lf < lo) & (lf > lo - edge_octaves)
    above = (lf > hi) & (lf < hi + edge_octaves)
    t[below] = 0.5 * (1 + np.cos(np.pi * (lo - lf[below]) / edge_octaves))
    t[above] = 0.5 * (1 + np.cos(np.pi * (lf[above] - hi) / edge_octaves))
    return t


def design_response(est: TransferEstimate, settings: EstimateSettings, variant: str = "studio") -> DesignResponse:
    """Turn a raw estimate into a smoothed, limited magnitude (and phase) target."""
    if variant not in ("studio", "stage"):
        raise ValueError("variant must be 'studio' or 'stage'")
    f = est.freqs
    notes: list[str] = []
    tiny = 1e-30
    syx = est.syx if est.syx is not None else est.h * est.sxx
    # fine linear estimate without coherence shrinkage (floor only)
    fine_power = np.abs(syx) ** 2 / (est.sxx + est.floor + tiny) ** 2
    # energy-ratio fallback: what the microphone actually hears relative to the pickup
    oct_ = settings.fallback_octaves
    ratio_power = fractional_octave_smooth(f, est.syy, oct_) / (
        fractional_octave_smooth(f, est.sxx, oct_) + est.floor + tiny)
    coh_s = fractional_octave_smooth(f, est.coherence, 1 / 12)
    span = max(settings.coherence_high - settings.coherence_low, 1e-6)
    rel = np.clip((coh_s - settings.coherence_low) / span, 0.0, 1.0)
    mag_db = rel * 10 * np.log10(fine_power + tiny) + (1 - rel) * 10 * np.log10(ratio_power + tiny)

    # fractional-octave smoothing (power domain)
    if settings.smoothing_octaves > 0:
        mag_db = 10 * np.log10(
            fractional_octave_smooth(f, 10 ** (mag_db / 10), settings.smoothing_octaves) + 1e-30
        )
    # smoothed measured phase (complex smoothing keeps it well-behaved)
    hs = fractional_octave_smooth(f, est.h.real, max(settings.smoothing_octaves, 1 / 24)) + 1j * \
        fractional_octave_smooth(f, est.h.imag, max(settings.smoothing_octaves, 1 / 24))
    phase = np.unwrap(np.angle(hs))

    # band limits: hold edge gains outside [fmin, fmax]
    nyq = est.sample_rate / 2
    fmax = min(settings.fmax_hz, 0.95 * nyq)
    i_lo = int(np.searchsorted(f, settings.fmin_hz))
    i_hi = int(np.searchsorted(f, fmax)) - 1
    mag_db[:i_lo] = mag_db[i_lo]
    mag_db[i_hi + 1 :] = mag_db[i_hi]

    # reference level: the gain the pickup's energy actually sees (energy-weighted
    # power mean), so boost/cut limits are relative to the loudness-neutral level
    rb = (f >= settings.reference_band_hz[0]) & (f <= settings.reference_band_hz[1])
    w = est.sxx[rb] + 1e-300
    ref_db = float(10 * np.log10(np.sum(10 ** (mag_db[rb] / 10) * w) / np.sum(w)))

    hi_lim, lo_lim = ref_db + settings.max_boost_db, ref_db - settings.max_cut_db
    if np.any(mag_db > hi_lim):
        notes.append(f"boost limited to +{settings.max_boost_db:g} dB in "
                     f"{100 * np.mean(mag_db > hi_lim):.1f}% of bins")
    mag_db = np.clip(mag_db, lo_lim, hi_lim)

    if settings.lowcut_hz:
        fc = float(settings.lowcut_hz)
        r = (np.maximum(f, 1e-3) / fc) ** 2
        mag_db = mag_db + 10 * np.log10(r**2 / (1 + r**2))  # Butterworth 2nd-order magnitude
        notes.append(f"low-cut at {fc:g} Hz (12 dB/octave)")

    if variant == "stage":
        t = _log_taper(f, *settings.stage_band_hz)
        cap = ref_db + settings.stage_max_boost_db + (1 - t) * 200.0
        if np.any(mag_db > cap):
            notes.append(
                f"stage variant: boost in {settings.stage_band_hz[0]:g}-{settings.stage_band_hz[1]:g} Hz "
                f"capped at +{settings.stage_max_boost_db:g} dB"
            )
        mag_db = np.minimum(mag_db, cap)
        # light smoothing to round off the corners the cap introduces
        mag_db = 10 * np.log10(fractional_octave_smooth(f, 10 ** (mag_db / 10), 1 / 24) + 1e-30)

    return DesignResponse(f, mag_db, phase, rel, ref_db, variant, est.sample_rate, notes)


def unreliable_regions(est: TransferEstimate, threshold: float = 0.5, fmin: float = 20.0,
                       fmax: float | None = None, min_width_octaves: float = 1 / 6) -> list[tuple[float, float]]:
    """Contiguous frequency ranges where coherence is below ``threshold``."""
    f = est.freqs
    fmax = fmax or est.sample_rate / 2
    smooth = fractional_octave_smooth(f, est.coherence, 1 / 6)
    bad = (smooth < threshold) & (f >= fmin) & (f <= fmax)
    out = []
    edges = np.diff(np.concatenate(([0], bad.astype(np.int8), [0])))
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        lo, hi = float(f[s]), float(f[e - 1])
        if lo > 0 and np.log2(max(hi, lo) / lo) >= min_width_octaves:
            out.append((round(lo, 1), round(hi, 1)))
    return out

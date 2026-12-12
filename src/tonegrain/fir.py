"""Causal FIR design from a target response.

Phase modes
-----------
minimum   (default) Minimum-phase FIR via the real cepstrum. Energy is packed at
          the start, so algorithmic latency is effectively zero. The right
          choice for live use and the < 3 ms latency goal.
linear    Symmetric, linear-phase FIR. Pure delay of (taps - 1) / 2 samples
          (about 171 ms at the default 16384 taps, 48 kHz): studio / offline only.
measured  Keeps the smoothed measured phase after bulk-delay removal, with a
          configurable pre-delay to hold any pre-ringing. Latency equals the
          pre-delay. Experimental: for research comparisons.

Filter length is not latency: a 16384-tap minimum-phase FIR has ~0 samples of
algorithmic delay; what it costs is compute and memory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from .estimate import DesignResponse

PHASE_MODES = ("minimum", "linear", "measured")


@dataclass
class FirSettings:
    taps: int = 16384  # 341 ms; long enough for steel-string body modes (see docs/algorithm.md)
    phase: str = "minimum"
    pre_delay: int = 64  # samples, 'measured' mode only
    fade_fraction: float = 0.25  # half-Hann fade-out over the last part of the filter

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FirSettings":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FirResult:
    h: np.ndarray
    latency_samples: float  # algorithmic latency (group delay of the main energy)
    sample_rate: int
    phase: str


def _dense_grid(resp: DesignResponse, nfft: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fd = np.fft.rfftfreq(nfft, 1.0 / resp.sample_rate)
    mag_db = np.interp(fd, resp.freqs, resp.magnitude_db)
    phase = np.interp(fd, resp.freqs, resp.phase)
    rel = np.interp(fd, resp.freqs, resp.reliability)
    return fd, mag_db, phase, rel


def minimum_phase_spectrum(mag_db: np.ndarray, nfft: int) -> np.ndarray:
    """Minimum-phase complex spectrum (rfft bins) for a magnitude in dB (real cepstrum)."""
    log_mag = mag_db * (np.log(10.0) / 20.0)
    cep = np.fft.irfft(log_mag, nfft)
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1 : nfft // 2] = 2.0 * cep[1 : nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.rfft(fold))


def _fade_out(h: np.ndarray, fraction: float) -> np.ndarray:
    n = int(len(h) * fraction)
    if n > 1:
        h = h.copy()
        h[-n:] *= np.hanning(2 * n)[n:]
    return h


def design_fir(resp: DesignResponse, settings: FirSettings) -> FirResult:
    if settings.phase not in PHASE_MODES:
        raise ValueError(f"phase must be one of {PHASE_MODES}")
    taps = int(settings.taps)
    if taps < 16:
        raise ValueError("taps must be >= 16")
    nfft = design_nfft(taps)
    _, mag_db, phase, rel = _dense_grid(resp, nfft)
    sr = resp.sample_rate

    if settings.phase == "minimum":
        h_full = np.fft.irfft(minimum_phase_spectrum(mag_db, nfft), nfft)
        h = _fade_out(h_full[:taps], settings.fade_fraction)
        latency = float(np.argmax(np.abs(h)))  # informative; minimum phase => ~0
        latency = 0.0 if latency < 2 else latency
    elif settings.phase == "linear":
        if taps % 2 == 0:
            taps -= 1  # odd length gives an integer-sample delay
        mag = 10 ** (mag_db / 20)
        h_full = np.fft.irfft(mag, nfft)
        half = taps // 2
        h = np.concatenate((h_full[-half:], h_full[: half + 1]))
        h = h * signal.windows.tukey(taps, 0.5)
        latency = float(half)
    else:  # measured
        pre = int(settings.pre_delay)
        if not 0 <= pre < taps // 2:
            raise ValueError("pre_delay must be in [0, taps/2)")
        # trust measured phase only where the fine estimate was trusted
        mp = np.unwrap(np.angle(minimum_phase_spectrum(mag_db, nfft)))
        ph = rel * phase + (1 - rel) * mp
        spec = 10 ** (mag_db / 20) * np.exp(1j * ph)
        h_full = np.roll(np.fft.irfft(spec, nfft), pre)
        h = h_full[:taps].copy()
        if pre > 1:
            h[:pre] *= np.hanning(2 * pre)[:pre]
        h = _fade_out(h, settings.fade_fraction)
        latency = float(pre)
    return FirResult(h, latency, sr, settings.phase)


def frequency_response_db(h: np.ndarray, freqs: np.ndarray, sample_rate: int) -> np.ndarray:
    _, resp = signal.freqz(h, worN=freqs, fs=sample_rate)
    return 20 * np.log10(np.abs(resp) + 1e-30)


def reconstruction_error_db(h: np.ndarray, resp: DesignResponse, fmin: float = 40.0, fmax: float = 16000.0) -> float:
    """RMS dB difference between the FIR's magnitude and the target, on a log-frequency grid."""
    fmax = min(fmax, 0.95 * resp.sample_rate / 2)
    grid = np.geomspace(fmin, fmax, 512)
    target = np.interp(grid, resp.freqs, resp.magnitude_db)
    actual = frequency_response_db(h, grid, resp.sample_rate)
    return float(np.sqrt(np.mean((actual - target) ** 2)))


def energy_centroid_samples(h: np.ndarray) -> float:
    e = h**2
    return float(np.sum(np.arange(len(h)) * e) / (np.sum(e) + 1e-30))


def length_sweep(resp: DesignResponse, settings: FirSettings,
                 lengths: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)) -> list[dict]:
    """Quantify truncation error and effective delay at several filter lengths."""
    out = []
    for n in lengths:
        r = design_fir(resp, FirSettings(**{**settings.to_dict(), "taps": n,
                                            "pre_delay": min(settings.pre_delay, n // 4)}))
        out.append({
            "taps": len(r.h),
            "duration_ms": 1000 * len(r.h) / resp.sample_rate,
            "magnitude_error_db": round(reconstruction_error_db(r.h, resp), 3),
            "latency_ms": round(1000 * r.latency_samples / resp.sample_rate, 3),
            "energy_centroid_ms": round(1000 * energy_centroid_samples(r.h) / resp.sample_rate, 3),
        })
    return out


def resample_fir(h: np.ndarray, sr_in: int, sr_out: int, phase: str = "minimum",
                 latency_samples: float = 0.0) -> tuple[np.ndarray, float]:
    """Redesign a filter at another sample rate, preserving its response and phase mode.

    Time-domain resampling of a minimum-phase IR would cut off the resampler's
    pre-ringing at t = 0 and lose high-frequency gain, so instead the filter's
    exact complex response is evaluated on the new rate's frequency grid and a
    fresh FIR of the same duration is designed from it. Above the old Nyquist
    (when upsampling) the gain at the old band edge is held.
    Returns (taps, latency in samples at the new rate).
    """
    return reshape_fir(h, sr_in, sr_out, phase, latency_samples)


def correction_reference_db(freqs: np.ndarray, mag_db: np.ndarray) -> float:
    """The filter's overall level: its power mean over 100 Hz-8 kHz, weighted 1/f like a playing spectrum."""
    f = np.asarray(freqs, dtype=np.float64)
    sel = (f >= 100.0) & (f <= 8000.0)
    w = 1.0 / f[sel]
    return float(10 * np.log10(np.sum(w * 10 ** (mag_db[sel] / 10)) / np.sum(w)))


def design_nfft(taps: int) -> int:
    """The FFT size ``design_fir`` works on for a filter of ``taps`` taps."""
    return int(2 ** np.ceil(np.log2(max(16 * int(taps), 65536))))


def exact_response_on_design_grid(h: np.ndarray, sr_in: int, sr_out: int, taps: int) -> tuple[np.ndarray, np.ndarray]:
    """``h``'s complex response (at ``sr_in``) on exactly the bins a ``taps``-tap design at ``sr_out`` uses.

    Evaluated directly (chirp-z), not interpolated, so narrow body resonances keep
    their exact height and width through a rate change. Above ``sr_in``'s Nyquist
    the response at the band edge is held.
    """
    f = np.fft.rfftfreq(design_nfft(taps), 1.0 / sr_out)
    edge = 0.999 * sr_in / 2
    m = int(np.count_nonzero(f <= edge))
    resp = np.empty(len(f), dtype=np.complex128)
    h = np.asarray(h, dtype=np.float64)
    n_in, rem = divmod(design_nfft(taps) * int(sr_in), int(sr_out))
    if rem == 0 and n_in >= len(h):  # whole-number grid (e.g. 48 <-> 96 kHz): a plain FFT is exact
        resp[:m] = np.fft.rfft(h, n_in)[:m]
    else:
        resp[:m] = signal.zoom_fft(h, [0.0, float(f[m - 1])], m=m, fs=sr_in, endpoint=True) if m > 1 else np.sum(h)
    if m < len(f):
        resp[m:] = signal.freqz(h, worN=[edge], fs=sr_in)[1][0]
    return f, resp


def reshape_fir(h: np.ndarray, sr_in: int, sr_out: int, phase: str = "minimum",
                latency_samples: float = 0.0, adjust_db=None, strength: float = 1.0) -> tuple[np.ndarray, float]:
    """Redesign a filter, optionally at a new rate and with a magnitude adjustment.

    ``strength`` scales the filter's shape in dB about its overall level (0 is
    flat at that level, 1 unchanged). ``adjust_db`` is a callable mapping
    frequency in Hz to a gain change in dB (zero-phase); it is added to the filter's magnitude before a fresh FIR of the
    same duration and phase mode is designed. With no rate change and no
    adjustment the taps are returned unchanged.
    """
    if sr_in == sr_out and adjust_db is None and strength == 1.0:
        return h.copy(), float(latency_samples)
    ratio = sr_out / sr_in
    taps = int(round(len(h) * ratio))
    f_new, resp = exact_response_on_design_grid(h, sr_in, sr_out, taps)
    f_eval = np.minimum(f_new, 0.999 * sr_in / 2)
    mag_db = 20 * np.log10(np.abs(resp) + 1e-12)
    if strength != 1.0:  # scale the correction's shape in dB about its overall level
        ref = correction_reference_db(f_new, mag_db)
        mag_db = ref + strength * (mag_db - ref)
    if adjust_db is not None:
        mag_db = mag_db + np.asarray(adjust_db(f_new), dtype=np.float64)
    ph = np.unwrap(np.angle(resp * np.exp(2j * np.pi * f_eval * latency_samples / sr_in)))
    target = DesignResponse(f_new, mag_db, ph, np.ones_like(f_new), 0.0, "redesigned", int(sr_out))
    pre = int(round(latency_samples * ratio))
    r = design_fir(target, FirSettings(taps=taps, phase=phase, pre_delay=pre if phase == "measured" else 64,
                                       fade_fraction=0.05))
    return r.h, r.latency_samples

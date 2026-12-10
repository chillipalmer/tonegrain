"""Objective comparison metrics.

Primary success metric
----------------------
``lsd_db``: frame-wise log-spectral distance between a candidate signal and
the held-out microphone recording, after loudness matching. Each frame's
spectrum is summarised in 1/6-octave bands from 50 Hz to 16 kHz (finer than
the 1/3-octave EQ baseline so the metric can see resonances, coarse enough to
ignore noise between harmonics). Only active frames (within 50 dB of the
loudest frame) count, and only bands where the microphone has long-term content
(within 30 dB of its strongest band, ``BAND_RANGE_DB``), so a small instrument is not scored on
the noise floor below its range. Lower is better.

The model "passes" a held-out take when its LSD beats the fitted graphic EQ
by at least the configured margin and also beats the raw pickup. The default
margin (0.5 dB) is an initial hypothesis to be calibrated against blind
listening results, not an established perceptual threshold.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .align import apply_alignment, estimate_alignment

BAND_FMIN, BAND_FMAX, BANDS_PER_OCTAVE = 50.0, 16000.0, 6


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def playing_samples(gate: np.ndarray, sample_rate: int, range_db: float = 40.0) -> np.ndarray:
    """Boolean per-sample mask of 100 ms blocks where ``gate`` (the pickup) is playing."""
    fr = max(int(0.1 * sample_rate), 1)
    nb = int(np.ceil(len(gate) / fr))
    padded = np.zeros(nb * fr)
    padded[: len(gate)] = gate
    lv = 10 * np.log10(np.mean(padded.reshape(nb, fr) ** 2, axis=1) + 1e-30)
    return np.repeat(lv > np.percentile(lv, 90) - range_db, fr)[: len(gate)]


def level_match(x: np.ndarray, ref: np.ndarray, sample_rate: int = 48000,
                gate: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Scale ``x`` to the RMS of ``ref`` (both DC-blocked above 20 Hz). Returns (x, gain_db).

    With ``gate`` (the pickup), only playing passages count, so noise in pauses doesn't skew the match."""
    sos = signal.butter(2, 20.0, "highpass", fs=sample_rate, output="sos")
    a, b = signal.sosfilt(sos, x), signal.sosfilt(sos, ref)
    if gate is not None:
        n = min(len(a), len(b), len(gate))
        mask = playing_samples(gate[:n], sample_rate)
        a, b = a[:n][mask], b[:n][mask]
    g = rms(b) / (rms(a) + 1e-30)
    return x * g, float(20 * np.log10(g + 1e-30))


def _band_matrix(nfft: int, sample_rate: int) -> np.ndarray:
    f = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    fmax = min(BAND_FMAX, 0.45 * sample_rate)
    n_bands = int(np.floor(np.log2(fmax / BAND_FMIN) * BANDS_PER_OCTAVE))
    edges = BAND_FMIN * 2.0 ** (np.arange(n_bands + 1) / BANDS_PER_OCTAVE)
    m = np.zeros((n_bands, len(f)))
    for i in range(n_bands):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if not sel.any():  # very narrow low band: take the nearest bin
            sel = np.abs(f - np.sqrt(edges[i] * edges[i + 1])) == np.min(np.abs(f - np.sqrt(edges[i] * edges[i + 1])))
        m[i, sel] = 1.0 / sel.sum()
    return m


def banded_stft_db(x: np.ndarray, sample_rate: int, nfft: int = 8192, hop: int = 2048) -> np.ndarray:
    _, _, z = signal.stft(x, sample_rate, window="hann", nperseg=nfft, noverlap=nfft - hop,
                          boundary=None, padded=False)
    p = np.abs(z) ** 2
    return 10 * np.log10(_band_matrix(nfft, sample_rate) @ p + 1e-20)  # (bands, frames)


#: Bands whose long-term level in the reference is further than this below its strongest band
#: carry little instrument content (e.g. room rumble below a small instrument's range) and are
#: not scored. 30 dB is an initial hypothesis; with 50 dB, near-silent bands under a
#: high-tuned instrument's range dominated the score on the first real captures.
BAND_RANGE_DB = 30.0


def content_bands(r_db: np.ndarray, range_db: float = BAND_RANGE_DB) -> np.ndarray:
    """Mask of bands where the reference has meaningful long-term content."""
    lt = 10 * np.log10(np.mean(10 ** (r_db / 10), axis=1) + 1e-30)
    return lt > lt.max() - range_db


def playing_frames(gate: np.ndarray, sample_rate: int, n_frames: int, range_db: float = 40.0) -> np.ndarray:
    """Frames (same STFT grid as banded_stft_db) where the pickup is actually playing."""
    g = banded_stft_db(gate, sample_rate)
    lv = 10 * np.log10(np.mean(10 ** (g / 10), axis=0) + 1e-30)[:n_frames]
    return lv > np.percentile(lv, 90) - range_db


def log_spectral_distance(est: np.ndarray, ref: np.ndarray, sample_rate: int,
                          active_range_db: float = 50.0, band_range_db: float = BAND_RANGE_DB,
                          gate: np.ndarray | None = None) -> float:
    """Frame-wise LSD. ``gate`` (the pickup) restricts scoring to frames where it is playing,
    so microphone-only noise (bumps, rustle, room noise between pieces) is not scored."""
    n = min(len(est), len(ref))
    e, r = banded_stft_db(est[:n], sample_rate), banded_stft_db(ref[:n], sample_rate)
    if gate is not None:  # drop non-playing frames first, so their noise can't decide which bands count
        keep = playing_frames(gate[:n], sample_rate, r.shape[1])
        e, r = e[:, keep], r[:, keep]
    bands = content_bands(r, band_range_db)
    e, r = e[bands], r[bands]
    frame_level = 10 * np.log10(np.mean(10 ** (r / 10), axis=0) + 1e-30)
    active = frame_level > frame_level.max() - active_range_db
    if not active.any():
        return float("nan")
    d = np.sqrt(np.mean((e[:, active] - r[:, active]) ** 2, axis=0))
    return float(np.mean(d))


def long_term_spectral_error(est: np.ndarray, ref: np.ndarray, sample_rate: int,
                             band_range_db: float = BAND_RANGE_DB, gate: np.ndarray | None = None) -> float:
    """RMS dB difference of long-term average spectra in 1/6-octave bands (playing frames only if gated)."""
    n = min(len(est), len(ref))
    e = banded_stft_db(est[:n], sample_rate)
    r = banded_stft_db(ref[:n], sample_rate)
    if gate is not None:
        keep = playing_frames(gate[:n], sample_rate, r.shape[1])
        e, r = e[:, keep], r[:, keep]
    bands = content_bands(r, band_range_db)
    le = 10 * np.log10(np.mean(10 ** (e[bands] / 10), axis=1))
    lr = 10 * np.log10(np.mean(10 ** (r[bands] / 10), axis=1))
    return float(np.sqrt(np.mean((le - lr) ** 2)))


def band_centres(sample_rate: int, nfft: int = 8192) -> np.ndarray:
    """Centre frequencies of the 1/6-octave scoring bands (same grid as banded_stft_db)."""
    fmax = min(BAND_FMAX, 0.45 * sample_rate)
    n_bands = int(np.floor(np.log2(fmax / BAND_FMIN) * BANDS_PER_OCTAVE))
    return BAND_FMIN * 2.0 ** ((np.arange(n_bands) + 0.5) / BANDS_PER_OCTAVE)


def band_errors(est: np.ndarray, ref: np.ndarray, sample_rate: int, band_range_db: float = BAND_RANGE_DB,
                gate: np.ndarray | None = None, threshold_db: float = 2.0, limit: int = 5) -> list[dict]:
    """Largest long-term level errors (est minus ref) in content bands, worst first.

    A single band that is a few dB off barely moves LSD, but is clearly audible
    as a resonance or a hole, so these are reported separately."""
    n = min(len(est), len(ref))
    e = banded_stft_db(est[:n], sample_rate)
    r = banded_stft_db(ref[:n], sample_rate)
    if gate is not None:
        keep = playing_frames(gate[:n], sample_rate, r.shape[1])
        e, r = e[:, keep], r[:, keep]
    bands = content_bands(r, band_range_db)
    le = 10 * np.log10(np.mean(10 ** (e / 10), axis=1) + 1e-30)
    lr = 10 * np.log10(np.mean(10 ** (r / 10), axis=1) + 1e-30)
    diff = le - lr
    diff = diff - np.median(diff[bands])
    centres = band_centres(sample_rate)[: len(diff)]
    idx = [i for i in np.argsort(-np.abs(diff)) if bands[i] and abs(diff[i]) >= threshold_db][:limit]
    return [{"hz": round(float(centres[i]), 1), "error_db": round(float(diff[i]), 2)} for i in idx]


def aligned_snr_db(est: np.ndarray, ref: np.ndarray, sample_rate: int) -> float:
    """Waveform match after bulk-delay/polarity alignment and least-squares gain (higher is better)."""
    n = min(len(est), len(ref))
    al = estimate_alignment(est[:n], ref[:n], sample_rate)
    r = apply_alignment(ref[:n], al)
    g = float(np.dot(est[:n], r) / (np.dot(est[:n], est[:n]) + 1e-30))
    err = r - g * est[:n]
    return float(10 * np.log10(np.sum(r**2) / (np.sum(err**2) + 1e-30)))


def onset_envelope(x: np.ndarray, sample_rate: int, nfft: int = 1024, hop: int = 256) -> np.ndarray:
    _, _, z = signal.stft(x, sample_rate, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    logp = np.log10(_band_matrix(nfft, sample_rate) @ (np.abs(z) ** 2) + 1e-12)
    return np.sum(np.maximum(np.diff(logp, axis=1), 0.0), axis=0)


def transient_correlation(est: np.ndarray, ref: np.ndarray, sample_rate: int) -> float:
    """Correlation of spectral-flux onset envelopes (1.0 = identical attack structure)."""
    n = min(len(est), len(ref))
    a, b = onset_envelope(est[:n], sample_rate), onset_envelope(ref[:n], sample_rate)
    a, b = a - a.mean(), b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def filter_stats(h: np.ndarray, sample_rate: int) -> dict:
    """Peak gain and white-noise gain of a filter (relative to unity)."""
    w, resp = signal.freqz(h, worN=16384, fs=sample_rate)
    return {
        "peak_gain_db": float(20 * np.log10(np.max(np.abs(resp)) + 1e-30)),
        "peak_gain_hz": float(w[int(np.argmax(np.abs(resp)))]),
        "noise_gain_db": float(10 * np.log10(np.sum(h**2) + 1e-30)),
    }


def compare(candidate: np.ndarray, mic: np.ndarray, sample_rate: int,
            band_range_db: float = BAND_RANGE_DB, gate: np.ndarray | None = None) -> dict:
    """All metrics for one loudness-matched candidate against the microphone."""
    c, trim = level_match(candidate, mic, sample_rate, gate)
    return {
        "lsd_db": round(log_spectral_distance(c, mic, sample_rate, band_range_db=band_range_db, gate=gate), 3),
        "ltas_error_db": round(long_term_spectral_error(c, mic, sample_rate, band_range_db, gate), 3),
        "aligned_snr_db": round(aligned_snr_db(c, mic, sample_rate), 3),
        "transient_corr": round(transient_correlation(c, mic, sample_rate), 4),
        "level_match_db": round(trim, 3),
        "band_errors": band_errors(c, mic, sample_rate, band_range_db, gate),
    }

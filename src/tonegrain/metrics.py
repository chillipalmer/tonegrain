"""Objective comparison metrics.

Primary success metric
----------------------
``lsd_db``: frame-wise log-spectral distance between a candidate signal and
the held-out microphone recording, after loudness matching. Each frame's
spectrum is summarised in 1/6-octave bands from 50 Hz to 16 kHz (``fmin`` moves
the bottom lower for instruments that reach below a guitar; finer than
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


def _band_matrix(nfft: int, sample_rate: int, fmin: float = BAND_FMIN) -> np.ndarray:
    f = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    fmax = min(BAND_FMAX, 0.45 * sample_rate)
    n_bands = int(np.floor(np.log2(fmax / fmin) * BANDS_PER_OCTAVE))
    edges = fmin * 2.0 ** (np.arange(n_bands + 1) / BANDS_PER_OCTAVE)
    m = np.zeros((n_bands, len(f)))
    for i in range(n_bands):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if not sel.any():  # very narrow low band: take the nearest bin
            sel = np.abs(f - np.sqrt(edges[i] * edges[i + 1])) == np.min(np.abs(f - np.sqrt(edges[i] * edges[i + 1])))
        m[i, sel] = 1.0 / sel.sum()
    return m


def banded_stft_db(x: np.ndarray, sample_rate: int, nfft: int = 8192, hop: int = 2048,
                   fmin: float = BAND_FMIN) -> np.ndarray:
    _, _, z = signal.stft(x, sample_rate, window="hann", nperseg=nfft, noverlap=nfft - hop,
                          boundary=None, padded=False)
    p = np.abs(z) ** 2
    return 10 * np.log10(_band_matrix(nfft, sample_rate, fmin) @ p + 1e-20)  # (bands, frames)


#: Bands whose long-term level in the reference is further than this below its strongest band
#: carry little instrument content (e.g. room rumble below a small instrument's range) and are
#: not scored. 30 dB is an initial hypothesis; with 50 dB, near-silent bands under a
#: high-tuned instrument's range dominated the score on the first real captures.
BAND_RANGE_DB = 30.0


def content_bands(r_db: np.ndarray, range_db: float = BAND_RANGE_DB) -> np.ndarray:
    """Mask of bands where the reference has meaningful long-term content."""
    lt = 10 * np.log10(np.mean(10 ** (r_db / 10), axis=1) + 1e-30)
    return lt > lt.max() - range_db


def playing_frames(gate: np.ndarray, sample_rate: int, n_frames: int, range_db: float = 40.0,
                   fmin: float = BAND_FMIN) -> np.ndarray:
    """Frames (same STFT grid as banded_stft_db) where the pickup is actually playing."""
    g = banded_stft_db(gate, sample_rate, fmin=fmin)
    lv = 10 * np.log10(np.mean(10 ** (g / 10), axis=0) + 1e-30)[:n_frames]
    return lv > np.percentile(lv, 90) - range_db


def log_spectral_distance(est: np.ndarray, ref: np.ndarray, sample_rate: int,
                          active_range_db: float = 50.0, band_range_db: float = BAND_RANGE_DB,
                          gate: np.ndarray | None = None, fmin: float = BAND_FMIN) -> float:
    """Frame-wise LSD. ``gate`` (the pickup) restricts scoring to frames where it is playing,
    so microphone-only noise (bumps, rustle, room noise between pieces) is not scored."""
    n = min(len(est), len(ref))
    e, r = banded_stft_db(est[:n], sample_rate, fmin=fmin), banded_stft_db(ref[:n], sample_rate, fmin=fmin)
    if gate is not None:  # drop non-playing frames first, so their noise can't decide which bands count
        keep = playing_frames(gate[:n], sample_rate, r.shape[1], fmin=fmin)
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
                             band_range_db: float = BAND_RANGE_DB, gate: np.ndarray | None = None,
                             fmin: float = BAND_FMIN) -> float:
    """RMS dB difference of long-term average spectra in 1/6-octave bands (playing frames only if gated)."""
    n = min(len(est), len(ref))
    e = banded_stft_db(est[:n], sample_rate, fmin=fmin)
    r = banded_stft_db(ref[:n], sample_rate, fmin=fmin)
    if gate is not None:
        keep = playing_frames(gate[:n], sample_rate, r.shape[1], fmin=fmin)
        e, r = e[:, keep], r[:, keep]
    bands = content_bands(r, band_range_db)
    le = 10 * np.log10(np.mean(10 ** (e[bands] / 10), axis=1))
    lr = 10 * np.log10(np.mean(10 ** (r[bands] / 10), axis=1))
    return float(np.sqrt(np.mean((le - lr) ** 2)))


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
            band_range_db: float = BAND_RANGE_DB, gate: np.ndarray | None = None,
            fmin: float = BAND_FMIN) -> dict:
    """All metrics for one loudness-matched candidate against the microphone.

    ``fmin`` is the bottom of the scored bands; lower it for instruments that reach below a guitar."""
    c, trim = level_match(candidate, mic, sample_rate, gate)
    return {
        "lsd_db": round(log_spectral_distance(c, mic, sample_rate, band_range_db=band_range_db, gate=gate,
                                               fmin=fmin), 3),
        "ltas_error_db": round(long_term_spectral_error(c, mic, sample_rate, band_range_db, gate, fmin), 3),
        "aligned_snr_db": round(aligned_snr_db(c, mic, sample_rate), 3),
        "transient_corr": round(transient_correlation(c, mic, sample_rate), 4),
        "level_match_db": round(trim, 3),
    }


def band_centres(sample_rate: int, nfft: int = 8192, fmin: float = BAND_FMIN) -> np.ndarray:
    """Centre frequencies of the bands ``banded_stft_db`` returns."""
    fmax = min(BAND_FMAX, 0.45 * sample_rate)
    n_bands = int(np.floor(np.log2(fmax / fmin) * BANDS_PER_OCTAVE))
    return fmin * 2.0 ** ((np.arange(n_bands) + 0.5) / BANDS_PER_OCTAVE)


def long_term_spectra(candidates: dict[str, np.ndarray], mic: np.ndarray, sample_rate: int,
                      gate: np.ndarray, fmin: float = BAND_FMIN, band_range_db: float = BAND_RANGE_DB) -> dict:
    """Average spectra of each candidate and the mic, as the score sees them, for a graph.

    Each candidate is loudness-matched to the mic first and only playing frames
    count (as in ``compare``), in the same 1/6-octave bands. Levels are in dB
    relative to the mic's strongest band; ``scored`` marks the bands the score uses.
    """
    n = min(len(mic), len(gate), *(len(v) for v in candidates.values()))
    r = banded_stft_db(mic[:n], sample_rate, fmin=fmin)
    keep = playing_frames(gate[:n], sample_rate, r.shape[1], fmin=fmin)

    def ltas(db: np.ndarray) -> np.ndarray:
        return 10 * np.log10(np.mean(10 ** (db[:, keep] / 10), axis=1) + 1e-30)

    ref = ltas(r)
    top = float(ref.max())
    out = {"hz": [round(float(f), 1) for f in band_centres(sample_rate, fmin=fmin)],
           "scored": [bool(b) for b in content_bands(r[:, keep], band_range_db)],
           "curves": {"mic": [round(float(v - top), 2) for v in ref]}}
    for name, x in candidates.items():
        c, _ = level_match(x[:n], mic[:n], sample_rate, gate[:n])
        out["curves"][name] = [round(float(v - top), 2) for v in ltas(banded_stft_db(c, sample_rate, fmin=fmin))]
    return out

"""Magnitude-only EQ baseline: a fitted 31-band, 1/3-octave graphic EQ.

This is the "a well-tuned EQ" the model has to beat. Gains are fitted from
the long-term spectra of the same training takes (ratio of microphone to
pickup band energy), limited to +/-15 dB as on a typical graphic EQ, and
realised as a minimum-phase FIR whose response interpolates smoothly between
band centres. It knows nothing about coherence, fine resonances or phase.
"""

from __future__ import annotations

import numpy as np

from .estimate import DesignResponse, SpectralAccumulator
from .fir import FirResult, FirSettings, design_fir

ISO_CENTRES_HZ = tuple(float(1000.0 * 2.0 ** (k / 3.0)) for k in range(-16, 15))  # 25 Hz .. 20 kHz
GRAPHIC_EQ_RANGE_DB = 15.0


def fit_graphic_eq(acc: SpectralAccumulator) -> tuple[list[float], list[float]]:
    freqs, sxx, syy, _ = acc.spectra()
    nyq = acc.sample_rate / 2
    centres, gains = [], []
    for c in ISO_CENTRES_HZ:
        if c * 2 ** (1 / 6) > nyq:
            break
        band = (freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6))
        if not band.any():
            continue
        g = 10 * np.log10((np.sum(syy[band]) + 1e-30) / (np.sum(sxx[band]) + 1e-30))
        centres.append(c)
        gains.append(float(g))
    gains_arr = np.array(gains)
    ref = float(np.median(gains_arr))  # overall level is a trim, not an EQ band
    gains_arr = ref + np.clip(gains_arr - ref, -GRAPHIC_EQ_RANGE_DB, GRAPHIC_EQ_RANGE_DB)
    return centres, [float(g) for g in gains_arr]


def graphic_eq_response(centres: list[float], gains_db: list[float], sample_rate: int,
                        nbins: int = 8193) -> DesignResponse:
    freqs = np.linspace(0, sample_rate / 2, nbins)
    lf = np.log2(np.maximum(freqs, 1.0))
    mag_db = np.interp(lf, np.log2(centres), gains_db)  # holds edge values outside
    return DesignResponse(freqs, mag_db, np.zeros_like(freqs), np.ones_like(freqs),
                          float(np.median(gains_db)), "baseline_eq", int(sample_rate))


def design_graphic_eq(acc: SpectralAccumulator, taps: int) -> tuple[FirResult, list[float], list[float]]:
    centres, gains = fit_graphic_eq(acc)
    resp = graphic_eq_response(centres, gains, acc.sample_rate)
    return design_fir(resp, FirSettings(taps=taps, phase="minimum")), centres, gains

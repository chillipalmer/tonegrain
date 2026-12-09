"""Time alignment between pickup and microphone signals.

The microphone normally lags the pickup by the acoustic propagation time
(about 2.9 ms per metre). That bulk delay is not part of the tone we want to
model, so it is estimated (to a fraction of a sample), recorded in the profile
metadata, and removed before the transfer function is estimated. Whatever
phase response remains after bulk-delay removal is treated as meaningful.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal


@dataclass
class Alignment:
    delay_samples: float  # positive: microphone lags the pickup
    polarity: int  # +1 or -1, applied to the microphone
    peak_strength: float  # normalised GCC peak height, 0..1 (confidence indicator)
    sample_rate: int

    @property
    def delay_ms(self) -> float:
        return 1000.0 * self.delay_samples / self.sample_rate

    def to_dict(self) -> dict:
        d = asdict(self)
        d["delay_ms"] = self.delay_ms
        return d


def _gcc(x: np.ndarray, y: np.ndarray, nperseg: int, weighting: str) -> tuple[np.ndarray, np.ndarray]:
    """Welch-averaged generalised cross-correlation spectrum (rfft bins)."""
    _, sxy = signal.csd(x, y, nperseg=nperseg, window="hann", detrend=False, return_onesided=True)
    if weighting == "phat":
        w = sxy / (np.abs(sxy) + 1e-12 * np.max(np.abs(sxy)) + 1e-300)
    elif weighting == "none":
        _, sxx = signal.welch(x, nperseg=nperseg, window="hann", detrend=False)
        _, syy = signal.welch(y, nperseg=nperseg, window="hann", detrend=False)
        w = sxy / np.sqrt(np.mean(sxx) * np.mean(syy) + 1e-300)
    else:
        raise ValueError(f"unknown weighting {weighting!r}")
    freqs = np.arange(len(w)) / nperseg  # cycles/sample
    return freqs, w


def estimate_alignment(
    pickup: np.ndarray,
    mic: np.ndarray,
    sample_rate: int,
    max_delay_ms: float = 30.0,
    weighting: str = "phat",
    nperseg: int = 16384,
    gate_silence: bool = True,
) -> Alignment:
    """Estimate fractional bulk delay and polarity of ``mic`` relative to ``pickup``.

    Uses Welch-averaged GCC (PHAT weighting by default, which sharpens the
    peak for strongly resonant paths), an integer peak search limited to
    +/- ``max_delay_ms``, then sub-sample refinement by evaluating the
    band-limited correlation on a fine grid around the peak.
    """
    n = min(len(pickup), len(mic))
    nperseg = int(min(nperseg, 2 ** int(np.floor(np.log2(max(n, 256))))))
    x, y = pickup[:n], mic[:n]
    if gate_silence:
        # mute both channels where the pickup is not playing, so microphone-only noise
        # (stand bumps, rustle, room noise in pauses) can't pull the correlation peak
        from .metrics import playing_samples

        mask = playing_samples(x, sample_rate).astype(float)
        if 0 < mask.mean() < 1:
            ramp = max(int(0.01 * sample_rate), 1)
            mask = np.convolve(mask, np.ones(ramp) / ramp, mode="same")
            x, y = x * mask, y * mask
    freqs, w = _gcc(x, y, nperseg, weighting)
    # band-limit: ignore DC and the top 10% of the band where anti-alias filters live
    band = (freqs > 20.0 / sample_rate) & (freqs < 0.45)
    w = np.where(band, w, 0.0)

    r = np.fft.irfft(w, nperseg)
    max_lag = int(min(np.ceil(max_delay_ms * 1e-3 * sample_rate), nperseg // 2 - 2))
    lags = np.concatenate((np.arange(0, max_lag + 1), np.arange(-max_lag, 0)))
    vals = np.concatenate((r[: max_lag + 1], r[-max_lag:]))
    i = int(np.argmax(np.abs(vals)))
    d0 = float(lags[i])

    # sub-sample refinement: evaluate R(tau) = Re sum_k W_k e^{j 2 pi f_k tau}
    k_weights = np.where((np.arange(len(w)) == 0) | (np.arange(len(w)) == len(w) - 1), 1.0, 2.0)

    def corr(tau: np.ndarray) -> np.ndarray:
        ph = np.exp(2j * np.pi * np.outer(tau, freqs))
        return (ph @ (w * k_weights)).real / nperseg

    grid = d0 + np.linspace(-1.0, 1.0, 201)
    for _ in range(2):
        cv = corr(grid)
        j = int(np.argmax(np.abs(cv)))
        centre, step = grid[j], grid[1] - grid[0]
        grid = centre + np.linspace(-step, step, 101)
    cv = corr(grid)
    j = int(np.argmax(np.abs(cv)))
    delay = float(grid[j])
    peak = float(cv[j])
    norm = float(np.sum(np.abs(w) * k_weights) / nperseg) or 1.0
    return Alignment(delay, 1 if peak >= 0 else -1, min(abs(peak) / norm, 1.0), int(sample_rate))


def fractional_shift(x: np.ndarray, shift_samples: float) -> np.ndarray:
    """Delay ``x`` by ``shift_samples`` (negative advances), band-limited, same length.

    Implemented as a linear phase in the frequency domain with zero padding,
    so no wrap-around reaches the output.
    """
    n = len(x)
    pad = int(np.ceil(abs(shift_samples))) + 64
    nfft = int(2 ** np.ceil(np.log2(n + 2 * pad)))
    buf = np.zeros(nfft)
    buf[pad : pad + n] = x
    spec = np.fft.rfft(buf)
    k = np.arange(len(spec))
    spec *= np.exp(-2j * np.pi * k * shift_samples / nfft)
    if nfft % 2 == 0:  # Nyquist bin must stay real for a real-valued shift
        spec[-1] = spec[-1].real * np.cos(np.pi * shift_samples)
    return np.fft.irfft(spec, nfft)[pad : pad + n]


def apply_alignment(mic: np.ndarray, alignment: Alignment) -> np.ndarray:
    """Remove the bulk delay and polarity inversion from the microphone signal."""
    return alignment.polarity * fractional_shift(mic, -alignment.delay_samples)

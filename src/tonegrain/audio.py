"""Audio I/O, resampling and capture-quality checks.

All internal processing uses float64 mono arrays in the range [-1, 1].
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

CLIP_THRESHOLD = 0.999

#: Project standard: 48 kHz, 24-bit PCM for captures and rendered audio.
STANDARD_RATE = 48000
STANDARD_SUBTYPE = "PCM_24"
#: Peak ceiling applied (as a clean gain change, never a clipper) before fixed-point output.
OUTPUT_CEILING_DBFS = -0.3


@dataclass
class Signal:
    """A mono signal with its sample rate and provenance."""

    data: np.ndarray
    sample_rate: int
    source: str = ""
    channel: int = 0
    sha256: str = ""

    @property
    def duration_s(self) -> float:
        return len(self.data) / self.sample_rate


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_format(path: str | Path) -> tuple[int, str]:
    info = sf.info(str(path))
    return int(info.samplerate), str(info.subtype)


def format_warnings(path: str | Path) -> list[str]:
    """Warn when a file is not at the project standard (48 kHz, 24-bit or float)."""
    sr, subtype = describe_format(path)
    out = []
    if sr != STANDARD_RATE:
        out.append(f"{path}: {sr} Hz, project standard is {STANDARD_RATE} Hz")
    if subtype not in ("PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
        out.append(f"{path}: {subtype} audio, project standard is 24-bit PCM (or float)")
    return out


def read_channel(path: str | Path, channel: int = 0) -> Signal:
    """Read one channel of an audio file (WAV, FLAC, AIFF and other formats the audio I/O library reads) as float64."""
    data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if channel >= data.shape[1]:
        raise ValueError(f"{path}: has {data.shape[1]} channel(s), channel {channel} requested")
    return Signal(data[:, channel].copy(), int(sr), str(path), channel, file_sha256(path))


_PCM_BITS = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def tpdf_dither(x: np.ndarray, bits: int, seed: int = 0) -> np.ndarray:
    """Add triangular-PDF dither of +/-1 LSB before fixed-point quantisation."""
    lsb = 2.0 ** -(bits - 1)
    rng = np.random.default_rng(seed)
    return x + (rng.random(x.shape) - rng.random(x.shape)) * lsb


def write_wav(
    path: str | Path,
    data: np.ndarray,
    sample_rate: int,
    subtype: str = STANDARD_SUBTYPE,
    protect_peak: bool = True,
    dither: bool = True,
) -> float:
    """Write a WAV file without ever hard-clipping.

    For fixed-point subtypes the signal is (1) attenuated with a clean gain
    change if its peak exceeds ``OUTPUT_CEILING_DBFS`` and (2) TPDF-dithered.
    Returns the gain change applied in dB (0.0 if none). Float output is
    written as-is.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(data, dtype=np.float64)
    gain_db = 0.0
    if subtype in _PCM_BITS:
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        ceiling = 10 ** (OUTPUT_CEILING_DBFS / 20)
        if peak > ceiling:
            if not protect_peak:
                raise ValueError(f"{path}: peak {20*np.log10(peak):.2f} dBFS would clip in {subtype}")
            gain_db = float(20 * np.log10(ceiling / peak))
            x = x * (ceiling / peak)
        if dither and subtype != "PCM_32":
            x = tpdf_dither(x, _PCM_BITS[subtype])
        x = np.clip(x, -1.0, 1.0 - 2.0 ** -(_PCM_BITS[subtype] - 1))
    sf.write(str(path), x, int(sample_rate), subtype=subtype)
    return gain_db


#: Resampler stop-band attenuation. 180 dB is far below 24-bit (about 144 dB) and
#: still well above float64 round-off, so nothing it lets through is measurable.
RESAMPLE_STOP_DB = 180.0
#: Pass band, as a fraction of the lower Nyquist: flat to 21.8 kHz at 48 kHz, 20.1 kHz at 44.1 kHz.
RESAMPLE_PASS_FRACTION = 0.91


@lru_cache(maxsize=16)
def resampler_filter(up: int, down: int, sr_in: int) -> np.ndarray:
    """The linear-phase anti-aliasing / anti-imaging filter for an ``up``/``down`` conversion.

    A Kaiser-windowed sinc designed at the intermediate rate ``up * sr_in``: flat
    (ripple about 1e-8 dB) up to ``RESAMPLE_PASS_FRACTION`` of the lower Nyquist and
    at least ``RESAMPLE_STOP_DB`` down from the lower Nyquist itself, so nothing
    above the output's Nyquist can fold back (aliasing) and no images of the input survive.
    Its length follows from the Kaiser design formula (535 taps for 48 <-> 96 kHz).
    """
    sr_hi = up * sr_in
    lo_nyq = min(sr_in, sr_in * up / down) / 2
    f_pass, f_stop = RESAMPLE_PASS_FRACTION * lo_nyq, lo_nyq
    dw = 2 * np.pi * (f_stop - f_pass) / sr_hi
    n = int(np.ceil((RESAMPLE_STOP_DB - 7.95) / (2.285 * dw))) + 1
    n += (n + 1) % 2  # odd length: a whole-sample delay, which resample_poly removes exactly
    beta = 0.1102 * (RESAMPLE_STOP_DB - 8.7)
    # resample_poly applies the gain of `up` itself, so the prototype filter is unit-gain here
    return signal.firwin(n, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=sr_hi)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited polyphase resampling in float64. Never called implicitly.

    Linear phase (no phase change in the pass band), zero added delay, and
    measured flat to within 0.0001 dB up to 21.8 kHz with aliases and images
    more than 160 dB down (see docs/sample-rates.md).
    """
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float64)
    frac = Fraction(int(sr_out), int(sr_in))
    up, down = frac.numerator, frac.denominator
    return signal.resample_poly(np.asarray(x, dtype=np.float64), up, down,
                                window=resampler_filter(up, down, int(sr_in)))


def match_rates(a: Signal, b: Signal, target: int | None) -> tuple[Signal, Signal]:
    """Ensure both signals share a rate. Resamples only when ``target`` is given."""
    if target is None:
        if a.sample_rate != b.sample_rate:
            raise ValueError(
                f"sample-rate mismatch ({a.sample_rate} vs {b.sample_rate} Hz); "
                "pass --resample RATE to resample explicitly"
            )
        return a, b
    out = []
    for s in (a, b):
        out.append(Signal(resample(s.data, s.sample_rate, target), target, s.source, s.channel, s.sha256))
    return out[0], out[1]


# ---------------------------------------------------------------- quality checks


@dataclass
class QualityReport:
    peak_dbfs: float
    rms_dbfs: float
    noise_floor_dbfs: float
    clipped_samples: int
    dropouts: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _db(x: float, floor: float = -200.0) -> float:
    return float(max(20 * np.log10(max(x, 1e-12)), floor))


def quality_report(x: np.ndarray, sample_rate: int, label: str = "signal") -> QualityReport:
    """Check clipping, noise floor, dropouts and level for one channel."""
    x = np.asarray(x, dtype=np.float64)
    warnings: list[str] = []
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0

    clipped = int(np.sum(np.abs(x) >= CLIP_THRESHOLD))
    if clipped:
        warnings.append(f"{label}: {clipped} sample(s) at or near full scale (possible clipping)")

    frame = max(int(0.05 * sample_rate), 1)
    n_frames = len(x) // frame
    if n_frames >= 4:
        frames = x[: n_frames * frame].reshape(n_frames, frame)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        noise = float(np.percentile(frame_rms, 5))
    else:
        noise = rms
    noise_db = _db(noise)
    if rms > 0 and _db(rms) - noise_db < 30:
        warnings.append(
            f"{label}: only {(_db(rms) - noise_db):.1f} dB between average level and the quietest 5% "
            "of the take (record a few seconds of silence to check the true noise floor)"
        )

    # dropouts: runs of exact digital zero longer than 1 ms inside the signal
    min_run = max(int(0.001 * sample_rate), 2)
    nz = np.flatnonzero(x != 0.0)
    dropouts = 0
    if len(nz) > 1:
        inner = x[nz[0] : nz[-1] + 1] == 0.0
        if inner.any():
            edges = np.diff(np.concatenate(([0], inner.astype(np.int8), [0])))
            starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            dropouts = int(np.sum((ends - starts) >= min_run))
    if dropouts:
        warnings.append(f"{label}: {dropouts} dropout(s) (runs of digital silence > 1 ms)")
    if peak < 10 ** (-40 / 20):
        warnings.append(f"{label}: very low level (peak {_db(peak):.1f} dBFS)")

    return QualityReport(_db(peak), _db(rms), noise_db, clipped, dropouts, warnings)


def excitation_coverage(
    x: np.ndarray, sample_rate: int, fmin: float = 60.0, fmax: float = 12000.0, range_db: float = 50.0
) -> list[float]:
    """Return centre frequencies of 1/3-octave bands with weak excitation.

    A band is weak when its long-term level is more than ``range_db`` below the
    strongest band. Weak bands give unreliable transfer-function estimates.
    """
    f, pxx = signal.welch(x, sample_rate, nperseg=min(8192, len(x)))
    centres = 1000.0 * 2.0 ** (np.arange(-20, 14) / 3.0)
    centres = centres[(centres >= fmin) & (centres <= min(fmax, sample_rate / 2.2))]
    levels = []
    for c in centres:
        band = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        levels.append(10 * np.log10(np.mean(pxx[band]) + 1e-30) if band.any() else -300.0)
    levels = np.array(levels)
    if not len(levels):
        return []
    return [float(c) for c, lv in zip(centres, levels) if lv < levels.max() - range_db]

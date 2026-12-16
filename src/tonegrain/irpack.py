"""One-step "recording pair in, pedal-ready IRs out".

Used by the ``make-irs`` command and the desktop app. It trains studio and
stage profiles from one simultaneous pickup + microphone pair with the normal
training code, then writes impulse responses shaped for a hardware IR loader
with user IRs: WAV, 24-bit, 48 kHz, 200 ms (9600 samples) by default; 20 to 500 ms on request.

A pedal-length IR is a truncation of the full 16384-tap minimum-phase filter.
Minimum phase packs the energy at the start, so a 200 ms cut with a short
fade-out stays very close to the full filter; the error is measured and
reported for every export.

Both IRs are scaled by one common factor when needed so neither exceeds the
fixed-point ceiling. That keeps studio and stage level-matched when switched,
and the notes file says how much make-up gain restores the trained level.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .audio import OUTPUT_CEILING_DBFS, STANDARD_RATE, write_wav
from .fir import frequency_response_db
from .instrument import InstrumentSetup
from .pedals import SUBTYPES, bits_label
from .pedals import pedal as pedal_by_key
from .metrics import compare, long_term_spectra
from .pipeline import Take, TrainSettings, load_take, profile_at_rate, train
from .profile import SUFFIX
from .render import convolve
from .voicing import StageShaping, Voicing, apply_stage_shaping, suggest_notch_hz

PEDAL_RATE = STANDARD_RATE  # 48 kHz
PEDAL_TAPS = 9600  # 200 ms at 48 kHz, the default length
IR_LENGTHS_MS = (20, 40, 100, 200, 400, 500)  # lengths the app offers; shorter ones are also scored as cuts
# Latency of one common hardware IR loader at its 40/100/200 ms IR-length settings (its published figures).
# Loaders differ: this is a rough guide, extended past those points along the nearest segment.
_LOADER_LATENCY_POINTS = ((40, 2.2), (100, 3.5), (200, 4.8))


def ir_ms(taps: int, rate: int = PEDAL_RATE) -> float:
    return 1000.0 * taps / rate


def taps_for_ms(ms: float, rate: int = PEDAL_RATE) -> int:
    return int(round(ms * rate / 1000))


def loader_latency_ms(length_ms: float) -> float:
    """Rough latency of a typical hardware IR loader running an IR of ``length_ms``.

    The IR itself adds almost nothing (minimum phase: its energy arrives in well under
    0.1 ms). Loaders process longer IRs in bigger blocks, so their own delay grows
    with the IR length setting.
    """
    pts = _LOADER_LATENCY_POINTS
    if length_ms <= pts[1][0]:
        (a, la), (b, lb) = pts[0], pts[1]
    else:
        (a, la), (b, lb) = pts[-2], pts[-1]
    return round(max(1.0, la + (lb - la) * (length_ms - a) / (b - a)), 1)


def length_guide(length_ms: float) -> dict:
    """What the app says about an IR length: likely latency and what the length buys."""
    # measured on real takes (scores on another take, lower is closer to the mic): on a cavaquinho every
    # length from 20 to 500 ms scored within about 0.1 dB; on a steel-string guitar 100 ms cost about
    # 0.25 dB, 40 ms 0.6 to 1.0 dB, while 200 ms is within 0.03 dB of the full filter
    if length_ms < 40:
        what = ("Very short, lowest latency. Keeps the overall tone shape but drops the body's low resonances. "
                "Small, high-tuned instruments barely change; a guitar loses about 1 dB of closeness to the mic, "
                "and bigger instruments more.")
    elif length_ms < 100:
        what = ("Short, low latency. Small, high-tuned instruments barely change; a steel-string guitar loses "
                "0.6 to 1 dB of closeness to the mic, mostly in the low end and body ring.")
    elif length_ms < 200:
        what = "A good compromise: on a steel-string guitar about 0.25 dB less close to the mic than 200 ms."
    elif length_ms < 400:
        what = ("Full detail down to about 5 Hz: the whole body resonance of a guitar-sized instrument, within "
                "0.03 dB of the full filter. The recommended length.")
    else:
        what = ("Extra-long, more latency. Holds very narrow, slow-decaying low resonances, which only big bodies "
                "such as a double bass or cello have. On smaller instruments it sounds the same as 200 ms. "
                "Only if your loader takes IRs this long.")
    return {"ms": length_ms, "latency_ms": loader_latency_ms(length_ms),
            "detail_hz": round(1000.0 / length_ms, 1), "text": what}
TECHNIQUE_GAP_DB = 0.3  # a technique's own IR must beat the shared one by this much to be exported (initial guess)
MIN_TECHNIQUE_HELD_S = 4.0  # held-out playing a technique needs before it is scored on its own
MIN_TECHNIQUE_TRAIN_S = 10.0  # ...and training audio for its own IR
GUARD_S = 0.25  # training audio this close to a held-out slice is dropped, so no analysis frame straddles both

_PICKUP_WORDS = {"di", "pickup", "pu", "piezo", "pickups", "line", "ug", "undersaddle"}
_MIC_WORDS = {"mic", "microphone", "mics", "room", "condenser", "omni", "cardioid"}


# ---------------------------------------------------------------- pairing


def _tokens(path: str | Path, keep_case: bool = False) -> list[str]:
    stem = Path(path).stem if keep_case else Path(path).stem.lower()
    return [t for t in re.split(r"[^A-Za-z0-9]+", stem) if t]


def role_of(path: str | Path) -> str | None:
    """Guess whether a file is the pickup ("pickup") or the microphone ("mic") from its name."""
    toks = set(_tokens(path))
    is_p, is_m = bool(toks & _PICKUP_WORDS), bool(toks & _MIC_WORDS)
    if is_p and not is_m:
        return "pickup"
    if is_m and not is_p:
        return "mic"
    return None


def take_label(path: str | Path) -> str:
    """A short name for the take: the file name without the role word, e.g. "07"."""
    toks = [t for t in _tokens(path, keep_case=True) if t.lower() not in _PICKUP_WORDS | _MIC_WORDS]
    return " ".join(toks) or Path(path).stem


def take_name(path: str | Path) -> str:
    """The name to show for the take a recording belongs to.

    A take recorded in the app lives in ``<take>/recording/<take> - DI.wav``, so its
    folder name is its full name. ``take_label`` would drop role-like words such as
    "omni" or "mic" from it and can make two different takes read the same.
    """
    p = Path(path)
    if p.parent.name == "recording" and p.parent.parent.name:
        return p.parent.parent.name
    return take_label(p)


def pair_files(paths: list[str | Path]) -> tuple[Path, Path]:
    """Return (pickup, mic) from two dropped files, using their names.

    Raises ValueError when the names do not say which is which; the caller can
    then ask the user or let them swap.
    """
    if len(paths) != 2:
        raise ValueError(f"expected 2 files (pickup and mic), got {len(paths)}")
    a, b = (Path(p) for p in paths)
    roles = (role_of(a), role_of(b))
    if roles in (("pickup", "mic"), ("pickup", None), (None, "mic")):
        return a, b
    if roles in (("mic", "pickup"), ("mic", None), (None, "pickup")):
        return b, a
    raise ValueError("can't tell from the file names which file is the pickup and which is the mic")


# ---------------------------------------------------------------- truncation


def truncate_ir(h: np.ndarray, taps: int, sample_rate: int, fmin: float = 40.0) -> tuple[np.ndarray, dict]:
    """Shorten ``h`` to exactly ``taps`` samples with a half-Hann fade over the last eighth.

    A shorter filter is zero-padded. Returns the IR and its response error
    against the full filter (RMS and worst case, ``fmin`` to 16 kHz).
    """
    h = np.asarray(h, dtype=np.float64)
    if len(h) <= taps:
        out = np.zeros(taps)
        out[: len(h)] = h
        return out, {"rms_db": 0.0, "worst_db": 0.0, "worst_hz": None}
    fade = max(taps // 8, 1)
    out = h[:taps].copy()
    out[-fade:] *= np.hanning(2 * fade)[fade:]
    grid = np.geomspace(fmin, min(16000.0, 0.45 * sample_rate), 400)
    err = frequency_response_db(out, grid, sample_rate) - frequency_response_db(h, grid, sample_rate)
    i = int(np.argmax(np.abs(err)))
    return out, {"rms_db": round(float(np.sqrt(np.mean(err**2))), 3), "worst_db": round(float(err[i]), 2),
                 "worst_hz": round(float(grid[i]))}


# ---------------------------------------------------------------- headroom


def _allpass(h: np.ndarray, fc: float, sample_rate: int, q: float = 0.7) -> np.ndarray:
    from scipy import signal

    w = 2 * np.pi * fc / sample_rate
    a, c = np.sin(w) / (2 * q), np.cos(w)
    return signal.lfilter([1 - a, -2 * c, 1 + a], [1 + a, -2 * c, 1 - a], h)


def fit_peak(h: np.ndarray, sample_rate: int, ceiling: float,
             max_stages: int = 3) -> tuple[np.ndarray, float | None, int]:
    """Lower a level-matched IR's peak below ``ceiling`` without changing its magnitude response.

    A minimum-phase filter packs its energy into the first sample, which can
    land above full scale. A second-order all-pass high in the treble (unity
    gain at every frequency) spreads that first sample over a few more. One
    stage covers a small overshoot; a filter whose first sample is a few dB
    over (a broad treble lift) needs two or three in series. Each stage adds
    well under 0.1 ms of delay, almost all of it the same at every frequency,
    so the tone is unchanged. Returns the IR, the all-pass frequency and the
    number of stages used, or (h, None, 0) when it already fits or nothing helps.
    """
    if float(np.max(np.abs(h))) <= ceiling:
        return h, None, 0
    for stages in range(1, max_stages + 1):
        for frac in (1 / 3, 1 / 4, 1 / 5):  # 16, 12, 9.6 kHz at 48 kHz
            fc = frac * sample_rate
            y = h
            for _ in range(stages):
                y = _allpass(y, fc, sample_rate)
            if float(np.max(np.abs(y))) <= ceiling:
                return y, fc, stages
    return h, None, 0


# ---------------------------------------------------------------- main entry


@dataclass
class PedalIrOptions:
    name: str = ""
    instrument: str = ""
    microphone: str = ""
    taps: int = PEDAL_TAPS
    rate: int = PEDAL_RATE
    bits: int = 24  # 16, 24 or 32 (32-bit float)
    stage: bool = True
    low_cut_hz: float | None = None
    quack_cut_db: float | None = None
    quack_hz: float | None = None
    air_db: float | None = None
    air_hz: float | None = None
    strength: float = 1.0  # share of the learned correction, 0..1.5
    stage_notch: bool = False  # notch the body resonance in the stage IR
    stage_notch_hz: float | None = None  # None: use the suggested frequency
    stage_notch_db: float = 6.0
    stage_notch_q: float = 6.0
    stage_low_cut_hz: float | None = None
    keep_level: bool = True  # treble all-pass instead of scaling when the peak would clip
    check_holdout: bool = True  # score on a quarter held out in slices before training on everything
    holdout_fraction: float = 0.25
    min_holdout_s: float = 15.0
    check_take: tuple[str, str] | None = None  # (pickup, mic) of another take: score the written WAVs on it
    setup: InstrumentSetup = field(default_factory=InstrumentSetup)  # lowest note and playing styles
    pedal: str = "other"  # the IR pedal it is for (see pedals.py); sets nothing by itself, the app fills taps/rate

    def taps_at(self, rate: int) -> int:
        """The IR length in samples at ``rate`` (the take's rate, for scoring)."""
        return int(round(self.taps * rate / self.rate))

    def voicing(self) -> Voicing:
        return Voicing.from_args(self.quack_cut_db, self.quack_hz, self.air_db, self.air_hz, self.strength)

    def stage_shaping(self, notch_hz: float | None) -> StageShaping:
        return StageShaping(notch_hz if self.stage_notch else None, self.stage_notch_db, self.stage_notch_q,
                            self.stage_low_cut_hz)

    @property
    def score_fmin(self) -> float:
        return self.setup.limits.score_fmin_hz

    def train_settings(self) -> TrainSettings:
        s = TrainSettings()
        need = self.taps_at(STANDARD_RATE)  # the filter is trained at 48 kHz
        if need > s.fir.taps:  # an extra-long IR needs a filter at least as long to cut from
            s.fir.taps = int(2 ** np.ceil(np.log2(need)))
        lim = self.setup.limits
        s.estimate.fmin_hz = lim.fmin_hz
        s.estimate.reference_band_hz = (lim.fmin_hz, s.estimate.reference_band_hz[1])
        s.estimate.stage_band_hz = lim.stage_band_hz
        if self.low_cut_hz:
            s.estimate.lowcut_hz = float(self.low_cut_hz)
        return s


@dataclass
class PedalIrResult:
    out_dir: Path
    files: list[Path] = field(default_factory=list)
    makeup_gain_db: float = 0.0
    peak_fit_hz: dict = field(default_factory=dict)  # variant -> all-pass frequency, where one was used
    peak_fit_stages: dict = field(default_factory=dict)  # variant -> how many all-pass stages in series
    truncation: dict = field(default_factory=dict)
    check: dict | None = None
    cross_check: dict | None = None
    suggested_notch_hz: float | None = None
    headroom: dict | None = None
    stage_shaping: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    length: dict = field(default_factory=dict)  # IR length, likely loader latency and what the length buys
    technique_irs: list[str] = field(default_factory=list)  # techniques ("bowed", "plucked") given their own IR
    spectra: dict | None = None  # average spectra of pickup, simple EQ, IR and mic, for the results graph
    curves: dict | None = None  # the written IRs' and the simple EQ's responses, for the results graph


def _safe_name(s: str) -> str:
    s = re.sub(r"[^\w\- .#()]+", "", s).strip()
    return s or "profile"


def _interleave(n: int, sr: int, fraction: float, block_s: float = 2.0) -> np.ndarray:
    """Mask of held-out samples: one ``block_s`` block in every ``block_s / fraction``.

    Spreading the held-out audio through the take samples every kind of playing
    in the script, instead of only whatever happens to come last.
    """
    block = max(int(block_s * sr), 1)
    period = max(int(round(block / fraction)), block + 1)
    pos = np.arange(n) % period
    start = (period - block) // 2
    return (pos >= start) & (pos < start + block)


def _dilate(mask: np.ndarray, width: int) -> np.ndarray:
    """``mask`` grown by ``width`` samples on each side."""
    if width <= 0:
        return mask.copy()
    n = len(mask)
    c = np.concatenate([[0], np.cumsum(mask, dtype=np.int64)])
    i = np.arange(n)
    return (c[np.minimum(n, i + width + 1)] - c[np.maximum(0, i - width)]) > 0


def _as_written(h: np.ndarray, taps: int, sample_rate: int, keep_level: bool, fmin: float = 40.0,
                subtype: str = "PCM_24") -> np.ndarray:
    """``h`` exactly as ``make_pedal_irs`` writes it: peak fit, truncation, scaling and rounding to ``subtype``.

    The shared studio/stage scale is replaced by this filter's own; the scale
    does not change a level-matched score, only where the rounding falls.
    """
    import tempfile

    import soundfile as sf

    ceiling = 10 ** (OUTPUT_CEILING_DBFS / 20)
    if keep_level:
        h, _, _ = fit_peak(h, sample_rate, ceiling)
    h, _ = truncate_ir(h, taps, sample_rate, fmin)
    h = h * min(1.0, ceiling / float(np.max(np.abs(h))) * (1 - 1e-9))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ir.wav"
        write_wav(path, h, sample_rate, subtype, protect_peak=False, dither=False)
        return sf.read(str(path), dtype="float64")[0]


def _length_scores(ir: np.ndarray, x: np.ndarray, mic: np.ndarray, sel: np.ndarray, sr: int,
                   full_taps: int, fmin: float) -> list[dict]:
    """Score the written IR as a loader plays it at shorter length settings (its first N ms, cut off)."""
    out = []
    for ms in sorted((m for m in IR_LENGTHS_MS if m <= 100), reverse=True):
        taps = int(round(ms * sr / 1000))
        if taps >= full_taps:
            continue
        y = convolve(x, ir[:taps])[: len(x)]
        out.append({"ms": ms, "taps": taps,
                    "lsd_db": round(float(compare(y[sel], mic[sel], sr, gate=x[sel], fmin=fmin)["lsd_db"]), 2)})
    return out


def technique_masks(pickup_path: str | Path, n: int, sample_rate: int) -> dict[str, np.ndarray]:
    """Per playing technique ("plucked", "bowed"), a sample mask of the guided steps that used only it.

    Read from the take's ``take.json`` (written by the app). Empty unless the take has
    steps of at least two techniques, so single-technique instruments are unaffected.
    """
    tj = Path(pickup_path).parent / "take.json"
    if not tj.exists():
        return {}
    try:
        steps = json.loads(tj.read_text()).get("steps") or []
    except (OSError, ValueError):
        return {}
    masks: dict[str, np.ndarray] = {}
    t = 0.0
    for st in steps:
        end = t + float(st.get("seconds", 0.0))
        tech = st.get("technique") or ""
        if tech:
            m = masks.setdefault(tech, np.zeros(n, dtype=bool))
            m[int(t * sample_rate): min(n, int(end * sample_rate))] = True
        t = end
    return masks if len(masks) >= 2 else {}


def _technique_scores(x: np.ndarray, mic: np.ndarray, held: np.ndarray, trn: np.ndarray, ir: np.ndarray,
                      masks: dict[str, np.ndarray], take: Take, opts: PedalIrOptions,
                      log: Callable[[str], None]) -> dict:
    """The shared IR against an IR trained on one technique alone, both on that technique's held-out slices."""
    from .audio import Signal

    sr, n, fmin = take.pickup.sample_rate, len(x), opts.score_fmin
    y = convolve(x, ir)[:n]
    out = {}
    for tech, m in masks.items():
        h_t, tr_t = held & m, trn & m
        if np.count_nonzero(h_t) < MIN_TECHNIQUE_HELD_S * sr or np.count_nonzero(tr_t) < MIN_TECHNIQUE_TRAIN_S * sr:
            continue
        sub = Take(Signal(np.ascontiguousarray(x[tr_t]), sr, take.pickup.source, take.pickup.channel, take.pickup.sha256),
                   Signal(np.ascontiguousarray(mic[tr_t]), sr, take.mic.source, take.mic.channel, take.mic.sha256))
        prof = train([sub], opts.train_settings(), "check-" + tech, variants=("studio",), log=lambda _m: None)[0]
        h, _, _ = profile_at_rate(prof, sr, allow_resample=True, voicing=opts.voicing())
        own = _as_written(h, opts.taps_at(sr), sr, opts.keep_level, opts.setup.limits.fmin_hz,
                     SUBTYPES[opts.bits])
        xs, ms = x[h_t], mic[h_t]
        out[tech] = {"seconds": round(float(np.count_nonzero(h_t)) / sr, 1),
                     "raw_pickup": round(float(compare(xs, ms, sr, gate=xs, fmin=fmin)["lsd_db"]), 2),
                     "shared_ir": round(float(compare(y[h_t], ms, sr, gate=xs, fmin=fmin)["lsd_db"]), 2),
                     "own_ir": round(float(compare(convolve(x, own)[:n][h_t], ms, sr, gate=xs, fmin=fmin)["lsd_db"]), 2)}
        t = out[tech]
        log(f"{tech} passages ({t['seconds']:.0f} s held out): shared IR {t['shared_ir']:.2f} dB, "
            f"an IR trained on {tech} only {t['own_ir']:.2f} dB, raw pickup {t['raw_pickup']:.2f} dB")
    return out


def _holdout_check(take: Take, opts: PedalIrOptions, log: Callable[[str], None],
                   masks: dict[str, np.ndarray] | None = None) -> dict | None:
    """Score the IR on held-out slices of the take, as the exported WAV.

    Every learned parameter, alignment included, comes from the training part
    only; training audio within ``GUARD_S`` of a held-out slice is dropped.
    The score is for a model trained on about 70% of the take; the IRs that
    are written are then trained on all of it.
    """
    from .align import apply_alignment, estimate_alignment
    from .audio import Signal

    dur = min(take.pickup.duration_s, take.mic.duration_s)
    if dur * opts.holdout_fraction < opts.min_holdout_s:
        log(f"quality check skipped: the take is {dur:.0f} s; it needs at least "
            f"{opts.min_holdout_s / opts.holdout_fraction:.0f} s to hold some back")
        return None
    sr = take.pickup.sample_rate
    n = min(len(take.pickup.data), len(take.mic.data))
    x = take.pickup.data[:n]
    held = _interleave(n, sr, opts.holdout_fraction)
    trn = ~_dilate(held, int(GUARD_S * sr))
    al = estimate_alignment(x[trn], take.mic.data[:n][trn], sr)
    mic = apply_alignment(take.mic.data[:n], al)[:n]

    def sig(d: np.ndarray, like: Signal) -> Signal:
        return Signal(np.ascontiguousarray(d), sr, like.source, like.channel, like.sha256)

    tr = Take(sig(x[trn], take.pickup), sig(mic[trn], take.mic))
    log(f"quality check: training on {np.count_nonzero(trn) / sr:.0f} s and scoring the exported IR on "
        f"{np.count_nonzero(held) / sr:.0f} s held out in 2 s slices spread through the take")
    prof = train([tr], opts.train_settings(), "check", variants=("studio",), log=lambda _m: None)[0]
    h, b, _ = profile_at_rate(prof, sr, allow_resample=True, voicing=opts.voicing())
    ir = _as_written(h, opts.taps_at(sr), sr, opts.keep_level, opts.setup.limits.fmin_hz,
                     SUBTYPES[opts.bits])
    # filter the whole take, then cut out the held-out slices, so no filter tail crosses a slice edge
    xs, ms = x[held], mic[held]
    fmin = opts.score_fmin
    out = {"raw_pickup": compare(xs, ms, sr, gate=xs, fmin=fmin)["lsd_db"],
           "pedal_ir": compare(convolve(x, ir)[:n][held], ms, sr, gate=xs, fmin=fmin)["lsd_db"]}
    if b is not None:
        out["fitted_eq"] = compare(convolve(x, b)[:n][held], ms, sr, gate=xs, fmin=fmin)["lsd_db"]
    out = {k: round(float(v), 2) for k, v in out.items()}
    out["shorter"] = _length_scores(ir, x, mic, held, sr, opts.taps_at(sr), fmin)
    out["heldout_seconds"] = round(float(np.count_nonzero(held)) / sr, 1)
    out["method"] = "same take, 2 s slices held out, alignment and filter from the rest, exported IR"
    cands = {"pickup": xs, "ir": convolve(x, ir)[:n][held]}
    if b is not None:
        cands["eq"] = convolve(x, b)[:n][held]
    out["spectra"] = {**long_term_spectra(cands, ms, sr, xs, fmin), "fair": True}
    if masks:
        tech = _technique_scores(x, mic, held, trn, ir, masks, take, opts, log)
        if tech:
            out["techniques"] = tech
    return out


def _headroom_check(take: Take, pickup_path, log: Callable[[str], None]) -> dict | None:
    """Pickup preamp headroom against the mic; names the guided step when the take has one."""
    from .headroom import check

    spans = None
    tj = Path(pickup_path).parent / "take.json"
    if tj.exists():
        try:
            from .audition import step_spans

            spans = step_spans(tj)
        except (OSError, ValueError, KeyError):
            spans = None
    r = check(take.pickup.data, take.mic.data, take.pickup.sample_rate, spans)
    if r:
        log(f"pickup headroom: loudest peaks {r['drop_db']:+.1f} dB against the mic, "
            f"half-wave drift {r['asymmetry_db']:.1f} dB" + (" (strained)" if r["warn"] else ""))
    return r


def check_on_take(irs: dict[str, Path], pickup_path: str | Path, mic_path: str | Path,
                  baseline: np.ndarray | None = None, fmin: float = 50.0) -> dict:
    """Score written IR files on a different take that none of them was trained on.

    ``irs`` maps a variant ("studio", "stage") to its WAV. ``baseline`` is the
    fitted EQ trained alongside them, scored for comparison when given.
    """
    import soundfile as sf

    from .align import apply_alignment, estimate_alignment

    take = load_take(str(pickup_path), str(mic_path))
    sr = take.pickup.sample_rate
    n = min(len(take.pickup.data), len(take.mic.data))
    x = take.pickup.data[:n]
    mic = apply_alignment(take.mic.data[:n], estimate_alignment(x, take.mic.data[:n], sr))[:n]
    out: dict = {"take": take_name(pickup_path), "seconds": round(n / sr, 1),
                 "raw_pickup": round(float(compare(x, mic, sr, gate=x, fmin=fmin)["lsd_db"]), 2)}
    if baseline is not None:
        out["fitted_eq"] = round(float(compare(convolve(x, baseline)[:n], mic, sr, gate=x, fmin=fmin)["lsd_db"]), 2)
    everything = np.ones(n, dtype=bool)
    for variant, path in irs.items():
        ir, rate = sf.read(str(path), dtype="float64")
        if rate != sr:  # e.g. a 96 kHz IR: score it at the take's rate (the level-matched score ignores gain)
            from .audio import resample

            ir = resample(ir, rate, sr)
        out[variant] = round(float(compare(convolve(x, ir)[:n], mic, sr, gate=x, fmin=fmin)["lsd_db"]), 2)
        if variant == "studio":
            out["shorter"] = _length_scores(ir, x, mic, everything, sr, len(ir), fmin)
    return out


def _curves(irs: dict[str, np.ndarray], baseline: np.ndarray | None, rate: int, fmin: float) -> dict:
    """Magnitude responses of the written IRs and the simple EQ, for the results graph."""
    grid = np.geomspace(fmin, min(16000.0, 0.45 * rate), 240)
    out = {k: frequency_response_db(h, grid, rate) for k, h in irs.items()}
    if baseline is not None:
        out["eq"] = frequency_response_db(baseline, grid, rate)
    return {"hz": [round(float(f), 1) for f in grid],
            "curves": {k: [round(float(v), 2) for v in c] for k, c in out.items()}}


def _take_spectra(take: Take, studio, voicing, opts: PedalIrOptions) -> dict | None:
    """Spectra on the whole take, when there was no held-out check to take them from."""
    from .align import apply_alignment, estimate_alignment

    sr = take.pickup.sample_rate
    n = min(len(take.pickup.data), len(take.mic.data))
    x = take.pickup.data[:n]
    mic = apply_alignment(take.mic.data[:n], estimate_alignment(x, take.mic.data[:n], sr))[:n]
    h, b, _ = profile_at_rate(studio, sr, allow_resample=True, voicing=voicing)
    h, _ = truncate_ir(h, opts.taps_at(sr), sr, opts.setup.limits.fmin_hz)
    cands = {"pickup": x, "ir": convolve(x, h)[:n]}
    if b is not None:
        cands["eq"] = convolve(x, b)[:n]
    return {**long_term_spectra(cands, mic, sr, x, opts.score_fmin), "fair": False}


def make_pedal_irs(pickup_path: str | Path, mic_path: str | Path, out_root: str | Path,
                   opts: PedalIrOptions | None = None,
                   log: Callable[[str], None] = print) -> PedalIrResult:
    """Train from one pickup + mic pair and write pedal-ready IRs into ``out_root/<name>/``."""
    opts = opts or PedalIrOptions()
    if opts.check_take:
        opts.check_take = (str(opts.check_take[0]), str(opts.check_take[1]))
    name = _safe_name(opts.name or take_label(pickup_path))
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    result = PedalIrResult(out_dir)
    result.length = length_guide(ir_ms(opts.taps, opts.rate))
    known = dict(pedal_by_key(opts.pedal).latency_ms)
    if opts.rate == pedal_by_key(opts.pedal).rate and opts.taps in known:
        result.length.update(latency_ms=known[opts.taps], latency_source="published")
    result.length.update(pedal=pedal_by_key(opts.pedal).label, rate=opts.rate, bits=opts.bits, taps=opts.taps)

    log(f"reading {Path(pickup_path).name} (pickup) and {Path(mic_path).name} (mic)")
    take = load_take(str(pickup_path), str(mic_path))
    sr = take.pickup.sample_rate
    if sr != PEDAL_RATE:
        result.warnings.append(f"recordings are {sr} Hz; IRs are resampled to {opts.rate} Hz "
                               "(high-quality polyphase). Record at 48 kHz to avoid this.")

    result.headroom = _headroom_check(take, pickup_path, log)
    if result.headroom and result.headroom["warn"]:
        from .headroom import advice

        result.warnings.insert(0, advice(result.headroom))

    masks = technique_masks(pickup_path, min(len(take.pickup.data), len(take.mic.data)), sr)
    if opts.check_holdout:
        result.check = _holdout_check(take, opts, log, masks)
        if result.check:
            c = result.check
            log("quality check (lower is closer to the mic): raw pickup "
                f"{c['raw_pickup']:.2f} dB, fitted EQ {c.get('fitted_eq', float('nan')):.2f} dB, "
                f"pedal IR {c['pedal_ir']:.2f} dB"
                + "".join(f"; first {s['ms']} ms only {s['lsd_db']:.2f} dB" for s in c["shorter"]))

    log("training on the whole take")
    variants = ("studio", "stage") if opts.stage else ("studio",)
    msgs: list[str] = []

    def tlog(m: str) -> None:
        msgs.append(m)
        log(m)

    log(f"instrument: lowest note {opts.setup.lowest_name} ({opts.setup.lowest_hz:.1f} Hz), "
        f"played {', '.join(opts.setup.styles)}")
    profiles = train([take], opts.train_settings(), name, {"source": "make-irs", "instrument_setup": opts.setup.to_dict(),
                                                   **({"instrument": opts.instrument} if opts.instrument else {}),
                                                   **({"microphone": opts.microphone} if opts.microphone else {})}, variants, log=tlog)
    result.warnings += [m[len("warning: "):] for m in msgs if m.startswith("warning: ")]

    voicing = opts.voicing()
    ceiling = 10 ** (OUTPUT_CEILING_DBFS / 20)
    studio = next(p for p in profiles if p.variant == "studio")
    h_studio = profile_at_rate(studio, sr, allow_resample=True, voicing=voicing)[0]
    hz = suggest_notch_hz(h_studio, sr, *opts.setup.limits.notch_search_hz)
    result.suggested_notch_hz = round(hz, 1) if hz else None
    if hz:
        log(f"body resonance the IR boosts most: {hz:.0f} Hz")
    shaping = opts.stage_shaping(opts.stage_notch_hz or hz)
    if opts.stage_notch and shaping.notch_hz is None:
        result.warnings.append("no clear body resonance to notch; give the notch frequency to set one by hand")
    irs = {}
    for p in profiles:
        h, _, lat = profile_at_rate(p, opts.rate, allow_resample=True, voicing=voicing)
        if p.variant == "stage" and shaping.active:
            h, _ = apply_stage_shaping(h, opts.rate, p.phase, lat, shaping)
            result.stage_shaping = shaping.to_dict()
            log("stage: " + ", ".join(f"{k} {v:g}" for k, v in result.stage_shaping.items()))
        fc, stages = None, 0
        if opts.keep_level:
            h, fc, stages = fit_peak(h, opts.rate, ceiling)  # keep the trained level when a phase tweak can
        elif float(np.max(np.abs(h))) > ceiling:
            log(f"{p.variant}: peak over full scale; level-keeping is off, so the IRs will be scaled down")
        if fc:
            result.peak_fit_hz[p.variant] = round(fc)
            result.peak_fit_stages[p.variant] = stages
            log(f"{p.variant}: peak brought under full scale with a {fc / 1000:.1f} kHz all-pass"
                f"{f' ({stages} stages)' if stages > 1 else ''} (magnitude unchanged, no level loss)")
        irs[p.variant], result.truncation[p.variant] = truncate_ir(h, opts.taps, opts.rate, opts.setup.limits.fmin_hz)
        p.save(out_dir / f"{name}{'' if p.variant == 'studio' else '.stage'}{SUFFIX}")

    # a technique whose own IR came out clearly closer than the shared one also gets that IR
    for tech, sc in ((result.check or {}).get("techniques") or {}).items():
        if sc["own_ir"] > sc["shared_ir"] - TECHNIQUE_GAP_DB:
            continue
        from .audio import Signal

        m = masks[tech]
        n = len(m)
        sub = Take(Signal(np.ascontiguousarray(take.pickup.data[:n][m]), sr, take.pickup.source, take.pickup.channel,
                          take.pickup.sha256),
                   Signal(np.ascontiguousarray(take.mic.data[:n][m]), sr, take.mic.source, take.mic.channel,
                          take.mic.sha256))
        log(f"{tech} playing: an IR of its own scored {sc['shared_ir'] - sc['own_ir']:.2f} dB closer to the mic, "
            f"so it gets one (trained on its {np.count_nonzero(m) / sr:.0f} s)")
        tp = train([sub], opts.train_settings(), f"{name} {tech}", {"source": "make-irs", "technique": tech},
                   ("studio",), log=lambda _m: None)[0]
        h, _, _ = profile_at_rate(tp, opts.rate, allow_resample=True, voicing=voicing)
        if opts.keep_level:
            h, _, _ = fit_peak(h, opts.rate, ceiling)
        irs[tech], result.truncation[tech] = truncate_ir(h, opts.taps, opts.rate, opts.setup.limits.fmin_hz)
        result.technique_irs.append(tech)

    # one common scale, only if still needed, so all IRs fit the fixed-point ceiling and stay level-matched
    peak = max(float(np.max(np.abs(h))) for h in irs.values())
    scale = min(1.0, ceiling / peak * (1 - 1e-9))  # a hair under, so rounding can't land on the ceiling
    result.makeup_gain_db = round(float(-20 * np.log10(scale)), 2)

    for variant, h in irs.items():
        path = out_dir / f"{name} - {variant}.wav"
        write_wav(path, h * scale, opts.rate, SUBTYPES[opts.bits], protect_peak=False, dither=False)
        result.files.append(path)
        t = result.truncation[variant]
        log(f"wrote {path.name}: {opts.taps} samples ({1000 * opts.taps / opts.rate:.0f} ms), "
            f"{opts.rate} Hz, {bits_label(opts.bits)}; error vs full filter {t['rms_db']:.2f} dB RMS")

    result.curves = _curves({v: h * scale for v, h in irs.items()},
                            profile_at_rate(studio, opts.rate, allow_resample=True, voicing=voicing)[1],
                            opts.rate, opts.setup.limits.fmin_hz)
    result.spectra = (result.check or {}).pop("spectra", None)
    if result.spectra is None:  # no held-out check: show the take itself, which the IRs were trained on
        result.spectra = _take_spectra(take, studio, voicing, opts)

    if opts.check_take:
        other_p, other_m = opts.check_take
        log(f"checking the IRs on another take, {take_name(other_p)}, which they were not trained on")
        try:
            studio = next(p for p in profiles if p.variant == "studio")
            base = profile_at_rate(studio, opts.rate, allow_resample=True, voicing=voicing)[1]
            wavs = {v: out_dir / f"{name} - {v}.wav" for v in irs}
            result.cross_check = check_on_take(wavs, other_p, other_m, base, opts.score_fmin)
            c = result.cross_check
            log(f"on take {c['take']}: raw pickup {c['raw_pickup']:.2f} dB"
                + (f", fitted EQ {c['fitted_eq']:.2f} dB" if "fitted_eq" in c else "")
                + "".join(f", {v} IR {c[v]:.2f} dB" for v in irs))
        except Exception as e:  # a bad other take must not lose the IRs just written
            result.warnings.append(f"couldn't check the IRs on the other take: {e}")

    notes = out_dir / f"{name} - notes.txt"
    notes.write_text(_notes_text(name, pickup_path, mic_path, opts, result, voicing))
    (out_dir / f"{name} - settings.json").write_text(json.dumps({
        "tonegrain_version": __version__, "pickup": Path(pickup_path).name, "mic": Path(mic_path).name,
        "pickup_path": str(Path(pickup_path).resolve()), "mic_path": str(Path(mic_path).resolve()),
        "options": {k: v for k, v in asdict(opts).items() if v is not None and k != "setup"},
        "instrument_setup": opts.setup.to_dict(),
        "makeup_gain_db": result.makeup_gain_db, "truncation": result.truncation,
        "quality_check_lsd_db": result.check, "other_take_check_lsd_db": result.cross_check,
        "ir_length": result.length, "technique_irs": result.technique_irs,
        "graph": {"spectra": result.spectra, "curves": result.curves},
        "suggested_notch_hz": result.suggested_notch_hz, "pickup_headroom": result.headroom, "stage_shaping": result.stage_shaping,
        "warnings": result.warnings,
    }, indent=2) + "\n")
    result.files.append(notes)
    return result


def _notes_text(name, pickup_path, mic_path, opts, r: PedalIrResult, voicing: Voicing) -> str:
    lines = [f"{name}: impulse responses for a hardware IR loader", "",
             f"Made from {Path(pickup_path).name} (pickup) and {Path(mic_path).name} (mic).",
             *([f"Instrument: {opts.instrument}"] if opts.instrument else []),
             *([f"Microphone: {opts.microphone}"] if opts.microphone else []),
             *([f"Pedal: {pedal_by_key(opts.pedal).label}"] if opts.pedal != "other" else []),
             f"Lowest note: {opts.setup.lowest_name} ({opts.setup.lowest_hz:.1f} Hz); played {', '.join(opts.setup.styles)}", "",
             "Files",
             f"  {name} - studio.wav   full correction",
             f"  {name} - stage.wav    boost between {opts.setup.limits.stage_band_hz[0]:g} and "
             f"{opts.setup.limits.stage_band_hz[1]:g} Hz capped at +3 dB, for feedback resistance"
             if opts.stage else None,
             *[f"  {name} - {t}.wav{' ' * max(1, 9 - len(t))}trained on the {t} playing only" for t in r.technique_irs], "",
             f"Format: WAV, {bits_label(opts.bits)}, {opts.rate} Hz, exactly {opts.taps} samples "
             f"({1000 * opts.taps / opts.rate:.0f} ms), minimum phase (no added delay).", "",
             "Loading",
             "  - Import with the loader's original offset. Don't let it trim or shift the start of the IR.",
             f"  - Set the loader's IR length to {ir_ms(opts.taps, opts.rate):.0f} ms (or its maximum, if lower); "
             "shorter settings cut the low end.",
             f"  - Likely latency at this length: about {r.length['latency_ms']:.1f} ms "
             + ("(the pedal's published figure" if r.length.get("latency_source") == "published"
                else "(a typical hardware loader; check your pedal's figures") + "; the IR itself adds under 0.1 ms).",
             *([f"  - {pedal_by_key(opts.pedal).label}: {pedal_by_key(opts.pedal).note}"]
               if opts.pedal != "other" and pedal_by_key(opts.pedal).note else []), ""]
    if r.peak_fit_hz:
        lines += ["Level",
                  "  The filter's first sample would have gone over full scale. A treble all-pass",
                  "  (" + ", ".join(f"{v} {hz / 1000:.1f} kHz" + (f" x{r.peak_fit_stages[v]}" if r.peak_fit_stages.get(v, 1) > 1 else "")
                                  for v, hz in r.peak_fit_hz.items()) + ") spread it instead, so the",
                  "  level is kept. The tone is unchanged; the sound arrives under "
                  + ("0.1" if max(r.peak_fit_stages.values() or [1]) == 1 else "0.2") + " ms later.", ""]
    if r.makeup_gain_db > 0:
        lines += ["Make-up gain",
                  *(["  Keep full level was on, but this filter's first sample was too far over full",
                     "  scale for the all-pass to bring it under, so the IRs had to be scaled down."]
                    if opts.keep_level else []),
                  f"  Both IRs were scaled down by {r.makeup_gain_db:.2f} dB to fit {bits_label(opts.bits)} without clipping.",
                  f"  Add {r.makeup_gain_db:.1f} dB of output level on the loader to make the processed",
                  "  sound as loud as the bypassed pickup. Studio and stage share the same scaling,",
                  "  so switching between them stays level-matched.", ""]
    else:
        lines += ["Make-up gain", "  None needed: the IRs are at the trained level (processed as loud as the pickup).", ""]
    if r.check:
        c = r.check
        lines += ["Quality check (log-spectral distance to the mic on "
                  f"{c['heldout_seconds']:.0f} s held out in short slices through the take; lower is closer)",
                  f"  raw pickup  {c['raw_pickup']:.2f} dB",
                  *([f"  fitted EQ   {c['fitted_eq']:.2f} dB"] if "fitted_eq" in c else []),
                  f"  pedal IR    {c['pedal_ir']:.2f} dB",
                  f"  (a model trained on the rest of the take, scored as the exported {bits_label(opts.bits)} WAV)", ""]
        tech = c.get("techniques") or {}
        if tech:
            lines += ["By playing technique (held-out slices of each technique's guided steps)"]
            for t, sc in tech.items():
                lines.append(f"  {t:<8}  shared IR {sc['shared_ir']:.2f} dB, an IR of its own {sc['own_ir']:.2f} dB, "
                             f"raw pickup {sc['raw_pickup']:.2f} dB ({sc['seconds']:.0f} s)")
            lines.append("  " + (f"{', '.join(r.technique_irs)} also got an IR of its own (at least "
                                 f"{TECHNIQUE_GAP_DB:g} dB closer); switch to it for that playing."
                                 if r.technique_irs else
                                 "One IR suits every technique: no technique's own IR was clearly closer."))
            lines.append("")
    shorter = (r.cross_check or {}).get("shorter") or (r.check or {}).get("shorter")
    if shorter:
        lines += ["Shorter IR-length settings",
                  "  If the loader plays only the start of the IR (a shorter length setting, for lower",
                  "  latency), the studio IR scores:",
                  *[f"  first {s['ms']:>3} ms  {s['lsd_db']:.2f} dB" for s in shorter], ""]
    if r.cross_check:
        c = r.cross_check
        lines += [f"Check on another take ({c['take']}, {c['seconds']:.0f} s, not used for training; "
                  "the fairest score)",
                  f"  raw pickup  {c['raw_pickup']:.2f} dB",
                  *([f"  fitted EQ   {c['fitted_eq']:.2f} dB"] if "fitted_eq" in c else []),
                  *[f"  {v:<10}  {c[v]:.2f} dB" for v in ("studio", "stage") if v in c], ""]
    if voicing.active:
        lines += ["Voicing: " + ", ".join(f"{k} {v:g}" for k, v in voicing.to_dict().items()), ""]
    if r.stage_shaping:
        sh = r.stage_shaping
        lines += ["Stage IR extras: " + ", ".join(
            ([f"{sh['notch_db']:g} dB notch at {sh['notch_hz']:g} Hz (Q {sh['notch_q']:g})"] if "notch_hz" in sh else [])
            + ([f"low-cut at {sh['low_cut_hz']:g} Hz"] if "low_cut_hz" in sh else [])), ""]
    if r.suggested_notch_hz:
        lines += [f"Body resonance the IR boosts most: {r.suggested_notch_hz:.0f} Hz "
                  "(the first place to notch if it feeds back).", ""]
    if opts.low_cut_hz:
        lines += [f"Low-cut built in at {opts.low_cut_hz:g} Hz.", ""]
    if r.warnings:
        lines += ["Warnings"] + [f"  - {w}" for w in r.warnings] + [""]
    lines += ["The .tgp.json files are the full-length profiles, kept so the IRs can be re-exported later."]
    return "\n".join(l for l in lines if l is not None) + "\n"

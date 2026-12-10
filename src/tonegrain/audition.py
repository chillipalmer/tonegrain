"""Listening comparison: one section of a take as each source, aligned and loudness-matched.

The sources are the bare pickup, the microphone, the fitted EQ and the IR
files exactly as they were written (studio and stage). Every source is the
same stretch of time: the mic is delay- and polarity-aligned to the pickup,
each processed version is filtered over the whole take and then cut, so no
filter start-up lands in the loop, and each is scaled to the mic's loudness
over the playing in the section. One common gain then keeps the loudest
source under -1 dBFS, so the matching survives.

The section is a step of the guided take ("Play like on stage" by default).
When an earlier take of the same instrument and mic exists, its section is
used: the IRs never heard it, so the comparison is fair.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .align import apply_alignment, estimate_alignment
from .audio import read_channel, tpdf_dither
from .metrics import level_match
from .pipeline import profile_at_rate
from .profile import SUFFIX, Profile
from .render import convolve
from .voicing import Voicing

DEFAULT_STEP = "Play like on stage"
FALLBACK_SECONDS = 12.0
HEADROOM_DBFS = -1.0
EDGE_FADE_S = 0.01
SOURCES = ("pickup", "mic", "eq", "studio", "stage")
LABELS = {"pickup": "Bare pickup", "mic": "Mic", "eq": "Simple EQ", "studio": "Studio IR", "stage": "Stage IR"}


def step_spans(take_json: str | Path) -> list[dict]:
    """The playing steps of a guided take with their start and end in seconds."""
    d = json.loads(Path(take_json).read_text())
    t, out = 0.0, []
    for st in d.get("steps") or []:
        end = t + float(st["seconds"])
        if st.get("kind", "play") in ("play", "topup", "ring"):
            out.append({"title": st["title"], "start": round(t, 2), "end": round(end, 2)})
        t = end
    return out


def _loudest_span(x: np.ndarray, sr: int, seconds: float) -> tuple[float, float]:
    """Start and end of the loudest ``seconds`` stretch, for takes recorded without the guide."""
    n = int(seconds * sr)
    if len(x) <= n:
        return 0.0, len(x) / sr
    hop = sr // 2
    e = np.convolve(x.astype(np.float64) ** 2, np.ones(hop), "valid")[::hop]
    w = max(n // hop, 1)
    s = np.convolve(e, np.ones(w), "valid")
    i = int(np.argmax(s)) * hop
    return i / sr, (i + n) / sr


def _recording_of(pickup: str | Path) -> Path | None:
    p = Path(pickup).parent / "take.json"
    return p if p.exists() else None


def sections(ir_dir: str | Path) -> dict:
    """Which take to listen to and the sections it offers.

    Reads ``<name> - settings.json`` in ``ir_dir``. Returns the take's pickup
    and mic paths, whether the IRs were trained on it (``fair`` is False
    then), and its sections, with the default first.
    """
    ir_dir = Path(ir_dir)
    settings = json.loads(next(ir_dir.glob("* - settings.json")).read_text())
    own = (settings.get("pickup_path"), settings.get("mic_path"))
    other = (settings.get("options") or {}).get("check_take")
    if other and all(Path(p).exists() for p in other):
        pickup, mic, fair = other[0], other[1], True
    elif all(own) and all(Path(p).exists() for p in own):
        pickup, mic, fair = own[0], own[1], False
    else:
        raise FileNotFoundError("the recording these IRs were made from has moved; can't build the comparison")
    tj = _recording_of(pickup)
    spans = step_spans(tj) if tj else []
    spans = [s for s in spans if s["end"] - s["start"] >= 3.0]
    spans.sort(key=lambda s: s["title"] != DEFAULT_STEP)
    if not spans:
        sig = read_channel(pickup)
        a, b = _loudest_span(sig.data, sig.sample_rate, FALLBACK_SECONDS)
        spans = [{"title": "Loudest part", "start": round(a, 2), "end": round(b, 2)}]
    from .irpack import take_label

    return {"pickup": str(pickup), "mic": str(mic), "fair": fair, "take": take_label(pickup), "sections": spans}


def render(ir_dir: str | Path, pickup: str | Path, mic: str | Path, start: float, end: float) -> dict[str, np.ndarray]:
    """Each source over ``start``..``end`` seconds, aligned and loudness-matched to the mic."""
    ir_dir = Path(ir_dir)
    settings = json.loads(next(ir_dir.glob("* - settings.json")).read_text())
    name = next(ir_dir.glob("* - settings.json")).name[: -len(" - settings.json")]
    p, m = read_channel(pickup), read_channel(mic)
    sr = p.sample_rate
    if m.sample_rate != sr:
        raise ValueError("pickup and mic recordings have different sample rates")
    n = min(len(p.data), len(m.data))
    x = p.data[:n]
    ma = apply_alignment(m.data[:n], estimate_alignment(x, m.data[:n], sr))[:n]

    out = {"pickup": x, "mic": ma}
    for variant in ("studio", "stage"):
        wav = ir_dir / f"{name} - {variant}.wav"
        if wav.exists():
            h, rate = sf.read(str(wav), dtype="float64")
            if rate != sr:
                raise ValueError(f"the IRs are {rate} Hz but the recording is {sr} Hz")
            out[variant] = convolve(x, h)[:n]
    prof = ir_dir / f"{name}{SUFFIX}"
    if prof.exists():
        o = settings.get("options") or {}
        voicing = Voicing.from_args(o.get("quack_cut_db"), o.get("quack_hz"), o.get("air_db"), o.get("air_hz"))
        b = profile_at_rate(Profile.load(prof), sr, allow_resample=True, voicing=voicing)[1]
        if b is not None:
            out["eq"] = convolve(x, b)[:n]

    a, z = max(0, int(start * sr)), min(n, int(end * sr))
    if z - a < sr:
        raise ValueError("that section is shorter than a second")
    gate = x[a:z]
    clips = {}
    for k in SOURCES:
        if k in out:
            seg = out[k][a:z]
            clips[k] = seg if k == "mic" else level_match(seg, ma[a:z], sr, gate)[0]
    peak = max(float(np.max(np.abs(c))) for c in clips.values())
    g = min(1.0, 10 ** (HEADROOM_DBFS / 20) / max(peak, 1e-12))
    f = int(EDGE_FADE_S * sr)
    ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
    for k, c in clips.items():
        c = c * g
        c[:f] *= ramp
        c[-f:] *= ramp[::-1]
        clips[k] = c
    return clips


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    """24-bit WAV in memory, TPDF-dithered, for the page's audio player."""
    y = np.clip(tpdf_dither(np.asarray(x, dtype=np.float64), 24), -1.0, 1.0 - 2.0 ** -23)
    buf = io.BytesIO()
    sf.write(buf, y, sr, subtype="PCM_24", format="WAV")
    return buf.getvalue()


def save_ratings(ir_dir: str | Path, entry: dict) -> Path:
    """Append one listening result to ``<name> - listening.json``."""
    ir_dir = Path(ir_dir)
    name = next(ir_dir.glob("* - settings.json")).name[: -len(" - settings.json")]
    path = ir_dir / f"{name} - listening.json"
    data = json.loads(path.read_text()) if path.exists() else []
    data.append(entry)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path

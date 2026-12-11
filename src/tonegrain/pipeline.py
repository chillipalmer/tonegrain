"""High-level train / apply / evaluate pipeline used by the CLI."""

from __future__ import annotations

import dataclasses

import json
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import scipy

from . import __version__
from .align import apply_alignment, estimate_alignment
from .audio import (STANDARD_RATE, Signal, excitation_coverage, format_warnings, match_rates,
                    quality_report, read_channel, resample)
from .baseline import design_graphic_eq
from .estimate import (EstimateSettings, SpectralAccumulator, design_response, estimate_transfer,
                       unreliable_regions)
from .voicing import Voicing, apply_voicing
from .fir import FirSettings, design_fir, energy_centroid_samples, length_sweep, reconstruction_error_db, resample_fir
from .metrics import BAND_FMIN, BAND_RANGE_DB, compare, filter_stats, rms
from .profile import Profile
from .render import convolve


@dataclass
class TrainSettings:
    estimate: EstimateSettings = field(default_factory=EstimateSettings)
    fir: FirSettings = field(default_factory=FirSettings)
    max_delay_ms: float = 30.0
    alignment_weighting: str = "phat"
    normalisation: str = "pickup_rms"  # or "none"
    resample_to: int | None = None
    baseline: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["estimate"] = self.estimate.to_dict()
        d["fir"] = self.fir.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainSettings":
        d = dict(d)
        est = EstimateSettings.from_dict(d.pop("estimate", {}))
        fir = FirSettings.from_dict(d.pop("fir", {}))
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(estimate=est, fir=fir, **known)

    @classmethod
    def load(cls, path: str | Path) -> "TrainSettings":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class Take:
    pickup: Signal
    mic: Signal


def load_take(pickup_path: str, mic_path: str, pickup_channel: int = 0, mic_channel: int = 0,
              resample_to: int | None = None) -> Take:
    p = read_channel(pickup_path, pickup_channel)
    m = read_channel(mic_path, mic_channel)
    p, m = match_rates(p, m, resample_to)
    return Take(p, m)


def _environment() -> dict:
    return {"tonegrain": __version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "python": platform.python_version()}


def _response_summary(resp, est, n: int = 256) -> dict:
    grid = np.geomspace(20.0, resp.sample_rate / 2 * 0.95, n)
    return {
        "freqs_hz": [round(float(f), 2) for f in grid],
        "magnitude_db": [round(float(v), 3) for v in np.interp(grid, resp.freqs, resp.magnitude_db)],
        "coherence": [round(float(v), 4) for v in np.interp(grid, est.freqs, est.coherence)],
        "reference_db": round(resp.reference_db, 3),
    }


def train(takes: list[Take], settings: TrainSettings, name: str, metadata: dict | None = None,
          variants: tuple[str, ...] = ("studio",), log=print) -> list[Profile]:
    if not takes:
        raise ValueError("at least one take is required")
    sr = takes[0].pickup.sample_rate
    if any(t.pickup.sample_rate != sr for t in takes):
        raise ValueError("all takes must share a sample rate (use --resample)")
    if sr != STANDARD_RATE:
        log(f"warning: training at {sr} Hz; the project standard is {STANDARD_RATE} Hz")

    acc = SpectralAccumulator(settings.estimate.nperseg, sr)
    take_info, all_warnings = [], []
    aligned_pickups = []
    for i, t in enumerate(takes):
        qp = quality_report(t.pickup.data, sr, f"take {i + 1} pickup")
        qm = quality_report(t.mic.data, sr, f"take {i + 1} mic")
        al = estimate_alignment(t.pickup.data, t.mic.data, sr, settings.max_delay_ms, settings.alignment_weighting)
        warnings = qp.warnings + qm.warnings
        for path in {t.pickup.source, t.mic.source}:
            if path and Path(path).exists():
                warnings += format_warnings(path)
        if al.peak_strength < 0.05:
            warnings.append(f"take {i + 1}: weak alignment peak ({al.peak_strength:.3f}); "
                            "check that the files are a simultaneous pair")
        if al.polarity < 0:
            warnings.append(f"take {i + 1}: the best alignment of the mic came out inverted (corrected). On a resonant "
                            "instrument this is often a neighbouring correlation peak rather than a real polarity "
                            "flip; it doesn't change the IR, which only uses the magnitude")
        weak = excitation_coverage(t.pickup.data, sr)
        if weak:
            warnings.append(f"take {i + 1}: weak pickup excitation near {', '.join(f'{f:.0f}' for f in weak)} Hz")
        mic_aligned = apply_alignment(t.mic.data, al)
        acc.add(t.pickup.data, mic_aligned, settings.estimate)
        aligned_pickups.append(t.pickup.data)
        all_warnings += warnings
        take_info.append({
            "pickup": {"file": Path(t.pickup.source).name, "channel": t.pickup.channel, "sha256": t.pickup.sha256},
            "mic": {"file": Path(t.mic.source).name, "channel": t.mic.channel, "sha256": t.mic.sha256},
            "duration_s": round(min(t.pickup.duration_s, t.mic.duration_s), 3),
            "alignment": al.to_dict(),
            "quality": {"pickup": qp.to_dict(), "mic": qm.to_dict()},
        })
        log(f"take {i + 1}: delay {al.delay_ms:.3f} ms ({al.delay_samples:.2f} samples), "
            f"polarity {'+' if al.polarity > 0 else '-'}, confidence {al.peak_strength:.2f}")
    for w in all_warnings:
        log(f"warning: {w}")

    est = estimate_transfer(acc, settings.estimate)
    bad = unreliable_regions(est, fmax=settings.estimate.fmax_hz)
    if bad:
        log("low-coherence regions (estimate de-emphasised): "
            + ", ".join(f"{lo:.0f}-{hi:.0f} Hz" for lo, hi in bad))

    base_h, centres, gains = (None, [], [])
    if settings.baseline:
        base_res, centres, gains = design_graphic_eq(acc, settings.fir.taps)
        base_h = base_res.h

    pickup_concat = np.concatenate(aligned_pickups)

    def normalise(h: np.ndarray) -> tuple[np.ndarray, float]:
        if settings.normalisation == "none":
            return h, 0.0
        y = convolve(pickup_concat, h)
        g = rms(pickup_concat) / (rms(y) + 1e-30)
        return h * g, float(20 * np.log10(g))

    if base_h is not None:
        base_h, _ = normalise(base_h)

    profiles = []
    for variant in variants:
        resp = design_response(est, settings.estimate, variant)
        for n in resp.notes:
            log(f"{variant}: {n}")
        fr = design_fir(resp, settings.fir)
        h, gain_db = normalise(fr.h)
        sweep = length_sweep(resp, settings.fir)
        stats = filter_stats(h, sr)
        log(f"{variant}: {len(h)} taps, {fr.phase}-phase, latency {1000 * fr.latency_samples / sr:.2f} ms, "
            f"fit error {reconstruction_error_db(fr.h, resp):.2f} dB, peak gain {stats['peak_gain_db']:.1f} dB "
            f"at {stats['peak_gain_hz']:.0f} Hz")
        profiles.append(Profile(
            name=name if variant == "studio" else f"{name} (stage)",
            sample_rate=sr,
            h=h,
            phase=fr.phase,
            latency_samples=fr.latency_samples,
            variant=variant,
            metadata=dict(metadata or {}),
            baseline_h=base_h,
            baseline_eq={"type": "graphic_eq_1/3_octave", "centres_hz": [round(c, 2) for c in centres],
                         "gains_db": [round(g, 3) for g in gains]},
            response=_response_summary(resp, est),
            training={
                "settings": settings.to_dict(),
                "takes": take_info,
                "warnings": all_warnings,
                "design_notes": resp.notes,
                "unreliable_regions_hz": bad,
                "normalisation": {"mode": settings.normalisation, "gain_applied_db": round(gain_db, 3)},
                "filter_stats": stats,
                "energy_centroid_ms": round(1000 * energy_centroid_samples(h) / sr, 3),
                "length_sweep": sweep,
                "environment": _environment(),
            },
        ))
    return profiles


def profile_at_rate(profile: Profile, sample_rate: int, allow_resample: bool,
                    voicing: Voicing | None = None) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Return (filter, baseline filter, latency in samples) at ``sample_rate``.

    ``voicing`` (quack cut / air) is applied to both the model and the baseline;
    its correction strength only to the model.
    """
    h, b, lat = _profile_at_rate(profile, sample_rate, allow_resample)
    if voicing is not None and voicing.active:
        h, lat = apply_voicing(h, sample_rate, profile.phase, lat, voicing)
        if b is not None:  # the baseline gets the taste controls but stays a full-strength fit
            b, _ = apply_voicing(b, sample_rate, "minimum", 0.0, dataclasses.replace(voicing, strength=1.0))
    return h, b, lat


def _profile_at_rate(profile: Profile, sample_rate: int,
                     allow_resample: bool) -> tuple[np.ndarray, np.ndarray | None, float]:
    if profile.sample_rate == sample_rate:
        return profile.h, profile.baseline_h, profile.latency_samples
    if not allow_resample:
        raise ValueError(f"profile is {profile.sample_rate} Hz but audio is {sample_rate} Hz; "
                         "pass --resample-profile to resample the filter explicitly")
    h, lat = resample_fir(profile.h, profile.sample_rate, sample_rate, profile.phase, profile.latency_samples)
    b = profile.baseline_h
    if b is not None:
        b, _ = resample_fir(b, profile.sample_rate, sample_rate, "minimum")
    return h, b, lat


def apply_profile(x: np.ndarray, sample_rate: int, profile: Profile, method: str = "fft",
                  compensate_latency: bool = False, mix: float = 1.0, trim_db: float = 0.0,
                  allow_resample: bool = False, use_baseline: bool = False,
                  voicing: Voicing | None = None) -> np.ndarray:
    h, b, lat = profile_at_rate(profile, sample_rate, allow_resample, voicing)
    if use_baseline:
        if b is None:
            raise ValueError("profile has no baseline EQ")
        h, lat = b, 0.0
    y = convolve(x, h, method, keep_tail=compensate_latency and lat > 0)
    if compensate_latency and lat > 0:
        y = y[int(round(lat)) : int(round(lat)) + len(x)]
    if mix < 1.0:  # dry path is delayed to match the wet path unless latency is compensated
        dry = x if compensate_latency or lat == 0 else np.concatenate((np.zeros(int(round(lat))), x))[: len(x)]
        y = mix * y + (1 - mix) * dry
    return y * 10 ** (trim_db / 20)


def evaluate(profile: Profile, take: Take, min_improvement_db: float = 0.5, allow_resample: bool = False,
             max_delay_ms: float = 30.0, band_range_db: float = BAND_RANGE_DB,
             voicing: Voicing | None = None, score_fmin: float = BAND_FMIN) -> dict:
    """Compare raw pickup, fitted EQ baseline and model against a held-out microphone take.

    ``score_fmin`` is the bottom of the scored bands (lower it for instruments below a guitar's range)."""
    sr = take.pickup.sample_rate
    x = take.pickup.data
    al = estimate_alignment(x, take.mic.data, sr, max_delay_ms)
    mic = apply_alignment(take.mic.data, al)
    n = min(len(x), len(mic))
    x, mic = x[:n], mic[:n]
    h, b, lat = profile_at_rate(profile, sr, allow_resample)
    if voicing is not None and voicing.active:  # voiced model only; baseline stays the plain fitted EQ
        h, lat = apply_voicing(h, sr, profile.phase, lat, voicing)
    candidates = {"raw_pickup": x, "model": convolve(x, h)}
    if b is not None:
        candidates["eq_baseline"] = convolve(x, b)
    results = {k: compare(v, mic, sr, band_range_db, gate=x, fmin=score_fmin) for k, v in candidates.items()}
    report = {
        "profile": profile.name,
        "variant": profile.variant,
        "heldout": {"pickup": Path(take.pickup.source).name, "mic": Path(take.mic.source).name,
                    "duration_s": round(n / sr, 3), "alignment": al.to_dict()},
        "results": results,
        "filter": {**filter_stats(h, sr), "latency_ms": round(1000 * lat / sr, 3),
                   "taps": len(h), "phase": profile.phase,
                   **({"voicing": voicing.to_dict()} if voicing is not None and voicing.active else {})},
    }
    m = results["model"]["lsd_db"]
    verdict = {"metric": "lsd_db", "min_improvement_db": min_improvement_db, "band_range_db": band_range_db,
               "improvement_over_raw_db": round(results["raw_pickup"]["lsd_db"] - m, 3)}
    if "eq_baseline" in results:
        imp = results["eq_baseline"]["lsd_db"] - m
        verdict["improvement_over_eq_db"] = round(imp, 3)
        verdict["pass"] = bool(imp >= min_improvement_db and verdict["improvement_over_raw_db"] > 0)
    else:
        verdict["pass"] = None
        verdict["note"] = "profile has no baseline EQ; cannot apply the success criterion"
    report["verdict"] = verdict
    report["_signals"] = {**candidates, "mic": mic}
    return report


def resample_signal(s: Signal, rate: int) -> Signal:
    return Signal(resample(s.data, s.sample_rate, rate), rate, s.source, s.channel, s.sha256)

"""Command-line interface: ``tonegrain <command> ...``.

Commands: make-irs, train, apply, export-ir, evaluate, synth, bench, info.
Run ``tonegrain <command> --help`` for options.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .audio import STANDARD_SUBTYPE, read_channel, write_wav, format_warnings
from .fir import PHASE_MODES
from .instrument import STYLES, InstrumentSetup
from .irpack import PEDAL_RATE, PEDAL_TAPS, PedalIrOptions, make_pedal_irs, pair_files, truncate_ir
from .metrics import level_match, playing_samples
from .pipeline import TrainSettings, apply_profile, evaluate, load_take, profile_at_rate, train
from .profile import SUFFIX, Profile
from .render import METHODS, benchmark
from .voicing import AIR_DEFAULT_HZ, QUACK_DEFAULT_HZ, Voicing

SUBTYPES = {"pcm24": "PCM_24", "float32": "FLOAT"}


def _add_voicing_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("voicing (optional, independent; applied on top of the profile)")
    g.add_argument("--quack-cut", type=float, nargs="?", const=4.0, metavar="DB",
                   help="broad cut of the piezo's nasal upper mids; bare flag = 4 dB (max 12)")
    g.add_argument("--quack-hz", type=float, metavar="HZ",
                   help=f"centre of the quack cut (default {QUACK_DEFAULT_HZ:g}; try higher on small, high-tuned instruments)")
    g.add_argument("--air", type=float, nargs="?", const=4.0, metavar="DB",
                   help="gentle high shelf for open top end; bare flag = 4 dB (max 12)")
    g.add_argument("--air-hz", type=float, metavar="HZ", help=f"air shelf corner (default {AIR_DEFAULT_HZ:g})")
    g.add_argument("--strength", type=float, metavar="PCT",
                   help="how much of the learned correction to use, in percent (default 100; 0 = flat, max 150)")


def _voicing(args) -> Voicing:
    return Voicing.from_args(args.quack_cut, args.quack_hz, args.air, args.air_hz,
                             None if args.strength is None else args.strength / 100)


def _add_take_args(p: argparse.ArgumentParser, required: bool) -> None:
    g = p.add_argument_group("input takes (simultaneous pickup + microphone recordings)")
    g.add_argument("--take", nargs=2, action="append", metavar=("PICKUP_WAV", "MIC_WAV"), default=[],
                   help="a pair of mono (or multichannel, see channel options) files; repeatable")
    g.add_argument("--stereo", action="append", metavar="WAV", default=[],
                   help="one multichannel file holding both signals; repeatable")
    g.add_argument("--pickup-channel", type=int, default=0, help="channel index of the pickup (default 0)")
    g.add_argument("--mic-channel", type=int, default=None,
                   help="channel index of the microphone (default 1 for --stereo, 0 for --take)")
    g.add_argument("--resample", type=int, metavar="RATE", default=None,
                   help="explicitly resample inputs to RATE Hz (high-quality polyphase); "
                        "otherwise mismatched rates are an error")


def _load_takes(args) -> list:
    takes = []
    for pickup, mic in args.take:
        mc = 0 if args.mic_channel is None else args.mic_channel
        takes.append(load_take(pickup, mic, args.pickup_channel, mc, args.resample))
    for path in args.stereo:
        mc = 1 if args.mic_channel is None else args.mic_channel
        takes.append(load_take(path, path, args.pickup_channel, mc, args.resample))
    if not takes:
        raise SystemExit("error: give at least one --take PICKUP MIC or --stereo FILE")
    return takes


def _parse_meta(items: list[str]) -> dict:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"error: --meta expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# ------------------------------------------------------------------ make-irs


def cmd_make_irs(args) -> int:
    if args.mic:
        pickup, mic = args.files[0], args.mic
        if len(args.files) != 1:
            raise SystemExit("error: with --mic give exactly one pickup file")
    else:
        pickup, mic = pair_files(args.files)
    opts = PedalIrOptions(name=args.name or "", taps=args.taps, rate=args.rate, bits=args.bits, stage=not args.no_stage,
                          low_cut_hz=args.low_cut, quack_cut_db=args.quack_cut, quack_hz=args.quack_hz,
                          air_db=args.air, air_hz=args.air_hz, check_holdout=not args.no_check,
                          keep_level=not args.scale_to_fit,
                          strength=1.0 if args.strength is None else args.strength / 100,
                          stage_notch=args.stage_notch is not None,
                          stage_notch_hz=args.stage_notch or None, stage_notch_db=args.stage_notch_db,
                          stage_notch_q=args.stage_notch_q, stage_low_cut_hz=args.stage_low_cut,
                          check_take=tuple(str(f) for f in pair_files(args.check_take)) if args.check_take else None,
                          setup=InstrumentSetup(args.lowest_note, tuple(args.styles.split(","))))
    r = make_pedal_irs(pickup, mic, args.out_dir, opts)
    print(f"\nIRs are in {r.out_dir}/")
    if r.makeup_gain_db > 0:
        print(f"make-up gain: add {r.makeup_gain_db:.1f} dB on the loader (both IRs scaled by the same amount)")
    return 0


# ------------------------------------------------------------------ train


def cmd_train(args) -> int:
    settings = TrainSettings.load(args.config) if args.config else TrainSettings()
    e, f = settings.estimate, settings.fir
    overrides = [
        (e, "nperseg", args.nperseg), (e, "smoothing_octaves", args.smoothing),
        (e, "lambda_rel", args.reg), (e, "max_boost_db", args.max_boost), (e, "max_cut_db", args.max_cut),
        (e, "fmin_hz", args.fmin), (e, "lowcut_hz", args.low_cut), (e, "fmax_hz", args.fmax), (e, "stage_max_boost_db", args.stage_max_boost),
        (f, "taps", args.taps), (f, "phase", args.phase), (f, "pre_delay", args.pre_delay),
        (settings, "normalisation", args.normalisation), (settings, "max_delay_ms", args.max_delay_ms),
    ]
    for obj, attr, val in overrides:
        if val is not None:
            setattr(obj, attr, val)
    if args.no_baseline:
        settings.baseline = False
    settings.resample_to = args.resample

    takes = _load_takes(args)
    meta = {k: v for k, v in {"instrument": args.instrument, "pickup": args.pickup_type,
                              "microphone": args.microphone, "position": args.position,
                              "notes": args.notes}.items() if v}
    meta.update(_parse_meta(args.meta))
    variants = ("studio", "stage") if args.stage_variant else ("studio",)
    profiles = train(takes, settings, args.name, meta, variants)

    out = Path(args.out)
    base = out.name[: -len(SUFFIX)] if out.name.endswith(SUFFIX) else out.name
    written = []
    for p in profiles:
        name = base if p.variant == "studio" else f"{base}.stage"
        written.append(p.save(out.with_name(name + SUFFIX)))
    if args.save_config:
        Path(args.save_config).write_text(json.dumps(settings.to_dict(), indent=2) + "\n")
    for w in written:
        print(f"wrote {w}")
    return 0


# ------------------------------------------------------------------ apply


def cmd_apply(args) -> int:
    prof = Profile.load(args.profile)
    sig = read_channel(args.input, args.channel)
    for w in format_warnings(args.input):
        print(f"warning: {w}", file=sys.stderr)
    y = apply_profile(sig.data, sig.sample_rate, prof, args.method, args.compensate_latency, args.mix,
                      args.trim_db, args.resample_profile, args.baseline, _voicing(args))
    gain = write_wav(args.output, y, sig.sample_rate, SUBTYPES[args.format])
    if gain:
        print(f"warning: output would have exceeded {-0.3} dBFS; attenuated by {-gain:.2f} dB "
              "(clean gain change, no clipping)", file=sys.stderr)
    print(f"wrote {args.output} ({args.format}, {sig.sample_rate} Hz)")
    return 0


# ------------------------------------------------------------------ export-ir


def cmd_export_ir(args) -> int:
    prof = Profile.load(args.profile)
    rate = args.rate or prof.sample_rate
    if args.baseline and prof.baseline_h is None:
        raise SystemExit("error: profile has no baseline EQ")
    voicing = _voicing(args)
    h, b, lat = profile_at_rate(prof, rate, allow_resample=True, voicing=voicing)
    if args.baseline:
        h, lat = b, 0.0
    if args.taps and args.taps < len(h):
        h, err = truncate_ir(h, args.taps, rate)
        print(f"truncated to {args.taps} taps ({1000 * args.taps / rate:.1f} ms): response error RMS "
              f"{err['rms_db']:.2f} dB, worst {abs(err['worst_db']):.1f} dB at {err['worst_hz']} Hz")
    gain_db = write_wav(args.output, h, rate, SUBTYPES[args.format], protect_peak=True, dither=False)
    side = {
        "source_profile": Path(args.profile).name,
        "profile_name": prof.name,
        "variant": "baseline_eq" if args.baseline else prof.variant,
        "phase": "minimum" if args.baseline else prof.phase,
        "sample_rate": rate,
        "taps": int(len(h)),
        "format": args.format,
        "latency_ms": round(1000 * lat / rate, 3),
        "gain_offset_db": round(gain_db, 3),
        **({"voicing": voicing.to_dict()} if voicing.active else {}),
        "note": "If gain_offset_db is non-zero the IR was scaled down to fit fixed-point; "
                "add that much make-up gain in the host to restore the profile's level.",
    }
    Path(str(args.output) + ".json").write_text(json.dumps(side, indent=2) + "\n")
    print(f"wrote {args.output} ({len(h)} taps, {rate} Hz, {args.format})"
          + (f"; scaled by {gain_db:.2f} dB to avoid clipping" if gain_db else ""))
    return 0


# ------------------------------------------------------------------ evaluate


def _write_audition(report: dict, out_dir: Path, sample_rate: int, seconds: float, seed: int) -> None:
    sig = report["_signals"]
    mic = sig["mic"]
    gate = sig["raw_pickup"]
    playing = np.flatnonzero(playing_samples(gate, sample_rate))
    start = int(playing[0]) if len(playing) else 0  # skip any silence (and stand noise) before playing
    end = min(len(mic), start + int(seconds * sample_rate)) if seconds > 0 else len(mic)
    clips = {"mic": mic[start:end]}
    for k in ("raw_pickup", "eq_baseline", "model"):
        if k in sig:
            clips[k] = level_match(sig[k], mic, sample_rate, gate)[0][start:end]
    # one common gain so every clip stays loudness-matched and below -1 dBFS
    peak = max(float(np.max(np.abs(c))) for c in clips.values())
    common = min(1.0, 10 ** (-1 / 20) / (peak + 1e-30))
    rng = np.random.default_rng(seed)
    names = list(clips)
    labels = [chr(ord("A") + i) for i in range(len(names))]
    order = rng.permutation(len(names))
    key = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for lab, idx in zip(labels, order):
        write_wav(out_dir / f"{lab}.wav", clips[names[idx]] * common, sample_rate, STANDARD_SUBTYPE,
                  protect_peak=False)
        key[lab] = names[idx]
    (out_dir / "KEY_do_not_open_until_rated.json").write_text(
        json.dumps({"seed": seed, "common_gain_db": round(20 * np.log10(common), 3), "key": key}, indent=2) + "\n")
    (out_dir / "ratings.csv").write_text(
        "clip,naturalness_1to5,attack_1to5,body_1to5,harshness_1to5,preference_rank,notes\n"
        + "".join(f"{lab},,,,,,\n" for lab in labels))


def cmd_evaluate(args) -> int:
    prof = Profile.load(args.profile)
    takes = _load_takes(args)
    voicing = _voicing(args)
    reports = []
    for t in takes:
        r = evaluate(prof, t, args.min_improvement, args.resample_profile, band_range_db=args.band_range,
                     voicing=voicing)
        if args.audition_dir:
            d = Path(args.audition_dir)
            if len(takes) > 1:
                d = d / Path(t.pickup.source).stem
            _write_audition(r, d, t.pickup.sample_rate, args.audition_seconds, args.seed)
        r.pop("_signals")
        reports.append(r)
        _print_report(r)
    summary = {"tonegrain_version": __version__, "profile": Path(args.profile).name, "evaluations": reports,
               "pass": all(r["verdict"].get("pass") for r in reports)}
    if args.report:
        Path(args.report).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {args.report}")
    if args.strict and not summary["pass"]:
        return 1
    return 0


def _print_report(r: dict) -> None:
    print(f"\nheld-out: {r['heldout']['pickup']} / {r['heldout']['mic']} ({r['heldout']['duration_s']} s)")
    print(f"{'candidate':<14}{'LSD dB':>9}{'LTAS dB':>9}{'SNR dB':>9}{'onset r':>9}")
    for k, v in r["results"].items():
        print(f"{k:<14}{v['lsd_db']:>9.2f}{v['ltas_error_db']:>9.2f}{v['aligned_snr_db']:>9.2f}"
              f"{v['transient_corr']:>9.3f}")
    fl = r["filter"]
    print(f"filter: {fl['taps']} taps, {fl['phase']}-phase, latency {fl['latency_ms']:.2f} ms, "
          f"peak gain {fl['peak_gain_db']:.1f} dB @ {fl['peak_gain_hz']:.0f} Hz, noise gain {fl['noise_gain_db']:.1f} dB")
    if fl.get("voicing"):
        print("voicing on model: " + ", ".join(f"{k} {v:g}" for k, v in fl["voicing"].items())
              + " (taste controls; the score measures closeness to the mic, not preference)")
    v = r["verdict"]
    if v.get("pass") is None:
        print(f"verdict: n/a ({v.get('note')})")
    else:
        print(f"verdict: {'PASS' if v['pass'] else 'FAIL'} - model beats fitted EQ by "
              f"{v['improvement_over_eq_db']:.2f} dB LSD (needs >= {v['min_improvement_db']:.2f}), "
              f"beats raw pickup by {v['improvement_over_raw_db']:.2f} dB")


# ------------------------------------------------------------------ synth


def cmd_rate_proof(args) -> int:
    from .rateproof import run, write_abx

    take = load_take(args.pickup, args.mic, args.pickup_channel, args.mic_channel)
    r = run(take, args.base_rate, args.train_fraction)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rate-proof.json").write_text(json.dumps(r["report"], indent=2), encoding="utf-8")
    rep = r["report"]
    print(json.dumps(rep, indent=2))
    if args.abx:
        key = write_abx(out / "abx", *r["renders"], take.pickup.sample_rate, args.trials, args.seconds, args.seed)
        (out / "abx-key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
        print(f"ABX set written to {out / 'abx'}; the key is in {out / 'abx-key.json'} (don't open it before listening)")
    return 0


def cmd_synth(args) -> int:
    from .synthetic import make_pair

    out = Path(args.out_dir)
    tr = make_pair(args.seed, args.duration, args.scenario, args.delay, -1 if args.invert else 1)
    ho = make_pair(args.seed + 1, max(args.duration / 2, 5.0), args.scenario, args.delay, -1 if args.invert else 1)
    for prefix, p in (("train", tr), ("heldout", ho)):
        write_wav(out / f"{prefix}_pickup.wav", p.pickup, p.sample_rate)
        write_wav(out / f"{prefix}_mic.wav", p.mic, p.sample_rate)
    write_wav(out / "truth_body_ir.wav", tr.true_ir / max(1.0, float(np.max(np.abs(tr.true_ir))) / 0.9),
              tr.sample_rate, "FLOAT", dither=False)
    (out / "SYNTHETIC_README.txt").write_text(
        "SYNTHETIC DATA generated by `tonegrain synth`. Not a real instrument.\n"
        f"seed={args.seed} scenario={args.scenario} duration={args.duration}s delay={args.delay} samples "
        f"polarity={'inverted' if args.invert else 'normal'} rate=48000 Hz format=24-bit PCM\n"
        "Use it to check the pipeline end to end; it says nothing about how real profiles sound.\n")
    print(f"wrote synthetic train and held-out pairs to {out}/")
    return 0


# ------------------------------------------------------------------ bench / info


def cmd_bench(args) -> int:
    prof = Profile.load(args.profile)
    h = prof.h
    for row in benchmark(h, prof.sample_rate, args.seconds, args.block):
        print(json.dumps(row))
    return 0


def cmd_info(args) -> int:
    prof = Profile.load(args.profile)  # validates checksum and schema
    d = prof.to_json()
    t = d["training"]
    print(f"{prof.name}  [{prof.variant}]  schema v{d['schema_version']}  created {d['created_utc']}")
    print(f"metadata: {json.dumps(prof.metadata)}")
    print(f"filter: {len(prof.h)} taps @ {prof.sample_rate} Hz, {prof.phase}-phase, "
          f"latency {d['filter']['latency_ms']:.2f} ms")
    if t.get("filter_stats"):
        s = t["filter_stats"]
        print(f"peak gain {s['peak_gain_db']:.1f} dB @ {s['peak_gain_hz']:.0f} Hz, noise gain {s['noise_gain_db']:.1f} dB")
    for w in t.get("warnings", []):
        print(f"training warning: {w}")
    if t.get("unreliable_regions_hz"):
        print("low-coherence regions: " + ", ".join(f"{a:.0f}-{b:.0f} Hz" for a, b in t["unreliable_regions_hz"]))
    if t.get("length_sweep"):
        print("length sweep (taps: magnitude error dB):  "
              + "  ".join(f"{r['taps']}: {r['magnitude_error_db']:.2f}" for r in t["length_sweep"]))
    print("profile OK")
    return 0


# ------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tonegrain", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"tonegrain {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-irs", help="one step: pickup + mic recording in, pedal-ready studio and stage IRs out")
    p.add_argument("files", nargs="+", help="the pickup and mic WAVs (roles guessed from names such as "
                   "'07 - DI' / '07 - Mic'), or just the pickup file with --mic")
    p.add_argument("--mic", help="the mic file, when the names don't say which is which")
    p.add_argument("--out-dir", default=".", help="IRs go in OUT_DIR/NAME/ (default: current folder)")
    p.add_argument("--name", help="name for the IRs (default: the take name, e.g. '07')")
    p.add_argument("--taps", type=int, default=PEDAL_TAPS, help=f"IR length in samples (default {PEDAL_TAPS} = 200 ms)")
    p.add_argument("--rate", type=int, default=PEDAL_RATE, help=f"IR sample rate (default {PEDAL_RATE})")
    p.add_argument("--bits", type=int, choices=(16, 24, 32), default=24,
                   help="IR bit depth: 16, 24 or 32 (32-bit float); default 24")
    p.add_argument("--no-stage", action="store_true", help="skip the stage IR")
    p.add_argument("--lowest-note", default="E2", metavar="NOTE",
                   help="the instrument's lowest note, as a name (E1, C2, G3) or in Hz; sets the low-frequency "
                        "limits (default E2, a guitar)")
    p.add_argument("--styles", default="plucked,strummed",
                   help=f"how it is played, comma-separated from {', '.join(STYLES)} (default plucked,strummed)")
    p.add_argument("--low-cut", type=float, metavar="HZ", help="build a low-cut into both IRs")
    p.add_argument("--no-check", action="store_true", help="skip the held-out quality check (faster)")
    p.add_argument("--stage-notch", type=float, nargs="?", const=0.0, metavar="HZ",
                   help="notch the body resonance in the stage IR; bare flag = the strongest resonance found in the take")
    p.add_argument("--stage-notch-db", type=float, default=6.0, metavar="DB", help="stage notch depth (default 6)")
    p.add_argument("--stage-notch-q", type=float, default=6.0, metavar="Q", help="stage notch Q (default 6)")
    p.add_argument("--stage-low-cut", type=float, metavar="HZ", help="a low-cut in the stage IR only")
    p.add_argument("--check-take", nargs=2, metavar=("PICKUP", "MIC"),
                   help="another take of the same instrument and mic: score the written IRs on it "
                        "(the fairest check, since they were not trained on it)")
    p.add_argument("--scale-to-fit", action="store_true",
                   help="if an IR's first sample would clip, scale both IRs down (make-up gain needed) instead of "
                        "keeping the level with a treble all-pass (the default)")
    _add_voicing_args(p)
    p.set_defaults(func=cmd_make_irs)

    p = sub.add_parser("train", help="train a profile from paired pickup/mic recordings")
    _add_take_args(p, True)
    p.add_argument("--name", required=True, help="profile name")
    p.add_argument("--out", required=True, help=f"output profile path (suffix {SUFFIX} added if missing)")
    p.add_argument("--config", help="JSON training settings (see --save-config)")
    p.add_argument("--save-config", help="write the effective settings as JSON for exact reproduction")
    p.add_argument("--instrument"), p.add_argument("--pickup-type"), p.add_argument("--microphone")
    p.add_argument("--position", help="mic position, e.g. '20 cm, 12th fret, on-axis'")
    p.add_argument("--notes")
    p.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE", help="extra metadata; repeatable")
    p.add_argument("--taps", type=int, help="FIR length (default 16384; minimum phase adds no delay, length costs only CPU)")
    p.add_argument("--phase", choices=PHASE_MODES, help="FIR phase (default minimum: live-safe, ~0 latency)")
    p.add_argument("--pre-delay", type=int, help="measured-phase pre-delay in samples (default 64)")
    p.add_argument("--nperseg", type=int, help="Welch segment length (default 32768)")
    p.add_argument("--smoothing", type=float, help="fractional-octave smoothing, e.g. 0.0208 (1/48, default), 0 disables")
    p.add_argument("--reg", type=float, help="absolute regularisation floor relative to mean pickup power (1e-4)")
    p.add_argument("--max-boost", type=float, help="maximum boost in dB above the reference level (15)")
    p.add_argument("--max-cut", type=float, help="maximum cut in dB below the reference level (48)")
    p.add_argument("--fmin", type=float, help="hold gain below this frequency (40 Hz)")
    p.add_argument("--fmax", type=float, help="hold gain above this frequency (18000 Hz)")
    p.add_argument("--low-cut", type=float, metavar="HZ",
                   help="build a 12 dB/octave low-cut into the profile, set below the instrument's lowest "
                        "note (e.g. 70 for guitar, 150 for small high-tuned instruments); off by default")
    p.add_argument("--max-delay-ms", type=float, help="alignment search range (30 ms)")
    p.add_argument("--normalisation", choices=("pickup_rms", "none"),
                   help="pickup_rms (default): output as loud as the pickup; none: raw mic/pickup gain ratio")
    p.add_argument("--stage-variant", action="store_true",
                   help="also write NAME.stage profile with low-mid (80-250 Hz) boost capped for feedback resistance")
    p.add_argument("--stage-max-boost", type=float, help="stage variant boost cap in dB (3)")
    p.add_argument("--no-baseline", action="store_true", help="do not fit the graphic-EQ comparison baseline")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("apply", help="render a recording through a profile (offline)")
    p.add_argument("profile"), p.add_argument("input"), p.add_argument("output")
    p.add_argument("--channel", type=int, default=0, help="input channel (default 0)")
    p.add_argument("--method", choices=METHODS, default="fft")
    p.add_argument("--compensate-latency", action="store_true", help="remove the filter's algorithmic delay")
    p.add_argument("--mix", type=float, default=1.0, help="wet/dry blend 0..1 (default 1 = fully processed)")
    p.add_argument("--trim-db", type=float, default=0.0, help="output trim")
    p.add_argument("--format", choices=SUBTYPES, default="pcm24", help="pcm24 (dithered, default) or float32")
    p.add_argument("--resample-profile", action="store_true", help="allow resampling the filter to the input rate")
    p.add_argument("--baseline", action="store_true", help="render with the profile's fitted EQ baseline instead")
    _add_voicing_args(p)
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("export-ir", help="export a profile's filter as a WAV impulse response")
    p.add_argument("profile"), p.add_argument("output")
    p.add_argument("--rate", type=int, help="resample the IR to this rate (gain preserved)")
    p.add_argument("--taps", type=int, help="truncate (with fade-out) to this many taps, for limited IR loaders")
    p.add_argument("--format", choices=SUBTYPES, default="pcm24")
    p.add_argument("--baseline", action="store_true", help="export the fitted EQ baseline instead")
    _add_voicing_args(p)
    p.set_defaults(func=cmd_export_ir)

    p = sub.add_parser("evaluate", help="score a profile on held-out pairs against raw pickup and fitted EQ")
    p.add_argument("profile")
    _add_take_args(p, True)
    p.add_argument("--min-improvement", type=float, default=0.5,
                   help="LSD margin in dB the model must beat the fitted EQ by to PASS (default 0.5)")
    p.add_argument("--band-range", type=float, default=30.0, metavar="DB",
                   help="score only bands within this many dB of the mic's strongest band (default 30)")
    p.add_argument("--report", help="write the full JSON report here")
    p.add_argument("--audition-dir", help="write randomised, loudness-matched blind A/B clips here")
    p.add_argument("--audition-seconds", type=float, default=20.0, help="clip length (0 = whole take)")
    p.add_argument("--seed", type=int, default=0, help="seed for the blind-test shuffle")
    p.add_argument("--resample-profile", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit with status 1 if any take fails")
    _add_voicing_args(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("rate-proof",
                       help="on a high-rate take (e.g. 96 kHz): compare an IR trained natively at that rate "
                            "with one trained at 48 kHz and converted, plus an optional ABX listening set")
    p.add_argument("--pickup", required=True), p.add_argument("--mic", required=True)
    p.add_argument("--pickup-channel", type=int, default=0), p.add_argument("--mic-channel", type=int, default=0)
    p.add_argument("--out", required=True, help="output folder for the report (and ABX set)")
    p.add_argument("--base-rate", type=int, default=48000, help="the usual training rate (48000)")
    p.add_argument("--train-fraction", type=float, default=0.6, help="share of the take used for training (0.6)")
    p.add_argument("--abx", action="store_true", help="also write an ABX listening set from the held-out part")
    p.add_argument("--trials", type=int, default=8), p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_rate_proof)

    p = sub.add_parser("synth", help="write a deterministic SYNTHETIC train/held-out dataset")
    p.add_argument("out_dir")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--scenario", choices=("guitar", "known_fir"), default="guitar")
    p.add_argument("--delay", type=float, default=57.3, help="mic delay in samples (fractional allowed)")
    p.add_argument("--invert", action="store_true", help="invert mic polarity")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("bench", help="benchmark direct, FFT and partitioned convolution for a profile")
    p.add_argument("profile")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--block", type=int, default=64)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("info", help="validate a profile and print its summary")
    p.add_argument("profile")
    p.set_defaults(func=cmd_info)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

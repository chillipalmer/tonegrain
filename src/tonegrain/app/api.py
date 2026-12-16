"""Logic behind the desktop app's window. No GUI imports, so it is testable headless."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .. import capture, instrument, pedals, pitch
from ..irpack import (IR_LENGTHS_MS, PEDAL_RATE, PEDAL_TAPS, PedalIrOptions, length_guide, make_pedal_irs, pair_files,
                      role_of, take_label, taps_for_ms)

AUDIO_SUFFIXES = {".wav", ".wave", ".aif", ".aiff", ".flac"}


def default_output_dir() -> Path:
    return Path.home() / "Documents" / "ToneGrain IRs"


def settings_path() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "ToneGrain"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "tonegrain"
    return base / "app-settings.json"


def describe_audio(path: str | Path) -> dict:
    """Format and level summary shown in the window for each file."""
    info = sf.info(str(path))
    peak = 0.0
    with sf.SoundFile(str(path)) as f:
        for block in f.blocks(blocksize=1 << 18, dtype="float64", always_2d=True):
            peak = max(peak, float(np.max(np.abs(block))) if block.size else 0.0)
    notes = []
    if info.samplerate != PEDAL_RATE:
        notes.append(f"{info.samplerate} Hz (48 kHz expected)")
    if info.subtype not in ("PCM_24", "FLOAT", "DOUBLE", "PCM_32"):
        notes.append(f"{info.subtype} (24-bit expected)")
    if info.channels > 1:
        notes.append(f"{info.channels} channels: the first is used")
    if peak >= 10 ** (-0.1 / 20):
        notes.append("peaks at full scale: possible clipping")
    return {"path": str(path), "file": Path(path).name, "seconds": round(info.frames / info.samplerate, 1),
            "rate": info.samplerate, "format": info.subtype, "channels": info.channels,
            "peak_dbfs": round(20 * np.log10(peak), 1) if peak > 0 else None, "notes": notes}


class AppApi:
    """Methods the page calls through the web view bridge. Every return value is JSON-able."""

    def __init__(self, notify: Callable[[str, object], None] | None = None,
                 dialogs=None, settings_file: Path | None = None):
        self._notify = notify or (lambda event, data: None)
        self._dialogs = dialogs  # object with open_files() and choose_folder(start)
        self._settings_file = settings_file or settings_path()
        self.pickup: Path | None = None
        self.mic: Path | None = None
        self._busy = False
        self._settings = self._load_settings()
        self._backend = None  # audio backend override (tests)
        self._recorder: capture.Recorder | None = None
        self._run_script: capture.ScriptRun | None = None
        self._take_info: dict | None = None
        self._monitor = None   # monitor.Monitor while headphone listening is on
        self._learner = None
        self._clips: tuple[dict, int] | None = None  # the loaded comparison section (clips, rate)
        self._player = None    # player.LoopPlayer while the comparison loop plays
        self._player_key: str | None = None
        self._inputs_paused = False

    # ---------------------------------------------------------------- settings

    def _load_settings(self) -> dict:
        try:
            return json.loads(self._settings_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save_settings(self) -> None:
        try:
            self._settings_file.parent.mkdir(parents=True, exist_ok=True)
            self._settings_file.write_text(json.dumps(self._settings, indent=2))
        except OSError:
            pass

    def output_dir(self) -> Path:
        return Path(self._settings.get("output_dir") or default_output_dir())

    # ---------------------------------------------------------------- state

    def state(self) -> dict:
        files = {}
        for role, p in (("pickup", self.pickup), ("mic", self.mic)):
            if p is None:
                files[role] = None
                continue
            try:
                files[role] = describe_audio(p)
            except Exception as e:  # unreadable file: show why instead of failing
                files[role] = {"path": str(p), "file": p.name, "error": str(e), "notes": []}
        name = take_label(self.pickup) if self.pickup else ""
        return {"files": files, "suggested_name": name, "output_dir": str(self.output_dir()),
                "options": self._settings.get("options", {}), "busy": self._busy,
                "theme": self._settings.get("theme", "system"),
                "pedal": {"rate": PEDAL_RATE, "taps": PEDAL_TAPS}}

    def set_theme(self, theme: str) -> dict:
        """Light, dark, or follow the system (``system``); remembered between launches."""
        theme = theme if theme in ("light", "dark", "system") else "system"
        self._settings["theme"] = theme
        self._save_settings()
        return {"ok": True, "theme": theme}

    def set_files(self, paths: list[str]) -> dict:
        """Take one or two dropped files and work out which is the pickup and which the mic."""
        paths = [Path(p) for p in paths if p]
        bad = [p.name for p in paths if p.suffix.lower() not in AUDIO_SUFFIXES]
        if bad:
            return {**self.state(), "error": f"Not an audio file: {', '.join(bad)}"}
        if len(paths) == 2:
            try:
                self.pickup, self.mic = pair_files(paths)
            except ValueError:
                self.pickup, self.mic = paths  # names don't say; keep the order and let the user swap
                return {**self.state(), "warning": "The file names don't say which is the pickup and which "
                                                   "is the mic. Check the two boxes and use Swap if needed."}
        elif len(paths) == 1:
            p = paths[0]
            role = role_of(p)
            if role == "mic" or (role is None and self.pickup is not None and self.mic is None):
                self.mic = p
            else:
                self.pickup = p
        elif len(paths) > 2:
            return {**self.state(), "error": "Drop one pair at a time: the pickup file and the mic file."}
        return self.state()

    def set_file(self, role: str, path: str) -> dict:
        if role not in ("pickup", "mic"):
            raise ValueError(role)
        setattr(self, role, Path(path) if path else None)
        return self.state()

    def swap(self) -> dict:
        self.pickup, self.mic = self.mic, self.pickup
        return self.state()

    def clear(self) -> dict:
        self.pickup = self.mic = None
        return self.state()

    # ---------------------------------------------------------------- dialogs

    def browse_files(self) -> dict:
        if self._dialogs is None:
            return self.state()
        picked = self._dialogs.open_files()
        return self.set_files(list(picked)) if picked else self.state()

    def browse_output(self) -> dict:
        if self._dialogs is not None:
            picked = self._dialogs.choose_folder(str(self.output_dir()))
            if picked:
                self._settings["output_dir"] = str(picked)
                self._save_settings()
        return self.state()

    def reveal(self, path: str) -> None:
        if sys.platform == "darwin":
            subprocess.run(["open", "-R", path], check=False)
        elif sys.platform.startswith("linux"):
            subprocess.run(["xdg-open", str(Path(path).parent)], check=False)


    # ---------------------------------------------------------------- recording

    def list_inputs(self) -> dict:
        try:
            devs = capture.list_inputs(self._backend)
        except Exception as e:
            return {"devices": [], "error": f"Can't list audio inputs: {e}"}
        return {"devices": devs, "saved": self._settings.get("inputs")}

    def open_inputs(self, device: int, pickup_channel: int, mic_channel: int, listen_out: int = 0) -> dict:
        """Start metering. Channels are 1-based, as printed on the interface.

        ``listen_out`` > 0 also starts headphone monitoring on that output and the next one."""
        self._stop_player(resume=False)
        self.close_inputs()
        out = {"ok": True}
        try:
            sess = capture.Session(int(device), int(pickup_channel) - 1, int(mic_channel) - 1)
            m = None
            if listen_out:
                from .. import monitor as mon

                m = mon.Monitor(None, sess.device, sess.pickup_channel, sess.mic_channel,
                                int(listen_out) - 1, sess.rate,
                                block=int(self._settings.get("listen_block", mon.default_block())),
                                latency=self._settings.get("listen_latency", mon.LATENCY))
                m.set_volume_db(float(self._settings.get("listen_volume_db", 0.0)))
                m.set_source("filtered")
            rec = capture.Recorder(sess, self._backend, listener=m)
            try:
                rec.monitor()
            except Exception as e:
                if m is None:
                    raise
                # recording must still work without headphones
                out["listen_error"] = f"Headphone listening didn't start: {e}"
                m = None
                rec = capture.Recorder(sess, self._backend)
                rec.monitor()
        except Exception as e:
            return {"ok": False, "error": str(e)}
        self._recorder, self._monitor = rec, m
        self._settings["inputs"] = {"device": int(device), "pickup_channel": int(pickup_channel),
                                    "mic_channel": int(mic_channel), "listen_out": int(listen_out or 0)}
        self._save_settings()
        out["rate"] = sess.rate
        if m is not None:
            out["listen"] = m.status()
        return out

    def set_listen(self, source: str) -> dict:
        if self._monitor is None:
            return {"ok": False}
        self._monitor.set_source(source)
        return {"ok": True, **self._monitor.status()}

    def set_listen_block(self, block: int) -> dict:
        """Headphone buffer size in samples: smaller is less delay, larger is safer against clicks."""
        if self._monitor is None:
            return {"ok": False}
        block = int(block)
        if block not in (16, 32, 64, 128):
            return {"ok": False, "error": "block must be 16, 32, 64 or 128"}
        try:
            self._monitor.rebuild(block)
        except RuntimeError as e:
            return {"ok": False, "error": str(e)}
        self._settings["listen_block"] = block
        self._save_settings()
        return {"ok": True, **self._monitor.status()}

    def set_listen_volume(self, db: float) -> dict:
        if self._monitor is None:
            return {"ok": False}
        self._monitor.set_volume_db(float(db))
        self._settings["listen_volume_db"] = float(db)
        self._save_settings()
        return {"ok": True}

    def close_inputs(self) -> None:
        self._stop_player(resume=False)
        if self._run_script is not None and not self._run_script.done.is_set():
            self._run_script.cancel()
            self._run_script.done.wait(2)
        self._monitor = None
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None

    def meters(self) -> dict:
        if self._recorder is None:
            return {"open": False}
        out = {"open": True, **self._recorder.meters()}
        if self._run_script is not None and not self._run_script.done.is_set():
            out["script"] = self._run_script.status()
        if self._monitor is not None:
            try:
                if self._monitor.check_health():  # remember the block that works on this computer
                    self._settings["listen_block"] = self._monitor.block
                    self._save_settings()
            except Exception as e:
                out["listen_error"] = f"Headphone listening stopped: {e}"
            out["listen"] = self._monitor.status()
        return out

    def level_check_start(self) -> dict:
        if self._recorder is None:
            return {"ok": False, "error": "Choose the inputs first."}
        self._recorder.reset_hold()
        return {"ok": True}

    def level_check_result(self) -> dict:
        if self._recorder is None:
            return {"ok": False, "error": "Choose the inputs first."}
        p, m = self._recorder.held()
        adv = [capture.level_advice(p.peak_db, p.clipped, "Pickup"),
               capture.level_advice(m.peak_db, m.clipped, "Mic")]
        return {"ok": all(a["ok"] for a in adv), "pickup": {**p.to_dict(), **adv[0]},
                "mic": {**m.to_dict(), **adv[1]}}

    def note_listen_start(self) -> dict:
        """Start listening for the player's lowest note (a few seconds, nothing saved)."""
        if self._recorder is None:
            return {"ok": False, "error": "Choose the inputs first, then play your lowest note."}
        if self._recorder.taking:
            return {"ok": False, "error": "Not while recording."}
        self._recorder.sniff_start()
        return {"ok": True}

    def note_listen_result(self) -> dict:
        """Stop listening and name the lowest note heard (on the pickup, or the mic if the pickup was silent)."""
        if self._recorder is None:
            return {"ok": False, "error": "Choose the inputs first."}
        pickup, mic = self._recorder.sniff_stop()
        rate = self._recorder.session.rate
        r = pitch.lowest_note(pickup, rate)
        if not r["ok"] and len(mic) and float(np.max(np.abs(pickup), initial=0.0)) < 10 ** (-60 / 20):
            r = pitch.lowest_note(mic, rate)
        return r

    def script(self, minutes: float = 1.0, styles: list[str] | None = None) -> list[dict]:
        return [{"seconds": s.seconds, "title": s.title, "detail": s.detail, "silent": s.silent}
                for s in capture.playing_script(minutes, tuple(styles or ("plucked", "strummed")))]

    def ir_lengths(self) -> list[dict]:
        """The IR lengths on offer, each with its likely loader latency and what it buys."""
        return [length_guide(ms) for ms in IR_LENGTHS_MS]

    def pedal_choices(self) -> list[dict]:
        """Every pedal with its lengths; each length carries its latency and what it buys."""
        out = []
        for p in pedals.PEDALS:
            d = p.to_dict()
            for ln in d["lengths"]:
                g = length_guide(ln["ms"])
                ln.setdefault("latency_ms", g["latency_ms"])
                ln["latency_source"] = "published" if ln["taps"] in dict(p.latency_ms) else "typical"
                ln["text"] = g["text"]
            out.append(d)
        return out

    def instrument_choices(self) -> dict:
        """Presets, the notes for the lowest-note picker, and the playing styles."""
        return {"presets": [{"key": p.key, "label": p.label, "lowest_hz": round(instrument.note_hz(p.lowest), 2),
                             "styles": list(p.styles)} for p in instrument.PRESETS],
                "notes": instrument.note_choices(), "styles": list(instrument.STYLES)}

    def instrument_info(self, raw_options: dict) -> dict:
        """Limits, suggested low-cut and setup tips for the lowest note and styles in ``raw_options``."""
        try:
            return {"ok": True, **instrument.describe(self.setup_from(raw_options or {}))}
        except (TypeError, ValueError) as e:
            return {"ok": False, "error": str(e)}

    def start_take(self, raw_options: dict, minutes: float = 1.0) -> dict:
        if self._recorder is None:
            return {"started": False, "error": "Choose the inputs first."}
        if self._busy:
            return {"started": False, "error": "Already working."}
        self._stop_player()
        try:
            opts = self.options_from(raw_options or {})
        except (TypeError, ValueError) as e:
            return {"started": False, "error": f"Check the settings: {e}"}
        if not opts.name:
            parts = [x for x in (opts.instrument, opts.microphone) if x]
            opts.name = " - ".join(parts + [time.strftime("%Y-%m-%d %H%M")]) if parts \
                else "Take " + time.strftime("%Y-%m-%d %H%M")
        opts.name = self.free_name(opts.name)  # a new recording never lands in an existing folder
        self._settings["options"] = {k: v for k, v in (raw_options or {}).items() if k != "name"}
        self._save_settings()
        self._busy = True
        steps = capture.playing_script(minutes, opts.setup.styles)
        run = capture.ScriptRun(self._recorder, steps, coverage_low_hz=opts.setup.limits.coverage_low_hz)
        self._run_script = run
        self._learner = None
        if self._monitor is not None:
            from .. import monitor as mon

            self._monitor.reset()
            self._learner = mon.MorphLearner(self._recorder, run, self._monitor, opts.train_settings(),
                                             self._recorder.session.rate, opts.voicing())
        run.start()
        if self._learner is not None:
            self._learner.start()
        threading.Thread(target=self._after_take, args=(run, steps, opts), daemon=True).start()
        return {"started": True, "total": run.total_seconds, "name": opts.name}

    def cancel_take(self) -> None:
        if self._run_script is not None:
            self._run_script.cancel()

    def _after_take(self, run: "capture.ScriptRun", steps, opts: PedalIrOptions) -> None:
        run.done.wait()
        if run.cancelled:
            self._busy = False
            self._notify("take_cancelled", None)
            return
        pickup, mic, overflows = run.result
        rate = self._recorder.session.rate if self._recorder else capture.CAPTURE_RATE
        from ..irpack import _safe_name

        name = _safe_name(opts.name)
        raw_dir = self.output_dir() / name / "recording"
        try:
            p_path, m_path = capture.save_take(raw_dir, name, pickup, mic, rate)
        except Exception as e:
            self._busy = False
            self._notify("failed", f"Couldn't save the recording: {e}")
            return
        levels = capture.noise_and_peaks(pickup, mic, rate, steps)
        problems = []
        if overflows:
            problems.append(f"The interface dropped audio {overflows} time(s). Close other apps and record again.")
        for key, label in (("pickup", "Pickup"), ("mic", "Mic")):
            lv = levels[key]
            if lv["clipped"]:
                problems.append(f"{label} clipped during the take. Turn its gain down a few dB and record again.")
            elif lv["peak_db"] is not None and lv["peak_db"] < -40:
                problems.append(f"{label} is nearly silent (peak {lv['peak_db']} dBFS). Check the input.")
        notes = [n for key, label in (("pickup", "Pickup"), ("mic", "Mic"))
                 if levels[key]["noise_rms_db"] is not None and levels[key]["peak_db"] is not None
                 for n in [capture.noise_check(levels[key]["noise_rms_db"], levels[key]["peak_db"], label)] if n]
        cov = run.coverage.summary()
        if cov["needed"] and not cov["complete"]:
            hz = ", ".join(f"{h / 1000:.1f} kHz" if h >= 1000 else f"{h:.0f} Hz" for h in cov["weak_hz"])
            notes.append(f"Learned {cov['learned']} of {cov['needed']} frequency bands; still settling: {hz}. "
                         "The IRs are usable; a longer take (2 minutes) would firm these up.")
        coverage = {k: cov[k] for k in ("learned", "needed", "complete", "weak_hz", "active_seconds")}
        coverage["topups"] = run.topups
        coverage["bands"] = [{k: b[k] for k in ("hz", "state", "uncertainty_db")} for b in cov["bands"]]
        self._take_info = {"raw": [str(p_path), str(m_path)], "levels": levels, "notes": notes,
                           "steps": run.step_report, "coverage": coverage}
        try:
            import json as _json

            (raw_dir / "take.json").write_text(_json.dumps({
                "instrument": opts.instrument, "microphone": opts.microphone,
                "instrument_setup": opts.setup.to_dict(), "rate": rate,
                "inputs": self._settings.get("inputs"), "overflows": overflows,
                "levels": levels, "steps": run.step_report, "coverage": coverage}, indent=2) + "\n")
        except OSError:
            pass
        self._notify("take_done", {**self._take_info, "problems": problems})
        if problems:
            self._busy = False
            return
        self.pickup, self.mic = p_path, m_path
        opts.name = name
        if self._learner is not None:  # hear the final filter while the IRs are made
            threading.Thread(target=self._learner.finish, args=(pickup, mic), daemon=True).start()
        self._run(p_path, m_path, opts)

    # ---------------------------------------------------------------- the work

    @staticmethod
    def length_from(raw: dict) -> dict:
        """The pedal, sample rate, bit depth and IR length (in samples at that rate) from the options."""
        p = pedals.pedal(raw.get("pedal"))
        rate, bits, lengths, default = p.rate, p.bits, p.lengths, p.default
        if p.key == pedals.OTHER:  # the rate and bit depth are chosen by hand
            def pick(key, choices, fallback):
                try:
                    v = int(float(raw.get(key)))
                except (TypeError, ValueError):
                    return fallback
                return v if v in choices else fallback

            rate = pick("ir_rate", pedals.OTHER_RATES, p.rate)
            bits = pick("ir_bits", pedals.OTHER_BITS, p.bits)
            lengths = pedals.other_lengths(rate)
            default = taps_for_ms(p.ms(p.default), rate)
        taps = raw.get("ir_taps")
        taps = int(float(taps)) if taps not in (None, "") else None
        if taps is None and raw.get("ir_ms") not in (None, ""):  # settings saved before the pedal menu
            taps = taps_for_ms(float(raw["ir_ms"]), rate)
        if taps not in lengths:
            taps = default
        return {"pedal": p.key, "rate": rate, "bits": bits, "taps": taps}

    @staticmethod
    def setup_from(raw: dict) -> "instrument.InstrumentSetup":
        """The lowest note (a note name or Hz) and the ticked playing styles; a guitar when not given."""
        lowest = raw.get("lowest_hz")
        styles = tuple(s for s in instrument.STYLES if raw.get(f"style_{s}"))
        if lowest in (None, ""):
            lowest = instrument.GUITAR_LOWEST_HZ
        if not any(f"style_{s}" in raw for s in instrument.STYLES):
            styles = ("plucked", "strummed")
        return instrument.InstrumentSetup(lowest, styles)

    @classmethod
    def options_from(cls, raw: dict) -> PedalIrOptions:
        def num(key):
            v = raw.get(key)
            if v in (None, "", False):
                return None
            return float(v)

        return PedalIrOptions(
            name=str(raw.get("name") or "").strip(),
            instrument=str(raw.get("instrument") or "").strip(),
            microphone=str(raw.get("microphone") or "").strip(),
            stage=bool(raw.get("stage", True)),
            low_cut_hz=num("low_cut_hz") if raw.get("low_cut_on") else None,
            quack_cut_db=num("quack_cut_db") if raw.get("quack_on") else None,
            quack_hz=num("quack_hz") if raw.get("quack_on") else None,
            air_db=num("air_db") if raw.get("air_on") else None,
            air_hz=num("air_hz") if raw.get("air_on") else None,
            strength=(num("strength") if num("strength") is not None else 100.0) / 100,
            stage_notch=bool(raw.get("stage_notch_on")),
            stage_notch_hz=num("stage_notch_hz") if raw.get("stage_notch_on") else None,
            stage_notch_db=num("stage_notch_db") or 6.0,
            stage_low_cut_hz=num("stage_low_cut_hz") if raw.get("stage_low_cut_on") else None,
            check_holdout=bool(raw.get("check", True)),
            **cls.length_from(raw),
            keep_level=bool(raw.get("keep_level", True)),
            setup=cls.setup_from(raw),
        )

    def make(self, raw_options: dict) -> dict:
        """Start making IRs on a worker thread; progress arrives through ``notify``."""
        if self._busy:
            return {"started": False, "error": "Already working."}
        if not (self.pickup and self.mic):
            return {"started": False, "error": "Add both the pickup and the mic recording first."}
        try:
            opts = self.options_from(raw_options or {})
        except (TypeError, ValueError) as e:
            return {"started": False, "error": f"Check the settings: {e}"}
        if not opts.name:
            from ..irpack import take_label

            opts.name = take_label(self.pickup)
        opts.name = self.free_name(opts.name)  # never overwrite IRs made earlier
        keep = {k: v for k, v in (raw_options or {}).items() if k != "name"}
        self._settings["options"] = keep
        self._save_settings()
        self._busy = True
        t = threading.Thread(target=self._run, args=(self.pickup, self.mic, opts), daemon=True)
        t.start()
        return {"started": True}

    # ---------------------------------------------------------------- listening comparison

    def audition_sections(self, out_dir: str) -> dict:
        from .. import audition

        try:
            return {"ok": True, **audition.sections(out_dir)}
        except (OSError, ValueError, StopIteration) as e:
            return {"ok": False, "error": str(e) or "no IRs in that folder"}

    def audition_load(self, out_dir: str, pickup: str, mic: str, start: float, end: float) -> dict:
        """Prepare the section as each source, aligned and loudness-matched, for audition_play."""
        from .. import audition

        self._stop_player()
        try:
            clips = audition.render(out_dir, pickup, mic, float(start), float(end))
        except (OSError, ValueError, StopIteration) as e:
            return {"ok": False, "error": str(e)}
        sr = audition.read_channel(pickup).sample_rate
        self._clips = (clips, sr)
        return {"ok": True, "rate": sr, "order": [k for k in audition.SOURCES if k in clips],
                "labels": {k: audition.LABELS[k] for k in clips}}

    # The loop plays here, not in the page: the page can only reach the computer's default
    # output, and the player wants to hear it on the interface chosen on the first screen.

    def _interface(self) -> int | None:
        if self._recorder is not None:
            return self._recorder.session.device
        saved = self._settings.get("inputs") or {}
        return saved.get("device")

    def audition_outputs(self) -> dict:
        """Where the comparison can play, and which one is chosen."""
        from .. import player

        dev = self._interface()
        try:
            choices = player.output_choices(dev, self._backend)
        except Exception as e:
            return {"outputs": [{"id": player.DEFAULT, "label": "This computer's sound output"}],
                    "selected": player.DEFAULT, "error": str(e)}
        ids = [c["id"] for c in choices]
        chosen = self._settings.get("audition_output")
        if chosen not in ids:
            saved = self._settings.get("inputs") or {}
            listen = f"{dev}:{saved.get('listen_out')}" if saved.get("device") == dev and saved.get("listen_out") else None
            chosen = listen if listen in ids else ids[0]
        return {"outputs": choices, "selected": chosen}

    def audition_set_output(self, output_id: str) -> dict:
        self._settings["audition_output"] = str(output_id)
        self._save_settings()
        if self._player is not None:
            key = self._player_key
            return self.audition_play(key)
        return {"ok": True}

    def audition_play(self, source: str) -> dict:
        from .. import player

        if self._clips is None:
            return {"ok": False, "error": "Nothing loaded to play."}
        if self._recorder is not None and self._recorder.taking:
            return {"ok": False, "error": "Not while recording."}
        self._stop_player()
        output_id = self.audition_outputs()["selected"]
        device, _ = player.parse(output_id)
        clips, sr = self._clips
        # the interface's input stream is paused while the loop plays on it: two streams on one
        # device can starve each other, and the headphones shouldn't mix the live pickup in
        if self._recorder is not None and device is not None and device == self._recorder.session.device:
            self._recorder.close()
            self._inputs_paused = True
        p = player.LoopPlayer(clips, sr, output_id, self._backend)
        try:
            p.start(source if source in clips else next(iter(clips)))
        except Exception as e:
            self._stop_player()
            return {"ok": False, "error": f"Couldn't play on that output: {e}"}
        self._player, self._player_key = p, source
        return {"ok": True, "output": output_id}

    def audition_select(self, source: str) -> dict:
        self._player_key = source
        if self._player is not None:
            self._player.select(source)
        return {"ok": True}

    def audition_stop(self) -> dict:
        self._stop_player()
        return {"ok": True}

    def _stop_player(self, resume: bool = True) -> None:
        p, self._player = self._player, None
        if p is not None:
            p.stop()
        if self._inputs_paused:
            self._inputs_paused = False
            if resume and self._recorder is not None:
                try:
                    self._recorder.monitor()
                except Exception:
                    pass

    def audition_save(self, out_dir: str, entry: dict) -> dict:
        from .. import audition

        try:
            path = audition.save_ratings(out_dir, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **(entry or {})})
        except (OSError, ValueError, StopIteration) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "path": str(path)}

    def free_name(self, name: str) -> str:
        """``name``, or ``name (2)``, ``(3)``... so that no existing folder in the output folder is reused."""
        from ..irpack import _safe_name

        base = _safe_name(name)
        out, n = base, 2
        while (self.output_dir() / out).exists():
            out, n = f"{base} ({n})", n + 1
        return out

    def earlier_take(self, instrument: str, microphone: str, exclude: list[Path]) -> tuple[str, str] | None:
        """The newest other recorded take of the same instrument and mic, as (pickup, mic) paths.

        Takes are matched on the instrument and microphone typed for them; with
        no instrument typed there is nothing to match on.
        """
        import json as _json

        key = (instrument.strip().casefold(), microphone.strip().casefold())
        if not key[0]:
            return None
        skip = {Path(p).resolve().parent for p in exclude}
        best = None
        for info in self.output_dir().glob("*/recording/take.json"):
            rec = info.parent
            if rec.resolve() in skip:
                continue
            try:
                d = _json.loads(info.read_text())
            except (OSError, ValueError):
                continue
            if (str(d.get("instrument") or "").strip().casefold(),
                    str(d.get("microphone") or "").strip().casefold()) != key:
                continue
            di, mic = sorted(rec.glob("* - DI.wav")), sorted(rec.glob("* - Mic.wav"))
            if len(di) != 1 or len(mic) != 1:
                continue
            t = info.stat().st_mtime
            if best is None or t > best[0]:
                best = (t, str(di[0]), str(mic[0]))
        return (best[1], best[2]) if best else None

    # ---------------------------------------------------------------- library

    def library_list(self) -> dict:
        from .. import library

        return {"ok": True, "root": str(self.output_dir()), **library.scan(self.output_dir())}

    def library_open(self, path: str) -> dict:
        from .. import library

        try:
            r = library.result_of(path)
        except (OSError, ValueError) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "result": r, "entry": library.describe(path)}

    def library_notes(self, path: str, notes: str) -> dict:
        from .. import library

        try:
            library.set_notes(path, notes)
        except OSError as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True}

    def library_favourite(self, path: str, on: bool = True) -> dict:
        from .. import library

        try:
            library.set_favourite(self.output_dir(), path, bool(on))
        except (OSError, ValueError) as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True}

    def library_remake(self, path: str, raw_options: dict) -> dict:
        """Re-export the take behind ``path`` with new options, as a new version beside it."""
        import json as _json

        from .. import library

        if self._busy:
            return {"started": False, "error": "Already working."}
        rec_files = library.recording_of(path)
        if rec_files is None:
            return {"started": False, "error": "The recording for these IRs isn't in its folder any more, so they can't be remade."}
        try:
            opts = self.options_from(raw_options or {})
            vdir, name = library.next_version(path)
        except (TypeError, ValueError) as e:
            return {"started": False, "error": f"Check the settings: {e}"}
        sp = next(Path(path).glob("*" + library.SETTINGS_SUFFIX), None)
        saved = _json.loads(sp.read_text()) if sp else {}
        orig = saved.get("options") or {}
        opts.name = name
        opts.instrument = orig.get("instrument") or opts.instrument
        opts.microphone = orig.get("microphone") or opts.microphone
        # the recording's own instrument; IRs made before instruments were described were all guitar-tuned
        opts.setup = instrument.InstrumentSetup.from_dict(saved.get("instrument_setup")) if sp else opts.setup
        self._busy = True
        threading.Thread(target=self._run, args=(Path(rec_files[0]), Path(rec_files[1]), opts, vdir),
                         daemon=True).start()
        return {"started": True, "name": name}

    def _run(self, pickup: Path, mic: Path, opts: PedalIrOptions, out_root: Path | None = None) -> None:
        if opts.check_holdout and opts.check_take is None:
            try:
                opts.check_take = self.earlier_take(opts.instrument, opts.microphone, [pickup, mic])
            except OSError:
                pass
        try:
            r = make_pedal_irs(pickup, mic, out_root or self.output_dir(), opts, log=lambda m: self._notify("log", m))
        except Exception as e:
            self._busy = False
            self._notify("log", traceback.format_exc())
            self._notify("failed", str(e))
            return
        self._busy = False
        self._notify("done", {
            "out_dir": str(r.out_dir),
            "files": [str(f) for f in r.files],
            "makeup_gain_db": r.makeup_gain_db,
            "check": r.check,
            "cross_check": r.cross_check,
            "peak_fit_hz": r.peak_fit_hz,
            "suggested_notch_hz": r.suggested_notch_hz,
            "headroom": r.headroom,
            "stage_shaping": r.stage_shaping,
            "truncation": r.truncation,
            "length": r.length,
            "spectra": r.spectra,
            "curves": r.curves,
            "warnings": r.warnings + ((self._take_info or {}).get("notes") or []),
            "recording": (self._take_info or {}).get("raw"),
            "coverage": (self._take_info or {}).get("coverage"),
        })
        self._take_info = None

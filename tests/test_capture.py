"""Built-in recording, driven by a fake audio backend (no hardware). SYNTHETIC data only."""

import threading
import time

import numpy as np
import pytest
import soundfile as sf

from tonegrain import capture
from tonegrain.app.api import AppApi
from tonegrain.synthetic import make_pair


class FakeStream:
    def __init__(self, backend, device, channels, samplerate, dtype, latency, callback, **kw):
        self.b, self.channels, self.samplerate, self.callback = backend, channels, samplerate, callback
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        block, i = 960, 0
        src = self.b.source
        while not self._stop.is_set():
            frames = np.zeros((block, self.channels), dtype=np.float32)
            idx = (np.arange(block) + i) % len(src)
            frames[:, self.b.pickup_ch] = src[idx, 0] * self.b.gain[0]
            frames[:, self.b.mic_ch] = src[idx, 1] * self.b.gain[1]
            self.callback(frames, block, None, None)
            i += block
            time.sleep(block / self.samplerate / self.b.speed)

    def stop(self):
        self._stop.set()

    def close(self):
        pass


class FakeBackend:
    def __init__(self, gain=(1.0, 1.0), speed=1.0):
        pair = make_pair(seed=51, duration_s=10.0, scenario="guitar")
        src = np.stack([pair.pickup, pair.mic], axis=1)
        self.source = (src / np.max(np.abs(src), axis=0) * 10 ** (-9 / 20)).astype(np.float32)
        self.pickup_ch, self.mic_ch = 0, 3
        self.gain, self.speed = gain, speed

    def query_devices(self):
        return [{"name": "Built-in mic", "max_input_channels": 1, "default_samplerate": 48000.0},
                {"name": "Test interface", "max_input_channels": 4, "default_samplerate": 44100.0}]

    def InputStream(self, **kw):
        return FakeStream(self, **kw)


def test_level_advice_directions():
    assert capture.level_advice(-9, False, "Mic")["ok"]
    assert capture.level_advice(-2, False, "Mic")["action"] == "down"
    assert capture.level_advice(-30, False, "Mic") == {**capture.level_advice(-30, False, "Mic"), "action": "up", "db": 21}
    assert capture.level_advice(-0.1, True, "Mic")["action"] == "down"
    assert "No signal" in capture.level_advice(-90, False, "Mic")["text"]


def test_script_covers_the_guide_and_lasts_about_a_minute():
    steps = capture.playing_script(1)
    assert steps[0].silent and steps[0].seconds >= 5
    playing = sum(s.seconds for s in steps if not s.silent)
    assert 60 <= playing <= 85
    titles = " ".join(s.title.lower() for s in steps)
    for word in ("single notes", "chords", "soft", "loud", "fingerpicking", "muted"):
        assert word in titles
    assert sum(s.seconds for s in capture.playing_script(2) if not s.silent) > 1.8 * playing - 20


def test_recorder_is_sample_locked_and_lossless(tmp_path):
    be = FakeBackend()
    r = capture.Recorder(capture.Session(1, 0, 3), be)
    r.monitor()
    time.sleep(0.2)
    r.start_take()
    time.sleep(0.5)
    p, m, over = r.stop_take()
    r.close()
    assert len(p) == len(m) > 0 and over == 0
    # the pair keeps its exact sample relationship
    src = be.source
    k = int(np.argmin([np.sum((src[(np.arange(len(p)) + o) % len(src), 0] - p) ** 2) for o in range(0, len(src), 960)])) * 960
    np.testing.assert_array_equal(src[(np.arange(len(m)) + k) % len(src), 1], m)
    a, b = capture.save_take(tmp_path, "t", p, m, 48000)
    assert sf.info(str(a)).subtype == "FLOAT"
    np.testing.assert_array_equal(sf.read(str(a), dtype="float32")[0], p)  # bit-exact on disk


def test_level_check_through_the_app(tmp_path):
    api = AppApi(settings_file=tmp_path / "s.json")
    be = FakeBackend(gain=(1.0, 10 ** (12 / 20)))  # mic 12 dB too hot (peaks at +3 dBFS -> clips)
    tone = np.sin(2 * np.pi * 440 * np.arange(48000) / 48000) * 10 ** (-9 / 20)
    be.source = np.stack([tone, tone], axis=1).astype(np.float32)  # steady level: deterministic check
    api._backend = be
    devs = api.list_inputs()["devices"]
    assert [d["usable"] for d in devs] == [False, True]
    assert api.open_inputs(1, 1, 4)["ok"]
    api.level_check_start()
    time.sleep(1.5)
    r = api.level_check_result()
    api.close_inputs()
    assert r["pickup"]["ok"] and not r["mic"]["ok"] and r["mic"]["action"] == "down"
    assert api.open_inputs(1, 2, 2)["ok"] is False  # same channel twice is refused


def test_guided_take_makes_irs_and_keeps_the_raw_recording(tmp_path, monkeypatch):
    short = [capture.Step(1.0, "Stay quiet", "", silent=True), capture.Step(3.0, "Play", "")]
    monkeypatch.setattr(capture, "playing_script", lambda minutes=1.0: short)
    events, done = [], threading.Event()

    def notify(ev, data):
        events.append((ev, data))
        if ev in ("done", "failed"):
            done.set()

    api = AppApi(notify, settings_file=tmp_path / "s.json")
    api._settings["output_dir"] = str(tmp_path / "irs")
    api._backend = FakeBackend()
    assert api.open_inputs(1, 1, 4)["ok"]
    r = api.start_take({"name": "rec test", "check": True})
    assert r["started"]
    time.sleep(1.5)
    assert api.meters()["script"]["title"] == "Play"
    assert done.wait(60), events[-3:]
    api.close_inputs()
    kinds = [e for e, _ in events]
    assert "take_done" in kinds and kinds[-1] == "done"
    take = dict(events)["take_done"]
    assert not take["problems"]
    raw = tmp_path / "irs" / "rec test" / "recording"
    for f in ("rec test - DI.wav", "rec test - Mic.wav"):
        i = sf.info(str(raw / f))
        assert i.samplerate == 48000 and i.subtype == "FLOAT" and i.frames > 3.5 * 48000
    assert sf.info(str(tmp_path / "irs" / "rec test" / "rec test - studio.wav")).frames == 9600
    assert dict(events)["done"]["recording"]


def test_take_name_uses_instrument_and_microphone(tmp_path, monkeypatch):
    short = [capture.Step(0.5, "Stay quiet", "", silent=True), capture.Step(0.5, "Play", "")]
    monkeypatch.setattr(capture, "playing_script", lambda minutes=1.0: short)
    api = AppApi(settings_file=tmp_path / "s.json")
    api._settings["output_dir"] = str(tmp_path / "irs")
    api._backend = FakeBackend()
    assert api.open_inputs(1, 1, 4)["ok"]
    r = api.start_take({"instrument": "Cavaquinho", "microphone": "SDC 20 cm", "check": False})
    api._run_script.done.wait(10)
    api.close_inputs()
    assert r["name"].startswith("Cavaquinho - SDC 20 cm - ")
    assert api.options_from({"instrument": " Steel "}).instrument == "Steel"


class _ScriptedRecorder:
    """Feeds ScriptRun block levels from a function of (fake) time."""

    def __init__(self, level_at, clock):
        self.session = capture.Session(0, 0, 1)
        self.level_at, self.clock = level_at, clock
        self.blocks, self._last = [], 0.0

    def start_take(self):
        self.blocks = []

    def block_levels(self, start=0):
        now = self.clock()
        while self._last + 0.02 <= now:  # 20 ms blocks
            self._last += 0.02
            self.blocks.append((960, self.level_at(self._last)))
        return self.blocks[start:]

    def stop_take(self):
        return np.zeros(1), np.zeros(1), 0


def _run_fake(level_at):
    t = [0.0]
    clock = lambda: t[0]
    sleep = lambda dt: t.__setitem__(0, t[0] + dt)
    steps = [capture.Step(2, "quiet", "", silent=True), capture.Step(10, "soft chords", ""),
             capture.Step(5, "loud", "")]
    rec = _ScriptedRecorder(level_at, clock)
    run = capture.ScriptRun(rec, steps, clock=clock, sleep=sleep, rate=48000)
    run.recorder.start_take()
    run._t0 = run._step_t0 = 0.0
    run._run()
    return run.step_report


def test_steps_hold_until_enough_playing():
    noise, playing = 1e-4, 1e-2
    # plays throughout: no step is extended
    rep = _run_fake(lambda t: noise if t < 2 else playing)
    assert [r["extended"] for r in rep] == [False, False, False]
    assert rep[1]["seconds"] == pytest.approx(10, abs=0.1)
    # waits 6 s before starting the soft chords: that step holds until 7 s of playing (max 16 s)
    rep = _run_fake(lambda t: noise if t < 2 or 2 <= t < 8 else playing)
    assert rep[1]["extended"] and rep[1]["seconds"] == pytest.approx(13, abs=0.2)
    assert rep[1]["active_seconds"] >= 7
    # never plays: moves on at the cap (60 % longer)
    rep = _run_fake(lambda t: noise)
    assert rep[1]["seconds"] == pytest.approx(16, abs=0.2) and rep[2]["seconds"] == pytest.approx(8, abs=0.2)

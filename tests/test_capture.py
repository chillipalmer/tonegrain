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
    assert 60 <= playing <= 100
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
    monkeypatch.setattr(capture, "playing_script", lambda minutes=1.0, styles=(): short)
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
    monkeypatch.setattr(capture, "playing_script", lambda minutes=1.0, styles=(): short)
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

    def new_audio(self):
        return None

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


# ---------------------------------------------------------------- band coverage and top-ups

from scipy.signal import butter, sosfilt  # noqa: E402

from tonegrain import coverage  # noqa: E402

RATE = 48000


def _pair(seconds, seed=0, wobble_from=None):
    """White-noise 'pickup' and a fixed-EQ 'mic'. With ``wobble_from`` the mic's top octaves
    swing by +/-6 dB between alternate 3 s chunks, as an unsettled band would."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    p = 0.05 * rng.standard_normal(n)
    lo = sosfilt(butter(2, 2000, "low", fs=RATE, output="sos"), p)
    hi = sosfilt(butter(4, 5000, "high", fs=RATE, output="sos"), p)
    g = np.ones(n)
    if wobble_from is not None:
        t = np.arange(n) / RATE
        g = np.where((t >= wobble_from) & ((t // 3).astype(int) % 2 == 1), 4.0, 1.0)
    return np.stack([p, lo + 0.5 * p + hi * g], axis=1)


def test_coverage_settles_on_steady_playing():
    c = coverage.BandCoverage(RATE)
    x = _pair(20)
    c.feed(x[:RATE], None)  # opening second: not playing yet, skipped
    assert c.active_seconds == 0
    c.feed(x[RATE:], 1e-3)
    s = c.summary()
    assert s["complete"] and s["learned"] == s["needed"] >= 18
    assert c.weakest_region() is None


def test_coverage_finds_the_unsettled_region():
    c = coverage.BandCoverage(RATE)
    c.feed(_pair(30, wobble_from=0), 1e-3)
    s = c.summary()
    assert not s["complete"] and min(s["weak_hz"]) >= 2500
    assert c.weakest_region().key == "air"
    # quiet bands are not asked for
    c2 = coverage.BandCoverage(RATE)
    x = _pair(12)
    x[:, 1] = sosfilt(butter(8, 1000, "low", fs=RATE, output="sos"), x[:, 1])
    c2.feed(x, 1e-3)
    states = {b["hz"]: b["state"] for b in c2.bands()}
    assert states[10079.0] == "quiet" and c2.summary()["complete"]


class _AudioRecorder(_ScriptedRecorder):
    """Like _ScriptedRecorder, but also hands out the audio itself."""

    def __init__(self, audio, clock):
        self.audio, self._sent = audio, 0
        lv = lambda t: float(np.sqrt(np.mean(audio[int(t * RATE) - 960:int(t * RATE), 0] ** 2)))
        super().__init__(lv, clock)

    def new_audio(self):
        end = min(int(self.clock() * RATE), len(self.audio))
        out, self._sent = self.audio[self._sent:end], end
        return out if len(out) else None


def _run_topup(audio):
    t = [0.0]
    clock = lambda: t[0]
    sleep = lambda dt: t.__setitem__(0, t[0] + dt)
    steps = [capture.Step(2, "quiet", "", silent=True, kind="noise"), capture.Step(20, "play", ""),
             capture.Step(4, "Let it ring", "", kind="ring"),
             capture.Step(1, "still", "", silent=True, kind="still")]
    run = capture.ScriptRun(_AudioRecorder(audio, clock), steps, clock=clock, sleep=sleep, rate=RATE)
    run.recorder.start_take()
    run._t0 = run._step_t0 = 0.0
    run._run()
    return run


def test_topups_only_when_bands_are_unsettled():
    quiet = np.zeros((2 * RATE, 2))
    run = _run_topup(np.concatenate([quiet + 1e-5, _pair(80)]))
    assert run.topups == 0 and [s.kind for s in run.steps] == ["noise", "play", "ring", "still"]
    assert run.step_report[1]["bands_learned"].split("/")[0] == run.step_report[1]["bands_learned"].split("/")[1]

    run = _run_topup(np.concatenate([quiet + 1e-5, _pair(80, wobble_from=0)]))
    assert run.topups == capture.MAX_TOPUPS
    kinds = [s.kind for s in run.steps]
    assert kinds == ["noise", "play", "topup", "topup", "ring", "still"]
    assert run.steps[2].title == "More sparkle"
    assert [r["seconds"] for r in run.step_report[2:4]] == [pytest.approx(15, abs=0.1)] * 2

    # the gap closes during the first top-up: it ends early and no second one is added
    run = _run_topup(np.concatenate([quiet + 1e-5, _pair(22, wobble_from=0), _pair(60, seed=1)]))
    assert run.topups == 1
    assert capture.TOPUP_MIN_SECONDS <= run.step_report[2]["seconds"] < 15


def test_ring_out_is_not_held_for_playing():
    t = [0.0]
    clock = lambda: t[0]
    sleep = lambda dt: t.__setitem__(0, t[0] + dt)
    steps = [capture.Step(2, "quiet", "", silent=True, kind="noise"), capture.Step(5, "play", ""),
             capture.Step(8, "Let it ring", "", kind="ring")]
    rec = _ScriptedRecorder(lambda tt: 1e-4 if tt < 2 or tt > 8 else 1e-2, clock)
    run = capture.ScriptRun(rec, steps, clock=clock, sleep=sleep, rate=48000)
    run.recorder.start_take()
    run._t0 = run._step_t0 = 0.0
    run._run()
    ring = [r for r in run.step_report if r["kind"] == "ring"][0]
    assert ring["seconds"] == pytest.approx(8, abs=0.1) and not ring["extended"]

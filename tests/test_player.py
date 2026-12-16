"""Comparison loop playback on the chosen interface, with a fake audio backend (no hardware)."""

import numpy as np

from tonegrain import player
from tonegrain.app.api import AppApi
from tests.test_capture import FakeBackend


class FakeOut:
    def __init__(self, backend, device, channels, samplerate, callback, **kw):
        self.b, self.device, self.channels, self.samplerate, self.callback = backend, device, channels, samplerate, callback
        self.started = self.closed = False
        backend.outputs.append(self)

    def pull(self, frames):
        out = np.zeros((frames, self.channels), np.float32)
        self.callback(out, frames, None, None)
        return out

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


class OutBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.outputs = []

    def query_devices(self):
        devs = super().query_devices()
        devs[0]["max_output_channels"] = 2
        devs[1]["max_output_channels"] = 6
        return devs

    def OutputStream(self, **kw):
        return FakeOut(self, **kw)


def clips(n=4800):
    t = np.arange(n) / 48000
    return {"mic": 0.5 * np.sin(2 * np.pi * 440 * t), "studio": 0.5 * np.sin(2 * np.pi * 220 * t)}


def test_choices_list_the_interface_pairs_then_the_computer():
    ch = player.output_choices(1, OutBackend())
    assert [c["id"] for c in ch] == ["1:1", "1:3", "1:5", "default"]
    assert "Test interface" in ch[0]["label"] and "outputs 1–2" in ch[0]["label"]
    assert player.parse("1:3") == (1, 2) and player.parse("default") == (None, 0)


def test_loop_plays_on_the_chosen_pair_and_switches_without_a_click():
    b = OutBackend()
    c = clips()
    p = player.LoopPlayer(c, 48000, "1:3", b)
    p.start("mic")
    s = b.outputs[-1]
    assert s.device == 1 and s.channels == 4 and s.samplerate == 48000 and s.started
    y = s.pull(1000)
    assert np.allclose(y[:, 2], c["mic"][:1000], atol=1e-6) and np.array_equal(y[:, 2], y[:, 3])
    assert not y[:, :2].any()
    p.select("studio")
    y = np.concatenate([s.pull(1000) for _ in range(10)])[:, 2]  # wraps the 4800-sample loop
    assert np.max(np.abs(np.diff(y))) < 0.1  # gain ramps, no jump
    idx = (np.arange(len(y)) + 1000) % 4800
    assert np.allclose(y[-1000:], c["studio"][idx][-1000:], atol=1e-4)
    p.stop()
    assert s.closed and not p.playing


def test_app_plays_on_the_first_screen_interface_and_pauses_its_inputs(tmp_path):
    b = OutBackend()
    api = AppApi(settings_file=tmp_path / "settings.json")
    api._backend = b
    api._settings["inputs"] = {"device": 1, "pickup_channel": 1, "mic_channel": 4, "listen_out": 3}
    assert api.audition_output() == "1:3"  # the headphone pair chosen on the first screen
    assert api.audition_play("mic")["ok"] is False  # nothing loaded yet
    api._clips = (clips(), 48000)
    assert api.open_inputs(1, 1, 4, 0)["ok"]
    assert api.audition_play("mic")["ok"]
    assert api._recorder._stream is None  # inputs paused while the loop plays on the interface
    assert b.outputs[-1].device == 1
    api.audition_select("studio")
    api.audition_stop()
    assert b.outputs[-1].closed
    assert api._player is None and api._recorder._stream is not None
    api.close_inputs()
    api._settings["inputs"]["listen_out"] = 0
    assert api.audition_output() == "1:1"  # no headphone pair: outputs 1-2
    api._settings["inputs"]["device"] = 0
    assert api.audition_output() == "0:1"

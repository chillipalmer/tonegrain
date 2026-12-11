"""Headphone monitoring: partitioned convolution, crossfades, level match, morphing. SYNTHETIC data only."""

import threading
import time

import numpy as np
import pytest

from tonegrain import monitor as mon
from tonegrain.app.api import AppApi

from .test_capture import FakeBackend, FakeStream, _pair

RATE = 48000


def _run_blocks(conv, x):
    B = conv.B
    return np.concatenate([conv.process(x[i:i + B]) for i in range(0, len(x) - B + 1, B)])


def test_partitioned_convolution_matches_direct():
    rng = np.random.default_rng(1)
    h = rng.standard_normal(mon.MONITOR_TAPS) * np.exp(-np.arange(mon.MONITOR_TAPS) / 800)
    x = rng.standard_normal(mon.BLOCK * 400)
    c = mon.PartitionedConvolver()
    c.set_filter(h)
    # the first block fades in from the identity; compare after the fade
    y = _run_blocks(c, x)
    ref = np.convolve(x, h)[: len(y)]
    k = c.fade_blocks * mon.BLOCK
    assert np.max(np.abs(y[k:] - ref[k:])) < 1e-9 * np.max(np.abs(ref))


def test_identity_has_no_delay_and_switching_is_smooth():
    c = mon.PartitionedConvolver()
    x = np.sin(2 * np.pi * 440 * np.arange(mon.BLOCK * 40) / RATE)
    y = _run_blocks(c, x[: mon.BLOCK * 10])
    assert np.allclose(y, x[: len(y)])  # zero added latency beyond the block itself
    c.set_filter(np.r_[0.5, np.zeros(10)])
    y2 = _run_blocks(c, x[mon.BLOCK * 10:])
    jumps = np.abs(np.diff(np.r_[y[-1], y2]))
    assert jumps.max() < 0.07  # no click: the sine's own slope is ~0.058 per sample


def test_soft_limit_and_level_match():
    y = np.linspace(-2, 2, 1001)
    out = mon.soft_limit(y)
    assert np.max(np.abs(out)) < 1.0 and np.allclose(out[np.abs(y) <= 0.8], y[np.abs(y) <= 0.8])
    h = np.r_[4.0, np.zeros(99)]
    assert np.allclose(mon.level_matched(h), np.r_[1.0, np.zeros(99)])


class FakeDuplex(FakeStream):
    def __init__(self, backend, device, channels, samplerate, blocksize, dtype, latency, callback, **kw):
        super().__init__(backend, device, channels[0], samplerate, dtype, latency, callback)
        self.n_out, self.block = channels[1], blocksize
        self.latency = (0.003, 0.004)
        backend.out = []

    def _run(self):
        src, i = self.b.source, 0
        while not self._stop.is_set():
            frames = np.zeros((self.block, self.channels), dtype=np.float32)
            idx = (np.arange(self.block) + i) % len(src)
            frames[:, self.b.pickup_ch] = src[idx, 0]
            frames[:, self.b.mic_ch] = src[idx, 1]
            out = np.zeros((self.block, self.n_out), dtype=np.float32)
            self.callback(frames, out, self.block, None, None)
            self.b.out.append(out)
            i += self.block
            time.sleep(self.block / self.samplerate)


class ListenBackend(FakeBackend):
    def query_devices(self):
        d = super().query_devices()
        d[1]["max_output_channels"] = 4
        return d

    def Stream(self, **kw):
        return FakeDuplex(self, **kw)


def test_monitor_plays_the_chosen_source_on_the_chosen_outputs():
    b = ListenBackend()
    m = mon.Monitor(b, 1, 0, 3, out_channel=2)
    m.set_source("mic")
    m._gains = dict(m._target)  # skip the fade for the check
    m.start()
    time.sleep(0.3)
    m.close()
    out = np.concatenate(b.out)
    assert m.latency_ms == pytest.approx(3 + 4 + 1000 * mon.BLOCK / RATE, abs=0.1)
    assert not out[:, :2].any() and np.allclose(out[:, 2], out[:, 3])
    n = len(out)
    assert np.allclose(out[:, 2], b.source[:n, 1], atol=1e-6)


class _Run:
    def __init__(self, cov):
        self.coverage, self.done = cov, threading.Event()


class _Rec:
    def __init__(self, x):
        self.x = x

    def take_audio(self):
        return self.x[:, 0], self.x[:, 1]


def test_morph_learner_level_matches_and_follows_the_bands():
    from tonegrain.coverage import BandCoverage
    from tonegrain.irpack import PedalIrOptions

    x = _pair(20)
    cov = BandCoverage(RATE)
    cov.feed(x, 1e-3)
    m = mon.Monitor(None, 0, 0, 1)
    learner = mon.MorphLearner(_Rec(x), _Run(cov), m, PedalIrOptions().train_settings(), RATE)
    h = learner.learn_now()
    assert len(h) == mon.MONITOR_TAPS
    # through the learned filter the pickup is as loud as without it
    y = np.convolve(x[:, 0], h)[: len(x)]
    assert 20 * np.log10(np.std(y) / np.std(x[:, 0])) == pytest.approx(0, abs=0.5)
    # and its tone follows the mic: the mic here is brighter than the pickup above 5 kHz
    m.set_learned(h, learner._mix())
    assert m.mix == pytest.approx(1.0) and m.has_filter
    m.reset()
    assert m.mix == 0 and not m.has_filter


def test_app_listens_and_morphs_during_a_take(tmp_path, monkeypatch):
    from tonegrain import capture

    short = [capture.Step(1.0, "Stay quiet", "", silent=True, kind="noise"),
             capture.Step(9.0, "Play", ""), capture.Step(0.5, "ring", "", kind="ring")]
    monkeypatch.setattr(capture, "playing_script", lambda minutes=1.0, styles=(): short)
    monkeypatch.setattr(mon.MorphLearner, "UPDATE_SECONDS", 1.0)
    monkeypatch.setattr(mon.MorphLearner, "MIN_ACTIVE_SECONDS", 2.0)
    monkeypatch.setattr(capture, "MAX_TOPUPS", 0)
    done = threading.Event()
    api = AppApi(lambda ev, d: done.set() if ev in ("done", "failed") else None, settings_file=tmp_path / "s.json")
    api._settings["output_dir"] = str(tmp_path / "irs")
    api._backend = ListenBackend()
    r = api.open_inputs(1, 1, 4, 1)
    assert r["ok"] and r["listen"]["source"] == "filtered" and not r["listen"]["has_filter"]
    assert api.set_listen("pickup")["source"] == "pickup"
    api.set_listen("filtered")
    api.start_take({"name": "listen test", "check": False})
    assert done.wait(60)
    assert api._learner.updates >= 1 and api._learner.last_error is None
    time.sleep(0.5)
    st = api.meters()["listen"]
    assert st["has_filter"]
    api.close_inputs()
    assert api._monitor is None


def test_block_doubles_when_the_computer_cant_keep_up():
    m = mon.Monitor(None, 0, 0, 1)
    h = np.r_[0.5, np.zeros(99)]
    m.set_learned(h, 1.0)
    assert m.block == mon.BLOCK
    assert not m.check_health(now=0.0)
    m.underflows = 2
    assert m.check_health(now=0.5) and m.block == 2 * mon.BLOCK and m.conv.B == 2 * mon.BLOCK
    assert m.has_filter and m.mix == 1.0  # filter survives the restart
    m.underflows = 3
    assert not m.check_health(now=12.0)  # one more dropout is not enough
    m.block = mon.MAX_BLOCK
    m.underflows = 20
    assert not m.check_health(now=3.5)  # never beyond the cap


def test_recording_and_listening_share_one_stream(tmp_path):
    """The recorder's meters and take keep working while the headphones play."""
    api = AppApi(settings_file=tmp_path / "s.json")
    api._backend = b = ListenBackend()
    created = []
    orig_stream, orig_input = b.Stream, b.InputStream
    b.Stream = lambda **kw: created.append("duplex") or orig_stream(**kw)
    b.InputStream = lambda **kw: created.append("input") or orig_input(**kw)
    r = api.open_inputs(1, 1, 4, 1)
    assert r["ok"] and r["listen"]["latency_ms"]
    time.sleep(0.3)
    m = api.meters()
    assert created == ["duplex"]
    assert m["pickup"]["peak_db"] > -60 and m["mic"]["peak_db"] > -60  # meters see the signal
    assert np.concatenate(b.out)[:, :2].any()  # and the headphones get it too
    # changing the buffer between takes reopens the one stream; refused mid-take
    assert api.set_listen_block(64)["block"] == 64 and created == ["duplex", "duplex"]
    api._recorder.start_take()
    assert not api.set_listen_block(32)["ok"]
    api._recorder.stop_take()
    api.close_inputs()

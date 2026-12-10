"""The compiled audio engine: same sound as the Python path, bit-exact recording. SYNTHETIC data only."""

import os
import shutil
import threading
import time

import numpy as np
import pytest

from tonegrain import monitor as mon
from tonegrain import native

from .test_capture import FakeBackend

RATE = 48000

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module", autouse=True)
def engine_lib(tmp_path_factory):
    out = native.build(tmp_path_factory.mktemp("eng") / native.LIB_NAME)
    old = os.environ.get("TONEGRAIN_ENGINE")
    os.environ["TONEGRAIN_ENGINE"] = str(out)
    native._lib, native._load_error = None, None
    yield out
    if old is None:
        os.environ.pop("TONEGRAIN_ENGINE", None)
    else:
        os.environ["TONEGRAIN_ENGINE"] = old
    native._lib, native._load_error = None, None


def _engine(block=16, n_in=4, n_out=4, out_ch=2):
    return native.NativeEngine(block, mon.MONITOR_TAPS, RATE, n_in, n_out, 0, 3, out_ch, mon.FADE_MS)


def _input(n, n_in=4, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, n_in), np.float32)
    x[:, 0] = 0.2 * rng.standard_normal(n)
    x[:, 3] = 0.2 * rng.standard_normal(n)
    return x


def test_recording_through_the_engine_is_bit_exact():
    e = _engine()
    x = _input(16 * 500)
    e.process(x)
    rec = e.read()
    assert rec.dtype == np.float32 and np.array_equal(rec, x[:, [0, 3]])
    assert len(e.read()) == 0
    e.close()


@pytest.mark.parametrize("block", [16, 64])
def test_engine_sounds_like_the_python_monitor(block):
    rng = np.random.default_rng(3)
    h = (rng.standard_normal(mon.MONITOR_TAPS) * np.exp(-np.arange(mon.MONITOR_TAPS) / 600)).astype(np.float32)
    e = _engine(block)
    m = mon.Monitor(None, 0, 0, 1, block=block)
    m.set_source("filtered")
    m.set_learned(h, 1.0)
    e.set_gains(0, 1, 0, 1.0)
    e.set_filter(h)
    x = _input(block * 900)
    y_native = e.process(x)
    y_py = np.concatenate([m._block(x[i:i + block][:, [0, 3]]) for i in range(0, len(x), block)])
    assert np.array_equal(y_native[:, 2], y_native[:, 3]) and not y_native[:, :2].any()
    assert np.max(np.abs(y_native[:, 2] - y_py)) < 2e-4 * max(1.0, np.max(np.abs(y_py)))
    e.close()


def test_engine_filter_matches_direct_convolution_and_switches_smoothly():
    e = _engine(32)
    h = np.r_[0.5, np.zeros(50), -0.25].astype(np.float32)
    e.set_gains(0, 1, 0, 1.0)
    e.set_filter(h)
    n = 32 * 400
    x = np.zeros((n, 4), np.float32)
    x[:, 0] = 0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / RATE)
    y = e.process(x)[:, 2]
    ref = np.convolve(x[:, 0], h)[:n]
    k = 32 * 120  # after the 60 ms crossfade from the identity
    assert np.max(np.abs(y[k:] - ref[k:])) < 1e-5
    assert np.max(np.abs(np.diff(y))) < 0.03  # no click at the switch (sine slope ~0.014)
    e.close()


class EngineThatPlays(native.NativeEngine):
    """The real engine, driven from a thread with the fake interface's signal instead of a device."""

    source = None

    def start(self, portaudio_path, device, latency, mac_strict):
        self.running = True
        self._stop = threading.Event()

        def run():
            i = 0
            while not self._stop.is_set():
                idx = (np.arange(self.block * 8) + i) % len(self.source)
                x = np.zeros((len(idx), self.n_in), np.float32)
                x[:, 0], x[:, 1] = self.source[idx, 0], self.source[idx, 1]
                self.process(x)
                i += len(idx)
                time.sleep(len(idx) / self.rate)

        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        if self.running:
            self._stop.set()
            time.sleep(0.02)
            self.running = False

    def stream_info(self):
        return (0.002, 0.0015, float(self.rate))


def test_app_uses_the_engine_for_recording_and_listening(tmp_path, monkeypatch):
    from tonegrain.app.api import AppApi

    b = FakeBackend()
    b._libname = "fake-portaudio"
    EngineThatPlays.source = b.source
    monkeypatch.setattr(native, "NativeEngine", EngineThatPlays)
    api = AppApi(settings_file=tmp_path / "s.json")
    api._backend = b
    r = api.open_inputs(1, 1, 2, 1)
    assert r["ok"] and r["listen"]["engine"] == "native" and r["listen"]["block"] == 16
    assert r["listen"]["latency_ms"] == pytest.approx(2 + 1.5 + 1000 * 16 / RATE, abs=0.05)
    time.sleep(0.3)
    m = api.meters()
    assert m["pickup"]["peak_db"] > -60 and m["mic"]["peak_db"] > -60
    rec = api._recorder
    rec.start_take()
    time.sleep(0.5)
    p, mic, over = rec.stop_take()
    assert over == 0 and len(p) > 0.3 * RATE
    # the take is the interface's samples, unchanged and in order
    start = int(np.flatnonzero(np.isclose(b.source[:, 0], p[0]))[0])
    idx = (np.arange(len(p)) + start) % len(b.source)
    assert np.array_equal(p, b.source[idx, 0]) and np.array_equal(mic, b.source[idx, 1])
    assert api.set_listen_block(64)["block"] == 64 and api._recorder.native
    api.close_inputs()

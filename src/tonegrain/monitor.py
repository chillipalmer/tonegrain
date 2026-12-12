"""Headphone monitoring through the app: hear the pickup turn into the learned sound.

A second, low-latency stream on the same interface reads the pickup and mic
inputs and plays one of three sources to a pair of outputs:

* ``pickup``   - the raw pickup,
* ``filtered`` - the pickup through the current filter,
* ``mic``      - the microphone.

During a guided take the filter is re-learned from the take so far every few
seconds (the same training code as the final IRs) and blended in as the
take's frequency bands settle, so the pickup gradually becomes the filtered
sound. The filter is level-matched to the pickup so the morph doesn't jump in
volume. Switching sources or filters crossfades.

This is monitoring only: the recording stream is separate and untouched, and
nothing here is written to disk. A soft limiter protects the ears if the
headphone signal ever exceeds full scale.

Delay: the processing adds one block (16 samples, 0.33 ms) and nothing else; the
filter is minimum-phase. The rest is the interface driver's own buffering, so the
stream asks for the smallest buffer it allows. If the computer can't keep up
(dropouts in the headphones), the block size doubles automatically. Re-learning
runs in a separate process so the audio thread never waits for it.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

BLOCK = 64                  # samples per processing block (1.3 ms at 48 kHz); smaller can tick (Python timing)
MAX_BLOCK = 128             # if the computer can't keep up, the block doubles up to this
LATENCY = 0.0               # ask the driver for its smallest buffer (about 2 ms each way on a fast interface)
UNDERFLOWS_TO_STEP_UP = 2   # this many dropouts within STEP_UP_WINDOW_S doubles the block
STEP_UP_WINDOW_S = 10.0
GIL_SWITCH_S = 0.0005       # let the audio thread in quickly: Python's default (5 ms) exceeds the buffer
MONITOR_TAPS = 9600         # the pedal IR length: what you hear is what the pedal will do
FADE_MS = 60.0              # crossfade on any change of filter or source
SOURCES = ("pickup", "filtered", "mic")


def default_block() -> int:
    """16 samples with the compiled engine (no Python on the audio deadline), else 64."""
    from . import native

    return NATIVE_BLOCK if native.available() else BLOCK


NATIVE_BLOCK = 16


class PartitionedConvolver:
    """Uniformly partitioned overlap-save convolution: low latency (one block), long filters.

    ``set_filter`` may be called from any thread; the change is picked up at the
    next block and crossfaded over ``FADE_BLOCKS`` blocks.
    """

    def __init__(self, block: int = BLOCK, taps: int = MONITOR_TAPS, rate: int = 48000):
        self.B, self.taps = block, taps
        self.fade_blocks = max(1, int(round(FADE_MS / 1000 * rate / block)))
        self.K = -(-taps // block)
        self._fdl = np.zeros((self.K, block + 1), complex)
        self._prev = np.zeros(block)
        self._H = self._partitions(np.r_[1.0, np.zeros(taps - 1)])
        self._H_next = None
        self._H_old = None
        self._fade = 0
        self._lock = threading.Lock()

    def _partitions(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, float)[: self.taps]
        h = np.pad(h, (0, self.K * self.B - len(h)))
        parts = h.reshape(self.K, self.B)
        return np.fft.rfft(np.pad(parts, ((0, 0), (0, self.B))), axis=1)

    def set_filter(self, h: np.ndarray) -> None:
        H = self._partitions(h)
        with self._lock:
            self._H_next = H

    def _conv(self, H: np.ndarray) -> np.ndarray:
        return np.fft.irfft(np.sum(self._fdl * H, axis=0))[self.B:]

    def process(self, x: np.ndarray) -> np.ndarray:
        """One block in, one block out."""
        X = np.fft.rfft(np.r_[self._prev, x])
        self._prev = np.asarray(x, float).copy()
        self._fdl = np.roll(self._fdl, 1, axis=0)
        self._fdl[0] = X
        with self._lock:
            if self._H_next is not None:
                self._H_old = self._H if self._fade == 0 else self._H_old
                self._H, self._H_next, self._fade = self._H_next, None, self.fade_blocks
        y = self._conv(self._H)
        if self._fade:
            n = self.fade_blocks
            g = (n - self._fade + np.arange(1, self.B + 1) / self.B) / n
            y = g * y + (1 - g) * self._conv(self._H_old)
            self._fade -= 1
        return y


def level_matched(h: np.ndarray, pickup_psd: np.ndarray | None = None) -> np.ndarray:
    """Scale ``h`` so the pickup sounds as loud through it as without it.

    Uses the pickup's own spectrum when given (power-weighted gain), else a flat one."""
    H = np.abs(np.fft.rfft(h, 2 * (len(pickup_psd) - 1) if pickup_psd is not None else None)) ** 2
    w = pickup_psd if pickup_psd is not None else np.ones_like(H)
    g = np.sqrt(np.sum(H * w) / max(np.sum(w), 1e-30))
    return h / g if g > 0 else h


def soft_limit(y: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Transparent below ``knee``; smoothly saturates towards 1.0 above it (ears, not the take)."""
    a = np.abs(y)
    over = a > knee
    if not over.any():
        return y
    out = y.copy()
    room = 1.0 - knee
    out[over] = np.sign(y[over]) * (knee + room * np.tanh((a[over] - knee) / room))
    return out


class Monitor:
    """Pickup and mic in, the chosen source out to two outputs.

    In the app it rides on the recorder's duplex stream (``host``), so recording and listening
    share one stream. ``start()`` opens a stream of its own (tests and probes only)."""

    def __init__(self, backend, device: int, pickup_channel: int, mic_channel: int,
                 out_channel: int = 0, rate: int = 48000, block: int = BLOCK, latency=LATENCY):
        self._sd = backend
        self.device, self.rate, self.block, self.req_latency = device, rate, int(block), latency
        self.pickup_ch, self.mic_ch, self.out_ch = pickup_channel, mic_channel, out_channel
        self.conv = PartitionedConvolver(self.block, MONITOR_TAPS, rate)
        self.fade_blocks = self.conv.fade_blocks
        self.source = "pickup"
        self._gains = {s: (1.0 if s == "pickup" else 0.0) for s in SOURCES}
        self._target = dict(self._gains)
        self.volume = 1.0
        self.mix = 0.0               # how far the filtered sound has replaced the pickup (0..1)
        self._h = None               # the learned, level-matched filter (None until there is one)
        self._stream = None
        self.underflows = 0
        self.latency_ms: float | None = None
        self._in = np.zeros((0, 2))
        self._out = np.zeros((0, 2))
        self._health = (time.monotonic(), 0)
        self._started_output = False
        self.stepped_up = 0
        self.host = None             # a capture.Recorder whose stream feeds process()
        self.engine = None           # native.NativeEngine doing the audio, when it runs
        self.engine_error: str | None = None

    # control (any thread)

    def set_source(self, source: str) -> None:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        self.source = source
        self._target = {s: (1.0 if s == source else 0.0) for s in SOURCES}
        self._send_gains()

    def _send_gains(self) -> None:
        if self.engine is not None:
            t = self._target
            self.engine.set_gains(t["pickup"], t["filtered"], t["mic"], self.volume)

    def attach_engine(self, engine) -> None:
        """Hand the audio to a compiled engine (or back to Python with None), keeping all settings."""
        self.engine = engine
        if engine is not None:
            self.latency_ms = None
            info = engine.stream_info()
            if info:
                self.latency_ms = round(1000 * (info[0] + info[1]) + 1000 * self.block / self.rate, 1)
            self._send_gains()
            self._push()

    def set_volume_db(self, db: float) -> None:
        self.volume = 0.0 if db <= -60 else float(10 ** (db / 20))
        self._send_gains()

    def set_learned(self, h: np.ndarray | None, mix: float) -> None:
        """New learned filter (or None to keep the last) and how much of it to hear."""
        mix = float(np.clip(mix, 0.0, 1.0))
        if h is None and abs(mix - self.mix) < 0.01:
            return
        if h is not None:
            self._h = np.asarray(h, float)
        self.mix = mix
        self._push()

    def reset(self) -> None:
        """Back to the plain pickup (start of a new take)."""
        self._h, self.mix = None, 0.0
        self._push()

    def _push(self) -> None:
        d = np.zeros(MONITOR_TAPS)
        d[0] = 1.0
        h = d if self._h is None else (1 - self.mix) * d + self.mix * self._pad(self._h)
        if self.engine is not None:
            self.engine.set_filter(h)
        else:
            self.conv.set_filter(h)

    @staticmethod
    def _pad(h: np.ndarray) -> np.ndarray:
        return np.pad(h[:MONITOR_TAPS], (0, max(0, MONITOR_TAPS - len(h))))

    @property
    def has_filter(self) -> bool:
        return self._h is not None

    # audio

    def _block(self, x: np.ndarray) -> np.ndarray:
        """x: (block, 2) pickup, mic -> (block,) mono out."""
        p, m = x[:, 0].astype(float), x[:, 1].astype(float)
        f = self.conv.process(p)
        y = np.zeros(self.block)
        step = 1.0 / self.fade_blocks
        ramp = np.arange(1, self.block + 1) / self.block
        for s, sig in (("pickup", p), ("filtered", f), ("mic", m)):
            g0, g1 = self._gains[s], self._target[s]
            g1 = g0 + float(np.clip(g1 - g0, -step, step))
            self._gains[s] = g1
            if g0 or g1:
                y += (g0 + (g1 - g0) * ramp) * sig
        return soft_limit(self.volume * y)

    def stream_started(self, stream) -> None:
        lat = getattr(stream, "latency", None)
        if isinstance(lat, (tuple, list)) and len(lat) == 2:
            # input + output buffering + one processing block
            self.latency_ms = round(1000 * (float(lat[0]) + float(lat[1])) + 1000 * self.block / self.rate, 1)

    def process(self, indata, outdata, frames, time_info, status):
        if status and any(getattr(status, k, False) for k in
                          ("output_underflow", "output_overflow", "input_overflow", "input_underflow")):
            self.underflows += 1
        x = np.asarray(indata)[:, [self.pickup_ch, self.mic_ch]]
        self._in = np.concatenate([self._in, x]) if len(self._in) else x
        B = self.block
        while len(self._in) >= B:
            y = self._block(self._in[:B])
            self._in = self._in[B:]
            self._out = np.concatenate([self._out, np.stack([y, y], 1)]) if len(self._out) else np.stack([y, y], 1)
        n = min(frames, len(self._out))
        if n < frames and self._started_output:
            self.underflows += 1  # a gap filled with silence: count it like a driver dropout
        self._started_output |= n > 0
        outdata.fill(0)
        outdata[:n, self.out_ch:self.out_ch + 2] = self._out[:n]
        self._out = self._out[n:]

    def start(self) -> None:
        if self._stream is not None:
            return
        import sys

        # Other Python threads (recording, meters, band tracking) may otherwise hold the
        # interpreter for up to 5 ms, longer than the whole headphone buffer: clicks.
        if sys.getswitchinterval() > GIL_SWITCH_S:
            sys.setswitchinterval(GIL_SWITCH_S)
        n_in = max(self.pickup_ch, self.mic_ch) + 1
        n_out = self.out_ch + 2
        self._stream = self._sd.Stream(device=(self.device, self.device), channels=(n_in, n_out),
                                       samplerate=self.rate, blocksize=self.block, dtype="float32",
                                       latency=self.req_latency, callback=self.process)
        self._stream.start()
        self.stream_started(self._stream)

    def check_health(self, now: float | None = None) -> bool:
        """Call now and then (the UI's meter poll). Doubles the block if dropouts keep happening.

        Returns True if the stream was restarted with a bigger block."""
        now = time.monotonic() if now is None else now
        if self.engine is not None:
            self.underflows = self.engine.counters()["output_underflows"]
        t0, n0 = self._health
        if self.host is not None and self.host.taking:
            return False  # never restart the stream mid-take; dropouts only affect the headphones
        if self.underflows - n0 >= UNDERFLOWS_TO_STEP_UP and self.block < MAX_BLOCK:
            self.rebuild(self.block * 2)
            self.stepped_up += 1
            self._health = (now, self.underflows)
            return True
        if now - t0 >= STEP_UP_WINDOW_S:
            self._health = (now, self.underflows)
        return False

    def rebuild(self, block: int) -> None:
        """Restart the stream with another block size, keeping the source, level and filter."""
        if self.host is not None and self.host.taking:
            raise RuntimeError("can't change the headphone buffer while recording")
        running = self._stream is not None
        hosted = self.host is not None and self.host._stream is not None
        self.close()
        if hosted:
            self.host.close()
        self.block = int(block)
        self.conv = PartitionedConvolver(self.block, MONITOR_TAPS, self.rate)
        self.fade_blocks = self.conv.fade_blocks
        self._in, self._out = np.zeros((0, 2)), np.zeros((0, 2))
        self._started_output = False
        self._push()
        if running:
            self.start()
        if hosted:
            self.host.monitor()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def status(self) -> dict:
        if self.engine is not None:
            self.underflows = self.engine.counters()["output_underflows"]
        return {"engine": "native" if self.engine is not None else "python", "source": self.source, "mix": round(self.mix, 2), "has_filter": self.has_filter,
                "latency_ms": self.latency_ms, "block": self.block, "underflows": self.underflows, "volume_db": round(20 * np.log10(self.volume), 1)
                if self.volume > 0 else -60.0}


def learn_monitor_filter(pickup, mic, rate, settings, voicing=None) -> np.ndarray:
    """Train on the take so far and return the monitor filter, level-matched to the pickup.

    Module-level so it can run in a worker process."""
    from .audio import Signal
    from .irpack import truncate_ir
    from .pipeline import Take, profile_at_rate, train

    take = Take(Signal(np.asarray(pickup, float), rate), Signal(np.asarray(mic, float), rate))
    prof = train([take], settings, "monitor", {}, ("studio",), log=lambda *_: None)[0]
    h, _, _ = profile_at_rate(prof, rate, allow_resample=True, voicing=voicing)
    h, _ = truncate_ir(h, MONITOR_TAPS, rate)
    seg = np.asarray(pickup[-min(len(pickup), 20 * rate):], float)
    n = 16384  # >= MONITOR_TAPS, so the level match sees the whole filter
    frames = seg[: len(seg) // n * n].reshape(-1, n)
    psd = np.mean(np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2, axis=0) if len(frames) else None
    return level_matched(h, psd)


_POOL = None
USE_WORKER_PROCESS = True


def _exit_with_parent() -> None:
    """In the worker: end as soon as the app has gone.

    Cmd+Q on macOS ends the app without Python's clean-up, so nothing tells the pool to
    shut down and the worker would wait for work forever."""
    import multiprocessing as mp

    parent = mp.parent_process()

    def watch():
        parent.join()
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def _pool():
    """One spare process for re-learning, so heavy Python work never holds up the audio thread."""
    global _POOL
    if not USE_WORKER_PROCESS:
        return None
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        _POOL = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                    initializer=_exit_with_parent)
    return _POOL


class MorphLearner:
    """During a take: re-learn the filter from the take so far and morph the monitor towards it.

    ``mix`` follows the share of frequency bands that have settled, so the
    sound becomes fully filtered when the app has learned the instrument.
    """

    UPDATE_SECONDS = 5.0
    MIN_ACTIVE_SECONDS = 6.0

    def __init__(self, recorder, run, monitor: Monitor, train_settings, rate: int, voicing=None,
                 clock=time.monotonic, sleep=time.sleep):
        self.recorder, self.run, self.monitor = recorder, run, monitor
        self.settings, self.rate, self.voicing = train_settings, rate, voicing
        self._clock, self._sleep = clock, sleep
        self.updates = 0
        self.last_error: str | None = None

    def learn_now(self) -> np.ndarray | None:
        pickup, mic = self.recorder.take_audio()
        return self.learn(pickup, mic)

    def learn(self, pickup: np.ndarray, mic: np.ndarray) -> np.ndarray | None:
        """A level-matched monitor filter from a pickup + mic pair (the same training as the IRs)."""
        if len(pickup) < 2 * self.rate:
            return None
        args = (np.asarray(pickup, np.float32), np.asarray(mic, np.float32), self.rate, self.settings, self.voicing)
        pool = _pool()
        if pool is None:
            return learn_monitor_filter(*args)
        return pool.submit(learn_monitor_filter, *args).result()

    def _mix(self) -> float:
        c = self.run.coverage.summary()
        return c["learned"] / c["needed"] if c["needed"] else 0.0

    def loop(self) -> None:
        last = self._clock()
        while not self.run.done.is_set():
            self._sleep(0.5)
            now = self._clock()
            if self.run.coverage.active_seconds >= self.MIN_ACTIVE_SECONDS and now - last >= self.UPDATE_SECONDS:
                last = now
                try:
                    h = self.learn_now()
                    if h is not None:
                        self.updates += 1
                        self.monitor.set_learned(h, self._mix())
                except Exception as e:  # never let monitoring disturb the take
                    self.last_error = str(e)
            elif self.monitor.has_filter:
                self.monitor.set_learned(None, self._mix())

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.loop, daemon=True)
        t.start()
        return t

    def finish(self, pickup: np.ndarray, mic: np.ndarray) -> None:
        """After the take: learn from all of it and hear the final filter in full."""
        try:
            h = self.learn(pickup, mic)
        except Exception as e:
            self.last_error = str(e)
            h = None
        if h is not None:
            self.monitor.set_learned(h, 1.0)

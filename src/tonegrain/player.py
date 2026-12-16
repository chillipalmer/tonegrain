"""Loop playback for the listening comparison, on the audio interface the player chose.

The page used to play the comparison itself, which always went to the
computer's default output (usually its own speakers). Playing it here lets it
go to the interface picked on the first screen, on a chosen pair of outputs.

Every source loops together from the same position; switching only moves
gains (10 ms ramps, which always sum to one), so the loop never restarts,
switches are click-free and a crossfade can't go over the sources' own peaks.
The sources arrive already loudness-matched with headroom, so nothing here
can clip. Samples go to the driver as 32-bit float, untouched apart from the
gains: no resampling (the stream runs at the recording's rate and refuses a
hidden conversion on the interface).
"""

from __future__ import annotations

import sys
import threading

import numpy as np

RAMP_S = 0.01      # time constant of a source switch
BLOCK = 1024       # playback is not latency-critical; a big block never drops out
DEFAULT = "default"


def _backend():
    import sounddevice  # lazy: PortAudio is only needed for audio

    return sounddevice


def output_choices(device: int | None, backend=None) -> list[dict]:
    """Where the loop can play: each output pair on ``device``, then the computer's default output.

    ids are ``"<device>:<first output, 1-based>"`` or ``"default"``."""
    sd = backend or _backend()
    out = []
    if device is not None:
        try:
            devs = sd.query_devices()
            d = devs[int(device)]
        except Exception:
            d = None
        n = int(d.get("max_output_channels", 0)) if d else 0
        for i in range(1, n, 2):
            out.append({"id": f"{int(device)}:{i}", "label": f"{d['name']} · outputs {i}–{i + 1}"})
        if n == 1:
            out.append({"id": f"{int(device)}:1", "label": f"{d['name']} · output 1"})
    out.append({"id": DEFAULT, "label": "This computer's sound output"})
    return out


def parse(output_id: str) -> tuple[int | None, int]:
    """(device or None for the default output, first channel 0-based)."""
    if not output_id or output_id == DEFAULT:
        return None, 0
    dev, ch = output_id.split(":")
    return int(dev), max(int(ch) - 1, 0)


class LoopPlayer:
    """Plays several equal-length mono clips in a loop, one audible at a time."""

    def __init__(self, clips: dict[str, np.ndarray], rate: int, output_id: str = DEFAULT, backend=None):
        if not clips:
            raise ValueError("nothing to play")
        self.keys = list(clips)
        n = min(len(c) for c in clips.values())
        self._x = np.stack([np.asarray(clips[k][:n], dtype=np.float32) for k in self.keys])
        self.rate = int(rate)
        self.output_id = output_id
        self._sd = backend or _backend()
        self._a = float(np.exp(-1.0 / (RAMP_S * self.rate)))
        self._g = np.zeros(len(self.keys))
        self._target = np.zeros(len(self.keys))
        self._pos = 0
        self._lock = threading.Lock()
        self._stream = None
        self.out_ch = 0

    @property
    def playing(self) -> bool:
        return self._stream is not None

    def select(self, key: str, instant: bool = False) -> None:
        t = np.array([1.0 if k == key else 0.0 for k in self.keys])
        with self._lock:
            self._target = t
            if instant:
                self._g = t.copy()

    def _render(self, frames: int) -> np.ndarray:
        with self._lock:
            g0, t = self._g, self._target
            # one-pole ramp toward the target, per sample: g[i] = t + (g0 - t) a^(i+1)
            decay = self._a ** np.arange(1, frames + 1)
            g = t[:, None] + (g0 - t)[:, None] * decay[None, :]
            self._g = g[:, -1].copy()
            if np.all(np.abs(self._g - t) < 1e-6):
                self._g = t.copy()
            idx = (self._pos + np.arange(frames)) % self._x.shape[1]
            self._pos = int((self._pos + frames) % self._x.shape[1])
        return np.sum(self._x[:, idx] * g, axis=0, dtype=np.float64).astype(np.float32)

    def _callback(self, outdata, frames, time_info, status):
        y = self._render(frames)
        outdata.fill(0)
        outdata[:, self.out_ch] = y
        if outdata.shape[1] > self.out_ch + 1:
            outdata[:, self.out_ch + 1] = y

    def start(self, key: str) -> None:
        self.stop()
        self.select(key, instant=True)
        device, ch = parse(self.output_id)
        n_out = 2
        if device is not None:
            avail = int(self._sd.query_devices()[device].get("max_output_channels", 0))
            n_out = min(ch + 2, avail)
            if n_out <= ch:
                raise RuntimeError("that interface has no such outputs")
        self.out_ch = ch
        extra = {}
        if sys.platform == "darwin" and hasattr(self._sd, "CoreAudioSettings"):
            # run the device at the clips' rate; on the interface, refuse a hidden conversion
            extra["extra_settings"] = self._sd.CoreAudioSettings(change_device_parameters=True,
                                                                 fail_if_conversion_required=device is not None)
        stream = self._sd.OutputStream(device=device, channels=n_out, samplerate=self.rate, blocksize=BLOCK,
                                       dtype="float32", latency="high", callback=self._callback, **extra)
        stream.start()
        self._stream = stream
        actual = int(round(getattr(stream, "samplerate", self.rate)))
        if device is not None and actual != self.rate:
            self.stop()
            raise RuntimeError(f"the interface is running at {actual} Hz; set it to {self.rate} Hz")

    def stop(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass

"""Python side of the compiled audio engine (``native/tg_engine.c``).

The engine runs the recording + headphone stream in compiled code so small buffers don't
click when Python is busy. Python only controls it (filter, gains) and drains the recorded
samples. If the library isn't built or can't load, :func:`available` is False and the app
falls back to the pure-Python stream.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

LIB_NAME = "libtgengine.dylib" if sys.platform == "darwin" else "libtgengine.so"
_lib = None
_load_error: str | None = None


def library_path() -> Path:
    env = os.environ.get("TONEGRAIN_ENGINE")
    if env:
        return Path(env)
    base = Path(getattr(sys, "_MEIPASS", "")) / "tonegrain" if getattr(sys, "frozen", False) \
        else Path(__file__).parent
    return base / LIB_NAME


def _load():
    global _lib, _load_error
    if _lib is not None or _load_error is not None:
        return _lib
    try:
        lib = C.CDLL(str(library_path()))
    except OSError as e:
        _load_error = str(e)
        return None
    P, I, F, D = C.c_void_p, C.c_int, C.c_float, C.c_double
    fp = C.POINTER(C.c_float)
    lib.tg_create.restype = P
    lib.tg_create.argtypes = [I, I, D, I, I, I, I, I, D]
    lib.tg_destroy.argtypes = [P]
    lib.tg_set_filter.argtypes = [P, fp, I]
    lib.tg_set_filter.restype = I
    lib.tg_set_gains.argtypes = [P, F, F, F, F]
    lib.tg_read.argtypes = [P, fp, I]
    lib.tg_read.restype = I
    lib.tg_process.argtypes = [P, fp, fp, I]
    lib.tg_start.argtypes = [P, C.c_char_p, I, D, D, I]
    lib.tg_start.restype = I
    lib.tg_stop.argtypes = [P]
    lib.tg_stream_info.argtypes = [P, C.POINTER(D), C.POINTER(D), C.POINTER(D)]
    lib.tg_stream_info.restype = I
    lib.tg_counters.argtypes = [P, C.POINTER(C.c_long)]
    lib.tg_has_filter_pending.argtypes = [P]
    lib.tg_has_filter_pending.restype = I
    lib.tg_error.restype = C.c_char_p
    _lib = lib
    return lib


def available() -> bool:
    return _load() is not None


def _f32p(a: np.ndarray):
    return a.ctypes.data_as(C.POINTER(C.c_float))


class NativeEngine:
    """One duplex stream: records pickup + mic losslessly, plays the headphone mix."""

    def __init__(self, block: int, taps: int, rate: int, n_in: int, n_out: int,
                 pickup_ch: int, mic_ch: int, out_ch: int, fade_ms: float):
        lib = _load()
        if lib is None:
            raise RuntimeError(f"audio engine not available: {_load_error}")
        self._lib = lib
        self.block, self.rate, self.n_in, self.n_out = block, rate, n_in, n_out
        self._h = lib.tg_create(block, taps, float(rate), n_in, n_out, pickup_ch, mic_ch, out_ch, float(fade_ms))
        if not self._h:
            raise RuntimeError(lib.tg_error().decode())
        self._buf = np.zeros(2 * 65536, np.float32)
        self.running = False

    def set_filter(self, h: np.ndarray) -> None:
        h = np.ascontiguousarray(h, np.float32)
        self._lib.tg_set_filter(self._h, _f32p(h), len(h))

    def set_gains(self, pickup: float, filtered: float, mic: float, volume: float) -> None:
        self._lib.tg_set_gains(self._h, pickup, filtered, mic, volume)

    def read(self) -> np.ndarray:
        """Recorded frames since the last call, ``(n, 2)`` float32 (pickup, mic), bit-exact."""
        out = []
        while True:
            n = self._lib.tg_read(self._h, _f32p(self._buf), len(self._buf) // 2)
            if n:
                out.append(self._buf[: 2 * n].reshape(n, 2).copy())
            if n < len(self._buf) // 2:
                break
        return np.concatenate(out) if out else np.zeros((0, 2), np.float32)

    def process(self, indata: np.ndarray) -> np.ndarray:
        """Run the per-block audio code on ``(frames, n_in)`` without a device (tests)."""
        x = np.ascontiguousarray(indata, np.float32)
        y = np.zeros((len(x), self.n_out), np.float32)
        self._lib.tg_process(self._h, _f32p(x), _f32p(y), len(x))
        return y

    def start(self, portaudio_path: str, device: int, latency, mac_strict: bool) -> None:
        lat = 0.0 if latency in (None, "low") else float(latency)
        ok = self._lib.tg_start(self._h, str(portaudio_path).encode(), int(device), float(self.rate), lat,
                                1 if mac_strict else 0)
        if not ok:
            raise RuntimeError(self._lib.tg_error().decode())
        self.running = True

    def stop(self) -> None:
        if self.running:
            self._lib.tg_stop(self._h)
            self.running = False

    def stream_info(self) -> tuple[float, float, float] | None:
        a, b, r = C.c_double(), C.c_double(), C.c_double()
        if not self._lib.tg_stream_info(self._h, C.byref(a), C.byref(b), C.byref(r)):
            return None
        return a.value, b.value, r.value

    def counters(self) -> dict:
        c = (C.c_long * 4)()
        self._lib.tg_counters(self._h, c)
        return {"input_overflows": c[0], "output_underflows": c[1], "ring_overflows": c[2], "callbacks": c[3]}

    def close(self) -> None:
        self.stop()
        if self._h:
            self._lib.tg_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build(out: Path | None = None, cc: str = "cc") -> Path:
    """Compile the engine next to this module (or to ``out``). Used by the Mac build and tests."""
    import subprocess

    src = Path(__file__).resolve().parents[2] / "native" / "tg_engine.c"
    out = out or Path(__file__).parent / LIB_NAME
    cmd = [cc, "-O3", "-std=c11", "-shared", "-fPIC", "-D_GNU_SOURCE", str(src), "-o", str(out), "-lm"]
    if sys.platform != "darwin":
        cmd.append("-ldl")
    subprocess.run(cmd, check=True)
    return out


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else None))

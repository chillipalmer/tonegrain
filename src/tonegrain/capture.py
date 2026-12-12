"""Built-in recording: sample-locked pickup + mic capture from one audio interface.

Both signals come from **one input stream on one device**, so they share a
clock and every pair of samples was taken at the same instant. Audio is kept
as 32-bit float from the driver all the way to disk (lossless for a 24-bit
converter): no resampling, gain change, dither or normalisation is applied
to the raw takes.

On macOS the stream asks the driver to switch the device to 48 kHz and fails
rather than accept a sample-rate conversion. The level check gives advice for
the interface's gain knobs; it never changes the signal.

The audio backend (``sounddevice``, a PortAudio binding) is imported lazily
and can be replaced by any object with the same small surface, which is how
the tests drive this module without hardware.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from .coverage import BandCoverage

CAPTURE_RATE = 48000
CLIP_DBFS = -0.5          # a peak at or above this counts as a clip
TARGET_PEAK_DBFS = -9.0   # aim for loud playing to peak here
OK_PEAK_RANGE = (-15.0, -5.0)
MIN_RANGE_DB = 40.0       # loud peaks should sit this far above the noise floor
RECORD_BLOCK = 1024       # samples per recording callback (21 ms); the take is unchanged by it


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-10)))


# ---------------------------------------------------------------- the playing script


@dataclass(frozen=True)
class Step:
    seconds: float
    title: str
    detail: str
    silent: bool = False
    kind: str = "play"   # noise, play, ring, still or topup
    technique: str = ""  # "plucked" or "bowed" for a step that is one technique only; "" for mixed or silent


BASE_PLAYING_SECONDS = 88.0  # playing time per "minute" of script for one technique family
BOTH_FAMILIES_FACTOR = 1.35  # plucked and bowed both: a bit longer, so each still gets settled steps


def playing_script(minutes: float = 1.0, styles: tuple[str, ...] | list[str] = ("plucked", "strummed")) -> list[Step]:
    """What to play, in order. Follows the capture guide's mix of techniques and dynamics.

    ``styles`` (any of plucked, strummed, bowed, percussive) chooses the steps:
    plucked and strummed instruments get single notes, chords, fingerpicking and
    tone positions; bowed ones get long notes, bow positions and short strokes;
    percussive playing adds slaps and taps. Starts with silence for the noise
    floor and ends with a long ring-out. Playing steps scale with ``minutes``
    (about 1 minute of playing by default, a little longer when the instrument
    is both plucked and bowed); each is long enough to settle into rather than
    rush.
    """
    st = set(styles) or {"plucked"}
    plucks, strums, bows, perc = "plucked" in st, "strummed" in st, "bowed" in st, "percussive" in st
    if not (plucks or strums or bows):  # percussive only: play it as a plucked instrument with slaps
        plucks = True
    picked = plucks or strums
    P = "plucked"
    play: list[Step] = []
    if picked:
        if strums:
            play += [Step(10, "Single notes, soft", "Pick single notes gently, from the lowest string up the neck.", technique=P),
                     Step(10, "Single notes, loud", "Now play single notes hard with a pick if you have one, high to low, open strings and up the neck.", technique=P),
                     Step(10, "Chords, soft", "Strum chords softly with your fingers, in a few positions.", technique=P),
                     Step(10, "Chords, loud", "Strum hard, the way you do at your loudest (with a pick if you use one).", technique=P)]
        else:
            play += [Step(10, "Plucked notes, soft", "Pluck single notes gently, from your lowest note up the neck.", technique=P),
                     Step(10, "Plucked notes, loud", "Now pluck hard, high to low, open strings and up the neck, at your loudest.", technique=P)]
        if plucks:
            play.append(Step(8, "Fingerpicking", "Arpeggios and melody across all strings, mixed dynamics.", technique=P)
                        if strums else
                        Step(8, "Lines and melody", "Melodies, arpeggios and walking lines across all strings, mixed dynamics.", technique=P))
        how = "pick and strum" if strums else "pluck"
        play += [Step(10, "Near the bridge", (f"With a pick if you have one, {how} right by the bridge" if strums else
                                              "Pluck close to the bridge") + ": bright and twangy.", technique=P),
                 Step(10, "Over the neck", f"Now {how} over the end of the neck, where it meets the body: round and warm.",
                      technique=P)]
    if bows:
        B = "bowed"
        play += [Step(10, "Long bowed notes, soft", "Slow, full bows on single notes, softly, from your lowest note upwards.", technique=B),
                 Step(10, "Long bowed notes, loud", "Long notes with plenty of weight in the bow, at your loudest, low to high.", technique=B),
                 Step(10, "Bowing near the bridge", "Bow close to the bridge: bright and edgy.", technique=B),
                 Step(10, "Bowing over the fingerboard", "Now bow over the end of the fingerboard: soft and round.", technique=B),
                 Step(8, "Short strokes", "Short, accented strokes, string crossings and a few double stops.", technique=B)]
    if picked:
        play.append(Step(8, "Muted, harmonics, percussion", "Muted notes, a few harmonics, and any slaps or taps you use live."))
    elif perc:
        play.append(Step(8, "Harmonics and percussion", "A few harmonics, and any slaps, taps or col legno you use live."))
    else:
        play.append(Step(8, "Harmonics", "A few harmonics, and some quiet, delicate playing."))
    if perc and picked:
        play.append(Step(8, "Slaps and taps", "The slaps, taps and percussive hits you use live, soft and loud."))
    end = "End on a full chord." if strums else "End on a long, full note."
    play.append(Step(12, "Play like on stage",
                     "A bit of a song, at the dynamics you play live" + (", bowed and plucked. " if picked and bows else ". ")
                     + end))

    target = BASE_PLAYING_SECONDS * max(0.5, float(minutes)) * (BOTH_FAMILIES_FACTOR if picked and bows else 1.0)
    k = target / sum(x.seconds for x in play)
    play = [Step(x.seconds * k, x.title, x.detail, x.silent, x.kind, x.technique) for x in play]
    return [
        Step(6, "Stay quiet", "Hands still, the instrument muted lightly. Measuring the noise floor.", silent=True,
             kind="noise"),
        *play,
        Step(8, "Let it ring", "Let the last note or chord ring out completely. Don't touch the instrument.", kind="ring"),
        Step(3, "Stay still", "Nearly done. Keep still until recording stops.", silent=True, kind="still"),
    ]


# ---------------------------------------------------------------- level analysis


@dataclass
class ChannelLevel:
    peak_db: float
    clipped: bool

    def to_dict(self) -> dict:
        return {"peak_db": round(self.peak_db, 1), "clipped": self.clipped}


def level_advice(peak_db: float, clipped: bool, label: str) -> dict:
    """Advice for one channel after the loud-playing level check."""
    if clipped:
        change = TARGET_PEAK_DBFS - peak_db - 3  # the true peak is unknown once clipped; be generous
        return {"ok": False, "action": "down", "db": round(abs(change)),
                "text": f"{label} clipped. Turn its gain down by about {abs(change):.0f} dB and check again."}
    lo, hi = OK_PEAK_RANGE
    if peak_db < -60:
        return {"ok": False, "action": "none", "db": 0,
                "text": f"No signal on the {label.lower()} input. Check the cable, the channel choice and phantom power."}
    if peak_db > hi:
        d = peak_db - TARGET_PEAK_DBFS
        return {"ok": False, "action": "down", "db": round(d),
                "text": f"{label} is too hot (peaks {peak_db:.1f} dBFS). Turn its gain down by about {d:.0f} dB."}
    if peak_db < lo:
        d = TARGET_PEAK_DBFS - peak_db
        return {"ok": False, "action": "up", "db": round(d),
                "text": f"{label} is low (peaks {peak_db:.1f} dBFS). Turn its gain up by about {d:.0f} dB."}
    return {"ok": True, "action": "none", "db": 0, "text": f"{label} level is good (peaks {peak_db:.1f} dBFS)."}


def noise_check(noise_rms_db: float, loud_peak_db: float, label: str) -> str | None:
    rng = loud_peak_db - noise_rms_db
    if rng < MIN_RANGE_DB:
        return (f"{label}: only {rng:.0f} dB between the noise floor and your loudest playing "
                f"(aim for {MIN_RANGE_DB:.0f}+). Check for hum, fans, a noisy cable or a low gain.")
    return None


# ---------------------------------------------------------------- devices


def _backend():
    import sounddevice  # lazy: PortAudio is only needed when recording

    return sounddevice


def list_inputs(backend=None) -> list[dict]:
    """Input devices with at least two channels (both signals must come from one device)."""
    sd = backend or _backend()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] >= 1:
            out.append({"index": i, "name": d["name"], "channels": int(d["max_input_channels"]),
                        "default_rate": float(d["default_samplerate"]),
                        "outputs": int(d.get("max_output_channels", 0)),
                        "usable": d["max_input_channels"] >= 2})
    return out


# ---------------------------------------------------------------- the recorder


SNIFF_MAX_S = 15  # longest short listen kept


@dataclass
class _Meter:
    peak: float = 0.0
    hold: float = 0.0
    clipped: bool = False
    sumsq: float = 0.0
    n: int = 0

    def add(self, x: np.ndarray) -> None:
        p = float(np.max(np.abs(x))) if x.size else 0.0
        self.peak = max(self.peak, p)
        self.hold = max(self.hold, p)
        self.clipped |= p >= 10 ** (CLIP_DBFS / 20)
        self.sumsq += float(np.sum(x.astype(np.float64) ** 2))
        self.n += len(x)

    def take(self) -> dict:
        """Peak and RMS since the last call (for the meters), plus the held peak."""
        rms = np.sqrt(self.sumsq / self.n) if self.n else 0.0
        d = {"peak_db": round(_db(self.peak), 1), "rms_db": round(_db(rms), 1),
             "hold_db": round(_db(self.hold), 1), "clipped": self.clipped}
        self.peak, self.sumsq, self.n = 0.0, 0.0, 0
        return d

    def reset_hold(self) -> None:
        self.hold, self.clipped = 0.0, False


@dataclass
class Session:
    device: int
    pickup_channel: int  # 0-based
    mic_channel: int     # 0-based
    rate: int = CAPTURE_RATE


@dataclass
class Recording:
    pickup: np.ndarray
    mic: np.ndarray
    rate: int
    overflows: int
    steps: list[Step]
    step_starts: list[float] = field(default_factory=list)


class Recorder:
    """Opens one input stream and keeps meters running; records on demand.

    ``monitor()`` starts metering only. ``start_take()`` additionally keeps
    every sample until ``stop_take()``.
    """

    def __init__(self, session: Session, backend=None, listener=None):
        if session.pickup_channel == session.mic_channel:
            raise ValueError("the pickup and mic must be on different input channels")
        self.session = session
        self._sd = backend or _backend()
        self._lock = threading.Lock()
        self._meters = [_Meter(), _Meter()]
        self._chunks: list[np.ndarray] | None = None
        self._block_levels: list[tuple[int, float]] = []  # (frames, pickup RMS) per block, during a take
        self._taken = 0  # chunks already handed out by new_audio()
        self._sniff: list[np.ndarray] | None = None  # pickup only, while listening for the lowest note
        self._sniff_n = 0
        self._overflows = 0
        self._stream = None
        # Optional headphone monitor (tonegrain.monitor.Monitor). When present, recording and
        # listening share ONE duplex stream: a second stream on the same device can starve this one.
        self.listener = listener
        if listener is not None:
            listener.host = self
        self.engine = None          # native.NativeEngine when the compiled engine runs the stream
        self._drainer = None
        self._drain_lock = threading.Lock()
        self._engine_counts = {"input_overflows": 0, "ring_overflows": 0}
        self.use_native = True

    @property
    def taking(self) -> bool:
        return self._chunks is not None

    # stream control

    def _duplex_callback(self, indata, outdata, frames, time_info, status):
        self._callback(indata, frames, time_info, status)  # the take first, untouched
        try:
            self.listener.process(indata, outdata, frames, time_info, status)
        except Exception:  # a monitoring fault must never cost the recording
            outdata.fill(0)

    def _callback(self, indata, frames, time_info, status):
        if status and getattr(status, "input_overflow", False):
            self._overflows += 1
        self._ingest(indata[:, [self.session.pickup_channel, self.session.mic_channel]])

    def _ingest(self, pair: np.ndarray) -> None:
        """pair: (n, 2) pickup, mic, exactly as the driver delivered them."""
        with self._lock:
            self._meters[0].add(pair[:, 0])
            self._meters[1].add(pair[:, 1])
            if self._sniff is not None and self._sniff_n < SNIFF_MAX_S * self.session.rate:
                self._sniff.append(np.array(pair, dtype=np.float32, copy=True))
                self._sniff_n += len(pair)
            if self._chunks is not None:
                self._chunks.append(np.array(pair, dtype=np.float32, copy=True))
                x = pair[:, 0].astype(np.float64)
                self._block_levels.append((len(x), float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0))

    def monitor(self) -> None:
        if self._stream is not None:
            return
        s = self.session
        channels = max(s.pickup_channel, s.mic_channel) + 1
        extra = {}
        if sys.platform == "darwin" and hasattr(self._sd, "CoreAudioSettings"):
            # switch the device to our rate; refuse a hidden sample-rate conversion
            extra["extra_settings"] = self._sd.CoreAudioSettings(change_device_parameters=True,
                                                                 fail_if_conversion_required=True)
        L = self.listener
        if L is not None and self.use_native and self._start_native(L, channels):
            return
        L = self.listener
        if L is None:
            self._stream = self._sd.InputStream(device=s.device, channels=channels, samplerate=s.rate,
                                                blocksize=RECORD_BLOCK, dtype="float32", latency="high",
                                                callback=self._callback, **extra)
        else:
            if "extra_settings" in extra:
                extra["extra_settings"] = (extra["extra_settings"], extra["extra_settings"])
            if sys.getswitchinterval() > 0.0005:
                sys.setswitchinterval(0.0005)  # let the audio thread in quickly (default 5 ms > buffer)
            self._stream = self._sd.Stream(device=(s.device, s.device), channels=(channels, L.out_ch + 2),
                                           samplerate=s.rate, blocksize=L.block, dtype="float32",
                                           latency=L.req_latency, callback=self._duplex_callback, **extra)
        self._stream.start()
        if L is not None:
            L.stream_started(self._stream)
        actual = int(round(getattr(self._stream, "samplerate", s.rate)))
        if actual != s.rate:
            self.close()
            raise RuntimeError(f"the interface is running at {actual} Hz; set it to {s.rate} Hz")

    def _start_native(self, L, channels: int) -> bool:
        """Run the stream in the compiled engine. False (and the Python stream is used) if it can't."""
        from . import native
        from .monitor import FADE_MS, MONITOR_TAPS

        lib = getattr(self._sd, "_libname", None)
        if not lib or not native.available():
            return False
        s = self.session
        eng = native.NativeEngine(L.block, MONITOR_TAPS, s.rate, channels, L.out_ch + 2,
                                  s.pickup_channel, s.mic_channel, L.out_ch, FADE_MS)
        try:
            eng.start(lib, s.device, L.req_latency, mac_strict=sys.platform == "darwin")
        except RuntimeError as e:
            eng.close()
            L.engine_error = str(e)
            return False
        info = eng.stream_info()
        if info and int(round(info[2])) != s.rate:
            eng.close()
            raise RuntimeError(f"the interface is running at {int(round(info[2]))} Hz; set it to {s.rate} Hz")
        self.engine = eng
        self._engine_counts = {"input_overflows": 0, "ring_overflows": 0}
        L.attach_engine(eng)
        self._stop_drain = threading.Event()
        self._drainer = threading.Thread(target=self._drain_loop, daemon=True)
        self._drainer.start()
        return True

    def _drain(self) -> None:
        eng = self.engine
        if eng is None:
            return
        with self._drain_lock:
            x = eng.read()
            c = eng.counters()
            for k in ("input_overflows", "ring_overflows"):
                if c[k] > self._engine_counts[k]:
                    self._overflows += c[k] - self._engine_counts[k]
                    self._engine_counts[k] = c[k]
            if len(x):
                self._ingest(x)

    def _drain_loop(self) -> None:
        while not self._stop_drain.wait(0.005):
            self._drain()

    @property
    def native(self) -> bool:
        return self.engine is not None

    def close(self) -> None:
        if self.engine is not None:
            self._stop_drain.set()
            if self._drainer is not None:
                self._drainer.join(1)
            self.engine.stop()
            self._drain()
            if self.listener is not None:
                self.listener.attach_engine(None)
            self.engine.close()
            self.engine = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def restart(self) -> None:
        """Reopen the stream (e.g. a new headphone buffer size). Refused during a take."""
        if self.taking:
            raise RuntimeError("can't change the stream while recording")
        self.close()
        self.monitor()

    # meters

    def meters(self) -> dict:
        with self._lock:
            return {"pickup": self._meters[0].take(), "mic": self._meters[1].take()}

    def reset_hold(self) -> None:
        with self._lock:
            for m in self._meters:
                m.reset_hold()

    def held(self) -> tuple[ChannelLevel, ChannelLevel]:
        with self._lock:
            return tuple(ChannelLevel(_db(m.hold), m.clipped) for m in self._meters)  # type: ignore[return-value]

    # a short listen, e.g. for the lowest note (not saved)

    def sniff_start(self) -> None:
        with self._lock:
            self._sniff, self._sniff_n = [], 0

    def sniff_stop(self) -> tuple[np.ndarray, np.ndarray]:
        """The (pickup, mic) heard since ``sniff_start()``, at most ``SNIFF_MAX_S`` seconds."""
        self._drain()
        with self._lock:
            chunks, self._sniff, self._sniff_n = self._sniff or [], None, 0
        data = np.concatenate(chunks) if chunks else np.zeros((0, 2), dtype=np.float32)
        return data[:, 0].copy(), data[:, 1].copy()

    # recording

    def start_take(self) -> None:
        with self._lock:
            self._chunks = []
            self._taken = 0
            self._block_levels = []
            self._overflows = 0

    def block_levels(self, start: int = 0) -> list[tuple[int, float]]:
        with self._lock:
            return self._block_levels[start:]

    def take_audio(self) -> tuple[np.ndarray, np.ndarray]:
        """A copy of everything recorded so far in the current take (pickup, mic)."""
        self._drain()
        with self._lock:
            chunks = list(self._chunks or [])
        if not chunks:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        data = np.concatenate(chunks)
        return data[:, 0], data[:, 1]

    def new_audio(self) -> np.ndarray | None:
        """Samples recorded since the last call, ``(n, 2)`` (pickup, mic), or None if none."""
        with self._lock:
            if not self._chunks or self._taken >= len(self._chunks):
                return None
            new = self._chunks[self._taken:]
            self._taken = len(self._chunks)
        return np.concatenate(new)

    def stop_take(self) -> tuple[np.ndarray, np.ndarray, int]:
        self._drain()  # everything the engine has captured up to now
        with self._lock:
            chunks, self._chunks = self._chunks or [], None
            overflows = self._overflows
        data = np.concatenate(chunks) if chunks else np.zeros((0, 2), dtype=np.float32)
        return data[:, 0].copy(), data[:, 1].copy(), overflows


def save_take(out_dir: Path, name: str, pickup: np.ndarray, mic: np.ndarray, rate: int) -> tuple[Path, Path]:
    """Write the raw takes losslessly as 32-bit float mono WAVs (no gain change, no dither)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p, m = out_dir / f"{name} - DI.wav", out_dir / f"{name} - Mic.wav"
    sf.write(str(p), pickup, rate, subtype="FLOAT")
    sf.write(str(m), mic, rate, subtype="FLOAT")
    return p, m


def noise_and_peaks(pickup: np.ndarray, mic: np.ndarray, rate: int, steps: list[Step]) -> dict:
    """Noise floor from the silent opening step and loud peaks from the rest, per channel."""
    n0 = int(steps[0].seconds * rate) if steps and steps[0].silent else 0
    skip = int(0.5 * rate)  # ignore the first half-second (settling, the click of the button)
    out = {}
    for key, x in (("pickup", pickup), ("mic", mic)):
        quiet = x[skip:n0] if n0 > skip else x[:0]
        play = x[n0:]
        out[key] = {"noise_rms_db": round(_db(float(np.sqrt(np.mean(quiet.astype(np.float64) ** 2)))), 1)
                    if quiet.size else None,
                    "peak_db": round(_db(float(np.max(np.abs(play)))), 1) if play.size else None,
                    "clipped": bool(play.size and np.max(np.abs(play)) >= 10 ** (CLIP_DBFS / 20))}
    return out


ACTIVE_ABOVE_NOISE_DB = 12.0   # a block counts as playing when this far above the silent opening
ACTIVE_FLOOR_DBFS = -60.0      # ...and above this absolute level
ACTIVE_FRACTION = 0.7          # a step wants this share of its length as actual playing
MAX_EXTENSION = 0.6            # and may run this much longer to get it
MAX_TOPUPS = 2                 # extra targeted steps when some bands are still unsettled
TOPUP_SECONDS = 15.0           # longest a top-up runs
TOPUP_MIN_SECONDS = 6.0        # a top-up ends early once every band is learned, after this long


class ScriptRun:
    """Runs the guided take on a worker thread; the UI polls ``status()``.

    Silent steps run for their set length. A playing step moves on once it has
    lasted its set length **and** captured enough actual playing (blocks above
    the noise floor measured in the silent opening). If the player paused or
    played below the noise, the step holds for up to 60% longer, showing a
    "keep going" prompt, then moves on regardless.

    Meanwhile every playing frame feeds a :class:`~tonegrain.coverage.BandCoverage`.
    Before the ring-out, if some frequency bands are still unsettled, up to
    two short top-up steps are added that ask for the kind of playing that
    feeds them (low notes, mid-range notes, bright high notes, crisp attacks). A
    top-up ends as soon as everything is learned.
    """

    def __init__(self, recorder: Recorder, steps: list[Step], clock=time.monotonic, sleep=time.sleep,
                 rate: int | None = None, coverage_low_hz: float | None = None):
        self.recorder, self.steps = recorder, steps
        self.rate = rate or recorder.session.rate
        self._clock, self._sleep = clock, sleep
        self._t0 = None
        self._cancel = threading.Event()
        self.done = threading.Event()
        self.result: tuple[np.ndarray, np.ndarray, int] | None = None
        self.cancelled = False
        self.index = 0
        self._step_t0 = 0.0
        self._extended = False
        self._threshold: float | None = None
        self._noise_levels: list[float] = []
        self._seen_blocks = 0
        self._active_frames = 0
        self.step_report: list[dict] = []
        self.steps = list(steps)
        self.coverage = BandCoverage(self.rate, *(() if coverage_low_hz is None else (coverage_low_hz,)))
        self.topups = 0

    @property
    def total_seconds(self) -> float:
        return float(sum(s.seconds for s in self.steps))

    def start(self) -> None:
        self.recorder.start_take()
        self._t0 = self._step_t0 = self._clock()
        threading.Thread(target=self._run, daemon=True).start()

    def _absorb_levels(self) -> None:
        audio = self.recorder.new_audio()
        if audio is not None and len(audio):
            self.coverage.feed(audio, self._threshold)
        new = self.recorder.block_levels(self._seen_blocks)
        self._seen_blocks += len(new)
        step = self.steps[self.index] if self.index < len(self.steps) else None
        for frames, lv in new:
            if step is not None and step.silent and self._threshold is None:
                self._noise_levels.append(lv)
            elif self._threshold is not None and lv >= self._threshold:
                self._active_frames += frames

    def _set_threshold(self) -> None:
        noise = float(np.median(self._noise_levels)) if self._noise_levels else 0.0
        self._threshold = max(noise * 10 ** (ACTIVE_ABOVE_NOISE_DB / 20), 10 ** (ACTIVE_FLOOR_DBFS / 20))

    def _advance(self, now: float) -> None:
        st = self.steps[self.index]
        cov = self.coverage.summary()
        self.step_report.append({"title": st.title, "kind": st.kind, "technique": st.technique,
                                 "seconds": round(now - self._step_t0, 1),
                                 "active_seconds": round(self._active_frames / self.rate, 1),
                                 "extended": self._extended,
                                 "bands_learned": f"{cov['learned']}/{cov['needed']}"})
        if st.silent and self._threshold is None:
            self._set_threshold()
        self.index += 1
        self._step_t0 = now
        self._active_frames = 0
        self._extended = False
        nxt = self.steps[self.index] if self.index < len(self.steps) else None
        if nxt is not None and nxt.kind == "ring" and st.kind in ("play", "topup") \
                and self.topups < MAX_TOPUPS and not self._cancel.is_set():
            region = self.coverage.weakest_region()
            if region is not None:
                self.topups += 1
                self.steps.insert(self.index, Step(TOPUP_SECONDS, region.title,
                                                   region.detail + " End on a long note or full chord.", kind="topup"))

    def _run(self) -> None:
        while not self._cancel.is_set() and self.index < len(self.steps):
            self._sleep(0.05)
            self._absorb_levels()
            now = self._clock()
            st = self.steps[self.index]
            t = now - self._step_t0
            if st.kind == "topup":
                # ends early once every band is learned (checked after the minimum), else at its length
                if t >= st.seconds or (t >= TOPUP_MIN_SECONDS and self.coverage.summary()["complete"]):
                    self._advance(now)
                continue
            if t < st.seconds:
                continue
            if st.silent or st.kind == "ring":  # a ring-out decays below 'playing' by design
                self._advance(now)
                continue
            enough = self._active_frames / self.rate >= ACTIVE_FRACTION * st.seconds
            if enough or t >= st.seconds * (1 + MAX_EXTENSION):
                self._advance(now)
            else:
                self._extended = True
        self.result = self.recorder.stop_take()
        self.cancelled = self._cancel.is_set()
        self.done.set()

    def cancel(self) -> None:
        self._cancel.set()

    def elapsed(self) -> float:
        return 0.0 if self._t0 is None else self._clock() - self._t0

    def status(self) -> dict:
        i = min(self.index, len(self.steps))
        total = self.total_seconds
        if i >= len(self.steps):
            return {"index": i, "count": len(self.steps), "title": "Done", "detail": "", "silent": True,
                    "step_left": 0, "elapsed": round(total, 1), "total": round(total, 1), "next": None,
                    "extended": False, "topup": False, "coverage": self.coverage.summary()}
        st = self.steps[i]
        t = self._clock() - self._step_t0
        nxt = self.steps[i + 1] if i + 1 < len(self.steps) else None
        done_before = sum(s.seconds for s in self.steps[:i])
        return {"index": i, "count": len(self.steps), "title": st.title,
                "detail": ("Keep going: the app needs a little more playing for this step. " if self._extended else "")
                          + st.detail,
                "silent": st.silent, "step_left": round(max(0.0, st.seconds - t), 1),
                "elapsed": round(done_before + min(t, st.seconds), 1), "total": round(total, 1),
                "next": nxt.title if nxt else None, "extended": self._extended,
                "active": round(self._active_frames / self.rate, 1),
                "topup": st.kind == "topup", "coverage": self.coverage.summary()}

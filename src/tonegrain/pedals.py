"""IR pedals people load custom IRs into, and the file each one wants.

Picking a pedal in the app sets the IR's sample rate and offers only the
lengths that pedal can use. Every pedal here takes 24-bit WAV. Lengths are
in samples at the pedal's rate, so a pedal limited to 2048 or 1024 samples
gets exactly that many rather than a rounder, shorter number of
milliseconds.

The figures come from each maker's documentation, support pages or user
forums, checked in December 2026. Loaders change with firmware updates, so
"Other" keeps every length and rate available.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pedal:
    key: str
    label: str
    rate: int  # the sample rate it wants
    lengths: tuple[int, ...]  # IR lengths it can use, in samples at ``rate``
    default: int  # the length to pick first
    note: str = ""
    latency_ms: tuple[tuple[int, float], ...] = ()  # (length in samples, published latency), where known

    def ms(self, taps: int) -> float:
        return 1000.0 * taps / self.rate

    def to_dict(self) -> dict:
        lat = dict(self.latency_ms)
        return {"key": self.key, "label": self.label, "rate": self.rate, "default": self.default, "note": self.note,
                "lengths": [{"taps": t, "ms": round(self.ms(t), 3), "label": length_label(t, self.rate),
                             **({"latency_ms": lat[t]} if t in lat else {})} for t in self.lengths]}


def length_label(taps: int, rate: int) -> str:
    """``200 ms`` for a round length, ``2048 samples (43 ms)`` for a power-of-two one."""
    ms = 1000.0 * taps / rate
    if taps & (taps - 1) == 0:
        return f"{taps} samples ({ms:.0f} ms)"
    return f"{ms:g} ms"


def _ms(*ms: float, rate: int = 48000) -> tuple[int, ...]:
    return tuple(int(round(m * rate / 1000)) for m in ms)


OTHER_MS = (20, 40, 100, 200, 400, 500)

PEDALS = (
    Pedal("other", "Other / not listed", 48000, _ms(*OTHER_MS), 9600,
          "Every length at 48 kHz. Check your pedal's longest IR and use that, or the nearest below it."),
    Pedal("opus", "Opus", 48000, _ms(40, 100, 200), 9600,
          "Set Global, Audio Performance to the same length; its default plays only the first 40 ms.",
          latency_ms=((1920, 2.2), (4800, 3.5), (9600, 4.8))),
    Pedal("cab_m", "Two Notes C.A.B. M / M+", 48000, _ms(200), 9600,
          "Load the IR into a mic slot with the amp and power amp sections off."),
    Pedal("tc_impulse", "TC Electronic Impulse", 48000, _ms(200), 9600),
    Pedal("boss_ir200", "Boss IR-200", 48000, _ms(200, 500), 9600,
          "Takes 200 or 500 ms IRs. 500 ms only helps big, low instruments such as double bass."),
    Pedal("iridium", "Strymon Iridium", 96000, _ms(200, 500, rate=96000), 19200,
          "Only accepts 96 kHz files, so these IRs are resampled from the 48 kHz filter with the same "
          "high-quality resampler as everywhere else. Use Amp Bypass so only the IR shapes the sound."),
    Pedal("helix", "Line 6 Helix / HX Stomp / Pod Go", 48000, (1024, 2048), 2048,
          "Choose the 2048-sample IR block. The pedal shortens anything longer."),
    Pedal("axefx3", "Fractal Axe-Fx III", 48000, (2048, 8192), 8192,
          "Import as UltraRes (about 170 ms); a normal import keeps only 2048 samples."),
    Pedal("fm", "Fractal FM3 / FM9", 48000, (1024,), 1024, "Standard IRs are 1024 samples."),
    Pedal("quad_cortex", "Neural DSP Quad Cortex", 48000, (1024,), 1024,
          "Uses only the first 1024 samples (about 21 ms)."),
)


def pedal(key: str | None) -> Pedal:
    for p in PEDALS:
        if p.key == key:
            return p
    return PEDALS[0]

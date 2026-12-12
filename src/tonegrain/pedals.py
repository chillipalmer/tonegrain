"""IR pedals people load custom IRs into, and the file each one wants.

Picking a pedal in the app sets the IR's sample rate and bit depth and offers
only the lengths that pedal can use. Every pedal listed takes 24-bit WAV;
"Other" lets you choose the rate and bit depth yourself. Lengths are
in samples at the pedal's rate, so a pedal limited to 2048 or 1024 samples
gets exactly that many rather than a rounder, shorter number of
milliseconds.

The figures come from each maker's documentation, support pages or user
forums, checked in December 2026. Every listed loader accepts 24-bit, 48 kHz
WAV except the one that only takes 96 kHz. Several also take 44.1 or 96 kHz,
16-bit or 32-bit float, so the IRs are written at 48 kHz, 24-bit where that
works, and one editor converts every IR to 16-bit itself. Loaders change with firmware updates, so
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
    bits: int = 24  # the bit depth it wants (32 means 32-bit float)

    def ms(self, taps: int) -> float:
        return 1000.0 * taps / self.rate

    def to_dict(self) -> dict:
        lat = dict(self.latency_ms)
        def lengths(taps: tuple[int, ...], rate: int) -> list[dict]:
            return [{"taps": t, "ms": round(1000.0 * t / rate, 3), "label": length_label(t, rate),
                     **({"latency_ms": lat[t]} if t in lat and rate == self.rate else {})} for t in taps]

        d = {"key": self.key, "label": self.label, "rate": self.rate, "bits": self.bits, "default": self.default,
             "note": self.note, "lengths": lengths(self.lengths, self.rate)}
        if self.key == OTHER:  # the rate and bit depth are chosen by hand; the lengths follow the rate
            d.update(rates=list(OTHER_RATES), bit_depths=list(OTHER_BITS),
                     lengths_by_rate={str(r): lengths(other_lengths(r), r) for r in OTHER_RATES})
        return d


def length_label(taps: int, rate: int) -> str:
    """``200 ms`` for a round length, ``2048 samples (43 ms)`` for a power-of-two one."""
    ms = 1000.0 * taps / rate
    if taps & (taps - 1) == 0:
        return f"{taps} samples ({ms:.0f} ms)"
    return f"{ms:g} ms"


def _ms(*ms: float, rate: int = 48000) -> tuple[int, ...]:
    return tuple(int(round(m * rate / 1000)) for m in ms)


OTHER = "other"
OTHER_MS = (20, 40, 100, 200, 400, 500)
OTHER_RATES = (44100, 48000, 88200, 96000)
OTHER_BITS = (16, 24, 32)  # 32 is 32-bit float
SUBTYPES = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}


def bits_label(bits: int) -> str:
    return "32-bit float" if bits == 32 else f"{bits}-bit"


def other_lengths(rate: int) -> tuple[int, ...]:
    """The "Other" lengths (20 to 500 ms) in samples at ``rate``."""
    return _ms(*OTHER_MS, rate=rate)

PEDALS = (
    Pedal(OTHER, "Other / not listed", 48000, _ms(*OTHER_MS), 9600,
          "Check your pedal's longest IR and use that, or the nearest below it."),
    Pedal("opus", "Opus", 48000, _ms(40, 100, 200), 9600,
          "Set Global, Audio Performance to the same length; its default plays only the first 40 ms.",
          latency_ms=((1920, 2.2), (4800, 3.5), (9600, 4.8))),
    Pedal("cab_m", "Two Notes C.A.B. M / M+", 48000, _ms(20, 40, 100, 200), 9600,
          "Load the IR into a mic slot with the amp and power amp sections off."),
    Pedal("tc_impulse", "TC Electronic Impulse", 48000, _ms(200), 9600),
    Pedal("boss_ir200", "Boss IR-200", 48000, _ms(200, 500), 9600,
          "Takes 200 or 500 ms IRs. 500 ms only helps big, low instruments such as double bass."),
    Pedal("iridium", "Strymon Iridium", 96000, _ms(200, 500, rate=96000), 19200,
          "Only accepts 96 kHz files, so these IRs are converted from the 48 kHz filter by an exact "
          "redesign (within 0.001 dB of training at 96 kHz). Use Amp Bypass so only the IR shapes the sound."),
    Pedal("helix", "Line 6 Helix / HX Stomp / Pod Go", 48000, (1024, 2048), 2048,
          "Choose the 2048-sample IR block. The pedal shortens anything longer, and its editor stores IRs "
          "as 16-bit, 48 kHz."),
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

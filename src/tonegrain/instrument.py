"""What the instrument is: its lowest note and how it is played.

Everything that used to assume a guitar-sized instrument follows from these
two facts instead:

* the **lowest note** sets the frequency limits: where the learned filter stops
  holding its gain flat, where the scores and the take's progress meter start,
  the stage IR's feedback-prone region, where the body-notch search looks, and
  the suggested low-cut;
* the **playing styles** (plucked, strummed, bowed, percussive) choose what the
  guided take asks for.

The limits are chosen so a standard six-string guitar (lowest note E2, 82.4 Hz)
gets the filter, scores and stage settings the app used before, and
higher-tuned instruments never get limits *above* those; only instruments that
reach lower than a guitar move them down. (The progress meter now also asks
for the third-octave band that holds the lowest note, 79 Hz on a guitar.)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

STYLES = ("plucked", "strummed", "bowed", "percussive")

_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#b♯♭]?)(-?\d)\s*$")
_SEMITONE = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_hz(note: str) -> float:
    """Frequency of a note name such as ``E1``, ``C#2`` or ``Bb0`` (A4 = 440 Hz)."""
    m = _NOTE_RE.match(note)
    if not m:
        raise ValueError(f"not a note name: {note!r} (use e.g. E1, C2, G3)")
    letter, acc, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    semis = _SEMITONE[letter] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(acc, 0)
    return 440.0 * 2.0 ** ((semis + 12 * (octave - 4)) / 12)


def note_name(hz: float) -> str:
    """The nearest note name to ``hz``, e.g. 41.2 -> ``E1``."""
    k = int(round(12 * math.log2(hz / 440.0))) + 57  # semitones above C0
    return f"{_NAMES[k % 12]}{k // 12}"


def parse_lowest(value: str | float) -> float:
    """A lowest note given as a note name (``E1``) or in Hz (``41.2``)."""
    if isinstance(value, (int, float)):
        hz = float(value)
    else:
        try:
            hz = float(value)
        except ValueError:
            hz = note_hz(value)
    if not 20.0 <= hz <= 1000.0:
        raise ValueError("the lowest note must be between 20 and 1000 Hz")
    return hz


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    lowest: str
    styles: tuple[str, ...]


# Starting points only: each one just fills in the lowest note and the styles.
PRESETS = (
    Preset("guitar", "Guitar", "E2", ("plucked", "strummed")),
    Preset("mandolin", "Mandolin", "G3", ("plucked", "strummed")),
    Preset("ukulele", "Ukulele", "C4", ("plucked", "strummed")),
    Preset("small", "Other small-bodied (cavaquinho, charango…)", "G3", ("plucked", "strummed")),
    Preset("double_bass", "Double bass", "E1", ("plucked", "bowed")),
    Preset("double_bass_c", "Double bass, low C extension", "C1", ("plucked", "bowed")),
    Preset("bass_guitar", "Acoustic bass guitar", "E1", ("plucked",)),
    Preset("cello", "Cello", "C2", ("bowed", "plucked")),
    Preset("viola", "Viola", "C3", ("bowed", "plucked")),
    Preset("violin", "Violin", "G3", ("bowed", "plucked")),
)

GUITAR_LOWEST_HZ = note_hz("E2")


@dataclass(frozen=True)
class Limits:
    """Frequency limits that follow from the lowest note."""

    fmin_hz: float  # the learned filter holds its gain flat below this
    score_fmin_hz: float  # scores (LSD bands) start here
    coverage_low_hz: float  # the take's progress meter asks for bands from here up
    stage_band_hz: tuple[float, float]  # the stage IR caps boost in this feedback-prone region
    notch_search_hz: tuple[float, float]  # where the body-notch search looks
    low_cut_hz: float  # suggested low-cut: a little below the lowest note


def limits_for(lowest_hz: float) -> Limits:
    lo = float(lowest_hz)
    return Limits(
        fmin_hz=round(min(40.0, 0.8 * lo), 1),
        score_fmin_hz=round(min(50.0, lo * 2 ** (-1 / 12)), 1),
        coverage_low_hz=round(min(80.0, lo * 2 ** (-1 / 6)), 1),
        stage_band_hz=(float(min(80, round(0.97 * lo))), 250.0),
        notch_search_hz=(round(min(70.0, 0.85 * lo), 1), 400.0),
        low_cut_hz=float(max(20, 5 * round(0.85 * lo / 5))),
    )


@dataclass
class InstrumentSetup:
    lowest_hz: float = GUITAR_LOWEST_HZ
    styles: tuple[str, ...] = ("plucked", "strummed")

    def __post_init__(self) -> None:
        self.lowest_hz = parse_lowest(self.lowest_hz)
        styles = tuple(s for s in STYLES if s in set(self.styles))  # canonical order, no repeats
        unknown = set(self.styles) - set(STYLES)
        if unknown:
            raise ValueError(f"unknown playing style(s): {', '.join(sorted(unknown))}")
        self.styles = styles or ("plucked",)

    @property
    def limits(self) -> Limits:
        return limits_for(self.lowest_hz)

    @property
    def lowest_name(self) -> str:
        return note_name(self.lowest_hz)

    def to_dict(self) -> dict:
        return {"lowest_hz": round(self.lowest_hz, 2), "lowest_note": self.lowest_name, "styles": list(self.styles)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "InstrumentSetup":
        d = d or {}
        return cls(d.get("lowest_hz", GUITAR_LOWEST_HZ), tuple(d.get("styles") or ("plucked", "strummed")))


LOW_INSTRUMENT_HZ = 70.0  # below this lowest note the setup tips for big, low instruments apply


def setup_tips(setup: InstrumentSetup) -> list[dict]:
    """Advice for the capture that depends on the instrument, shown before recording.

    Big, low instruments (double bass, cello, bass guitar) need two things a
    guitar mostly gets away without: a pickup input that keeps the bottom octave,
    and a mic setup that doesn't learn the room's boom as part of the instrument.
    """
    if setup.lowest_hz >= LOW_INSTRUMENT_HZ:
        return []
    return [
        {"key": "impedance", "title": "Keep the pickup's low end.",
         "text": "A passive piezo pickup (one with no battery or preamp) loses its low notes into an ordinary "
                 "1 MΩ instrument input: the bottom octave fades out, and the IR can only boost it back along "
                 "with hiss. Put a preamp between the pickup and the interface, or use an input of about "
                 "10 MΩ. Pickups with their own preamp, and magnetic pickups, are fine as they are."},
        {"key": "room", "title": "Keep the room's boom out of the low end.",
         "text": "Ordinary rooms boom between about 40 and 120 Hz, and the mic hears that as part of the "
                 "instrument. Use an omni mic if you have one (a cardioid close up swells the bass), 30–50 cm "
                 "away and pointed at the body, with the player out of the corners and well away from walls."},
    ]


def describe(setup: InstrumentSetup) -> dict:
    """Everything the app shows about an instrument setup: limits, suggested low-cut and tips."""
    lim = setup.limits
    return {**setup.to_dict(), "low_cut_hz": lim.low_cut_hz, "stage_band_hz": list(lim.stage_band_hz),
            "fmin_hz": lim.fmin_hz, "tips": setup_tips(setup)}


def note_choices(low: str = "A0", high: str = "C5") -> list[dict]:
    """Every note from ``low`` to ``high``, for a lowest-note picker."""
    a, b = (int(round(12 * math.log2(note_hz(n) / 440.0))) for n in (low, high))
    return [{"name": note_name(440.0 * 2 ** (k / 12)), "hz": round(440.0 * 2 ** (k / 12), 2)} for k in range(a, b + 1)]

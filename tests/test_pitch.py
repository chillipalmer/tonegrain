"""Hearing the lowest note: the player plays it, the app names it."""

import time

import numpy as np
import pytest

from tonegrain.app.api import AppApi
from tonegrain.pitch import lowest_note

from .test_capture import FakeBackend

R = 48000


def _note(f, dur=1.5, amps=(0.2, 1, 0.7, 0.5, 0.3, 0.2), decay=2.0, vibrato=0.0):
    t = np.arange(int(R * dur)) / R
    ph = 2 * np.pi * f * t + vibrato * np.sin(2 * np.pi * 5 * t)
    return sum(a * np.sin((i + 1) * ph) for i, a in enumerate(amps)) * np.exp(-t * decay)


def _played(f, times=3, **kw):
    rng = np.random.default_rng(1)
    x = np.concatenate([np.concatenate([_note(f, **kw), np.zeros(int(0.3 * R))]) for _ in range(times)]) * 0.1
    return x + rng.normal(0, 1e-4, len(x))


@pytest.mark.parametrize("name,hz", [("B0", 30.87), ("E1", 41.2), ("A2", 110.0), ("G3", 196.0), ("E4", 329.63)])
def test_names_the_note(name, hz):
    r = lowest_note(_played(hz), R)
    assert r["ok"] and r["note"] == name and abs(r["cents"]) <= 3


def test_a_weak_fundamental_is_not_heard_an_octave_up():
    r = lowest_note(_played(41.2, amps=(0.02, 1, 0.8, 0.6, 0.4)), R)
    assert r["note"] == "E1"


def test_bowed_with_vibrato():
    r = lowest_note(_played(41.2, decay=0.1, vibrato=0.3), R)
    assert r["note"] == "E1"


def test_a_detuned_instrument_reports_cents_off():
    r = lowest_note(_played(196.0 * 2 ** (-0.3 / 12)), R)
    assert r["note"] == "G3" and -35 <= r["cents"] <= -25


def test_a_stray_higher_note_does_not_win():
    r = lowest_note(np.concatenate([_played(41.2), _played(110.0, times=1)]), R)
    assert r["note"] == "E1"


def test_silence_and_noise_are_refused():
    assert not lowest_note(np.zeros(3 * R), R)["ok"]
    assert not lowest_note(np.random.default_rng(0).normal(0, 0.05, 3 * R), R)["ok"]
    assert not lowest_note(np.zeros(100), R)["ok"]


def test_listening_through_the_app(tmp_path):
    api = AppApi(settings_file=tmp_path / "s.json")
    assert not api.note_listen_result()["ok"]  # no inputs yet
    assert not api.note_listen_start()["ok"]
    be = FakeBackend()
    tone = (_played(55.0, times=2) * 4).astype(np.float32)  # A1
    be.source = np.stack([tone, tone], axis=1)
    api._backend = be
    assert api.open_inputs(1, 1, 4)["ok"]
    assert api.note_listen_start()["ok"]
    time.sleep(3.0)
    r = api.note_listen_result()
    api.close_inputs()
    assert r["ok"] and r["note"] == "A1", r

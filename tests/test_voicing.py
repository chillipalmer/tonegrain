import json

import numpy as np
import pytest
import soundfile as sf

from tonegrain.cli import main
from tonegrain.fir import frequency_response_db
from tonegrain.pipeline import TrainSettings, evaluate, profile_at_rate, train
from tonegrain.voicing import Voicing, apply_voicing

from .conftest import as_take

SR = 48000
quiet = lambda *a: None  # noqa: E731


@pytest.fixture(scope="module")
def profile(guitar_pairs):
    return train([as_take(guitar_pairs[0])], TrainSettings(), "v", log=quiet)[0]


def _delta(prof, voicing, freqs):
    h0, _, _ = profile_at_rate(prof, SR, False)
    h1, _, _ = profile_at_rate(prof, SR, False, voicing)
    return frequency_response_db(h1, freqs, SR) - frequency_response_db(h0, freqs, SR)


def test_off_by_default_leaves_taps_untouched(profile):
    h, lat = apply_voicing(profile.h, SR, profile.phase, profile.latency_samples, Voicing())
    assert h is profile.h and lat == profile.latency_samples


def test_quack_cut_is_a_broad_bell_at_its_centre(profile):
    f = np.array([100.0, 500.0, 1000.0, 2000.0, 8000.0])
    d = _delta(profile, Voicing(quack_cut_db=6), f)
    assert d[2] == pytest.approx(-6, abs=0.5)
    assert -4.5 < d[1] < -1.5 and -4.5 < d[3] < -1.5  # one octave either side: about half depth
    assert abs(d[0]) < 0.5 and abs(d[4]) < 0.5


def test_quack_centre_moves(profile):
    d = _delta(profile, Voicing(quack_cut_db=6, quack_hz=2000), np.array([1000.0, 2000.0]))
    assert d[1] == pytest.approx(-6, abs=0.5) and d[0] > -4.5


def test_air_is_a_high_shelf(profile):
    f = np.array([500.0, 2000.0, 8000.0, 16000.0])
    d = _delta(profile, Voicing(air_db=4), f)
    assert abs(d[0]) < 0.3 and abs(d[1]) < 0.5
    assert d[2] == pytest.approx(2, abs=0.5)  # half gain at the corner
    assert d[3] > 3.2


def test_controls_are_independent(profile):
    f = np.geomspace(100, 16000, 40)
    both = _delta(profile, Voicing(quack_cut_db=5, air_db=5), f)
    sep = _delta(profile, Voicing(quack_cut_db=5), f) + _delta(profile, Voicing(air_db=5), f)
    assert np.max(np.abs(both - sep)) < 0.3


def test_minimum_phase_profile_stays_live_safe(profile):
    h, _, lat = profile_at_rate(profile, SR, False, Voicing(quack_cut_db=4, air_db=4))
    assert len(h) == len(profile.h)
    assert lat < 4 and int(np.argmax(np.abs(h))) < 4  # minimum phase: peak within a few samples (< 0.1 ms)


def test_limits_are_enforced():
    with pytest.raises(ValueError):
        Voicing(quack_cut_db=20)
    with pytest.raises(ValueError):
        Voicing(air_db=-3)
    with pytest.raises(ValueError):
        Voicing(air_hz=500)


def test_evaluate_voices_model_only(profile, guitar_pairs):
    take = as_take(guitar_pairs[1], "heldout")
    plain = evaluate(profile, take)
    voiced = evaluate(profile, take, voicing=Voicing(quack_cut_db=4))
    assert voiced["results"]["eq_baseline"] == plain["results"]["eq_baseline"]
    assert voiced["results"]["model"] != plain["results"]["model"]
    assert voiced["filter"]["voicing"] == {"quack_cut_db": 4.0, "quack_hz": 1000.0}


def test_cli_export_ir_with_voicing(tmp_path, profile):
    p = profile.save(tmp_path / "v")
    out = tmp_path / "ir.wav"
    assert main(["export-ir", str(p), str(out), "--quack-cut", "--air", "3", "--air-hz", "10000"]) == 0
    side = json.loads((tmp_path / "ir.wav.json").read_text())
    assert side["voicing"] == {"quack_cut_db": 4.0, "quack_hz": 1000.0, "air_db": 3.0, "air_hz": 10000.0}
    info = sf.info(str(out))
    assert info.samplerate == SR and info.subtype == "PCM_24"

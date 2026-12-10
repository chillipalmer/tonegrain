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


def test_strength_scales_the_correction_shape(profile):
    from tonegrain.fir import correction_reference_db

    f = np.geomspace(100, 8000, 200)
    h0, b0, _ = profile_at_rate(profile, SR, False)
    full = frequency_response_db(h0, f, SR)
    lin = np.linspace(0, SR / 2, 32769)  # the reference is taken on the redesign's linear grid
    ref = correction_reference_db(lin, frequency_response_db(h0, np.maximum(lin, 1.0), SR))
    for s in (0.0, 0.5, 1.25):
        h, b, _ = profile_at_rate(profile, SR, False, Voicing(strength=s))
        got = frequency_response_db(h, f, SR)
        want = ref + s * (full - ref)
        assert np.sqrt(np.mean((got - want) ** 2)) < 0.5, s
        np.testing.assert_array_equal(b, b0)  # the EQ baseline stays a full-strength fit
    flat = frequency_response_db(profile_at_rate(profile, SR, False, Voicing(strength=0.0))[0], f, SR)
    assert np.ptp(flat) < 1.5
    with pytest.raises(ValueError):
        Voicing(strength=1.6)


def test_stage_notch_and_low_cut_shape():
    from tonegrain.voicing import StageShaping

    sh = StageShaping(notch_hz=196.0, notch_db=8.0, notch_q=6.0, low_cut_hz=80.0)
    g = sh.gain_db(np.array([196.0, 400.0, 2000.0, 80.0]))
    assert g[0] == pytest.approx(-8.0 - 10 * np.log10(1 + (80 / 196) ** 4), abs=0.05)
    assert g[1] > -1.0 and abs(g[2]) < 0.05 and g[3] == pytest.approx(-3.0, abs=0.3)
    assert not StageShaping().active
    with pytest.raises(ValueError):
        StageShaping(notch_hz=20.0)


def test_suggest_notch_finds_the_body_boost():
    from scipy import signal

    from tonegrain.voicing import suggest_notch_hz

    imp = np.zeros(8192)
    imp[0] = 1.0
    b, a = signal.iirpeak(193.0, 6.0, fs=SR)  # the filter's body boost, plus a smaller bump higher up
    h = imp + 4 * signal.lfilter(b, a, imp)
    b2, a2 = signal.iirpeak(440.0, 4.0, fs=SR)
    h = h + 1.5 * signal.lfilter(b2, a2, imp)
    assert suggest_notch_hz(h, SR) == pytest.approx(193.0, rel=0.02)
    assert suggest_notch_hz(imp, SR) is None

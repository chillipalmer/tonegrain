import numpy as np
import pytest

from tonegrain import capture, coverage
from tonegrain.instrument import (PRESETS, InstrumentSetup, limits_for, note_hz, note_name, parse_lowest,
                                  setup_tips)
from tonegrain.irpack import PedalIrOptions
from tonegrain.pipeline import TrainSettings


def test_note_names_round_trip():
    assert note_hz("A4") == pytest.approx(440.0)
    assert note_hz("E1") == pytest.approx(41.20, abs=0.01)
    assert note_hz("Bb0") == pytest.approx(note_hz("A#0"))
    assert note_name(41.2) == "E1" and note_name(82.4) == "E2"
    assert parse_lowest("41.2") == pytest.approx(41.2) and parse_lowest("C1") == pytest.approx(32.70, abs=0.01)
    with pytest.raises(ValueError):
        parse_lowest("H2")
    with pytest.raises(ValueError):
        InstrumentSetup(10.0)


def test_a_guitar_keeps_the_settings_it_always_had():
    s = PedalIrOptions().train_settings().estimate
    d = TrainSettings().estimate
    assert (s.fmin_hz, s.reference_band_hz, s.stage_band_hz) == (d.fmin_hz, d.reference_band_hz, d.stage_band_hz)
    lim = InstrumentSetup().limits
    assert lim.score_fmin_hz == 50.0 and lim.notch_search_hz == (70.0, 400.0)


def test_higher_instruments_never_raise_the_limits():
    for hz in (196.0, 440.0):
        lim = limits_for(hz)
        assert lim.fmin_hz == 40.0 and lim.score_fmin_hz == 50.0 and lim.stage_band_hz == (80.0, 250.0)


def test_double_bass_limits_reach_its_bottom_octave():
    lim = InstrumentSetup("E1", ("plucked", "bowed")).limits
    assert lim.fmin_hz < 41.2 * 0.85
    assert lim.score_fmin_hz < 41.2 < lim.score_fmin_hz * 2 ** (1 / 6)  # the lowest band holds E1
    assert lim.low_cut_hz < 41.2
    assert lim.stage_band_hz[0] <= 41.2
    assert coverage.band_centres(lim.coverage_low_hz)[0] == pytest.approx(39.4, abs=0.5)


def test_tips_only_for_low_instruments():
    assert setup_tips(InstrumentSetup()) == []
    keys = [t["key"] for t in setup_tips(InstrumentSetup("E1"))]
    assert keys == ["impedance", "room"]


def test_presets_are_valid():
    for p in PRESETS:
        InstrumentSetup(p.lowest, p.styles)


def test_bowed_and_plucked_script_has_both_and_labels_them():
    steps = capture.playing_script(1, ("plucked", "bowed"))
    techniques = {s.technique for s in steps}
    assert {"plucked", "bowed"} <= techniques
    titles = " ".join(s.title.lower() for s in steps)
    assert "bowed" in titles and "chords" not in titles
    playing = sum(s.seconds for s in steps if not s.silent)
    guitar = sum(s.seconds for s in capture.playing_script(1) if not s.silent)
    assert guitar < playing < 1.6 * guitar


def test_bowed_only_script_has_no_plucking():
    steps = capture.playing_script(1, ("bowed",))
    assert all(s.technique in ("bowed", "") for s in steps)


def test_low_coverage_bands_have_bins_and_learn():
    rate = 48000
    c = coverage.BandCoverage(rate, InstrumentSetup("E1").limits.coverage_low_hz)
    assert c.centres[0] < 41.2 and all(len(b) for b in c._bins)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(rate * 12)
    c.feed(np.stack([x, 0.5 * x], axis=1), 0.01)
    s = c.summary()
    assert s["complete"], s


def test_double_bass_export_records_its_setup(tmp_path):
    import json

    from tonegrain.audio import write_wav
    from tonegrain.irpack import make_pedal_irs
    from tonegrain.synthetic import make_pair

    pair = make_pair(seed=41, duration_s=30.0, scenario="guitar")
    write_wav(tmp_path / "b - DI.wav", pair.pickup, pair.sample_rate)
    write_wav(tmp_path / "b - Mic.wav", pair.mic, pair.sample_rate)
    opts = PedalIrOptions(setup=InstrumentSetup("E1", ("plucked", "bowed")), check_holdout=False)
    r = make_pedal_irs(tmp_path / "b - DI.wav", tmp_path / "b - Mic.wav", tmp_path / "out", opts, log=lambda _m: None)
    saved = json.loads(next(r.out_dir.glob("* - settings.json")).read_text())
    assert saved["instrument_setup"]["lowest_note"] == "E1"
    notes = next(r.out_dir.glob("* - notes.txt")).read_text()
    assert "between 40 and 250 Hz" in notes and "Lowest note: E1" in notes


def test_app_reads_the_setup_from_its_options():
    from tonegrain.app.api import AppApi

    assert AppApi.setup_from({}) == InstrumentSetup()
    s = AppApi.setup_from({"lowest_hz": "41.2", "style_plucked": True, "style_strummed": False, "style_bowed": True})
    assert s.lowest_name == "E1" and s.styles == ("plucked", "bowed")
    assert AppApi.options_from({"lowest_hz": "E1"}).setup.limits.fmin_hz < 40


def test_ir_lengths_have_latency_and_guidance():
    from tonegrain.irpack import IR_LENGTHS_MS, length_guide, loader_latency_ms, taps_for_ms

    assert loader_latency_ms(40) == 2.2 and loader_latency_ms(200) == 4.8
    lats = [length_guide(ms)["latency_ms"] for ms in IR_LENGTHS_MS]
    assert lats == sorted(lats) and lats[0] >= 1.0
    assert taps_for_ms(500) == 24000
    assert PedalIrOptions(taps=taps_for_ms(500)).train_settings().fir.taps == 32768
    assert PedalIrOptions().train_settings().fir.taps == TrainSettings().fir.taps


def test_app_reads_the_ir_length():
    from tonegrain.app.api import AppApi

    assert AppApi.options_from({}).taps == 9600
    assert AppApi.options_from({"ir_ms": "40"}).taps == 1920

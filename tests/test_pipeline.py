import numpy as np
import pytest
import soundfile as sf

from tonegrain.cli import main
from tonegrain.pipeline import TrainSettings, apply_profile, evaluate, train
from tonegrain.profile import Profile
from tonegrain.synthetic import make_pair

from .conftest import as_take

SR = 48000
quiet = lambda *a: None  # noqa: E731


def test_synthetic_data_is_deterministic():
    a, b = make_pair(3, 3.0), make_pair(3, 3.0)
    assert np.array_equal(a.pickup, b.pickup) and np.array_equal(a.mic, b.mic)
    assert not np.array_equal(a.pickup, make_pair(4, 3.0).pickup)


def test_training_is_reproducible(guitar_pairs):
    train_pair, _ = guitar_pairs
    p1 = train([as_take(train_pair)], TrainSettings(), "x", log=quiet)[0]
    p2 = train([as_take(train_pair)], TrainSettings(), "x", log=quiet)[0]
    assert np.array_equal(p1.h, p2.h)


def test_model_beats_fitted_eq_on_heldout_synthetic(guitar_pairs):
    """The success criterion on SYNTHETIC data. Real-instrument results must be measured separately."""
    train_pair, heldout = guitar_pairs
    prof = train([as_take(train_pair)], TrainSettings(), "syn", log=quiet)[0]
    rep = evaluate(prof, as_take(heldout, "heldout"))
    res = rep["results"]
    assert res["model"]["lsd_db"] < res["eq_baseline"]["lsd_db"] < res["raw_pickup"]["lsd_db"]
    assert rep["verdict"]["pass"] is True


def test_known_fir_heldout_is_close(known_fir_pairs):
    train_pair, heldout = known_fir_pairs
    s = TrainSettings()
    s.estimate.smoothing_octaves = 0.0
    s.fir.taps = 8192
    prof = train([as_take(train_pair)], s, "kf", log=quiet)[0]
    rep = evaluate(prof, as_take(heldout, "heldout"))
    assert rep["results"]["model"]["lsd_db"] < 1.0
    assert rep["results"]["model"]["ltas_error_db"] < 0.5


def test_normalisation_keeps_pickup_loudness(guitar_pairs):
    train_pair, _ = guitar_pairs
    prof = train([as_take(train_pair)], TrainSettings(), "x", log=quiet)[0]
    y = apply_profile(train_pair.pickup, SR, prof)
    ratio_db = 20 * np.log10(np.std(y) / np.std(train_pair.pickup))
    assert abs(ratio_db) < 0.1


def test_multiple_takes_and_stage_variant(guitar_pairs):
    a, b = guitar_pairs
    profs = train([as_take(a), as_take(b, "b")], TrainSettings(), "x", variants=("studio", "stage"), log=quiet)
    assert [p.variant for p in profs] == ["studio", "stage"]
    assert len(profs[0].training["takes"]) == 2


def test_linear_phase_latency_compensation(guitar_pairs):
    train_pair, _ = guitar_pairs
    s = TrainSettings()
    s.fir.phase, s.fir.taps = "linear", 1025
    prof = train([as_take(train_pair)], s, "lin", log=quiet)[0]
    assert prof.latency_samples == 512
    x = np.zeros(4000)
    x[1000] = 1.0
    y = apply_profile(x, SR, prof, compensate_latency=True)
    assert abs(int(np.argmax(np.abs(y))) - 1000) <= 2


def test_cli_end_to_end(tmp_path):
    d = tmp_path / "raw"
    assert main(["synth", str(d), "--duration", "10", "--invert"]) == 0
    prof = tmp_path / "out" / "syn"
    assert main(["train", "--take", str(d / "train_pickup.wav"), str(d / "train_mic.wav"), "--name", "Syn",
                 "--out", str(prof), "--stage-variant", "--instrument", "synthetic",
                 "--save-config", str(tmp_path / "cfg.json")]) == 0
    p = tmp_path / "out" / "syn.tgp.json"
    assert p.exists() and (tmp_path / "out" / "syn.stage.tgp.json").exists()
    assert main(["info", str(p)]) == 0
    assert main(["evaluate", str(p), "--take", str(d / "heldout_pickup.wav"), str(d / "heldout_mic.wav"),
                 "--strict", "--report", str(tmp_path / "r.json"),
                 "--audition-dir", str(tmp_path / "aud"), "--audition-seconds", "3"]) == 0
    assert len(list((tmp_path / "aud").glob("?.wav"))) == 4
    out = tmp_path / "rendered.wav"
    assert main(["apply", str(p), str(d / "heldout_pickup.wav"), str(out)]) == 0
    assert sf.info(out).subtype == "PCM_24" and sf.info(out).samplerate == SR
    # reproducing from saved settings gives the identical filter
    assert main(["train", "--take", str(d / "train_pickup.wav"), str(d / "train_mic.wav"), "--name", "Syn",
                 "--out", str(tmp_path / "again"), "--config", str(tmp_path / "cfg.json")]) == 0
    assert np.array_equal(Profile.load(p).h, Profile.load(tmp_path / "again.tgp.json").h)


def test_export_ir_round_trip(tmp_path, guitar_pairs):
    train_pair, _ = guitar_pairs
    prof = train([as_take(train_pair)], TrainSettings(), "x", log=quiet)[0]
    path = prof.save(tmp_path / "p")
    assert main(["export-ir", str(path), str(tmp_path / "ir.wav"), "--format", "float32"]) == 0
    ir, sr = sf.read(tmp_path / "ir.wav")
    assert sr == SR and np.max(np.abs(ir - prof.h)) < 1e-6
    assert main(["export-ir", str(path), str(tmp_path / "ir24.wav")]) == 0
    ir24, _ = sf.read(tmp_path / "ir24.wav")
    import json
    side = json.loads((tmp_path / "ir24.wav.json").read_text())
    restored = ir24 * 10 ** (-side["gain_offset_db"] / 20)
    assert np.max(np.abs(restored - prof.h)) < 1e-5


def test_rate_mismatch_requires_explicit_resample(guitar_pairs):
    train_pair, _ = guitar_pairs
    prof = train([as_take(train_pair)], TrainSettings(), "x", log=quiet)[0]
    with pytest.raises(ValueError, match="resample"):
        apply_profile(train_pair.pickup, 44100, prof)


def test_mic_only_noise_while_not_playing_is_ignored(guitar_pairs):
    """Stand bumps or rustle in pauses (pickup silent) must not shape the profile or the score."""
    train_pair, heldout = guitar_pairs
    rng = np.random.default_rng(5)
    pre = 6 * SR
    sos = __import__("scipy.signal", fromlist=["butter"]).butter(4, 40, "lowpass", fs=SR, output="sos")
    thumps = 0.3 * __import__("scipy.signal", fromlist=["sosfilt"]).sosfilt(sos, rng.standard_normal(pre))

    def with_preroll(p):
        from tonegrain.synthetic import SyntheticPair
        pk = np.concatenate((1e-6 * rng.standard_normal(pre), p.pickup))
        mc = np.concatenate((thumps, p.mic))
        return SyntheticPair(pk, mc, p.sample_rate, p.delay_samples, p.polarity, p.true_ir)

    clean = train([as_take(train_pair)], TrainSettings(), "c", log=quiet)[0]
    noisy = train([as_take(with_preroll(train_pair))], TrainSettings(), "n", log=quiet)[0]
    grid = np.geomspace(40, 16000, 200)
    from tonegrain.fir import frequency_response_db
    diff = frequency_response_db(noisy.h, grid, SR) - frequency_response_db(clean.h, grid, SR)
    # segment framing shifts with the pre-roll, so allow normal estimation scatter, but no LF boost
    assert np.median(np.abs(diff)) < 0.5
    lf = grid < 100
    # ungated training (activity_range_db=None): LF mean +1.07 dB, max +4.1 dB; gated: +0.31 / +2.7
    # (the long default filter resolves fine ripple, so the max alone is a noisy criterion)
    assert np.mean(diff[lf]) < 0.6
    assert np.max(diff[lf]) < 3.5

    a = evaluate(clean, as_take(heldout, "h"))["results"]["model"]["lsd_db"]
    b = evaluate(clean, as_take(with_preroll(heldout), "h"))["results"]["model"]["lsd_db"]
    assert abs(a - b) < 0.3

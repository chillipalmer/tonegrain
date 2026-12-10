"""One-step pedal IR export. SYNTHETIC data only."""

import numpy as np
import pytest
import soundfile as sf

from tonegrain.audio import write_wav
from tonegrain.irpack import PEDAL_TAPS, PedalIrOptions, make_pedal_irs, pair_files, role_of, take_label, truncate_ir
from tonegrain.synthetic import make_pair


@pytest.mark.parametrize("name,role", [
    ("07 - DI.wav", "pickup"), ("07 - Mic.wav", "mic"), ("DI#07.wav", "pickup"), ("Mic#07.wav", "mic"),
    ("take3_pickup.wav", "pickup"), ("take3 microphone.wav", "mic"), ("take 3.wav", None), ("di mic.wav", None),
])
def test_role_from_name(name, role):
    assert role_of(name) == role


def test_pairing_is_order_independent():
    assert pair_files(["x/07 - Mic.wav", "x/07 - DI.wav"]) == pair_files(["x/07 - DI.wav", "x/07 - Mic.wav"])
    p, m = pair_files(["Mic#07.wav", "DI#07.wav"])
    assert p.name == "DI#07.wav" and m.name == "Mic#07.wav"
    assert take_label("DI#07.wav") == "07" and take_label("Steel 12th - DI.wav") == "Steel 12th"
    with pytest.raises(ValueError):
        pair_files(["a.wav", "b.wav"])


def test_truncate_is_exact_length_and_faded(rng):
    h = rng.standard_normal(16384) * np.exp(-np.arange(16384) / 800)
    out, err = truncate_ir(h, PEDAL_TAPS, 48000)
    assert len(out) == PEDAL_TAPS and out[-1] == 0.0
    np.testing.assert_array_equal(out[:1000], h[:1000])
    assert err["rms_db"] < 0.5
    short, _ = truncate_ir(h[:100], PEDAL_TAPS, 48000)
    assert len(short) == PEDAL_TAPS and not short[100:].any()


@pytest.fixture(scope="module")
def pedal_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("rec")
    pair = make_pair(seed=31, duration_s=70.0, scenario="guitar")
    write_wav(d / "05 - DI.wav", pair.pickup, pair.sample_rate)
    write_wav(d / "05 - Mic.wav", pair.mic, pair.sample_rate)
    out = tmp_path_factory.mktemp("out")
    r = make_pedal_irs(d / "05 - DI.wav", d / "05 - Mic.wav", out, PedalIrOptions(), log=lambda _m: None)
    return r


def test_pedal_irs_have_the_loader_format(pedal_run):
    wavs = sorted(f for f in pedal_run.files if f.suffix == ".wav")
    assert [w.name for w in wavs] == ["05 - stage.wav", "05 - studio.wav"]
    for w in wavs:
        info = sf.info(str(w))
        assert (info.samplerate, info.frames, info.subtype, info.channels) == (48000, 9600, "PCM_24", 1)
        assert np.max(np.abs(sf.read(str(w))[0])) <= 10 ** (-0.3 / 20) + 1e-6
    assert (pedal_run.out_dir / "05.tgp.json").exists() and (pedal_run.out_dir / "05.stage.tgp.json").exists()


def test_makeup_gain_restores_level_and_is_shared(pedal_run):
    from tonegrain.profile import Profile

    g = 10 ** (pedal_run.makeup_gain_db / 20)
    for variant, prof in (("studio", "05.tgp.json"), ("stage", "05.stage.tgp.json")):
        ir = sf.read(str(pedal_run.out_dir / f"05 - {variant}.wav"))[0]
        full = Profile.load(pedal_run.out_dir / prof).h
        # restoring the shared make-up gain brings the start of the IR back to the trained filter
        np.testing.assert_allclose(ir[:2000] * g, full[:2000], atol=3e-6 * g)


def test_quality_check_and_notes(pedal_run):
    c = pedal_run.check
    assert c and c["pedal_ir"] < c["raw_pickup"]
    notes = (pedal_run.out_dir / "05 - notes.txt").read_text()
    assert "9600 samples" in notes and "original offset" in notes


def test_fit_peak_keeps_level_and_magnitude(rng):
    from scipy import signal

    from tonegrain.irpack import fit_peak

    h = np.zeros(8192)  # room for the all-pass tail
    h[:2048] = rng.standard_normal(2048) * np.exp(-np.arange(2048) / 300) * 0.05
    h[0] = 1.05  # level-matched minimum-phase filter whose first tap is over full scale
    y, fc = fit_peak(h, 48000, 10 ** (-0.3 / 20))
    assert fc is not None and np.max(np.abs(y)) <= 10 ** (-0.3 / 20)
    _, a = signal.freqz(h, worN=2048)
    _, b = signal.freqz(y, worN=2048)
    np.testing.assert_allclose(np.abs(b), np.abs(a), rtol=1e-6)
    assert fit_peak(h * 0.5, 48000, 10 ** (-0.3 / 20))[1] is None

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
    other = make_pair(seed=32, duration_s=30.0, scenario="guitar")  # an independent take, same instrument
    write_wav(d / "06 - DI.wav", other.pickup, other.sample_rate)
    write_wav(d / "06 - Mic.wav", other.mic, other.sample_rate)
    out = tmp_path_factory.mktemp("out")
    opts = PedalIrOptions(check_take=(d / "06 - DI.wav", d / "06 - Mic.wav"))  # Paths, as the CLI gives
    r = make_pedal_irs(d / "05 - DI.wav", d / "05 - Mic.wav", out, opts, log=lambda _m: None)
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
    assert [s["ms"] for s in c["shorter"]] == [100, 40, 20]
    notes = (pedal_run.out_dir / "05 - notes.txt").read_text()
    assert "9600 samples" in notes and "original offset" in notes
    assert "exported 24-bit WAV" in notes and "first  40 ms" in notes


def test_written_irs_are_checked_on_another_take(pedal_run):
    x = pedal_run.cross_check
    assert x and x["take"] == "06" and {"studio", "stage", "fitted_eq", "raw_pickup"} <= x.keys()
    assert x["studio"] < x["raw_pickup"]
    notes = (pedal_run.out_dir / "05 - notes.txt").read_text()
    assert "Check on another take (06" in notes
    import json

    settings = json.loads((pedal_run.out_dir / "05 - settings.json").read_text())
    assert settings["other_take_check_lsd_db"]["studio"] == x["studio"]


def test_as_written_is_24_bit_and_under_the_ceiling(rng):
    from tonegrain.irpack import _as_written

    h = np.zeros(16384)
    h[:4000] = rng.standard_normal(4000) * np.exp(-np.arange(4000) / 400) * 0.1
    h[0] = 1.2
    ir = _as_written(h, PEDAL_TAPS, 48000, keep_level=True)
    assert len(ir) == PEDAL_TAPS and np.max(np.abs(ir)) <= 10 ** (-0.3 / 20) + 1e-9
    np.testing.assert_array_equal(ir * 2**23, np.round(ir * 2**23))


def test_dilate_grows_the_mask_both_ways():
    from tonegrain.irpack import _dilate

    m = np.zeros(20, dtype=bool)
    m[8:10] = True
    assert np.flatnonzero(_dilate(m, 3)).tolist() == list(range(5, 13))
    assert np.flatnonzero(_dilate(m, 0)).tolist() == [8, 9]


def test_fit_peak_keeps_level_and_magnitude(rng):
    from scipy import signal

    from tonegrain.irpack import fit_peak

    h = np.zeros(8192)  # room for the all-pass tail
    h[:2048] = rng.standard_normal(2048) * np.exp(-np.arange(2048) / 300) * 0.05
    h[0] = 1.05  # level-matched minimum-phase filter whose first tap is over full scale
    y, fc, stages = fit_peak(h, 48000, 10 ** (-0.3 / 20))
    assert fc is not None and stages == 1 and np.max(np.abs(y)) <= 10 ** (-0.3 / 20)
    _, a = signal.freqz(h, worN=2048)
    _, b = signal.freqz(y, worN=2048)
    np.testing.assert_allclose(np.abs(b), np.abs(a), rtol=1e-6)
    assert fit_peak(h * 0.5, 48000, 10 ** (-0.3 / 20))[1] is None


def test_fit_peak_uses_more_stages_for_a_bigger_overshoot(rng):
    from scipy import signal

    from tonegrain.irpack import fit_peak

    # minimum-phase filter with a low cut, a 1.4 kHz dip and a broad +5 dB treble lift: its first
    # tap lands ~3.5 dB over full scale, more than one all-pass stage can spread
    n = 16384
    f = np.fft.rfftfreq(n, 1 / 48000)
    db = (np.where(f < 150, -18.0, 0.0) + 5 / (1 + (3000 / np.maximum(f, 1)) ** 2)
          - 8 * np.exp(-0.5 * (np.log2(np.maximum(f, 1) / 1400) / 0.5) ** 2))
    c = np.fft.irfft(np.log(10 ** (db / 20)), n)
    fold = np.zeros(n)
    fold[0], fold[1:n // 2], fold[n // 2] = 1, 2, 1
    h = np.concatenate([np.fft.irfft(np.exp(np.fft.rfft(c * fold)), n)[:n // 2], np.zeros(n // 2)])  # room for the tail
    ceiling = 10 ** (-0.3 / 20)
    y, fc, stages = fit_peak(h, 48000, ceiling)
    assert fc is not None and stages >= 2 and np.max(np.abs(y)) <= ceiling
    _, a = signal.freqz(h, worN=4096)
    _, b = signal.freqz(y, worN=4096)
    np.testing.assert_allclose(np.abs(b), np.abs(a), rtol=1e-6)
    assert fit_peak(h, 48000, ceiling, max_stages=1)[1] is None


def test_stage_notch_low_cut_and_strength(tmp_path):
    from tonegrain.fir import frequency_response_db

    pair = make_pair(seed=33, duration_s=20.0, scenario="guitar")
    write_wav(tmp_path / "07 - DI.wav", pair.pickup, pair.sample_rate)
    write_wav(tmp_path / "07 - Mic.wav", pair.mic, pair.sample_rate)
    opts = PedalIrOptions(check_holdout=False, strength=0.8, stage_notch=True, stage_notch_hz=180.0,
                          stage_notch_db=9.0, stage_low_cut_hz=70.0)
    r = make_pedal_irs(tmp_path / "07 - DI.wav", tmp_path / "07 - Mic.wav", tmp_path / "out", opts, log=lambda _m: None)
    assert r.stage_shaping == {"notch_hz": 180.0, "notch_db": 9.0, "notch_q": 6.0, "low_cut_hz": 70.0}
    plain = make_pedal_irs(tmp_path / "07 - DI.wav", tmp_path / "07 - Mic.wav", tmp_path / "plain",
                           PedalIrOptions(check_holdout=False, strength=0.8), log=lambda _m: None)
    stage = sf.read(str(r.out_dir / "07 - stage.wav"))[0]
    before = sf.read(str(plain.out_dir / "07 - stage.wav"))[0]
    f = np.array([40.0, 180.0, 3000.0])
    d = frequency_response_db(stage, f, 48000) - frequency_response_db(before, f, 48000)
    assert d[1] == pytest.approx(-9.0 - 10 * np.log10(1 + (70 / 180) ** 4), abs=1.0)
    assert d[0] < -6.0 and abs(d[2]) < 0.3
    np.testing.assert_allclose(sf.read(str(r.out_dir / "07 - studio.wav"))[0],
                               sf.read(str(plain.out_dir / "07 - studio.wav"))[0], atol=1e-6)  # studio untouched
    notes = (r.out_dir / "07 - notes.txt").read_text()
    assert "9 dB notch at 180 Hz" in notes and "strength 0.8" in notes


def test_take_name_keeps_the_folder_name_of_an_app_take():
    from tonegrain.irpack import take_name

    a = "/x/Steel - SDC omni - 2026-12-11 1251/recording/Steel - SDC omni - 2026-12-11 1251 - DI.wav"
    b = "/x/Steel SDC 2026 12 11 1251/recording/Steel SDC 2026 12 11 1251 - DI.wav"
    # the word-stripping label made these two different takes read the same
    assert take_label(a) == take_label(b)
    assert take_name(a) == "Steel - SDC omni - 2026-12-11 1251" and take_name(a) != take_name(b)
    assert take_name("/x/07 - DI.wav") == "07"

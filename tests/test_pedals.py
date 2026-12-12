"""IR pedal presets and their export formats. SYNTHETIC data only."""

import numpy as np
import pytest
import soundfile as sf

from tonegrain.app.api import AppApi
from tonegrain.audio import write_wav
from tonegrain.irpack import PedalIrOptions, make_pedal_irs
from tonegrain.pedals import PEDALS, pedal
from tonegrain.synthetic import make_pair


def test_every_pedal_offers_its_default_and_sane_lengths():
    for p in PEDALS:
        assert p.default in p.lengths
        assert all(0 < p.ms(t) <= 500 for t in p.lengths)
    assert pedal("helix").lengths == (1024, 2048) and pedal("quad_cortex").lengths == (1024,)
    assert pedal("iridium").rate == 96000 and pedal("nonsense").key == "other"


def test_app_options_follow_the_pedal():
    o = AppApi.options_from({"pedal": "iridium", "ir_taps": "48000"})
    assert (o.rate, o.taps) == (96000, 48000)
    assert AppApi.options_from({"pedal": "helix", "ir_taps": "9600"}).taps == 2048  # not a length it takes
    assert AppApi.options_from({"ir_ms": "100"}).taps == 4800  # settings saved before the pedal menu
    lat = {ln["taps"]: ln for ln in next(p for p in AppApi.__new__(AppApi).pedal_choices() if p["key"] == "opus")["lengths"]}
    assert lat[9600]["latency_ms"] == 4.8 and lat[9600]["latency_source"] == "published"


@pytest.fixture(scope="module")
def take(tmp_path_factory):
    d = tmp_path_factory.mktemp("rec")
    pair = make_pair(seed=61, duration_s=30.0, scenario="guitar")
    write_wav(d / "p - DI.wav", pair.pickup, pair.sample_rate)
    write_wav(d / "p - Mic.wav", pair.mic, pair.sample_rate)
    return d


@pytest.mark.parametrize("key,taps", [("iridium", 48000), ("helix", 2048), ("quad_cortex", 1024)])
def test_export_matches_the_pedal(take, tmp_path, key, taps):
    o = PedalIrOptions(**AppApi.length_from({"pedal": key, "ir_taps": str(taps)}), check_holdout=False, stage=False,
                       check_take=(str(take / "p - DI.wav"), str(take / "p - Mic.wav")))
    r = make_pedal_irs(take / "p - DI.wav", take / "p - Mic.wav", tmp_path, o, log=lambda _m: None)
    w = next(f for f in r.files if f.name.endswith("studio.wav"))
    info = sf.info(str(w))
    assert (info.samplerate, info.frames, info.subtype) == (pedal(key).rate, taps, "PCM_24")
    assert np.isfinite(r.cross_check["studio"]) and r.cross_check["studio"] < r.cross_check["raw_pickup"]
    assert r.length["pedal"] == pedal(key).label


def test_other_takes_a_chosen_rate_and_bit_depth():
    o = AppApi.options_from({"pedal": "other", "ir_rate": "44100", "ir_bits": "16", "ir_taps": "8820"})
    assert (o.rate, o.bits, o.taps) == (44100, 16, 8820)
    o = AppApi.options_from({"pedal": "other", "ir_rate": "12345", "ir_bits": "8"})  # not offered: the defaults
    assert (o.rate, o.bits, o.taps) == (48000, 24, 9600)
    o = AppApi.options_from({"pedal": "iridium", "ir_rate": "44100", "ir_bits": "16"})  # a listed pedal decides
    assert (o.rate, o.bits) == (96000, 24)
    other = next(p for p in AppApi.__new__(AppApi).pedal_choices() if p["key"] == "other")
    assert [ln["taps"] for ln in other["lengths_by_rate"]["88200"]][3] == 17640  # 200 ms at 88.2 kHz


@pytest.mark.parametrize("rate,bits,subtype", [(44100, 16, "PCM_16"), (88200, 32, "FLOAT")])
def test_other_export_uses_the_chosen_format(take, tmp_path, rate, bits, subtype):
    o = PedalIrOptions(**AppApi.length_from({"pedal": "other", "ir_rate": rate, "ir_bits": bits}),
                       check_holdout=False, stage=False)
    r = make_pedal_irs(take / "p - DI.wav", take / "p - Mic.wav", tmp_path, o, log=lambda _m: None)
    info = sf.info(str(next(f for f in r.files if f.name.endswith("studio.wav"))))
    assert (info.samplerate, info.frames, info.subtype) == (rate, rate // 5, subtype)
    assert r.length["bits"] == bits

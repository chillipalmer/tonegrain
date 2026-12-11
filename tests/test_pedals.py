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

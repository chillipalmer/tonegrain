"""Listening comparison clips. SYNTHETIC data only."""

import io
import json

import numpy as np
import pytest
import soundfile as sf

from tonegrain import audition
from tonegrain.audio import write_wav
from tonegrain.irpack import PedalIrOptions, make_pedal_irs
from tonegrain.metrics import level_match
from tonegrain.synthetic import make_pair


def _take(d, name, seed, steps=None):
    pair = make_pair(seed=seed, duration_s=30.0, scenario="guitar")
    rec = d / name / "recording"
    rec.mkdir(parents=True)
    write_wav(rec / f"{name} - DI.wav", pair.pickup, pair.sample_rate)
    write_wav(rec / f"{name} - Mic.wav", pair.mic, pair.sample_rate)
    if steps:
        (rec / "take.json").write_text(json.dumps({"steps": steps}))
    return rec / f"{name} - DI.wav", rec / f"{name} - Mic.wav"


STEPS = [{"title": "Stay quiet", "kind": "noise", "seconds": 6.0},
         {"title": "Chords, loud", "kind": "play", "seconds": 10.0},
         {"title": "Play like on stage", "kind": "play", "seconds": 12.0},
         {"title": "Stay still", "kind": "still", "seconds": 2.0}]


@pytest.fixture(scope="module")
def irs(tmp_path_factory):
    d = tmp_path_factory.mktemp("takes")
    old = _take(d, "old", 51, STEPS)
    new = _take(d, "new", 52, STEPS)
    out = tmp_path_factory.mktemp("irs")
    fair = make_pedal_irs(*new, out, PedalIrOptions(name="fair", check_holdout=False,
                                                    check_take=(str(old[0]), str(old[1]))), log=lambda _m: None)
    own = make_pedal_irs(*new, out, PedalIrOptions(name="own", check_holdout=False), log=lambda _m: None)
    return fair.out_dir, own.out_dir, old, new


def test_step_spans_skip_silence_and_keep_times(tmp_path):
    p = tmp_path / "take.json"
    p.write_text(json.dumps({"steps": STEPS}))
    spans = audition.step_spans(p)
    assert [s["title"] for s in spans] == ["Chords, loud", "Play like on stage"]
    assert spans[1]["start"] == 16.0 and spans[1]["end"] == 28.0


def test_sections_prefer_the_earlier_take_and_stage_step(irs):
    fair_dir, own_dir, old, new = irs
    s = audition.sections(fair_dir)
    assert s["fair"] and s["pickup"] == str(old[0]) and s["sections"][0]["title"] == "Play like on stage"
    s = audition.sections(own_dir)
    assert not s["fair"] and s["pickup"] == str(new[0].resolve())


def test_sections_fall_back_to_the_loudest_part(irs, tmp_path):
    _, own_dir, _, new = irs
    (new[0].parent / "take.json").rename(tmp_path / "moved.json")
    try:
        s = audition.sections(own_dir)
    finally:
        (tmp_path / "moved.json").rename(new[0].parent / "take.json")
    assert s["sections"][0]["title"] == "Loudest part"
    assert s["sections"][0]["end"] - s["sections"][0]["start"] == pytest.approx(audition.FALLBACK_SECONDS, abs=0.01)


def test_render_aligns_matches_and_leaves_headroom(irs):
    fair_dir, _, old, _ = irs
    clips = audition.render(fair_dir, old[0], old[1], 16.0, 28.0)
    assert set(clips) == {"pickup", "mic", "eq", "studio", "stage"}
    assert len({len(c) for c in clips.values()}) == 1 and len(clips["mic"]) == 12 * 48000
    peak = max(np.max(np.abs(c)) for c in clips.values())
    assert peak <= 10 ** (audition.HEADROOM_DBFS / 20) + 1e-9
    for k in ("pickup", "eq", "studio", "stage"):
        assert abs(level_match(clips[k], clips["mic"], 48000, clips["pickup"])[1]) < 0.2
    data, sr = sf.read(io.BytesIO(audition.wav_bytes(clips["studio"], 48000)))
    assert sr == 48000 and sf.info(io.BytesIO(audition.wav_bytes(clips["studio"], 48000))).subtype == "PCM_24"
    assert np.max(np.abs(data - clips["studio"])) < 1e-5


def test_ratings_are_appended(irs):
    fair_dir = irs[0]
    audition.save_ratings(fair_dir, {"closest": "studio"})
    path = audition.save_ratings(fair_dir, {"closest": "eq"})
    assert [e["closest"] for e in json.loads(path.read_text())] == ["studio", "eq"]

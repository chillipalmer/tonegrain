"""The IR library index. SYNTHETIC data only."""

import json
import os
import threading
from pathlib import Path

import pytest

from tonegrain import library
from tonegrain.app.api import AppApi
from tonegrain.audio import write_wav
from tonegrain.irpack import PedalIrOptions, make_pedal_irs
from tonegrain.synthetic import make_pair


def _take(root: Path, name: str, seed: int, instrument: str, mtime: float, **opts) -> Path:
    pair = make_pair(seed=seed, duration_s=20.0, scenario="guitar")
    rec = root / name / "recording"
    rec.mkdir(parents=True)
    write_wav(rec / f"{name} - DI.wav", pair.pickup, pair.sample_rate)
    write_wav(rec / f"{name} - Mic.wav", pair.mic, pair.sample_rate)
    (rec / "take.json").write_text(json.dumps({"instrument": instrument, "microphone": "Omni"}))
    r = make_pedal_irs(rec / f"{name} - DI.wav", rec / f"{name} - Mic.wav", root,
                       PedalIrOptions(name=name, instrument=instrument, microphone="Omni", check_holdout=False, **opts),
                       log=lambda _m: None)
    sp = r.out_dir / f"{name} - settings.json"
    os.utime(sp, (mtime, mtime))
    return r.out_dir


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("irs")
    _take(root, "cav 1", 61, "Cavaco", 1000)
    _take(root, "cav 2", 62, "cavaco ", 2000, strength=0.8)
    _take(root, "steel 1", 63, "Steel", 1500)
    (root / "not irs").mkdir()
    return root


def test_scan_groups_by_instrument_newest_first(root):
    groups = library.scan(root)["groups"]
    assert [g["instrument"] for g in groups] == ["cavaco", "Steel"]  # the newest take's spelling
    cav = groups[0]
    assert [t["name"] for t in cav["takes"]] == ["cav 2", "cav 1"]
    assert cav["takes"][0]["settings"] == "strength 80%" and cav["takes"][1]["settings"] == "default settings"
    assert all(t["can_remake"] and t["microphone"] == "Omni" and len(t["irs"]) == 2 for t in cav["takes"])


def test_notes_and_one_favourite_per_instrument(root):
    library.set_notes(root / "cav 1", "12th fret, 15 cm")
    library.set_favourite(root, root / "cav 1")
    library.set_favourite(root, root / "cav 2")
    library.set_favourite(root, root / "steel 1")
    takes = {t["name"]: t for g in library.scan(root)["groups"] for t in g["takes"]}
    assert takes["cav 1"]["notes"] == "12th fret, 15 cm"
    assert [n for n, t in takes.items() if t["favourite"]] == ["cav 2", "steel 1"]
    library.set_favourite(root, root / "cav 2", on=False)
    takes = {t["name"]: t for g in library.scan(root)["groups"] for t in g["takes"]}
    assert not takes["cav 2"]["favourite"] and takes["steel 1"]["favourite"]


def test_result_of_reads_the_folder_back(root):
    r = library.result_of(root / "cav 2")
    assert r["out_dir"] == str(root / "cav 2")
    assert [Path(f).name for f in r["files"]] == ["cav 2 - studio.wav", "cav 2 - stage.wav", "cav 2 - notes.txt"]


def test_remake_saves_a_version_and_keeps_the_original(root, tmp_path):
    events, done = [], threading.Event()

    def notify(ev, data):
        events.append((ev, data))
        if ev in ("done", "failed"):
            done.set()

    api = AppApi(notify, None, tmp_path / "settings.json")
    api._settings["output_dir"] = str(root)
    before = (root / "cav 1" / "cav 1 - studio.wav").read_bytes()
    r = api.library_remake(str(root / "cav 1"), {"strength": "70", "stage": True, "check": False,
                                                 "stage_notch_on": True, "stage_notch_hz": "190"})
    assert r["started"] and r["name"] == "cav 1 v2"
    assert done.wait(120)
    assert events[-1][0] == "done", events[-3:]
    vdir = root / "cav 1" / "versions" / "cav 1 v2"
    assert (vdir / "cav 1 v2 - studio.wav").exists()
    assert (root / "cav 1" / "cav 1 - studio.wav").read_bytes() == before
    take = next(t for g in library.scan(root)["groups"] for t in g["takes"] if t["name"] == "cav 1")
    v = take["versions"][0]
    assert v["name"] == "cav 1 v2" and v["instrument"] == "Cavaco" and v["can_remake"]
    assert v["settings"] == "strength 70%, notch 6 dB at 190 Hz"
    assert library.next_version(vdir)[1] == "cav 1 v3"

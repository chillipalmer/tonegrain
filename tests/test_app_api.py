"""The desktop app's logic, driven headless (no window). SYNTHETIC data only."""

import threading

import soundfile as sf

from tonegrain.app.api import AppApi
from tonegrain.audio import write_wav
from tonegrain.synthetic import make_pair


class FakeDialogs:
    def __init__(self, files, folder):
        self.files, self.folder = files, folder

    def open_files(self):
        return self.files

    def choose_folder(self, start):
        return self.folder


def test_app_flow_makes_irs(tmp_path):
    pair = make_pair(seed=41, duration_s=20.0, scenario="guitar")
    di, mic = tmp_path / "DI#09.wav", tmp_path / "Mic#09.wav"
    write_wav(di, pair.pickup, pair.sample_rate)
    write_wav(mic, pair.mic, pair.sample_rate)
    events, done = [], threading.Event()

    def notify(ev, data):
        events.append((ev, data))
        if ev in ("done", "failed"):
            done.set()

    api = AppApi(notify, FakeDialogs([str(mic), str(di)], str(tmp_path / "irs")), tmp_path / "settings.json")
    st = api.browse_files()
    assert st["files"]["pickup"]["file"] == "DI#09.wav" and st["files"]["mic"]["file"] == "Mic#09.wav"
    assert st["suggested_name"] == "09" and st["files"]["pickup"]["rate"] == 48000
    assert api.browse_output()["output_dir"] == str(tmp_path / "irs")
    assert api.swap()["files"]["pickup"]["file"] == "Mic#09.wav"
    api.swap()

    r = api.make({"name": "cav test", "stage": True, "quack_on": True, "quack_cut_db": "3", "quack_hz": "1200",
                  "check": True})
    assert r["started"]
    assert done.wait(120)
    kind, result = events[-1]
    assert kind == "done", events[-3:]
    assert result["check"] is None  # 20 s is too short to hold a quarter back
    wav = tmp_path / "irs" / "cav test" / "cav test - studio.wav"
    assert sf.info(str(wav)).frames == 9600
    assert any(ev == "log" for ev, _ in events)
    # options are remembered (name is not)
    again = AppApi(notify, None, tmp_path / "settings.json").state()
    assert again["options"]["quack_cut_db"] == "3" and "name" not in again["options"]
    assert not again["busy"] and not api.state()["busy"]


def test_single_files_and_bad_input(tmp_path):
    api = AppApi(settings_file=tmp_path / "s.json")
    st = api.set_files([str(tmp_path / "notes.txt")])
    assert "error" in st
    st = api.set_files([str(tmp_path / "take 1.wav"), str(tmp_path / "take 2.wav")])
    assert "warning" in st  # names don't say which is which; order kept
    assert st["files"]["pickup"]["error"]  # missing file is reported, not raised


def test_theme_is_remembered(tmp_path):
    api = AppApi(settings_file=tmp_path / "s.json")
    assert api.state()["theme"] == "system"
    assert api.set_theme("dark")["theme"] == "dark"
    assert AppApi(settings_file=tmp_path / "s.json").state()["theme"] == "dark"
    assert api.set_theme("purple")["theme"] == "system"


def test_keep_level_option_maps_through():
    assert AppApi.options_from({}).keep_level is True
    assert AppApi.options_from({"keep_level": False}).keep_level is False


def test_earlier_take_matches_instrument_and_mic(tmp_path):
    import json
    import os

    api = AppApi(None, FakeDialogs([], str(tmp_path / "irs")), tmp_path / "settings.json")
    api.browse_output()

    def take(name, instrument, microphone, mtime):
        rec = tmp_path / "irs" / name / "recording"
        rec.mkdir(parents=True)
        for role in ("DI", "Mic"):
            (rec / f"{name} - {role}.wav").write_bytes(b"")
        (rec / "take.json").write_text(json.dumps({"instrument": instrument, "microphone": microphone}))
        os.utime(rec / "take.json", (mtime, mtime))
        return rec

    take("a", "Cavaco", "Omni", 100)
    newer = take("b", "cavaco ", "omni", 200)
    take("c", "Cavaco", "Cardioid", 300)
    current = take("d", "Cavaco", "Omni", 400)
    p, m = api.earlier_take("Cavaco", "Omni", [current / "d - DI.wav", current / "d - Mic.wav"])
    assert p == str(newer / "b - DI.wav") and m == str(newer / "b - Mic.wav")
    assert api.earlier_take("", "Omni", []) is None
    assert api.earlier_take("Steel", "Omni", []) is None


def test_new_work_never_reuses_an_existing_folder(tmp_path):
    api = AppApi(None, FakeDialogs([], str(tmp_path / "irs")), tmp_path / "settings.json")
    api.browse_output()
    assert api.free_name("Steel SDC 2026 12 11 1251") == "Steel SDC 2026 12 11 1251"
    (tmp_path / "irs" / "Steel SDC 2026 12 11 1251").mkdir(parents=True)
    assert api.free_name("Steel SDC 2026 12 11 1251") == "Steel SDC 2026 12 11 1251 (2)"
    (tmp_path / "irs" / "Steel SDC 2026 12 11 1251 (2)").mkdir()
    assert api.free_name("Steel SDC 2026 12 11 1251") == "Steel SDC 2026 12 11 1251 (3)"

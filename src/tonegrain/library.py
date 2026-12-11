"""The IR library: every IR folder in the output folder, grouped by instrument.

Nothing is moved or rewritten. A take is a folder holding ``<name> - settings.json``
(written with every set of IRs); its re-exports with other settings live in
``<take>/versions/<name> vN/`` and are full IR folders of their own. Notes go in
``library.json`` inside each folder, and the favourite IR per instrument in
``.tonegrain-library.json`` in the output folder.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

SETTINGS_SUFFIX = " - settings.json"
NOTES_FILE = "library.json"
INDEX_FILE = ".tonegrain-library.json"
VERSIONS_DIR = "versions"
UNNAMED = "Unnamed instrument"


def _settings_path(folder: Path) -> Path | None:
    found = sorted(folder.glob("*" + SETTINGS_SUFFIX))
    return found[0] if found else None


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _key(instrument: str) -> str:
    return (instrument or "").strip().casefold()


def recording_of(folder: str | Path) -> tuple[str, str] | None:
    """The pickup and mic recordings the IRs in ``folder`` were made from, if they still exist."""
    folder = Path(folder)
    sp = _settings_path(folder)
    s = _read_json(sp, {}) if sp else {}
    p, m = s.get("pickup_path"), s.get("mic_path")
    if p and m and Path(p).exists() and Path(m).exists():
        return p, m
    take = folder.parent.parent if folder.parent.name == VERSIONS_DIR else folder
    rec = take / "recording"
    di, mic = sorted(rec.glob("* - DI.wav")), sorted(rec.glob("* - Mic.wav"))
    if len(di) == 1 and len(mic) == 1:
        return str(di[0]), str(mic[0])
    return None


def _settings_summary(o: dict, shaping: dict) -> str:
    bits = []
    if o.get("strength") not in (None, 1.0, 1):
        bits.append(f"strength {round(100 * float(o['strength']))}%")
    if shaping.get("notch_hz"):
        bits.append(f"notch {shaping['notch_db']:g} dB at {round(shaping['notch_hz'])} Hz")
    if shaping.get("low_cut_hz"):
        bits.append(f"stage low-cut {shaping['low_cut_hz']:g} Hz")
    if o.get("low_cut_hz"):
        bits.append(f"low-cut {o['low_cut_hz']:g} Hz")
    if o.get("quack_cut_db"):
        bits.append(f"quack cut {o['quack_cut_db']:g} dB")
    if o.get("air_db"):
        bits.append(f"air {o['air_db']:g} dB")
    if o.get("stage") is False:
        bits.append("no stage IR")
    return ", ".join(bits) or "default settings"


def describe(folder: str | Path) -> dict | None:
    """One IR folder as a library entry, or None if it holds no IRs."""
    folder = Path(folder)
    sp = _settings_path(folder)
    if sp is None:
        return None
    s = _read_json(sp, {})
    o = s.get("options") or {}
    name = sp.name[: -len(SETTINGS_SUFFIX)]
    take_json = _read_json(folder / "recording" / "take.json", {})
    check, other = s.get("quality_check_lsd_db") or {}, s.get("other_take_check_lsd_db") or {}
    scores = {}
    if check:
        scores.update(ir=check.get("pedal_ir"), eq=check.get("fitted_eq"), raw=check.get("raw_pickup"))
    if other.get("studio") is not None:
        scores.update(other_ir=other.get("studio"), other_eq=other.get("fitted_eq"), other_take=other.get("take"))
    notes = _read_json(folder / NOTES_FILE, {})
    return {
        "path": str(folder), "name": name,
        "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(sp.stat().st_mtime)),
        "created_ts": sp.stat().st_mtime,
        "instrument": (o.get("instrument") or take_json.get("instrument") or "").strip(),
        "microphone": (o.get("microphone") or take_json.get("microphone") or "").strip(),
        "settings": _settings_summary(o, s.get("stage_shaping") or {}),
        "scores": {k: v for k, v in scores.items() if v is not None},
        "notes": notes.get("notes", ""),
        "can_remake": recording_of(folder) is not None,
        "irs": [str(p) for p in sorted(folder.glob(f"{name} - *.wav"))],
    }


def scan(root: str | Path) -> dict:
    """Every take in ``root`` with its versions, grouped by instrument, newest first."""
    root = Path(root)
    fav = _read_json(root / INDEX_FILE, {}).get("favourites", {})
    groups: dict[str, dict] = {}
    if root.is_dir():
        for d in root.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            e = describe(d)
            if e is None:
                continue
            vdir = d / VERSIONS_DIR
            versions = [v for v in (describe(x) for x in sorted(vdir.iterdir()) if x.is_dir()) if v] \
                if vdir.is_dir() else []
            versions.sort(key=lambda v: v["created_ts"])
            e["versions"] = versions
            g = groups.setdefault(_key(e["instrument"]), {"instrument": e["instrument"] or UNNAMED, "takes": []})
            g["takes"].append(e)
    for k, g in groups.items():
        g["takes"].sort(key=lambda t: t["created_ts"], reverse=True)
        g["instrument"] = g["takes"][0]["instrument"] or UNNAMED  # as typed most recently
        favourite = fav.get(k)
        for t in g["takes"]:
            for e in [t, *t["versions"]]:
                e["favourite"] = favourite is not None and Path(e["path"]).resolve() == (root / favourite).resolve()
        g["latest_ts"] = g["takes"][0]["created_ts"]
    return {"groups": sorted(groups.values(), key=lambda g: g["latest_ts"], reverse=True)}


def set_notes(folder: str | Path, notes: str) -> None:
    path = Path(folder) / NOTES_FILE
    data = _read_json(path, {})
    data["notes"] = str(notes)
    path.write_text(json.dumps(data, indent=2) + "\n")


def set_favourite(root: str | Path, folder: str | Path, on: bool = True) -> None:
    """Mark ``folder`` as its instrument's favourite IR (one per instrument), or clear it."""
    root, folder = Path(root), Path(folder)
    e = describe(folder)
    if e is None:
        raise ValueError("no IRs in that folder")
    path = root / INDEX_FILE
    data = _read_json(path, {})
    fav = data.setdefault("favourites", {})
    k = _key(e["instrument"])
    rel = str(folder.resolve().relative_to(root.resolve()))
    if on:
        fav[k] = rel
    elif fav.get(k) == rel:
        del fav[k]
    path.write_text(json.dumps(data, indent=2) + "\n")


def next_version(folder: str | Path) -> tuple[Path, str]:
    """Where a re-export of the take in ``folder`` goes, and its name ("<take> v2", "v3", ...)."""
    folder = Path(folder)
    take = folder.parent.parent if folder.parent.name == VERSIONS_DIR else folder
    e = describe(take)
    if e is None:
        raise ValueError("no IRs in that folder")
    vdir = take / VERSIONS_DIR
    n = 2 + (sum(1 for x in vdir.iterdir() if x.is_dir()) if vdir.is_dir() else 0)
    while (vdir / f"{e['name']} v{n}").exists():
        n += 1
    return vdir, f"{e['name']} v{n}"


def result_of(folder: str | Path) -> dict:
    """What the results screen shows for an IR folder, read back from its settings file."""
    folder = Path(folder)
    sp = _settings_path(folder)
    if sp is None:
        raise ValueError("no IRs in that folder")
    s = _read_json(sp, {})
    name = sp.name[: -len(SETTINGS_SUFFIX)]
    wavs = [folder / f"{name} - {v}.wav" for v in ("studio", "stage", *(s.get("technique_irs") or []))]
    files = [str(p) for p in wavs if p.exists()] + \
        [str(p) for p in sorted(folder.glob(f"{name} - notes.txt"))]
    return {"out_dir": str(folder), "files": files, "makeup_gain_db": s.get("makeup_gain_db", 0.0),
            "check": s.get("quality_check_lsd_db"), "cross_check": s.get("other_take_check_lsd_db"),
            "truncation": s.get("truncation") or {}, "peak_fit_hz": {},
            "suggested_notch_hz": s.get("suggested_notch_hz"), "headroom": s.get("pickup_headroom"), "stage_shaping": s.get("stage_shaping") or {},
            "warnings": s.get("warnings") or [], "recording": None, "coverage": None,
            "length": s.get("ir_length") or {}, "spectra": (s.get("graph") or {}).get("spectra"),
            "curves": (s.get("graph") or {}).get("curves")}

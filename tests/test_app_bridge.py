"""Every call the page makes must exist on the bridge the window exposes, or the page stops at that call."""

import re
from pathlib import Path

from tonegrain.app import main
from tonegrain.app.api import AppApi

UI = Path(main.__file__).parent / "ui.html"


def test_bridge_has_every_call_the_page_makes():
    used = set(re.findall(r"\bapi\.([A-Za-z_]+)\(", UI.read_text(encoding="utf-8")))
    assert used, "found no api calls in the page"
    missing = sorted(name for name in used if not callable(getattr(main._Bridge, name, None)))
    assert not missing, f"the page calls these, but the bridge doesn't expose them: {missing}"


def test_bridge_methods_reach_the_app():
    bridge = main._Bridge(AppApi())
    assert bridge.instrument_choices()["presets"]
    assert bridge.pedal_choices()
    info = bridge.instrument_info({"lowest_hz": "41.2", "style_plucked": True, "style_bowed": True})
    assert info["ok"] and info["low_cut_hz"] == 35.0

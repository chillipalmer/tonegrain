"""Open the app window. Needs the optional ``pywebview`` dependency (``pip install -e '.[app]'``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .api import AppApi


def _ui_html() -> str:
    base = Path(getattr(sys, "_MEIPASS", "")) / "tonegrain" / "app" if getattr(sys, "frozen", False) \
        else Path(__file__).parent
    return (base / "ui.html").read_text(encoding="utf-8")


class _Dialogs:
    def __init__(self, webview, window_ref):
        self._wv = webview
        self._win = window_ref

    def open_files(self):
        return self._win().create_file_dialog(
            self._wv.FileDialog.OPEN, allow_multiple=True,
            file_types=("Audio files (*.wav;*.aif;*.aiff;*.flac)", "All files (*.*)"))

    def choose_folder(self, start: str):
        picked = self._win().create_file_dialog(self._wv.FileDialog.FOLDER, directory=start)
        return picked[0] if picked else None


class _Bridge:
    """What the page sees as ``window.pywebview.api``: only these public methods."""

    def __init__(self, api: AppApi):
        self._api = api

    def state(self): return self._api.state()
    def set_theme(self, theme): return self._api.set_theme(theme)
    def set_files(self, paths): return self._api.set_files(paths)
    def swap(self): return self._api.swap()
    def clear(self): return self._api.clear()
    def browse_files(self): return self._api.browse_files()
    def browse_output(self): return self._api.browse_output()
    def reveal(self, path): return self._api.reveal(path)
    def make(self, options): return self._api.make(options)
    def list_inputs(self): return self._api.list_inputs()
    def open_inputs(self, device, pickup_channel, mic_channel, listen_out=0):
        return self._api.open_inputs(device, pickup_channel, mic_channel, listen_out)
    def set_listen(self, source): return self._api.set_listen(source)
    def set_listen_volume(self, db): return self._api.set_listen_volume(db)
    def set_listen_block(self, block): return self._api.set_listen_block(block)
    def close_inputs(self): return self._api.close_inputs()
    def meters(self): return self._api.meters()
    def level_check_start(self): return self._api.level_check_start()
    def level_check_result(self): return self._api.level_check_result()
    def script(self, minutes=1.0): return self._api.script(minutes)
    def start_take(self, options, minutes=1.0): return self._api.start_take(options, minutes)
    def cancel_take(self): return self._api.cancel_take()
    def audition_sections(self, out_dir): return self._api.audition_sections(out_dir)
    def audition_load(self, out_dir, pickup, mic, start, end):
        return self._api.audition_load(out_dir, pickup, mic, start, end)
    def audition_save(self, out_dir, entry): return self._api.audition_save(out_dir, entry)
    def audition_outputs(self): return self._api.audition_outputs()
    def audition_set_output(self, output_id): return self._api.audition_set_output(output_id)
    def audition_play(self, source): return self._api.audition_play(source)
    def audition_select(self, source): return self._api.audition_select(source)
    def audition_stop(self): return self._api.audition_stop()
    def library_list(self): return self._api.library_list()
    def library_open(self, path): return self._api.library_open(path)
    def library_notes(self, path, notes): return self._api.library_notes(path, notes)
    def library_favourite(self, path, on=True): return self._api.library_favourite(path, on)
    def library_remake(self, path, options): return self._api.library_remake(path, options)
    def instrument_choices(self): return self._api.instrument_choices()
    def instrument_info(self, options): return self._api.instrument_info(options)
    def pedal_choices(self): return self._api.pedal_choices()
    def note_listen_start(self): return self._api.note_listen_start()
    def note_listen_result(self): return self._api.note_listen_result()


def main() -> int:
    try:
        import webview
        from webview.dom import DOMEventHandler
    except ImportError:
        print("The app needs pywebview: pip install -e '.[app]'", file=sys.stderr)
        return 1

    holder = {}

    def notify(event: str, data) -> None:
        win = holder.get("window")
        if win is not None:
            win.evaluate_js(f"window.app && window.app.on({json.dumps(event)}, {json.dumps(data)})")

    api = AppApi(notify=notify, dialogs=_Dialogs(webview, lambda: holder["window"]))
    window = webview.create_window("ToneGrain: IRs from pickup + mic", html=_ui_html(), js_api=_Bridge(api),
                                   width=800, height=900, min_size=(700, 640))
    holder["window"] = window

    def on_drop(e):
        files = e.get("dataTransfer", {}).get("files", [])
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        if paths:
            notify("state", api.set_files(paths))

    def ignore(_e):
        pass

    def on_loaded():
        doc = window.dom.document
        doc.events.dragenter += DOMEventHandler(ignore, True, True)
        doc.events.dragover += DOMEventHandler(ignore, True, True, debounce=500)
        doc.events.drop += DOMEventHandler(on_drop, True, True)

    window.events.loaded += on_loaded
    window.events.closing += lambda: api.close_inputs()
    webview.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Desktop app: drop a pickup + mic recording pair, get pedal-ready IRs.

The window is a small HTML page (``ui.html``) in a native web view; all audio
work happens in Python through :mod:`tonegrain.irpack`. ``api.AppApi`` holds
the logic and has no GUI dependency, so it can be tested headless.
"""

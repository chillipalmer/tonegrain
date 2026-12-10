#!/bin/bash
# Build a double-clickable macOS app (ToneGrain.app) from this repository.
#
#   ./mac/build_app.sh             builds dist/ToneGrain.app
#   ./mac/build_app.sh --install   also copies it to /Applications
#
# Needs Python 3.10+ (python3 on the PATH). Everything else is installed into
# a private virtual environment (.venv-app) inside the repository. The app is
# built on and for this Mac, so it isn't quarantined and opens normally.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY="${PYTHON:-python3}"

"$PY" - <<'PYCHECK'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python 3.10 or newer is needed; this is {sys.version.split()[0]}")
PYCHECK

if [ ! -x .venv-app/bin/python ]; then
  echo "creating .venv-app"
  "$PY" -m venv .venv-app
fi
V=.venv-app/bin
"$V/python" -m pip install --quiet --upgrade pip
"$V/python" -m pip install --quiet ".[app]" "pyinstaller>=6"

# the compiled audio engine (recording + headphones without Python on the audio deadline)
ENGINE=build/engine/libtgengine.dylib
mkdir -p build/engine
cc -O3 -std=c11 -shared -fPIC "$ROOT/native/tg_engine.c" -o "$ENGINE" -lm
echo "compiled $ENGINE"

rm -rf build/app dist/ToneGrain.app
"$V/pyinstaller" --noconfirm --clean --windowed \
  --name ToneGrain \
  --osx-bundle-identifier local.tonegrain.app \
  --icon "$ROOT/mac/ToneGrain.icns" \
  --workpath build/app --distpath dist --specpath build/app \
  --add-data "$ROOT/src/tonegrain/app/ui.html:tonegrain/app" \
  --add-binary "$ROOT/$ENGINE:tonegrain" \
  --collect-all _soundfile_data \
  --collect-all _sounddevice_data \
  --hidden-import sounddevice \
  --collect-submodules webview \
  "$ROOT/mac/launch.py"

# recording needs macOS microphone permission: declare why, then re-sign the bundle (ad hoc)
PLIST=dist/ToneGrain.app/Contents/Info.plist
plutil -replace NSMicrophoneUsageDescription \
  -string "ToneGrain records your pickup and microphone to build impulse responses." "$PLIST"
codesign --force --deep --sign - dist/ToneGrain.app

echo
echo "built dist/ToneGrain.app"
if [ "${1:-}" = "--install" ]; then
  rm -rf /Applications/ToneGrain.app
  cp -R dist/ToneGrain.app /Applications/
  echo "installed /Applications/ToneGrain.app"
fi

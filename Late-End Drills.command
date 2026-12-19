#!/bin/bash
# Double-click to practise the last four stones of an end (stones 13-16), where calls cost the most:
# your own late-stone positions that cost win chance, plus late-end positions at your skill where the
# choice matters. Same keys as the other drills: set your call, L to have it graded, R retry, J next.
# The first run builds the set (a few minutes); delete data/drills/late.json to rebuild it.
cd "$(dirname "$0")"
APP="build/Chess On Ice AI.app"
DLL="$APP/Contents/Resources/Data/Managed/CurlingBridge.dll"
if pgrep -f "Chess On Ice AI.app/Contents/MacOS" >/dev/null; then
  echo "The game window is open: drills start a game of their own. Close the game window, then run this again."
  exit 1
fi
if [ ! -f data/drills/late.json ]; then
  echo "Building the late-end drill set (a few minutes, once)..."
  .venv/bin/python -m engine.drills late --n 30 || exit 1
fi
if [ ! -d "$APP" ] || [ -n "$(find bridge/src bridge/CurlingBridge.csproj tools/patcher/Program.cs tools/patcher/Patcher.csproj tools/build_app.sh -type f -newer "$DLL" 2>/dev/null)" ]; then
  ./tools/build_app.sh
fi
exec .venv/bin/python -m engine.server --drills --drill-set late --launch "$@"

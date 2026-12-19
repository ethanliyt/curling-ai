#!/bin/bash
# Double-click to practise calls: drill positions from your own games (the shots that cost the most),
# classic strategy situations and practice positions. No AI opponent: set your call, press L to have
# it graded, throw it if you like, then R to retry or J for the next drill.
# Uses your skill settings from the game's start screen (Yellow = you, Blue = the opponent you face).
cd "$(dirname "$0")"
APP="build/Chess On Ice AI.app"
DLL="$APP/Contents/Resources/Data/Managed/CurlingBridge.dll"
if pgrep -f "Chess On Ice AI.app/Contents/MacOS" >/dev/null; then
  echo "The game window is open: drills start a game of their own. Close the game window, then run this again."
  exit 1
fi
if [ ! -d "$APP" ] || [ -n "$(find bridge/src bridge/CurlingBridge.csproj tools/patcher/Program.cs tools/patcher/Patcher.csproj tools/build_app.sh -type f -newer "$DLL" 2>/dev/null)" ]; then
  ./tools/build_app.sh
fi
exec .venv/bin/python -m engine.server --drills --launch "$@"

#!/bin/bash
# Double-click to play Chess On Ice against the AI skip (you are Yellow, the AI is Blue).
# Starts the AI engine and opens the game window. Close the game window to finish.
cd "$(dirname "$0")"
APP="build/Chess On Ice AI.app"
DLL="$APP/Contents/Resources/Data/Managed/CurlingBridge.dll"
# rebuild the game copy when the bridge, the patcher or the build script is newer than the built app
# (engine and app go together)
if [ ! -d "$APP" ] || [ -n "$(find bridge/src bridge/CurlingBridge.csproj tools/patcher/Program.cs tools/patcher/Patcher.csproj tools/build_app.sh -type f -newer "$DLL" 2>/dev/null)" ]; then
  if pgrep -f "Chess On Ice AI.app/Contents/MacOS" >/dev/null; then
    echo "The game app needs an update: close the game window, then run this again."
    exit 1
  fi
  ./tools/build_app.sh
fi
exec .venv/bin/python -m engine.server --ai-team blue --launch "$@"

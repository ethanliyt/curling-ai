#!/bin/bash
# Build the private, patched copy of Chess On Ice with the AI bridge.
# The original app under game/original/ is never modified.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export DOTNET_ROOT="${DOTNET_ROOT:-/opt/homebrew/opt/dotnet/libexec}"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1

SRC="$ROOT/game/original/Chess On Ice 4.2 (MacOS).app"
# Optional destination (default build/Chess On Ice AI.app): build elsewhere while the game is open,
# then swap the bundles once it has closed.
DST="${1:-$ROOT/build/Chess On Ice AI.app}"
EXE="www.ChessOnIce.ca 4.2"

echo "==> Building bridge"
dotnet build "$ROOT/bridge/CurlingBridge.csproj" -c Release -o "$ROOT/build/bridge" -nologo -v quiet
echo "==> Building patcher"
dotnet build "$ROOT/tools/patcher/Patcher.csproj" -c Release -o "$ROOT/build/patcher" -nologo -v quiet

echo "==> Copying app"
rm -rf "$DST"
ditto "$SRC" "$DST"
chmod +x "$DST/Contents/MacOS/$EXE"
/usr/libexec/PlistBuddy \
  -c "Set :CFBundleIdentifier local.curlingai.chessonice" \
  -c "Set :CFBundleName Chess On Ice AI" \
  "$DST/Contents/Info.plist"

echo "==> Patching"
dotnet "$ROOT/build/patcher/Patcher.dll" "$DST/Contents/Resources/Data/Managed" "$ROOT/build/bridge/CurlingBridge.dll"

echo "==> Signing (ad hoc)"
xattr -cr "$DST"
codesign --force -s - "$DST"
codesign --verify "$DST" && echo "signature ok"
echo "Built: $DST"

#!/bin/bash
# From the Mac: wait for the M5 pipeline on FASRC to finish, then download the models into a
# staging folder (default data/m5_models_new) so they can be checked before the engine uses them.
#   bash cluster/wait_and_fetch.sh [staging_dir] [max_minutes]
# It only ever talks to FASRC through an open `ssh fasrc` connection (never a new login, so no
# failed password attempts): if the connection drops (sleep, a new network), it waits until you
# run `ssh fasrc` again. The connection's socket name follows the Mac's hostname, so any live
# ~/.ssh/cm-* socket is tried.
# Exit codes: 0 fetched, 4 a job failed, 5 timed out.
set -uo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
DEST=${1:-data/m5_models_new}
MAX=${2:-300}
CP=""

# A live control socket, probed so that a dead one can't fall back to a fresh login (the fallback
# would go to 0.0.0.0, not FASRC).
find_master() {
  local s
  for s in "$HOME"/.ssh/cm-*; do
    [ -S "$s" ] || continue
    if ssh -o ControlPath="$s" -o ControlMaster=no -o HostName=0.0.0.0 -o ConnectTimeout=3 \
         -o BatchMode=yes fasrc true 2>/dev/null; then
      CP="$s"; return 0
    fi
  done
  return 1
}
run() { ssh -o ControlPath="$CP" -o ControlMaster=no -o HostName=0.0.0.0 -o BatchMode=yes fasrc "$@"; }

waiting=0
for (( m=0; m<MAX; m++ )); do
  if ! find_master; then
    [ $waiting -eq 0 ] && echo "$(date +%H:%M) no open FASRC connection: waiting for 'ssh fasrc'" && waiting=1
    sleep 60; continue
  fi
  [ $waiting -eq 1 ] && echo "$(date +%H:%M) connected again" && waiting=0
  st=$(run 'cd curling-ai || exit 9; n=$(ls models/v*.npz 2>/dev/null | wc -l)
            jobs=$(squeue -u $USER -h -o "%j %r") || exit 9
            q=$(printf "%s\n" "$jobs" | grep -cE "^curl-(gen|train)" || true)
            bad=$(printf "%s\n" "$jobs" | grep -E "^curl-" | grep -c DependencyNeverSatisfied || true)
            echo "$n $q $bad"') || { sleep 60; continue; }
  read -r n q bad <<<"$st"
  if [ "${bad:-0}" -gt 0 ]; then
    echo "a job failed: $bad jobs can never start"; run 'cd curling-ai && ls -t logs | head -5'; exit 4
  fi
  if [ "${n:-0}" -ge 16 ] && [ "${q:-1}" -eq 0 ]; then
    mkdir -p "$DEST"
    rsync -az -e "ssh -o ControlPath=$CP -o ControlMaster=no -o HostName=0.0.0.0 -o BatchMode=yes" \
      'fasrc:curling-ai/models/' "$DEST/"
    echo "fetched $(ls "$DEST"/v*.npz | wc -l) models into $DEST after ~${m} min"
    exit 0
  fi
  sleep 60
done
echo "timed out after $MAX min"; exit 5

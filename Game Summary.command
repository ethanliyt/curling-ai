#!/bin/bash
# Double-click for the summary of your latest game against the AI: your own calls against the AI's
# cards, your broom and weight habits, your Undos, and rules for your next game. Opens in your browser.
# It reads the game's log, so it takes a second (no heavy computing, fine on battery).
cd "$(dirname "$0")"
exec .venv/bin/python -m engine.summary --open "$@"

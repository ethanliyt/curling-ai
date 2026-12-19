#!/bin/bash
# From the Mac: show the cluster queue and which models exist.
ssh -o BatchMode=yes fasrc 'squeue -u $USER -o "%.10i %.9P %.12j %.8T %.10M %.6D %R" | head -30; echo; ls curling-ai/models 2>/dev/null; for f in curling-ai/models/*.json; do [ -f "$f" ] && cat "$f" | tr -d "\n" && echo; done'

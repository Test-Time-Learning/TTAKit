#!/usr/bin/env bash
# Sync results from the 4090 server and rebuild leaderboard/dist/data.json
# so the static page picks up the latest runs after a browser Refresh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$HERE/scripts/sync_results.sh"
python3 "$HERE/leaderboard/build_static.py"

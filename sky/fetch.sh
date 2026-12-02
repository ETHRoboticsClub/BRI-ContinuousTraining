#!/usr/bin/env bash
# Bring the runs of a `sky exec` back: runs/ (checkpoints, log.csv, test_*.csv, probes) from the machine.
# Usage: sky/fetch.sh [cluster]    (default: hri-gpu)
set -euo pipefail
cluster="${1:-hri-gpu}"
cd "$(dirname "$0")/.."

rsync -av "$cluster:sky_workdir/runs/" runs/

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./control.sh --terrain --port 8801 "$@"

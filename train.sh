#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
for opt in "$@"; do
  case "$opt" in --dry-run|-h|--help) exec ./sonic train "$@";; esac
done
exec ./sonic train --execute "$@"

#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
destination="${1:?Usage: bash scripts/backup_results.sh /path/outside/project/backup.tar.gz}"
# Exclude large recovery checkpoints by default; preserve best.pt and all research evidence.
tar --exclude='*/last.pt' --exclude='*.tmp' -czf "$destination" configs docs outputs
printf 'Backup created: %s\n' "$destination"
printf 'Copy this archive off the instance and verify it before releasing storage.\n'

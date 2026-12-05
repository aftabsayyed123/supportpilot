#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
BACKUP_DIR="$HOME/backups"
STAMP="$(date +%F)"
mkdir -p "$BACKUP_DIR"

docker compose exec -T api python -c "
import sqlite3
source = sqlite3.connect('/app/state/checkpoints.sqlite')
target = sqlite3.connect('/app/state/checkpoints-backup.sqlite')
source.backup(target)
target.close()
source.close()
"

docker compose exec -T api tar czf - -C /app/state --exclude='checkpoints.sqlite*' . \
  > "$BACKUP_DIR/state-$STAMP.tar.gz"

find "$BACKUP_DIR" -name 'state-*.tar.gz' -mtime +7 -delete

echo "Backup saved: $BACKUP_DIR/state-$STAMP.tar.gz"

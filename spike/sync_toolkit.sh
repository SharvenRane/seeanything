#!/bin/bash
# Copy the toolkit to the build server (read only mount /repo inside the container).
# Extracts next to the live tree and swaps it in, so jobs that start a new Python process
# mid sync never import from a half written tree.
set -e
KEY=${KEY:-~/.ssh/mistiq_ovh_ed25519}
HOST=${HOST:-ubuntu@192.99.100.174}
DEST=/srv/mistiq/agent/seeanything-dev/repo
cd "$(dirname "$0")/.."
tar --exclude=__pycache__ --exclude=.pytest_cache -czf - toolkit | timeout 60 ssh -i $KEY $HOST \
  "mkdir -p $DEST/.new && rm -rf $DEST/.new/toolkit && tar -xzf - -C $DEST/.new && \
   (mv $DEST/toolkit $DEST/toolkit.old 2>/dev/null || true) && mv $DEST/.new/toolkit $DEST/toolkit && rm -rf $DEST/toolkit.old"
echo synced

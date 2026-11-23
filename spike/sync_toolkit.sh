#!/bin/bash
# Copy the toolkit to the build server (read only mount /repo inside the container).
set -e
KEY=${KEY:-~/.ssh/mistiq_ovh_ed25519}
HOST=${HOST:-ubuntu@192.99.100.174}
DEST=/srv/mistiq/agent/seeanything-dev/repo
cd "$(dirname "$0")/.."
tar --exclude=__pycache__ --exclude=.pytest_cache -czf - toolkit | timeout 60 ssh -i $KEY $HOST "rm -rf $DEST/toolkit && mkdir -p $DEST && tar -xzf - -C $DEST"
echo synced

#!/bin/bash
# Sync source from the Windows bind-mount into the container-local filesystem,
# then exec the requested command.
#
# Rationale: Docker Desktop's bind mounts (9p/gRPC-FUSE) make every file op a
# network RPC. RD-Agent's runtime does heavy CWD-relative IO (trace pickles,
# pickle_cache/, prompt_cache.db SQLite, workspaces). Running directly on the
# mount makes it crawl and eventually wedge in p9_client_rpc D-state. The mount
# stays as the editing source; the runtime works on a local copy.
set -e

SRC=/app/RD-Agent-src
DST=/app/RD-Agent

rsync -a --delete \
  --exclude '.git' \
  --exclude '.idea' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'log' \
  --exclude 'git_ignore_folder' \
  --exclude 'pickle_cache' \
  --exclude 'prompt_cache.db' \
  --exclude '.env' \
  "$SRC"/ "$DST"/

# .env must exist for dotenv (compose env_file already injects the vars, but
# `dotenv run` re-reads it from CWD).
if [ ! -f "$DST/.env" ] && [ -f "$SRC/.env" ]; then
  cp "$SRC/.env" "$DST/.env"
fi

exec "$@"

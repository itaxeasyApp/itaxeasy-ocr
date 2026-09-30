#!/usr/bin/env bash
#
# Server-side deploy for the iTaxEasy OCR API (FastAPI in Docker Compose),
# with automatic rollback.
#
# The GitHub Actions workflow fast-forwards the checkout to the latest main,
# exports the previously-deployed commit as PREV_DEPLOY_REF, then runs this.
# If the image build, container start, or the post-deploy health check fails,
# we reset back to the previous commit and rebuild it so the last known-good
# version stays live.
#
# Safe to run by hand too:  cd ~/OCR && bash scripts/deploy.sh
#
set -Eeuo pipefail

# Compose service publishes container :8000 on host :3004; nginx (ocr.itaxeasy.com)
# reverse-proxies to 127.0.0.1:3004. GET /api/ is the app's router root (returns 200).
HOST_PORT="3004"
HEALTH_URL="http://127.0.0.1:${HOST_PORT}/api/"
HEALTH_RETRIES=40            # x3s = up to ~120s for the ML deps (torch/yolo) to load
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

# docker compose v2 syntax. The deploy user is in the `docker` group, so no sudo.
dc() { docker compose "$@"; }

# api/.env (app config) and uploads/ (user data, bind-mounted) are gitignored and
# live on the server out-of-band; `git reset --hard` never touches untracked files.

# Commit to fall back to if this deploy fails. The workflow passes the
# previously-deployed SHA; otherwise derive it from the reflog.
PREV_REF="${PREV_DEPLOY_REF:-$(git rev-parse 'HEAD@{1}' 2>/dev/null || git rev-parse HEAD)}"
NEW_REF="$(git rev-parse HEAD)"
echo "==> deploying $NEW_REF | rollback target $PREV_REF"

build_and_start() {
  # Docker layer cache makes this fast when only app code changed (the heavy
  # pip/torch/tesseract layers are keyed on requirements.txt + the Dockerfile).
  echo "==> docker compose up -d --build"
  dc up -d --build
}

# One probe of the API. Requires a 2xx on /api/ -- this also catches a broken
# route mount (e.g. a missing /api prefix) that would otherwise silently 404.
probe() {
  curl -fsS -o /dev/null --max-time 5 "$HEALTH_URL"
}

# Return 0 once the API answers 2xx, retrying while the container boots.
healthy() {
  local i
  for i in $(seq 1 "$HEALTH_RETRIES"); do
    if probe; then
      return 0
    fi
    sleep 3
  done
  return 1
}

rollback() {
  trap - ERR                                   # don't recurse into ourselves
  echo "!!!! deploy of $NEW_REF FAILED -- rolling back to $PREV_REF" >&2
  if [ "$PREV_REF" = "$NEW_REF" ]; then
    echo "!! no earlier commit to roll back to (same ref); leaving as-is" >&2
    exit 1
  fi
  git reset --hard "$PREV_REF"
  if build_and_start && healthy; then
    echo "==> rollback OK: previous version ($PREV_REF) is live and healthy"
  else
    echo "!!!! ROLLBACK ALSO FAILED -- OCR API may be down, manual fix required" >&2
  fi
  exit 1
}

# A failing build/start trips this and rolls back.
trap rollback ERR
build_and_start
trap - ERR

# Build/start succeeded -- confirm the API actually answers before declaring
# victory. If it doesn't come up 2xx on /api/, roll back to the previous commit.
if ! healthy; then
  echo "!! new version built but is not responding 2xx on $HEALTH_URL" >&2
  rollback
fi

echo "==> deploy complete: $NEW_REF is live and healthy on port $HOST_PORT"

#!/usr/bin/env bash
#
# Local dev server for the iTaxEasy OCR API (FastAPI + uvicorn --reload).
#
# The two things that trip people up when starting by hand:
#   1. uvicorn lives in the `myenv` virtualenv, not on the system PATH.
#   2. `app.main:app` only resolves from inside api/ -- the repo root has no app/.
# This script handles both, plus venv/dep bootstrap and the uploads/ dirs.
#
#   ./dev_start.sh                    # http://localhost:8000
#   ./dev_start.sh --port 8080        # different port
#   ./dev_start.sh --install          # force-reinstall requirements first
#   ./dev_start.sh --no-reload        # no autoreload (closer to prod)
#
# Production is Docker Compose instead -- see scripts/deploy.sh.
#
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_DIR/myenv"
API_DIR="$REPO_DIR/api"

HOST="0.0.0.0"
PORT="8000"
RELOAD=1
FORCE_INSTALL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --port)       PORT="$2"; shift 2 ;;
    --host)       HOST="$2"; shift 2 ;;
    --install)    FORCE_INSTALL=1; shift ;;
    --no-reload)  RELOAD=0; shift ;;
    -h|--help)    sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)            echo "unknown option: $1 (try --help)" >&2; exit 1 ;;
  esac
done

# --- virtualenv -------------------------------------------------------------
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "==> creating virtualenv at myenv/"
  python3 -m venv "$VENV_DIR"
  FORCE_INSTALL=1
fi
PY="$VENV_DIR/bin/python"

# torch/ultralytics/yolo make a cold install slow (several minutes), so only do
# it when the venv is new, deps are missing, or --install was passed.
if [ "$FORCE_INSTALL" -eq 1 ] || ! "$PY" -c "import uvicorn, fastapi" >/dev/null 2>&1; then
  echo "==> installing api/requirements.txt (this can take a few minutes)"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r "$API_DIR/requirements.txt"
fi

# --- system OCR binaries ----------------------------------------------------
# pytesseract and pdf2image shell out to these; missing ones only blow up later
# at request time with a confusing traceback, so warn up front instead.
MISSING=()
command -v tesseract >/dev/null 2>&1 || MISSING+=("tesseract")
command -v pdftoppm  >/dev/null 2>&1 || MISSING+=("poppler")
if [ "${#MISSING[@]}" -gt 0 ]; then
  echo "!! missing system deps: ${MISSING[*]}" >&2
  echo "!! install with: brew install ${MISSING[*]}" >&2
  echo "!! the server will still start, but OCR requests will fail" >&2
fi

# --- upload dirs ------------------------------------------------------------
# The routers write to these relative to the process cwd (api/). The Dockerfile
# creates the same set inside the image.
mkdir -p "$API_DIR"/uploads/{aadhar,pan,invoice,purchase,driving_licence,gst_files}

# --- run --------------------------------------------------------------------
ARGS=(app.main:app --host "$HOST" --port "$PORT")
[ "$RELOAD" -eq 1 ] && ARGS+=(--reload)

echo "==> OCR API on http://localhost:$PORT  (docs: /docs, routes: /api/)"
cd "$API_DIR"
exec "$VENV_DIR/bin/uvicorn" "${ARGS[@]}"

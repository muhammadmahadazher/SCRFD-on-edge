#!/usr/bin/env bash
# One-click launcher for SCRFD-on-Edge on the Orange Pi desktop.
# Starts the local HTTPS server if needed, waits until healthy, reuses any running instance,
# preserves the existing SQLite registry / FAISS gallery / saved camera sources, and opens Chromium.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${SCRFD_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
HOST="${SCRFD_HOST:-0.0.0.0}"
PORT="${SCRFD_PORT:-8443}"
HEALTH_URL="https://127.0.0.1:${PORT}/api/auth/me"
OPEN_URL="https://localhost:${PORT}/"

# Resolve persistent data directory (preserves existing DB, gallery, and saved cameras)
if [[ -n "${SCRFD_DATA_DIR:-}" ]]; then
  DATA_DIR="$SCRFD_DATA_DIR"
elif [[ -f "$REPO_DIR/data/app.db" ]]; then
  DATA_DIR="$REPO_DIR/data"
elif [[ -f "${XDG_DATA_HOME:-$HOME/.local/share}/scrfd-on-edge/app.db" ]]; then
  DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/scrfd-on-edge"
elif [[ -f "$HOME/SCRFD-on-edge-webapp/data/app.db" ]]; then
  DATA_DIR="$HOME/SCRFD-on-edge-webapp/data"
else
  DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/scrfd-on-edge"
fi
mkdir -p "$DATA_DIR"
LOG_FILE="$DATA_DIR/launcher.log"
SERVER_LOG="$DATA_DIR/server.log"
PID_FILE="$DATA_DIR/server.pid"

log_msg() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG_FILE" >&2
}

show_error() {
  local title="$1"
  local body="$2"
  log_msg "ERROR [$title]: $body"
  if [[ "${SCRFD_NO_DIALOG:-0}" != "1" ]] && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v zenity >/dev/null 2>&1; then
      zenity --error --width=460 --title="$title" --text="$body" 2>/dev/null || true
    elif command -v xmessage >/dev/null 2>&1; then
      xmessage -center "$title: $body" 2>/dev/null || true
    fi
  fi
}

# Resolve Python virtualenv with FastAPI/ONNX/FAISS installed
if [[ -n "${SCRFD_PYTHON:-}" ]]; then
  PYTHON_BIN="$SCRFD_PYTHON"
elif [[ -x "$REPO_DIR/.venv-app/bin/python" ]]; then
  PYTHON_BIN="$REPO_DIR/.venv-app/bin/python"
elif [[ -x "$HOME/SCRFD-on-edge-webapp/.venv-app/bin/python" ]]; then
  PYTHON_BIN="$HOME/SCRFD-on-edge-webapp/.venv-app/bin/python"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi

if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  show_error "Start SCRFD — Python Not Found" \
    "Could not find a Python environment for SCRFD-on-Edge.\n\nCreate .venv-app and install dependencies:\n  python3.12 -m venv .venv-app && .venv-app/bin/pip install -e '.[webapp,onnx]'"
  exit 1
fi

# Resolve local models directory
if [[ -n "${SCRFD_MODELS_DIR:-}" ]]; then
  MODELS_DIR="$SCRFD_MODELS_DIR"
elif [[ -d "$REPO_DIR/models" ]] && [[ -f "$REPO_DIR/models/w600k_mbf.onnx" ]]; then
  MODELS_DIR="$REPO_DIR/models"
elif [[ -d "$HOME/SCRFD-on-edge-phase6/models" ]] && [[ -f "$HOME/SCRFD-on-edge-phase6/models/w600k_mbf.onnx" ]]; then
  MODELS_DIR="$HOME/SCRFD-on-edge-phase6/models"
elif [[ -d "$DATA_DIR/models" ]]; then
  MODELS_DIR="$DATA_DIR/models"
else
  MODELS_DIR="$REPO_DIR/models"
fi

server_ready() {
  curl -kfsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

open_browser() {
  if [[ "${SCRFD_NO_BROWSER:-0}" == "1" ]]; then
    log_msg "SCRFD_NO_BROWSER=1; console ready at $OPEN_URL"
    return 0
  fi
  local browser_bin=""
  for cand in chromium chromium-browser google-chrome; do
    if command -v "$cand" >/dev/null 2>&1; then
      browser_bin="$cand"
      break
    fi
  done
  if [[ -n "$browser_bin" ]]; then
    log_msg "Opening $OPEN_URL in $browser_bin"
    nohup "$browser_bin" --allow-insecure-localhost --new-window "$OPEN_URL" >/dev/null 2>&1 </dev/null &
  elif command -v xdg-open >/dev/null 2>&1; then
    log_msg "Opening $OPEN_URL via xdg-open"
    nohup xdg-open "$OPEN_URL" >/dev/null 2>&1 </dev/null &
  else
    show_error "Start SCRFD — Browser Not Found" \
      "The SCRFD server is running at $OPEN_URL, but Chromium was not found.\nOpen $OPEN_URL manually in your browser."
  fi
}

# 1. Reuse already-running server cleanly on second launch
if server_ready; then
  log_msg "Reusing already-running SCRFD server at $HEALTH_URL"
  open_browser
  exit 0
fi

# 2. Verify required local ONNX models before starting server
missing_models=()
if [[ ! -f "$MODELS_DIR/scrfd_500m_bnkps_640x384.onnx" && ! -f "$MODELS_DIR/scrfd_500m_bnkps_640x640.onnx" ]]; then
  missing_models+=("scrfd_500m_bnkps_640x384.onnx (or scrfd_500m_bnkps_640x640.onnx)")
fi
if [[ ! -f "$MODELS_DIR/w600k_mbf.onnx" ]]; then
  missing_models+=("w600k_mbf.onnx")
fi

if [[ "${#missing_models[@]}" -gt 0 ]]; then
  missing_list="$(printf '  - %s\n' "${missing_models[@]}")"
  show_error "Start SCRFD — Missing Local Models" \
    "Required ONNX models were not found in:\n  $MODELS_DIR\n\nMissing:\n${missing_list}\nPlace the local ONNX weights in $MODELS_DIR (or set SCRFD_MODELS_DIR). See docs/MODEL_PROVENANCE.md for exact download/export steps."
  exit 2
fi

# 3. Start local HTTPS server in background, preserving existing DB, FAISS gallery & cameras
log_msg "Starting SCRFD-on-Edge HTTPS server (data=$DATA_DIR, models=$MODELS_DIR, port=$PORT)"
nohup setsid env PYTHONPATH="$REPO_DIR/src" \
  "$PYTHON_BIN" "$REPO_DIR/scripts/run_webapp.py" serve \
  --data-dir "$DATA_DIR" \
  --models-dir "$MODELS_DIR" \
  --host "$HOST" \
  --port "$PORT" >>"$SERVER_LOG" 2>&1 </dev/null &
SERVER_PID=$!
echo "$SERVER_PID" >"$PID_FILE"

# 4. Wait until the HTTPS endpoint responds cleanly (up to 30s)
READY=0
for _ in $(seq 1 60); do
  if server_ready; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    tail_log="$(tail -n 12 "$SERVER_LOG" 2>/dev/null || true)"
    show_error "Start SCRFD — Server Failed to Start" \
      "SCRFD-on-Edge exited before becoming ready.\n\nRecent log ($SERVER_LOG):\n$tail_log"
    exit 3
  fi
  sleep 0.5
done

if [[ "$READY" != "1" ]]; then
  show_error "Start SCRFD — Startup Timeout" \
    "Timed out after 30s waiting for $HEALTH_URL.\nCheck $SERVER_LOG for details."
  exit 4
fi

log_msg "SCRFD-on-Edge HTTPS server ready (pid=$SERVER_PID)"
open_browser
exit 0

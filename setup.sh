#!/usr/bin/env bash
# setup.sh - restore the environment on a fresh or resumed VM.
#
# Usage:
#   ./setup.sh               create venv if needed, install deps if changed, start Prefect server
#   ./setup.sh --reinstall   force reinstall of dependencies
#   ./setup.sh --stop        stop the background Prefect server
#



set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
LOG_DIR="$PROJECT_ROOT/logs"
PID_FILE="$LOG_DIR/prefect-server.pid"
SERVER_LOG="$LOG_DIR/prefect-server.log"
STAMP_FILE="$VENV_DIR/.requirements.sha256"
HEALTH_URL="http://127.0.0.1:4200/api/health"

mkdir -p "$LOG_DIR"

server_healthy() {
    curl -fsS --max-time 3 "$HEALTH_URL" >/dev/null 2>&1
}

# ---------- --stop ----------
if [ "${1:-}" = "--stop" ]; then
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        kill "$(cat "$PID_FILE")"
        rm -f "$PID_FILE"
        echo "Prefect server stopped."
    else
        echo "No running server found via $PID_FILE."
    fi
    exit 0
fi

FORCE_REINSTALL=0
[ "${1:-}" = "--reinstall" ] && FORCE_REINSTALL=1

# ---------- warn if not under workspace ----------
case "$PROJECT_ROOT" in
    "$HOME"/workspace/*) ;;
    *) echo "WARNING: $PROJECT_ROOT is outside ~/workspace. On the lab VM this will be lost on terminate." >&2 ;;
esac

# ---------- 1. create venv if missing ----------
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    echo "[1/4] Creating virtual environment at $VENV_DIR"
    "${PYTHON_BIN:-python3.12}" -m venv "$VENV_DIR"
    FORCE_REINSTALL=1
else
    echo "[1/4] Virtual environment exists"
fi

# ---------- 2. source env.sh ----------
echo "[2/4] Sourcing env.sh"
# shellcheck disable=SC1091
source "$PROJECT_ROOT/env.sh"

# ---------- 3. install requirements (only if new or changed) ----------
REQ_FILE="$PROJECT_ROOT/requirements.txt"
if [ ! -f "$REQ_FILE" ]; then
    if [ -f "$PROJECT_ROOT/requirements.in" ]; then
        echo "WARNING: requirements.txt not found, falling back to requirements.in (unpinned)." >&2
        REQ_FILE="$PROJECT_ROOT/requirements.in"
    else
        echo "ERROR: no requirements.txt or requirements.in in $PROJECT_ROOT" >&2
        exit 1
    fi
fi

CURRENT_HASH="$(sha256sum "$REQ_FILE" | cut -d' ' -f1)"
STORED_HASH="$(cat "$STAMP_FILE" 2>/dev/null || true)"

if [ "$FORCE_REINSTALL" -eq 1 ] || [ "$CURRENT_HASH" != "$STORED_HASH" ]; then
    echo "[3/4] Installing dependencies from $(basename "$REQ_FILE")"
    python -m pip install --upgrade pip
    python -m pip install -r "$REQ_FILE"
    echo "$CURRENT_HASH" > "$STAMP_FILE"
else
    echo "[3/4] Dependencies unchanged, skipping install"
fi

# ---------- 4. start Prefect server in background ----------
if server_healthy; then
    echo "[4/4] Prefect server already running at http://127.0.0.1:4200"
else
    echo "[4/4] Starting Prefect server in background (log: $SERVER_LOG)"
    nohup prefect server start --host 127.0.0.1 --port 4200 >> "$SERVER_LOG" 2>&1 &
    echo $! > "$PID_FILE"

    # wait up to ~90 seconds for the API to come up
    for i in $(seq 1 45); do
        if server_healthy; then
            break
        fi
        sleep 2
    done

    if ! server_healthy; then
        echo "ERROR: server did not become healthy. Check $SERVER_LOG" >&2
        exit 1
    fi
fi

echo
echo "Ready."
echo "  UI:        http://127.0.0.1:4200"
echo "  API docs:  http://127.0.0.1:4200/docs"
echo "  PREFECT_HOME=$PREFECT_HOME"
echo "  Python:    $(python --version 2>&1)"
echo "  Prefect:   $(prefect version 2>/dev/null | head -n 1 || echo unknown)"
echo
echo "Note: this script's env (venv, PREFECT_HOME) applies to the script only."
echo "In your own terminal run:  source $PROJECT_ROOT/env.sh"



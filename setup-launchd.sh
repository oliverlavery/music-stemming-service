#!/usr/bin/env bash
# setup-launchd.sh — Install / remove the Demucs-MLX server as a macOS launchd service.
# Usage: ./setup-launchd.sh {install|uninstall|status|logs}
#
# The service runs the FastAPI server from the venv and listens on all interfaces (0.0.0.0:8787).
# It starts at boot or when the user logs in (depending on domain).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABEL="com.openclaw.demucs-mlx-server"
PLIST_DIR="${HOME}/Library/LaunchAgents"
PLIST_FILE="${PLIST_DIR}/${LABEL}.plist"
VENV_PYTHON="${SCRIPT_DIR}/venv/bin/python"
SERVER_MAIN="${SCRIPT_DIR}/server/main.py"
LOG_DIR="${HOME}/Library/Logs/${LABEL}"

usage() {
    echo "Usage: $0 {install|uninstall|status|logs}"
    exit 1
}

ensure_dirs() {
    mkdir -p "${PLIST_DIR}"
    mkdir -p "${LOG_DIR}"
}

write_plist() {
    cat <<EOF > "${PLIST_FILE}"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${LABEL}</string>

    <key>ProgramArguments</key>
    <array>
        <string>${VENV_PYTHON}</string>
        <string>${SERVER_MAIN}</string>
    </array>

    <key>WorkingDirectory</key>
    <string>${SCRIPT_DIR}</string>

    <key>EnvironmentVariables</key>
    <dict>
        <key>DEMUCS_MLX_HOST</key>
        <string>0.0.0.0</string>
        <key>DEMUCS_MLX_PORT</key>
        <string>8787</string>
        <key>ESSENTIA_MODELS_DIR</key>
        <string>/Volumes/OWC Envoy Ultra/shared/music/essentia_mac_indexer/models</string>
        <key>PYTHONUNBUFFERED</key>
        <string>1</string>
    </dict>

    <key>RunAtLoad</key>
    <true/>

    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>

    <key>StandardOutPath</key>
    <string>${LOG_DIR}/stdout.log</string>

    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/stderr.log</string>

    <key>ThrottleInterval</key>
    <integer>10</integer>
</dict>
</plist>
EOF
    echo "Written plist: ${PLIST_FILE}"
}

cmd_install() {
    if [[ ! -f "${VENV_PYTHON}" ]]; then
        echo "ERROR: venv not found at ${VENV_PYTHON}"
        echo "Run: python3 -m venv venv && source venv/bin/activate && pip install -r server/requirements.txt"
        exit 1
    fi
    if [[ ! -f "${SERVER_MAIN}" ]]; then
        echo "ERROR: server/main.py not found"
        exit 1
    fi

    ensure_dirs
    write_plist

    # Unload first if it exists, then load fresh
    if launchctl list | grep -q "^${LABEL}"; then
        echo "Unloading existing service…"
        launchctl unload "${PLIST_FILE}" 2>/dev/null || true
    fi

    echo "Loading service…"
    launchctl load "${PLIST_FILE}"

    echo ""
    echo "Service installed and started."
    echo "  Label : ${LABEL}"
    echo "  URL   : http://0.0.0.0:8787"
    echo "  Logs  : ${LOG_DIR}"
    echo ""
    echo "Check status with: $0 status"
}

cmd_uninstall() {
    if [[ -f "${PLIST_FILE}" ]]; then
        echo "Unloading ${LABEL}…"
        launchctl unload "${PLIST_FILE}" 2>/dev/null || true
        rm -f "${PLIST_FILE}"
        echo "Removed plist."
    else
        echo "No plist found at ${PLIST_FILE}"
    fi

    # Also try to remove by label in case plist is gone
    launchctl remove "${LABEL}" 2>/dev/null || true
    echo "Service uninstalled."
}

cmd_status() {
    if launchctl list | grep -q "^${LABEL}"; then
        echo "Service ${LABEL} is loaded."
        launchctl list "${LABEL}" 2>/dev/null | head -10 || true
    else
        echo "Service ${LABEL} is NOT loaded."
    fi
    echo ""
    echo "Recent logs:"
    if [[ -f "${LOG_DIR}/stderr.log" ]]; then
        tail -n 20 "${LOG_DIR}/stderr.log"
    else
        echo "(no stderr log yet)"
    fi
}

cmd_logs() {
    echo "=== ${LOG_DIR}/stdout.log ==="
    if [[ -f "${LOG_DIR}/stdout.log" ]]; then
        tail -n 50 "${LOG_DIR}/stdout.log"
    else
        echo "(no stdout log)"
    fi
    echo ""
    echo "=== ${LOG_DIR}/stderr.log ==="
    if [[ -f "${LOG_DIR}/stderr.log" ]]; then
        tail -n 50 "${LOG_DIR}/stderr.log"
    else
        echo "(no stderr log)"
    fi
}

# ── main ────────────────────────────────────────────────────────────────────

case "${1:-}" in
    install)
        cmd_install
        ;;
    uninstall)
        cmd_uninstall
        ;;
    status)
        cmd_status
        ;;
    logs)
        cmd_logs
        ;;
    *)
        usage
        ;;
esac

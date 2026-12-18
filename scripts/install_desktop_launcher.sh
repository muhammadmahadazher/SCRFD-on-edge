#!/usr/bin/env bash
# Install the "Start SCRFD" double-click desktop shortcut and Applications menu entry on the Orange Pi.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LAUNCHER="$REPO_DIR/scripts/start_scrfd.sh"
ICON_PATH="$REPO_DIR/src/scrfd_edge/webapp/static/icon.svg"

chmod +x "$LAUNCHER"

DESKTOP_DIR="${XDG_DESKTOP_DIR:-$HOME/Desktop}"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$DESKTOP_DIR" "$APPS_DIR"

DESKTOP_FILE="$DESKTOP_DIR/Start SCRFD.desktop"
APP_FILE="$APPS_DIR/start-scrfd.desktop"

cat >"$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Start SCRFD
GenericName=Face Recognition Console
Comment=Start SCRFD-on-Edge local HTTPS server and open Operator Console in Chromium
Exec=$LAUNCHER
Icon=$ICON_PATH
Terminal=false
StartupNotify=true
Categories=AudioVideo;Video;
EOF

cp "$DESKTOP_FILE" "$APP_FILE"
chmod +x "$DESKTOP_FILE" "$APP_FILE"

if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$DESKTOP_FILE"
  echo "Validated desktop entry: $DESKTOP_FILE"
fi

# Mark trusted for GNOME Desktop Icons NG when a DBus desktop session is active
if command -v gio >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi

echo "Installed desktop launcher:"
echo "  Desktop shortcut: $DESKTOP_FILE"
echo "  Applications menu: $APP_FILE"
echo ""
echo "One-time GNOME note: if double-clicking asks for permission, right-click 'Start SCRFD' on the desktop and choose 'Allow Launching'."

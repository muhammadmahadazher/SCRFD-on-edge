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

# Auto-detect active user DBus session (works over SSH as well as local desktop terminals)
if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]] && [[ -S "/run/user/$(id -u)/bus" ]]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"
fi

# Enable GNOME Desktop Icons NG (DING) if installed so icons render and launch directly on the desktop
if command -v gnome-extensions >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  if gnome-extensions list 2>/dev/null | grep -qx 'ding@rastersoft.com'; then
    gnome-extensions enable ding@rastersoft.com 2>/dev/null || true
  fi
fi

# Mark trusted for GNOME Desktop Icons NG when a DBus desktop session is active
if command -v gio >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS_DIR" 2>/dev/null || true
fi

echo "Installed desktop launcher:"
echo "  Desktop shortcut: $DESKTOP_FILE"
echo "  Applications menu: $APP_FILE"
echo ""
echo "Launch from the desktop wallpaper icon 'Start SCRFD' (or search 'Start SCRFD' in the Applications menu)."
echo "Note: GNOME Files (Nautilus) does not execute .desktop files when opened inside a folder window — launch from the desktop icon or Applications menu."

#!/bin/bash
set -euo pipefail
if ! command -v nmcli >/dev/null 2>&1; then
  echo "NetworkManager (nmcli) is required." >&2
  exit 1
fi
nmcli connection down id "Dashcam-ADAS" 2>/dev/null || true
nmcli radio wifi on
echo "Dashcam hotspot stopped."
echo "NetworkManager should reconnect to a saved Wi-Fi network automatically."

#!/bin/bash
set -euo pipefail
IFACE="${1:-wlan0}"
IP="$(ip -4 -o addr show dev "$IFACE" | awk '{split($4,a,"/"); print a[1]; exit}')"
if [ -z "${IP:-}" ]; then
  echo "No IPv4 address found on $IFACE. Connect Wi-Fi or start the hotspot first."
  exit 1
fi
echo "ADAS mobile dashboard: http://${IP}:8080"
echo "Wi-Fi interface: $IFACE"
PIN_FILE="$HOME/.config/dashcam/mobile.pin"
if [ -s "$PIN_FILE" ]; then
  printf "Dashboard PIN: "
  cat "$PIN_FILE"
else
  echo "Dashboard PIN file not found. Start the ADAS app first."
fi

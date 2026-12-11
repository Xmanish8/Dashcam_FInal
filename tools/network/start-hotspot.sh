#!/bin/bash
set -euo pipefail

IFACE="${1:-wlan0}"
CONFIG_DIR="$HOME/.config/dashcam"
PASSWORD_FILE="$CONFIG_DIR/hotspot.password"
CONNECTION="Dashcam-ADAS"
SSID="Dashcam-ADAS"

command -v nmcli >/dev/null 2>&1 || {
  echo "NetworkManager (nmcli) is required." >&2
  exit 1
}
mkdir -p "$CONFIG_DIR"
chmod 700 "$CONFIG_DIR"

if [ ! -s "$PASSWORD_FILE" ]; then
  python3 -c 'import secrets; print(secrets.token_urlsafe(15))' > "$PASSWORD_FILE"
  chmod 600 "$PASSWORD_FILE"
fi
PASSWORD="$(cat "$PASSWORD_FILE")"

echo "Starting Raspberry Pi hotspot on $IFACE..."
if nmcli connection show "$CONNECTION" >/dev/null 2>&1; then
  nmcli connection up "$CONNECTION" ifname "$IFACE"
else
  nmcli device wifi hotspot ifname "$IFACE" con-name "$CONNECTION" ssid "$SSID" password "$PASSWORD"
fi
sleep 2
IP="$(ip -4 -o addr show dev "$IFACE" | awk '{split($4,a,"/"); print a[1]; exit}')"
echo
echo "Hotspot is active."
echo "Wi-Fi name : $SSID"
echo "Password   : $PASSWORD"
echo "Dashboard  : http://${IP:-10.42.0.1}:8080"
echo
echo "Your Pi's mobile dashboard app must already be running."

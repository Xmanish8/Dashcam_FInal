# ADAS mobile dashboard

The mobile dashboard runs inside the existing `dashcam.app` process and reads frames from the existing `ModeRuntime.latest_frame()` API. It does not open Picamera2 or USB cameras itself.

## Start

Launch the normal ADAS application. It also starts the local mobile dashboard at TCP port 8080. The terminal prints the local URL and a six-digit access PIN.

Open that URL on a phone connected to the same Wi-Fi as the Raspberry Pi. Enter the PIN shown in the Pi terminal.

If the desktop autostart shortcut launches the app without a terminal, open a terminal and run:

```bash
cd ~/projects/Dashcam_FInal_PI
bash tools/network/mobile-url.sh
```

This prints the current `wlan0` dashboard URL and the PIN stored locally.

## Hotspot fallback

Run from the Pi terminal:

```bash
cd ~/projects/Dashcam_FInal_PI
bash tools/network/start-hotspot.sh
```

Connect the phone to Wi-Fi `Dashcam-ADAS`, using the password printed by the script. Open the dashboard URL printed by the script, normally `http://10.42.0.1:8080`.

To stop the hotspot:

```bash
bash tools/network/stop-hotspot.sh
```

NetworkManager may reconnect to a saved Wi-Fi network automatically. The hotspot script switches the Pi off its current Wi-Fi connection while active.

## Security and boundaries

- The HTTP server listens on the Pi's network interfaces at port 8080.
- A six-digit PIN is required to establish a browser session. It is stored in `~/.config/dashcam/mobile.pin` with user-only file permissions.
- The stream and controls are intended for trusted local Wi-Fi or the Pi's own hotspot. Do not expose port 8080 to the public internet or use it on an untrusted public network.
- The web dashboard can request Road Facing, Drive Facing, Parking, or stop the current mode. Mode changes are processed by the existing runtime.
- The mobile service stops when the main ADAS application exits.

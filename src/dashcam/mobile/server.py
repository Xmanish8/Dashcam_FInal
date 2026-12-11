"""Local mobile dashboard sharing the existing ADAS runtime and processed frames."""

from __future__ import annotations

import hmac
import json
import secrets
import socket
import subprocess
import threading
import time
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from ..runtime import FEATURE_MODES, ModeRuntime
from ..gui.state import Screen

MOBILE_DASHBOARD_MARKER = "ADAS_MOBILE_DASHBOARD_V1"
HOST = "0.0.0.0"
PORT = 8080
SESSION_SECONDS = 8 * 60 * 60


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#101820">
<title>ADAS Dashcam</title>
<style>
:root{color-scheme:dark;--bg:#101820;--panel:#192631;--panel2:#223542;--text:#edf4f7;--muted:#a9bbc5;--blue:#2196cf;--green:#24a36a;--red:#df5555}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px system-ui,-apple-system,Segoe UI,sans-serif}
main{width:min(100%,880px);margin:auto;padding:16px 14px 36px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:4px 0 16px}
h1{font-size:20px;margin:0;letter-spacing:.3px}.sub{color:var(--muted);font-size:12px;margin-top:3px}
.pill{border-radius:20px;padding:6px 10px;background:#183b31;color:#9de5c2;font-size:12px;white-space:nowrap}
.card{background:var(--panel);border:1px solid #2b3d49;border-radius:16px;padding:13px;margin:12px 0}
.cardhead{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px;font-weight:650}
.video{background:#05090c;border-radius:11px;overflow:hidden;min-height:190px;display:flex;align-items:center;justify-content:center}
.video img{display:block;width:100%;height:auto;max-height:58vh;object-fit:contain}
.placeholder{color:var(--muted);padding:44px 10px;text-align:center}
.modes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}
button{border:0;border-radius:11px;background:var(--panel2);color:var(--text);padding:13px 8px;font-size:14px;font-weight:650;min-height:48px;cursor:pointer}
button.primary{background:var(--blue)}button:disabled{opacity:.5}
.stop{width:100%;margin-top:9px;background:#543037}
.statusgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
.status{background:#14212a;border-radius:10px;padding:10px;min-width:0}
.k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}.v{font-size:14px;font-weight:650;margin-top:4px;overflow-wrap:anywhere}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px}
small,.muted{color:var(--muted)}.error{color:#ff9f9f}
#login{position:fixed;inset:0;background:#071017ee;display:flex;align-items:center;justify-content:center;padding:18px;z-index:5}
.loginbox{width:min(100%,360px);background:var(--panel);border:1px solid #38505e;border-radius:18px;padding:22px}
input{display:block;width:100%;border:1px solid #415561;background:#0d1720;color:white;border-radius:10px;padding:13px;font-size:18px;letter-spacing:3px;margin:15px 0}
#message{min-height:20px;color:#ffaaaa;font-size:13px}
@media(min-width:680px){main{padding-top:24px}.bodygrid{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(230px,1fr);gap:12px;align-items:start}.bodygrid .card{margin-top:0}}
</style>
</head>
<body>
<div id="login">
 <div class="loginbox">
  <h1>ADAS Dashcam</h1><p class="muted">Enter the access PIN shown in the Raspberry Pi terminal.</p>
  <form id="loginform"><input id="pin" inputmode="numeric" autocomplete="one-time-code" maxlength="6" placeholder="6-digit PIN" required>
  <button class="primary" style="width:100%">Connect to Raspberry Pi</button></form>
  <div id="message"></div>
 </div>
</div>
<main>
<header><div><h1>ADAS Dashcam</h1><div class="sub">Raspberry Pi live monitor and controls</div></div><div class="pill" id="connection">Connecting</div></header>
<div class="bodygrid">
 <section class="card">
  <div class="cardhead"><span>Live processed camera</span><span class="pill" id="live">WAITING</span></div>
  <div class="video"><img id="stream" alt="Live processed ADAS camera feed" hidden><div class="placeholder" id="videomsg">Select a mode on the dashboard to start its camera.</div></div>
 </section>
 <section class="card">
  <div class="cardhead">Detection modes</div>
  <div class="modes">
   <button data-mode="road-facing">Road</button>
   <button data-mode="drive-facing">Driver</button>
   <button data-mode="parking">Parking</button>
  </div>
  <button class="stop" data-mode="off">Stop active mode</button>
  <p class="muted" id="selected" style="font-size:12px;margin-bottom:0">No mode selected</p>
 </section>
</div>
<section class="card">
 <div class="cardhead">System status <small id="updated">Waiting for data</small></div>
 <div class="statusgrid" id="statusgrid">
  <div class="status"><div class="k">Camera</div><div class="v">Checking</div></div>
  <div class="status"><div class="k">Model</div><div class="v">Checking</div></div>
 </div>
 <p id="error" class="error" style="font-size:12px;margin-bottom:0"></p>
</section>
<p class="muted" style="font-size:11px;text-align:center">Local network only · Keep the Pi and phone on the same Wi-Fi or connect to the Pi hotspot.</p>
</main>
<script>
const login=document.getElementById('login'),msg=document.getElementById('message');
const stream=document.getElementById('stream'),videoMsg=document.getElementById('videomsg');
let authenticated=false;
async function api(path,options={}) {
 const response=await fetch(path,{cache:'no-store',credentials:'same-origin',...options});
 const data=await response.json().catch(()=>({error:'Invalid server response'}));
 if(!response.ok) throw new Error(data.error||('HTTP '+response.status));
 return data;
}
document.getElementById('loginform').addEventListener('submit',async e=>{
 e.preventDefault();msg.textContent='Connecting…';
 try {
  await api('/api/auth',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pin:document.getElementById('pin').value})});
  authenticated=true;login.style.display='none';stream.hidden=false;stream.src='/stream';refresh();
 } catch(err){msg.textContent=err.message;}
});
async function refresh(){
 if(!authenticated)return;
 try{
  const data=await api('/api/status');
  document.getElementById('connection').textContent='CONNECTED';
  document.getElementById('live').textContent=data.selected_mode?'LIVE':'IDLE';
  document.getElementById('selected').textContent='Selected mode: '+(data.selected_mode||'none');
  const grid=document.getElementById('statusgrid');grid.innerHTML='';
  for(const [mode,item] of Object.entries(data.modes)){
   const rows=[
    ['Mode',mode.replace('-',' ')],
    ['State',item.mode_state],
    ['Camera',item.camera_state],
    ['Model',item.model_state],
    ['Capture FPS',item.capture_fps==null?'—':item.capture_fps.toFixed(1)],
    ['Inference',item.inference_ms==null?'—':item.inference_ms.toFixed(0)+' ms'],
    ['Worker FPS',item.inference_fps==null?'—':item.inference_fps.toFixed(1)]
   ];
   for(const [key,value] of rows){
    const div=document.createElement('div');div.className='status';
    const k=document.createElement('div');k.className='k';k.textContent=key+' · '+mode;
    const v=document.createElement('div');v.className='v';v.textContent=value;
    div.append(k,v);grid.append(div);
   }
  }
  const current=data.selected_mode?data.modes[data.selected_mode]:null;
  document.getElementById('error').textContent=current?.error||'';
  document.getElementById('updated').textContent='Updated '+new Date().toLocaleTimeString();
  videoMsg.textContent=data.selected_mode?'Waiting for camera frame…':'Select a mode to start the camera.';
 }catch(err){
  document.getElementById('connection').textContent='DISCONNECTED';
  document.getElementById('error').textContent=err.message;
  if(String(err.message).includes('Authentication')){authenticated=false;login.style.display='flex';}
 }
}
document.querySelectorAll('button[data-mode]').forEach(button=>{
 button.addEventListener('click',async()=>{
  if(!authenticated)return;
  document.querySelectorAll('button[data-mode]').forEach(b=>b.disabled=true);
  try{
   const result=await api('/api/mode',{method:'POST',headers:{'Content-Type':'application/json','X-ADAS-Request':'1'},body:JSON.stringify({mode:button.dataset.mode})});
   document.getElementById('selected').textContent=result.message;
   setTimeout(refresh,500);
  }catch(err){document.getElementById('error').textContent=err.message;}
  finally{document.querySelectorAll('button[data-mode]').forEach(b=>b.disabled=false);}
 });
});
stream.addEventListener('error',()=>{videoMsg.textContent='Video stream reconnecting…';});
stream.addEventListener('load',()=>{videoMsg.style.display='none';});
setInterval(refresh,1200);
</script>
</body>
</html>
"""


def _local_ip() -> str:
    # Prefer the IPv4 address currently assigned to the Pi's Wi-Fi interface.
    try:
        result = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "dev", "wlan0"],
            check=True, capture_output=True, text=True, timeout=2,
        )
        for field in result.stdout.split():
            if "/" in field:
                address = field.split("/", 1)[0]
                if address and not address.startswith("127."):
                    return address
    except (OSError, subprocess.SubprocessError):
        pass

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 9))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


class MobileDashboardServer:
    """Serve mobile controls and processed MJPEG frames from the shared runtime."""

    def __init__(self, runtime: ModeRuntime, host: str = HOST, port: int = PORT):
        self.runtime = runtime
        self.host = host
        self.port = port
        self._stop_event = threading.Event()
        self._sessions: dict[str, float] = {}
        self._session_lock = threading.Lock()
        self._attempts: dict[str, list[float]] = {}
        self._attempt_lock = threading.Lock()
        config = Path.home() / ".config" / "dashcam"
        config.mkdir(parents=True, exist_ok=True)
        self._pin_path = config / "mobile.pin"
        if self._pin_path.exists():
            pin = self._pin_path.read_text(encoding="utf-8").strip()
            if len(pin) != 6 or not pin.isdigit():
                pin = self._new_pin()
        else:
            pin = self._new_pin()
        self.pin = pin
        self._pin_path.write_text(pin + "\n", encoding="utf-8")
        self._pin_path.chmod(0o600)
        self._server = ThreadingHTTPServer((self.host, self.port), self._handler_type())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    def _new_pin(self) -> str:
        return f"{secrets.randbelow(900000) + 100000:06d}"

    def _handler_type(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "DashcamMobile/1.0"

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _headers(self, status: int, content_type: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")

            def _json(self, status: int, data: dict[str, Any], extra_headers=None) -> None:
                body = json.dumps(data).encode("utf-8")
                self._headers(status)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for key, value in extra_headers.items():
                        self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body)

            def _body(self) -> dict[str, Any]:
                length = min(int(self.headers.get("Content-Length", "0")), 4096)
                raw = self.rfile.read(length) if length else b"{}"
                value = json.loads(raw.decode("utf-8"))
                if not isinstance(value, dict):
                    raise ValueError("JSON request must be an object")
                return value

            def _session_ok(self) -> bool:
                cookie = SimpleCookie()
                try:
                    cookie.load(self.headers.get("Cookie", ""))
                    token = cookie["dashcam_session"].value
                except Exception:
                    return False
                now = time.monotonic()
                with owner._session_lock:
                    expiry = owner._sessions.get(token, 0.0)
                    if expiry < now:
                        owner._sessions.pop(token, None)
                        return False
                    owner._sessions[token] = now + SESSION_SECONDS
                    return True

            def _require_session(self) -> bool:
                if self._session_ok():
                    return True
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "Authentication required"})
                return False

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/":
                    body = INDEX_HTML.encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/status":
                    if self._require_session():
                        self._json(HTTPStatus.OK, owner._status_payload())
                    return
                if path == "/stream":
                    if self._require_session():
                        self._stream()
                    return
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                try:
                    body = self._body()
                except (ValueError, json.JSONDecodeError, UnicodeDecodeError):
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request"})
                    return

                if path == "/api/auth":
                    self._authenticate(body)
                    return
                if path == "/api/mode":
                    if not self._require_session():
                        return
                    if self.headers.get("X-ADAS-Request") != "1":
                        self._json(HTTPStatus.FORBIDDEN, {"error": "Request validation failed"})
                        return
                    self._change_mode(body)
                    return
                if path == "/api/logout":
                    self._json(
                        HTTPStatus.OK,
                        {"ok": True},
                        {"Set-Cookie": "dashcam_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"},
                    )
                    return
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def _authenticate(self, body: dict[str, Any]) -> None:
                address = self.client_address[0]
                now = time.monotonic()
                with owner._attempt_lock:
                    recent = [t for t in owner._attempts.get(address, []) if now - t < 60]
                    if len(recent) >= 8:
                        owner._attempts[address] = recent
                        self._json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "Too many attempts. Try again in one minute."})
                        return
                    if not hmac.compare_digest(str(body.get("pin", "")), owner.pin):
                        recent.append(now)
                        owner._attempts[address] = recent
                        self._json(HTTPStatus.UNAUTHORIZED, {"error": "Incorrect PIN"})
                        return
                    owner._attempts.pop(address, None)
                token = secrets.token_urlsafe(32)
                with owner._session_lock:
                    owner._sessions[token] = now + SESSION_SECONDS
                self._json(
                    HTTPStatus.OK,
                    {"ok": True},
                    {
                        "Set-Cookie": (
                            f"dashcam_session={token}; HttpOnly; SameSite=Strict; "
                            f"Path=/; Max-Age={SESSION_SECONDS}"
                        )
                    },
                )

            def _change_mode(self, body: dict[str, Any]) -> None:
                requested = str(body.get("mode", ""))
                if requested == "off":
                    mode = None
                else:
                    mode = next((m for m in FEATURE_MODES if m.value == requested), None)
                    if mode is None:
                        self._json(HTTPStatus.BAD_REQUEST, {"error": "Unknown mode"})
                        return
                if owner.runtime.selected_mode is mode:
                    self._json(
                        HTTPStatus.OK,
                        {"ok": True, "message": f"Already selected: {requested or 'off'}"},
                    )
                    return
                try:
                    accepted = owner.runtime.select(mode)
                except Exception as exc:
                    self._json(HTTPStatus.CONFLICT, {"error": f"{type(exc).__name__}: {exc}"})
                    return
                if not accepted:
                    self._json(
                        HTTPStatus.CONFLICT,
                        {"error": "Mode change is busy or already selected. Try again shortly."},
                    )
                    return
                self._json(
                    HTTPStatus.OK,
                    {"ok": True, "message": f"Requested mode: {requested}"},
                )

            def _stream(self) -> None:
                self._headers(HTTPStatus.OK, "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Connection", "close")
                self.end_headers()
                last_frame_at = 0.0
                while not owner._stop_event.is_set():
                    try:
                        mode = owner.runtime.selected_mode
                        snapshot = owner.runtime.latest_frame(mode) if mode is not None else None
                        if snapshot is not None:
                            frame = snapshot.frame
                        else:
                            frame = owner._placeholder()
                        now = time.monotonic()
                        if now - last_frame_at < 0.12:
                            time.sleep(0.03)
                            continue
                        ok, encoded = cv2.imencode(
                            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72]
                        )
                        if ok:
                            data = encoded.tobytes()
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(data)).encode("ascii")
                                + b"\r\n\r\n"
                                + data
                                + b"\r\n"
                            )
                            self.wfile.flush()
                            last_frame_at = now
                        time.sleep(0.02)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break

        return Handler

    def _placeholder(self) -> np.ndarray:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(
            frame, "ADAS DASHCAM", (24, 160), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, (235, 240, 245), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, "Select a mode to start camera", (24, 205),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 185, 200), 1, cv2.LINE_AA
        )
        return frame

    def _status_payload(self) -> dict[str, Any]:
        selected = self.runtime.selected_mode
        modes = {}
        for mode in FEATURE_MODES:
            snapshot = self.runtime.snapshot(mode)
            modes[mode.value] = {
                "mode_state": snapshot.mode_state.value,
                "camera_state": snapshot.camera_state,
                "model_state": snapshot.model_state.value,
                "capture_fps": snapshot.capture_fps,
                "inference_ms": snapshot.inference_ms,
                "inference_fps": snapshot.inference_fps,
                "error": snapshot.error,
            }
        return {
            "selected_mode": selected.value if selected is not None else None,
            "modes": modes,
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="adas-mobile-http",
            daemon=True,
        )
        self._thread.start()
        print(f"[ADAS MOBILE] Dashboard: http://{_local_ip()}:{self.port}", flush=True)
        print(f"[ADAS MOBILE] Access PIN: {self.pin}", flush=True)
        print("[ADAS MOBILE] Keep phone and Raspberry Pi on the same Wi-Fi, or use the Pi hotspot.", flush=True)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=3.0)
        self._server.server_close()
        self._thread = None

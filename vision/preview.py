"""
ReMotion - live camera preview in a web browser (for the Pi without a screen).

The Pi serves the latest camera image (with the skeleton and status drawn on it)
as an MJPEG stream. Open it on any laptop or phone on the same Wi-Fi:
    http://remotion.local:8080
"""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PAGE = (b"<html><head><title>ReMotion preview</title></head>"
        b"<body style='margin:0;background:#111;text-align:center'>"
        b"<img src='/stream' style='max-width:100%;height:100vh;object-fit:contain'></body></html>")


class PreviewServer:
    def __init__(self, port=8080, quality=70):
        self.port, self.quality = port, quality
        self._jpeg = None
        self._cond = threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):          # keep the terminal clean
                pass

            def do_GET(self):
                if self.path != "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(PAGE)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpeg = server.wait_frame()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]          # the real port (if 0 was asked)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def update(self, frame):
        """Publish a new BGR frame (call once per loop)."""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._cond.notify_all()

    def wait_frame(self, timeout=2.0):
        with self._cond:
            self._cond.wait(timeout)
            return self._jpeg or b""

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

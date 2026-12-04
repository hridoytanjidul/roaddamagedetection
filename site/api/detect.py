"""
Vercel serverless function: POST a road photo (JPEG or PNG bytes) to /api/detect?conf=0.25 and get
the detected damage back as JSON. The photo is analysed in memory and never stored.

GET /api/detect returns a short status message (used as a health check).
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(__file__))
from _detector import detect  # noqa: E402

MAX_BYTES = 4_000_000          # Vercel limits request bodies to 4.5 MB; the page resizes photos first


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"ok": True, "model": "YOLO26s (ONNX)", "usage": "POST a JPEG or PNG photo to this URL"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._send(400, {"error": "Send a photo in the request body."})
        if length > MAX_BYTES:
            return self._send(413, {"error": "The photo is too large. Use one under 4 MB."})
        data = self.rfile.read(length)
        try:
            conf = float(parse_qs(urlparse(self.path).query).get("conf", ["0.25"])[0])
        except ValueError:
            conf = 0.25
        conf = min(max(conf, 0.05), 0.95)
        t0 = time.perf_counter()
        try:
            result = detect(data, conf=conf)
        except Exception:
            return self._send(400, {"error": "The file could not be read as a photo. Use a JPEG or PNG."})
        result["milliseconds"] = round((time.perf_counter() - t0) * 1000)
        self._send(200, result)

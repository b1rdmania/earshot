"""Loopback-only Studio. No static directory, remote URLs or client paths."""

import base64
import json
import secrets
import tempfile
from concurrent.futures import ThreadPoolExecutor
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .batch import evaluate
from .core import SUITES

LIMIT = 6_000_000


def analyze(body):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.wav"
        path.write_bytes(base64.b64decode(body["clip"], validate=True))
        ref = None
        if body.get("reference"):
            ref = Path(tmp) / "reference.wav"
            ref.write_bytes(base64.b64decode(body["reference"], validate=True))
        suite = body["suite"]
        choices = body.get("choices")
        if choices is not None and (not isinstance(choices, list) or len(choices) > 12):
            raise ValueError("Studio supports up to 12 options")
        return evaluate(
            path,
            suite,
            question=body.get("question"),
            choices=choices,
            order=body.get("order", "balanced"),
            reference=ref,
        )


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def respond(self, status, data, mime="application/json"):
        raw = (
            data.encode()
            if mime == "text/html"
            else json.dumps(data, allow_nan=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(raw)

    def allowed(self):
        return self.headers.get("Host") == self.server.address

    def do_GET(self):
        if not self.allowed() or self.path != "/":
            return self.respond(404, {})
        template = Path(__file__).with_name("studio.html").read_text()
        self.respond(
            200,
            template.replace("/*SUITES*/", json.dumps(SUITES)).replace(
                "TOKEN_HERE", self.server.token
            ),
            "text/html",
        )

    def do_POST(self):
        if (
            not self.allowed()
            or self.path != "/analyze"
            or self.headers.get("Origin") != "http://" + self.server.address
            or self.headers.get("X-Earshot") != self.server.token
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.respond(403, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= LIMIT:
                return self.respond(413, dict(error="Request too large"))
            result = self.server.worker.submit(
                analyze, json.loads(self.rfile.read(n))
            ).result()
        except Exception as exc:
            return self.respond(400, dict(error=str(exc) or "Invalid audio or request"))
        self.respond(200, result)


def serve(port=8765, launch=True):
    with (
        ThreadingHTTPServer(("127.0.0.1", port), Handler) as server,
        ThreadPoolExecutor(max_workers=1) as worker,
    ):
        # MLX stream state belongs to the thread that loaded the weights.
        server.worker = worker
        server.token = secrets.token_urlsafe(32)
        server.address = "127.0.0.1:" + str(server.server_port)
        url = "http://" + server.address + "/"
        print("Earshot Studio", url, flush=True)
        if launch:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

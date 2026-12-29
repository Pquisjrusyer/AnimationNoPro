# SPDX-License-Identifier: GPL-3.0-or-later
"""The face detector looks at the pictures of heads.py, in a browser: python samples/reader/serve.py FOLDER, then open the address."""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FOLDER, HERE = Path(sys.argv[1]), Path(__file__).resolve().parent
ADDON = HERE.parent.parent / "face_live"
FILES = {"": (HERE / "see.html", "text/html"), "reader.bin": (ADDON / "reader.bin", "application/octet-stream"),
         **{n: (ADDON / n, "text/javascript") for n in ("tracker.js", "lessons.js", "fit.js", "reader.js")}}


class Handler(BaseHTTPRequestHandler):
    def answer(self, data, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path[1:]
        if path == "people":  # those that were not looked at yet
            files = [f for f in sorted(FOLDER.glob("[0-9]*.json")) if not f.with_suffix(".f32").exists()]
            self.answer(json.dumps([[f.stem, sorted(json.loads(f.read_text("utf-8")))] for f in files]).encode())
        elif path in FILES:
            self.answer(FILES[path][0].read_bytes(), FILES[path][1])
        elif re.fullmatch(r"pictures/\d+_\d+\.jpg", path):
            self.answer((FOLDER / path).read_bytes(), "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        number = self.path[1:]
        if not number.isdigit():
            return self.send_error(404)
        (FOLDER / f"{number}.f32").write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        print("person", number, flush=True)
        self.answer(b"{}")

    def log_message(self, *args):
        pass


print("Open http://127.0.0.1:8797/", flush=True)
ThreadingHTTPServer(("127.0.0.1", 8797), Handler).serve_forever()

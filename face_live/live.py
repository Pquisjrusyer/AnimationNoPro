# SPDX-License-Identifier: GPL-3.0-or-later
"""Local HTTP server for the capture page and Claude. It hands frames to Blender's main thread.

It listens on 127.0.0.1 only. Browsers treat that address as secure enough to open the camera.
Phones use the separate server in phone.py.
"""
import base64
import json
import math
import mimetypes
import re
import secrets
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .body import HAND, LEGS, POINTS
from .shapes import ARKIT
from . import find_face

FILES = {"tracker.js": "text/javascript; charset=utf-8", "lessons.js": "text/javascript; charset=utf-8", "fit.js": "text/javascript; charset=utf-8", "reader.js": "text/javascript; charset=utf-8", "reader.bin": "application/octet-stream", "lessons.webp": "image/webp"}
COMMANDS = {"neutral", "record", "play"}
PHONE_TOOLS = {"sample", "rig", "play_take"}  # what the app may ask for, see remote.py
LONGEST = 1200  # seconds of voice kept for one take
PATIENCE = 20   # seconds a page may be silent during a job: loading the detector can block it


def parse_frame(data):
    """Phone JSON -> ({ARKit name: 0..1}, 16 floats or None, (what body.turns() needs or None, {side: hand points}) or None).
    Raises ValueError on bad input."""
    if not isinstance(data, dict) or not isinstance(data.get("b"), dict) or not isinstance(data.get("h", {}), dict):
        raise ValueError("bad frame")
    try:
        values = {n: float(data["b"][n]) for n in ARKIT if n in data["b"]}
        matrix = [float(v) for v in data["m"]] if data.get("m") else None
        pose, legs, place = ([float(v) for v in data[k]] if data.get(k) else None for k in "plr")
        hands = {side: [float(v) for v in data["h"][side]] for side in "LR" if data.get("h", {}).get(side)}
    except (TypeError, OverflowError) as error:
        raise ValueError("bad number") from error
    if not all(map(math.isfinite, [*values.values(), *(matrix or []), *(pose or []), *(legs or []), *(place or []), *hands.get("L", []), *hands.get("R", [])])):
        raise ValueError("bad number")
    sizes = (matrix, 16), (pose, POINTS * 4), (legs, LEGS * 4), (place, 7), *((h, HAND * 3) for h in hands.values())
    if any(part and len(part) != size for part, size in sizes):
        raise ValueError("bad size")
    return {n: min(max(v, 0.0), 1.0) for n, v in values.items()}, matrix, ((pose, legs or (), place) if pose else None, hands) if pose or hands else None


def parse_timed(data):
    """One frame of a processed video -> (seconds, values, matrix, body and hands)."""
    frame = parse_frame(data)
    seconds = data.get("t")
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("bad time")
    return float(seconds), *frame


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse would let two Blenders silently share the port.
    allow_reuse_address = False

    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.token = secrets.token_urlsafe(8)
        self.frames = deque(maxlen=600)  # (time, values, matrix, body and hands) not yet seen by Blender
        self.offset = math.inf  # from the clock of the phone to ours
        self.commands = deque(maxlen=16)
        self.recording = False
        self.playing = False
        self.take = ""  # name of the last or chosen one
        self.voice = None  # sound being received: [start in our seconds, samples per second, bytearray]
        self.voices = deque()  # finished ones
        self.face = ""  # shown on the phone, kept current by Blender's main thread
        self.message = ""
        self.fps = 24.0  # scene rate, kept current by Blender's main thread
        self.incoming = []  # frames of a video being uploaded
        self.takes = deque()  # finished videos
        self.job = None  # video chosen in Blender or by Claude: {id, path, neutral, region, body}, or {id, pictures} of a model
        self.faces = None  # what the page found in the pictures
        self.progress = ("idle", "")
        self.page_seen = 0.0
        self.control = None  # second token, for Claude; None while that connection is off
        self.calls = deque()  # [tool, args, Event, answer]
        self.details = {}  # model, rig and takes for the app, kept current by Blender's main thread
        self.work = None  # what the app asked for last: (its number, the item in calls)
        self.lock = threading.Lock()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://localhost:{self.server_port}/{self.token}/"

    def push(self, values, matrix, pose=None, clock=None):
        """clock: when the phone took the picture, in its own seconds. Wi-Fi delivers unevenly, which would shake a take."""
        now = time.perf_counter()
        if clock is not None:
            self.offset = min(self.offset, now - clock)  # of the fastest delivery
            if now - clock - self.offset > 2:
                self.offset = now - clock  # the phone's clock was set
            now = clock + self.offset
        self.frames.append((now, values, matrix, pose))

    def hear(self, data, clock):
        """A piece of the voice: 16-bit mono samples in base64. The first one says when it began on the phone's clock."""
        rate = data.get("rate")
        if not isinstance(rate, int) or not 8000 <= rate <= 48000 or not isinstance(data["voice"], str):
            raise ValueError("bad sound")
        sound = base64.b64decode(data["voice"], validate=True)
        with self.lock:
            if data.get("first"):
                if clock is None or len(sound) % 2:
                    raise ValueError("bad sound")
                began = clock + self.offset if math.isfinite(self.offset) else time.perf_counter()
                self.voice = [began, rate, bytearray()]
            if self.voice and len(sound) % 2 == 0 and len(self.voice[2]) < LONGEST * rate * 2:
                self.voice[2].extend(sound)
            if data.get("done") and self.voice:
                self.voices.append(self.voice)
                self.voice = None

    def start_job(self, path, neutral, region, body):
        self.job = {"id": secrets.token_hex(4), "path": path, "neutral": neutral, "region": region, "body": body}
        self.progress = ("waiting", "Waiting for the capture page")

    def start_pictures(self, pictures):
        self.job, self.faces = {"id": secrets.token_hex(4), "pictures": pictures}, None
        self.progress = ("waiting", "Waiting for the capture page")

    def job_state(self):
        return {"state": self.progress[0], "message": self.progress[1]}

    def offer(self, page):
        """What a capture page has to do. Two open pages must not both do it: the first one that asks gets the job, another
        one only when the first is gone."""
        job, now = self.job, time.monotonic()
        if not job or self.progress[0] in ("done", "error"):
            return None
        if job.setdefault("page", page) != page and now - job["seen"] > PATIENCE:
            job["page"] = page
        if job["page"] != page:
            return None
        job["seen"] = now
        return {"id": job["id"], "pictures": len(job["pictures"])} if "pictures" in job else {
            k: job[k] for k in ("id", "neutral", "region", "body")}

    def page_open(self):
        return time.monotonic() - self.page_seen < (PATIENCE if self.progress[0] == "running" else 4)

    def call(self, data):
        """Hand a tool call to Blender's main thread and wait for the answer."""
        item = [data.get("tool"), data.get("args", {}), threading.Event(), None]
        self.calls.append(item)
        if not item[2].wait(180):
            return {"error": "Blender is busy and did not answer in time"}
        return item[3]

    def accept(self, data):
        """Anything the capture page or the phone app may send. Raises ValueError on bad input."""
        if "job" in data:
            self.page_seen = time.monotonic()
            if data["job"] != (self.job or {}).get("id"):
                return  # about an older job
        if data.get("state") in ("running", "done", "error"):
            self.progress = (data["state"], str(data.get("message", ""))[:300])
        elif data.get("cmd") in COMMANDS:
            self.commands.append(data["cmd"])
        elif "take" in data:
            self.upload(data)
        elif "faces" in data:
            self.faces = find_face.check(data["faces"], len((self.job or {}).get("pictures", ())))
        elif "tool" in data:  # may take longer than a phone waits for an answer, so it looks for the end in more()
            if data["tool"] not in PHONE_TOOLS or not isinstance(data.get("args"), dict) or not isinstance(data.get("id"), int):
                raise ValueError("bad call")
            item = [data["tool"], data["args"], threading.Event(), None]
            self.work = data["id"], item
            self.calls.append(item)
        else:
            clock = data.get("clock")
            if clock is not None and not (isinstance(clock, (int, float)) and math.isfinite(clock)):
                raise ValueError("bad clock")
            if "voice" in data:
                self.hear(data, clock)
            else:
                self.push(*parse_frame(data), clock)

    def state(self):
        return {"rec": self.recording, "play": self.playing, "take": self.take, "fps": self.fps, "face": self.face, "message": self.message}

    def more(self):
        """What the Model page of the app shows."""
        number, item = self.work or (0, None)
        done = bool(item and item[2].is_set())
        return self.details | {"work": {"id": number, "done": done, "error": item[3].get("error", "").removeprefix("Error: ").strip() if done else ""}}

    def upload(self, data):
        frames = [parse_timed(f) for f in data["take"]] if isinstance(data["take"], list) else []
        with self.lock:
            if data.get("first"):
                self.incoming = []
            self.incoming += frames
            if data.get("done") and self.incoming:
                self.takes.append(self.incoming)
                self.incoming = []

    def close(self):
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass  # the page or the phone left, not worth a traceback in the console

    def reply(self, code, body=b"", kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if code >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, page = self.path.partition("?")
        if path == f"/{self.server.token}/config":
            self.server.page_seen = time.monotonic()
            return self.reply(200, json.dumps({"fps": self.server.fps, "job": self.server.offer(page)}).encode())
        job = self.server.job or {}
        if "path" in job and self.path == f"/{self.server.token}/video/{job['id']}":
            return self.send_video(job["path"])
        for i, picture in enumerate(job.get("pictures", ())):
            if self.path == f"/{self.server.token}/picture/{job['id']}/{i}":
                return self.reply(200, picture, "image/png")
        for name, kind in FILES.items():
            if self.path == f"/{self.server.token}/{name}":
                return self.reply(200, Path(__file__).with_name(name).read_bytes(), kind)
        if self.path != f"/{self.server.token}/":
            return self.reply(404)
        self.reply(200, Path(__file__).with_name("capture.html").read_bytes(), "text/html; charset=utf-8")

    def send_video(self, path):
        """Whole file or one byte range; browsers need ranges to seek."""
        try:
            file = open(path, "rb")
        except OSError:
            return self.reply(404)
        with file:
            size = file.seek(0, 2)
            asked = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            start = int(asked[1]) if asked else 0
            end = min(int(asked[2]), size - 1) if asked and asked[2] else size - 1
            if start > end:
                return self.reply(416)
            self.send_response(206 if asked else 200)
            self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if asked:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            file.seek(start)
            left = end - start + 1
            try:
                while left and (chunk := file.read(min(left, 1 << 18))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except OSError:
                self.close_connection = True  # the browser dropped this range, which is normal while seeking

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= 65536:
                raise ValueError("bad size")
            # Read before any reply: Windows resets a connection closed with unread data.
            code, answer = self.post(self.rfile.read(size))
        except (ValueError, RecursionError):
            return self.reply(400)
        self.reply(code, json.dumps(answer).encode())

    def post(self, body):
        """-> (status, answer)"""
        control = self.server.control and self.path == f"/{self.server.control}/call"
        if not control and self.path != f"/{self.server.token}/":
            return 404, {}
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("bad request")
        if control:
            return 200, self.server.call(data)
        self.server.accept(data)
        return 200, self.server.state()

    def log_message(self, *args):
        pass

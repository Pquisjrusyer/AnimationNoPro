# SPDX-License-Identifier: GPL-3.0-or-later
"""Local network server for the AnimationNoPro phone app.

Unlike the server in live.py, other devices can reach this one, so it only offers what the app needs:
a page to install the app, pairing with a code shown in Blender, and face data from paired phones.
"""
import hashlib
import json
import secrets
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from . import iphone
from .live import Handler

APK = Path(__file__).with_name("face_live.apk")
PAIRED = Path.home() / ".face_live" / "phones.json"  # hashes of the keys given to paired phones
PORT = 8766  # the app looks for Blender here
PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>AnimationNoPro</title><body style="font:18px system-ui;background:#14161a;color:#eee;padding:32px;max-width:28em;margin:auto">
<style>a{display:block;background:#2f7df6;color:#fff;padding:16px;border-radius:12px;text-align:center;text-decoration:none}</style>
<h1>AnimationNoPro</h1><h2>1. Install</h2><p><a href="/face_live.apk">Download the app</a></p>
<p>For Android. It asks once to allow installs from your browser, because the app does not come from the Play Store.</p>
<h2>2. Connect</h2><p id="open">Open the app and scan the QR code shown in Blender.</p>
<script>
const code = location.hash.match(/^#(\\d{6})/);
if (code) document.getElementById("open").innerHTML = `<a href="intent://connect?to=${location.host}&code=${code[1]}` +
  `#Intent;scheme=facelive;package=app.facelive.mocap;end">Open the app and connect</a>`;
</script>"""


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


class PhoneHandler(Handler):
    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/face_live.apk" and APK.is_file():
            self.reply(200, APK.read_bytes(), "application/vnd.android.package-archive")
        else:
            self.reply(404)

    def post(self, body):
        """-> (status, answer)"""
        server = self.server
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("bad request")
        if self.path == "/pair":
            key = server.pair(str(data.get("code", "")))
            return (200, {"key": key, "name": server.name}) if key else (403, {})
        if digest(self.path[1:]) not in server.paired:
            return 403, {}
        server.seen = time.monotonic()
        answer = {"name": server.name, "app": server.app}
        if data == {"hello": 1}:
            answer |= server.feed.more()
        else:
            server.feed.accept(data)
        return 200, server.feed.state() | answer


class PhoneServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, feed, port=PORT):
        """feed: the live.Server that hands the data to Blender."""
        self.feed = feed
        self.code = f"{secrets.randbelow(10 ** 6):06}"
        self.name = socket.gethostname()
        self.addresses = iphone.own_addresses()
        self.app = json.loads(APK.with_suffix(".json").read_text("utf-8"))  # its version: the app offers to update itself
        self.misses = []  # times of wrong codes
        self.lock = threading.Lock()
        self.seen = float("-inf")
        try:
            self.paired = set(json.loads(PAIRED.read_text("utf-8")))
        except (OSError, ValueError, TypeError):
            self.paired = set()
        super().__init__((iphone.HOST, port), PhoneHandler)
        # The app broadcasts a question; the answer tells it where to connect.
        self.finder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.finder.bind((iphone.HOST, port))
        except OSError:
            self.finder.close()
            self.finder = None  # the address can still be typed in
        threading.Thread(target=self.serve_forever, daemon=True).start()
        if self.finder:
            threading.Thread(target=self.answer, daemon=True).start()

    @property
    def link(self):
        """Text of the QR code: the app connects with it, any other scanner opens the page to get the app."""
        first, *others = self.addresses[:4]
        return f"http://{first}:{self.server_port}/#{','.join([self.code, *others])}"

    @property
    def connected(self):
        return time.monotonic() - self.seen < 5

    def pair(self, code):
        """A key for a phone that knows the code. Five wrong codes a minute at most, so it cannot be guessed."""
        with self.lock:
            now = time.monotonic()
            self.misses = [t for t in self.misses if now - t < 60]
            if len(self.misses) >= 5:
                return None
            if not secrets.compare_digest(code.encode(), self.code.encode()):
                self.misses.append(now)
                return None
            key = secrets.token_urlsafe(24)
            self.paired.add(digest(key))
            try:
                PAIRED.parent.mkdir(exist_ok=True)
                PAIRED.write_text(json.dumps(sorted(self.paired)), "utf-8")
            except OSError:
                pass  # works until Blender closes, then the code is asked again
            return key

    def answer(self):
        reply = json.dumps({"face_live": 1, "name": self.name, "port": self.server_port}).encode()
        while True:
            try:
                data, sender = self.finder.recvfrom(64)
                if data == b"FACE_LIVE?":
                    self.finder.sendto(reply, sender)
            except ConnectionResetError:
                continue  # Windows reports a phone that left
            except OSError:
                return  # closed

    def close(self):
        self.shutdown()
        self.server_close()
        if self.finder:
            self.finder.close()

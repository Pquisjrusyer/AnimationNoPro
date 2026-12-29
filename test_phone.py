"""The way from the Android app to Blender: QR code, pairing, frames, and what strangers on the network can do.
Run: blender -b --factory-startup --python-exit-code 1 --python test_phone.py"""
import hashlib
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import face_live
from face_live import State, iphone, phone, qr

face_live.register()
iphone.HOST = "127.0.0.1"  # no firewall question while testing
props = bpy.context.scene.face_live
from testface import face

props.face = face
props.port = 19100 + bpy.app.version[0] * 10 + bpy.app.version[1]
props.smoothing = 0
face.shape_key_add(name="Basis")
for name in ("jawOpen", "tongueOut"):
    face.shape_key_add(name=name).value = 0
blocks = face.data.shape_keys.key_blocks

# This picture was read back by a separate QR reader (jsQR 1.4.0).
rows = qr.qr("http://192.168.1.184:8766/#482913,192.168.188.2,192.168.56.1,192.168.137.1")
assert hashlib.sha256(repr(rows).encode()).hexdigest() == "19704cd33649736b1ad8ee2c1d1e361285b3da9f20264021ec8aa9f90d440a4e"
side, pixels = qr.pixels(rows)
assert side == 360 and len(pixels) == side * side * 4
try:
    qr.qr("x" * 107)
    raise SystemExit("accepted a long text")
except ValueError:
    pass
phone.PAIRED = Path(tempfile.mkdtemp()) / "home" / "phones.json"
phone.PhoneServer.__init__.__defaults__ = (props.port + 5,)
assert bpy.ops.face_live.app() == {"FINISHED"}
app = State.app
assert tuple(State.pictures["qr"].image_size) == (360, 360) and f"/#{app.code}" in app.link and app.addresses


def wait(test, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        face_live.tick()
        if test():
            return True
        time.sleep(0.01)


def http(path, data=None):
    body = None if data is None else data if isinstance(data, bytes) else json.dumps(data).encode()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{app.server_port}/{path}", body, timeout=5) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


assert b"face_live.apk" in http("")[1] and b"#Intent;scheme=facelive" in http("")[1]
assert http("face_live.apk")[1][:2] == b"PK"
# The app offers an update when Blender has a higher number than its own: both files must be from the same build.
with zipfile.ZipFile(phone.APK) as apk:
    assert json.loads(apk.read("assets/face_live.json")) == app.app and app.app["code"] >= 5 and app.app["name"]
wrong = "000000" if app.code != "000000" else "111111"
assert http("pair", {"code": wrong})[0] == 403
code, answer = http("pair", {"code": app.code})
key = json.loads(answer)["key"]
assert code == 200 and key not in phone.PAIRED.read_text(), "only a hash is kept"
frame = {"b": {"jawOpen": 0.5, "tongueOut": 0.7}, "m": None}
assert http("nokey", frame)[0] == 403 and not State.server.frames, "strangers cannot send"
# Nothing of the local server is reachable from the network.
assert http(f"{State.server.token}/", frame)[0] == http(f"{State.server.token}/config")[0] - 1 == 403
State.server.control = "secret"
assert http("secret/call", {"tool": "status", "args": {}})[0] == 403
State.server.control = None
face_live.tick()
code, answer = http(key, frame)
assert code == 200 and json.loads(answer) | {"message": ""} == {
    "rec": False, "play": False, "take": "", "fps": 24.0, "face": face.name, "message": "", "name": app.name, "app": app.app}
assert wait(lambda: abs(blocks["tongueOut"].value - 0.7) < 1e-5) and app.connected
for bad in (b"{", b"[]", {"b": 1}, frame | {"clock": "x"}, b'{"b": {}, "clock": NaN}'):
    assert http(key, bad)[0] == 400, bad
# Times come from the phone: uneven delivery does not shake a take.
State.server.frames.clear()
for i, delay in enumerate((0.0, 0.05, 0.0, 0.03)):
    time.sleep(0.02 + delay)
    State.server.push({}, None, None, 5000 + i / 30)
times = [f[0] for f in State.server.frames]
assert np.allclose(np.diff(times)[1:], 1 / 30, atol=0.03) and State.server.frames.clear() is None
assert http(key, {"cmd": "record"})[0] == 200 and wait(lambda: State.take is not None)
assert http(key, frame | {"clock": 6000.0})[0] == 200 and wait(lambda: State.take)
assert json.loads(http(key, {"hello": 1})[1])["rec"] is True
http(key, {"cmd": "record"})
assert wait(lambda: State.take is None and State.playing) and face_live.tick() and json.loads(http(key, {"hello": 1})[1])["take"]
assert http(key, {"cmd": "play"})[0] == 200 and wait(lambda: not State.playing)

# The Model page: only the tools made for it, and it learns how they ended.
def ask(tool, number, **args):
    assert http(key, {"tool": tool, "args": args, "id": number})[0] == 200
    if number == 1:
        assert json.loads(http(key, {"hello": 1})[1])["work"] == {"id": 1, "done": False, "error": ""}
    assert wait(lambda: State.server.work[1][2].is_set(), 60) and face_live.tick()
    answer = json.loads(http(key, {"hello": 1})[1])
    assert answer["work"]["id"] == number and answer["work"]["done"]
    return answer


for bad in ({"tool": "setup", "args": {}, "id": 1}, {"tool": "rig", "args": 1, "id": 1}, {"tool": "rig", "args": {}}):
    assert http(key, bad)[0] == 400 and not State.server.calls, bad
for obj in bpy.context.view_layer.objects:
    obj.select_set(False)
answer = ask("rig", 1, action="use")
assert answer["work"]["error"].startswith("Select the meshes") and answer["picked"] == [] and answer["controls"] is None and not answer["turn"]
assert "action must be" in ask("rig", 2, action="delete")["work"]["error"] and "No take named" in ask("play_take", 3, take="x")["work"]["error"]
answer = ask("sample", 4, character="man")
assert not answer["work"]["error"] and answer["face"] == "Sample Man" and answer["rig"] and len(answer["takes"]) == 1
name = answer["takes"][0][0]
assert ask("play_take", 5, take=name)["play"] and State.playing
face_live.play(bpy.context.scene, False)
props.face = face
# The app finds Blender by asking the network.
sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sender.settimeout(3)
sender.sendto(b"FACE_LIVE?", ("127.0.0.1", app.server_port))
assert json.loads(sender.recv(500)) == {"face_live": 1, "name": app.name, "port": app.server_port}
# Guessing is slowed down to five codes a minute; a paired phone is not affected.
assert [http("pair", {"code": wrong})[0] for _ in range(5)] == [403] * 5
assert http("pair", {"code": app.code})[0] == 403 and http(key, {"hello": 1})[0] == 200
bpy.ops.face_live.live()
assert State.app is None and State.pictures is None
assert bpy.ops.face_live.app() == {"FINISHED"}
app = State.app
assert http(key, {"hello": 1})[0] == 200, "a paired phone stays paired"
# A phone that has a newer app than this add-on still connects over USB; any other problem is shown.
asked, answer = [], "Failure [INSTALL_FAILED_VERSION_DOWNGRADE]"
def adb(command, **_):
    asked.append(command[1])
    return subprocess.CompletedProcess(command, command[1] == "install", "", answer)


real, subprocess.run = subprocess.run, adb
props.adb = sys.executable
assert bpy.ops.face_live.android() == {"FINISHED"} and asked == ["reverse", "install", "shell"]
answer = "no devices"
try:
    bpy.ops.face_live.android()
    raise SystemExit("hid a failed install")
except RuntimeError as error:
    assert "no devices" in str(error)
subprocess.run = real
bpy.ops.face_live.live()
face_live.unregister()
print("FACE_LIVE_PHONE_OK")

"""Run: blender -b --factory-startup --python-exit-code 1 --python test_face_live.py"""
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
import face_live
from face_live import State, shapes

face_live.register()
scene = bpy.context.scene
props = scene.face_live
from testface import eye, face, mesh, points, surface, verts
# Click every landmark through the operator's own ray code, as a front view would.
click = SimpleNamespace(
    face=face, step=0, center=0.0, tree=BVHTree.FromObject(face, bpy.context.evaluated_depsgraph_get())
)
place = face_live.FACELIVE_OT_landmarks.place
for n, _, is_side in face_live.STEPS:
    x, z = points[n + "_Left" if is_side else n]
    if n == "corner":
        assert "RIGHT" in place(click, bpy.context, Vector((-2 * x, -9, 2 * z)), Vector((0, 1, 0)))
    assert place(click, bpy.context, Vector((2 * x, -9, 2 * z)), Vector((0, 1, 0))) == "", n
bpy.context.view_layer.update()
placed = face_live.landmark_empties(face)
assert set(placed) == set(shapes.LANDMARKS)
for n, (x, z) in points.items():
    assert (placed[n].matrix_world.translation - 2 * surface(x, z)).length < 0.02, n

# --- shape keys
props.face, props.eye_left = face, eye
assert bpy.ops.face_live.generate() == {"FINISHED"}
keys = shapes.key_map(face)
assert set(keys) == set(shapes.ARKIT) and len(keys) == 52
assert not any(k.value for k in [*keys.values(), *shapes.key_map(eye).values()]), "the face looks unchanged at first"
basis = mesh.shape_keys.reference_key.data


def delta(name, x, z):
    i = min(range(len(verts)), key=lambda k: (verts[k] - surface(x, z)).length)
    return keys[name].data[i].co - basis[i].co


assert delta("jawOpen", 0, -0.525).z < -0.05, "lower lip opens"
assert delta("jawOpen", 0, -0.475).length < 0.01, "upper lip stays"
up, low = delta("eyeBlinkLeft", 0.4, 0.375), delta("eyeBlinkLeft", 0.4, 0.225)
assert -0.17 < up.z < -0.13 and low.length < 0.01, ("lid closes the gap", up, low)
assert delta("eyeBlinkLeft", -0.4, 0.375).length == 0
smile_l, smile_r = delta("mouthSmileLeft", 0.36, -0.5), delta("mouthSmileRight", -0.36, -0.5)
assert smile_l.x > 0 and smile_l.z > 0 and abs(smile_l.x + smile_r.x) < 1e-3
empty = [n for n in shapes.ARKIT if all((k.co - b.co).length < 1e-6 for k, b in zip(keys[n].data, basis))]
assert set(empty) == {"tongueOut"} | {f"eyeLook{d}{s}" for d in ("In", "Out") for s in shapes.SIDES}, empty
assert set(shapes.key_map(eye)) == {"eyeLook" + d + "Left" for d in ("Up", "Down", "In", "Out")}

# Hand-sculpted keys survive a second run unless overwriting is on.
keys["jawOpen"].data[0].co.x += 9
marked = keys["jawOpen"].data[0].co.x
bpy.ops.face_live.generate()
assert keys["jawOpen"].data[0].co.x == marked
props.overwrite = True
bpy.ops.face_live.generate()
assert keys["jawOpen"].data[0].co.x != marked
assert shapes.normalize("eyeBlink_L") == shapes.normalize("EyeBlinkLeft")

# --- expression editor
def begin(name):
    props.expression = name
    assert bpy.ops.face_live.edit() == {"FINISHED"}
    return face_live.edit_handles(face)


def drag(handle, offset):
    handle.matrix_basis.translation += Vector(offset)
    bpy.context.view_layer.update()
    face_live.edit_tick()


def snapshot():
    return {n: face_live.key_coords(k) for n, k in keys.items()}


before = snapshot()
face.active_shape_key_index = 0
handles = begin("mouthSmileLeft")
assert face.show_only_shape_key and face.active_shape_key.name == "mouthSmileLeft"
assert not bpy.ops.face_live.live.poll() and not bpy.ops.face_live.generate.poll()
was = delta("mouthSmileLeft", 0.36, -0.5)
was_right = delta("mouthSmileRight", -0.36, -0.5)
drag(handles["corner_Left"], (0.2, 0, 0.1))  # world units; the object is scaled by 2
assert (delta("mouthSmileLeft", 0.36, -0.5) - was - Vector((0.1, 0, 0.05))).length < 1e-4, "skin follows the handle"
i = face_live.shapes.nearest_vertices(shapes.basis_world(face), {n: e.matrix_world.translation for n, e in placed.items()},
                                       np.zeros(len(face.data.vertices)))
moved_now = face_live.key_coords(keys["mouthSmileLeft"]) - before["mouthSmileLeft"]
for n in ("lip_up", "cheek_Left", "corner_Right"):
    assert abs(moved_now[i[n]]).max() < 1e-4, ("untouched handle pins", n)
assert bpy.ops.face_live.edit_end(save=True) == {"FINISHED"}
assert (delta("mouthSmileRight", -0.36, -0.5) - was_right - Vector((-0.1, 0, 0.05))).length < 1e-4, "mirrored key"
after = snapshot()
assert {n for n in keys if abs(after[n] - before[n]).max() > 1e-6} == {"mouthSmileLeft", "mouthSmileRight"}
assert not face_live.edit_handles(face) and not face.show_only_shape_key and face.active_shape_key_index == 0

# Two-sided expression: only left handles, right side follows live. Cancel restores everything.
handles = begin("mouthPucker")
assert not any(n.endswith("_Right") for n in handles)
drag(handles["corner_Left"], (0.2, 0, 0))
change = face_live.key_coords(keys["mouthPucker"]) - after["mouthPucker"]
assert abs(change[i["corner_Left"]][0] - 0.1) < 1e-4 and abs(change[i["corner_Right"]][0] + 0.1) < 1e-4
bpy.ops.face_live.edit_end(save=False)
assert all(abs(v - after[n]).max() < 1e-7 for n, v in snapshot().items())

# Mirror off, then a handle disappears (as undo does): the edit ends instead of failing.
props.edit_mirror = False
handles = begin("mouthPucker")
assert len(handles) == len(shapes.LANDMARKS) - 2
bpy.data.objects.remove(handles["chin"])
assert face_live.edit_tick() is None and State.edit is None
assert not face.show_only_shape_key, "an interrupted edit gives the normal view back"
begin("jawOpen")
bpy.ops.face_live.edit_end(save=False)
props.edit_mirror = True
assert all(abs(v - after[n]).max() < 1e-7 for n, v in snapshot().items())

# --- live
props.port = 18700 + bpy.app.version[0] * 10 + bpy.app.version[1]  # versions can be tested in parallel
props.smoothing = 0
props.head = eye
eye.rotation_euler = (0, 0, 0.5)
bpy.ops.face_live.live()
url = State.server.url.replace("localhost", "127.0.0.1")  # Windows tries IPv6 first, which takes 2 seconds


def post(data, to=url):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(to, body), timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as error:
        return error.code


assert b"tracker.js" in urllib.request.urlopen(url, timeout=5).read()
assert b"FaceLandmarker" in urllib.request.urlopen(url + "tracker.js", timeout=5).read()
lessons = urllib.request.urlopen(url + "lessons.js", timeout=5).read().decode()
assert b"class Fit" in urllib.request.urlopen(url + "fit.js", timeout=5).read()
assert b"class Reader" in urllib.request.urlopen(url + "reader.js", timeout=5).read()
reader = json.loads(urllib.request.urlopen(url + "reader.bin", timeout=5).read().split(b"\n", 1)[0])
assert set(reader["outputs"]) <= set(shapes.ARKIT) and "jawOpen" in reader["outputs"], reader
assert urllib.request.urlopen(url + "lessons.webp", timeout=5).read()[8:12] == b"WEBP"
taught = {n for n in shapes.ARKIT if f'"{n}"' in lessons} | {n for n in shapes.ARKIT for s in ("Left", "Right") if n.endswith(s) and f'"{n[:-len(s)]}"' in lessons}
assert taught >= {"cheekPuff", "noseSneerLeft", "tongueOut", "jawForward", "browInnerUp"}, taught  # the names Blender knows
assert post({"b": {}}, f"http://127.0.0.1:{props.port}/wrong/") == 404
for bad in (b"nope", b"[]", b'{"b":{"jawOpen":NaN}}', b'{"b":{"jawOpen":null}}', b'{"b":{},"m":[1]}'):
    assert post(bad) == 400, bad

c, s = math.cos(0.3), math.sin(0.3)
yaw = [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]  # turn about the camera's up axis
identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
post({"b": {"jawOpen": 0.2}, "m": identity})
face_live.tick()
assert abs(keys["jawOpen"].value - 0.2) < 1e-5
post({"cmd": "neutral"})
face_live.tick()
post({"b": {"jawOpen": 0.2}, "m": identity})
face_live.tick()
assert keys["jawOpen"].value < 1e-5, "neutral pose is subtracted"

scene.frame_set(10)
post({"cmd": "record"})
face_live.tick()
for value in (0.2, 0.6, 1.0):
    post({"b": {"jawOpen": value, "eyeBlinkLeft": value}, "m": yaw})
    face_live.tick()
assert abs(eye.rotation_euler.z - 0.8) < 1e-4, eye.rotation_euler
post({"cmd": "record"})
face_live.tick()
action = mesh.shape_keys.animation_data.action
bag = action.layers[0].strips[0].channelbag(mesh.shape_keys.animation_data.action_slot)
curve = bag.fcurves.find('key_blocks["jawOpen"].value')
assert len(curve.keyframe_points) == 3 and curve.keyframe_points[0].co.x == 10
assert abs(curve.keyframe_points[2].co.y - 1) < 1e-5
assert eye.animation_data.action, "head rotation is baked"

assert State.playing
post({"cmd": "play"})
face_live.tick()
assert not State.playing and scene.frame_current == 10, "back to the live face"
props.mirror = True
post({"b": {"eyeBlinkLeft": 1.0}})
face_live.tick()
assert keys["eyeBlinkRight"].value == 1
props.mirror = False
bpy.ops.face_live.live()
assert State.server is None and keys["eyeBlinkRight"].value == 0
assert abs(eye.rotation_euler.z - 0.5) < 1e-4, "head returns to rest"

# --- CSV, as a new take that leaves the old one alone
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "take.csv"
    path.write_text(
        "Timecode,BlendshapeCount,EyeBlinkLeft,JawOpen\n00:00:01:59.0,61,0,0.5\n00:00:02:29.0,61,1,0.25\n", "utf-8"
    )
    scene.frame_set(1)
    assert bpy.ops.face_live.csv(filepath=str(path)) == {"FINISHED"}
new = mesh.shape_keys.animation_data.action
assert new != action and action.use_fake_user and len(curve.keyframe_points) == 3
bag = new.layers[0].strips[0].channelbag(mesh.shape_keys.animation_data.action_slot)
frames = [k.co.x for k in bag.fcurves.find('key_blocks["jawOpen"].value').keyframe_points]
assert frames[0] == 1 and abs(frames[1] - 13) < 1e-3, frames  # 30/60 s at 24 fps

# --- processed video, custom channels, retarget to a second character
other = bpy.data.objects.new("Other", bpy.data.meshes.new("Other"))
other.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
scene.collection.objects.link(other)
for n in ("Basis", "Blink", "MouthOpen"):
    other.shape_key_add(name=n)
props.face, props.eye_left, props.head = other, None, None
assert bpy.ops.face_live.channels() == {"FINISHED"} and len(props.channels) == 52
for n, target, gain in (("eyeBlinkLeft", "Blink", 1), ("eyeBlinkRight", "Blink", 1), ("jawOpen", "MouthOpen", 0.5)):
    props.channels[n].target, props.channels[n].gain = target, gain
bpy.ops.face_live.live()
url = State.server.url.replace("localhost", "127.0.0.1")
face_live.tick()
assert json.loads(urllib.request.urlopen(url + "config", timeout=5).read()) == {"fps": 24.0, "job": None}
frame = lambda t, jaw, blink: {"t": t, "b": {"jawOpen": jaw, "eyeBlinkLeft": 0.1, "eyeBlinkRight": blink}, "m": identity}
assert post({"take": [frame(9, 1, 1)], "first": True, "done": False}, url) == 200  # abandoned upload
assert post({"take": [frame(0, 0, 0)], "first": True, "done": False}, url) == 200
assert post({"take": [{"b": {}}], "done": True}, url) == 400
assert post({"take": [frame(0.5, 0.8, 0.9), frame(1, 0, 0)], "first": False, "done": True}, url) == 200
face_live.tick()


def curve_of(name):
    anim = props.face.data.shape_keys.animation_data
    found = anim.action.layers[0].strips[0].channelbag(anim.action_slot).fcurves.find(f'key_blocks["{name}"].value')
    return [tuple(round(v, 3) for v in k.co) for k in found.keyframe_points]


assert curve_of("MouthOpen") == [(1, 0), (13, 0.4), (25, 0)], curve_of("MouthOpen")
assert curve_of("Blink") == [(1, 0.1), (13, 0.9), (25, 0.1)], curve_of("Blink")
bpy.ops.face_live.live()

# The stored take goes on the first face too. Smoothing keeps the peak where it was.
props.face = face
props.channels.clear()
props.smoothing = 0.5
assert bpy.ops.face_live.retarget() == {"FINISHED"}
peak = max(curve_of("jawOpen"), key=lambda k: k[1])
assert peak[0] == 13 and 0 < peak[1] < 0.8, peak

# --- fewer keyframes, control rig
kept = face_live.reduce_keys(list(range(101)), [abs(i - 50) / 50 for i in range(101)], 0.01)
assert kept == ([0, 50, 100], [1, 0, 1]), kept
from face_live import rig as rig_module
assert set(rig_module.source()) == set(shapes.ARKIT)
values = dict.fromkeys(shapes.ARKIT, 0.0) | {"jawOpen": 0.7, "mouthSmileLeft": 0.4, "eyeBlinkRight": 1.0}
back = rig_module.to_values(rig_module.to_controls(values))
assert all(abs(back[n] - v) < 1e-6 for n, v in values.items())

props.smoothing = 0
bpy.ops.face_live.retarget()
original = dict(curve_of("jawOpen"))
assert bpy.ops.face_live.rig() == {"FINISHED"}
panel = props.rig
for f in (1, 7, 13, 25):
    scene.frame_set(f)
    want = float(np.interp(f, [1, 13, 25], [0, 0.8, 0]))
    assert abs(keys["jawOpen"].value - want) < 0.01, (f, keys["jawOpen"].value, want)
assert abs(panel.pose.bones["jaw"].location.y) < 1e-6
# Hand animation: dragging a control moves the face.
panel.animation_data.action = None
panel.pose.bones["corner_Left"].location = (0, 0.5, 0)
bpy.context.view_layer.update()
assert abs(keys["mouthSmileLeft"].value - 0.5) < 1e-5 and keys["mouthFrownLeft"].value == 0
scene.frame_set(1)
assert bpy.ops.face_live.retarget() == {"FINISHED"}  # mocap lands on the rig while it exists
scene.frame_set(13)
assert abs(keys["jawOpen"].value - 0.8) < 1e-3
bpy.context.view_layer.objects.active = face
assert bpy.ops.face_live.rig_bake() == {"FINISHED"} and props.rig is None
assert not mesh.shape_keys.animation_data.drivers
baked = dict(curve_of("jawOpen"))
assert abs(baked[13] - 0.8) < 1e-3 and len(baked) == 25

# --- Claude: the real MCP script talks to this Blender
from face_live import mcp_server, remote
assert {t["name"] for t in mcp_server.TOOLS} == set(remote.TOOLS)
sandbox = Path(tempfile.mkdtemp())
mcp_server.CONTROL = sandbox / ".face_live" / "control.json"  # never the user's real file
env = {**os.environ, "USERPROFILE": str(sandbox), "HOME": str(sandbox)}
props.reduce = 0
bpy.ops.face_live.live()
assert post({"tool": "status"}, url + "call") == 404, "the page token gives no control"
assert bpy.ops.face_live.claude() == {"FINISHED"}
mcp = subprocess.Popen([face_live.blender_python(), mcp_server.__file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       env=env, text=True, encoding="utf-8")


def ask(method, **params):
    answer = []
    mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
    mcp.stdin.flush()
    reader = threading.Thread(target=lambda: answer.append(json.loads(mcp.stdout.readline())), daemon=True)
    reader.start()
    end = time.time() + 40
    while reader.is_alive() and time.time() < end:
        face_live.tick()
        time.sleep(0.01)
    return answer[0]["result"]


def use(tool, **args):
    result = ask("tools/call", name=tool, arguments=args)
    assert not result.get("isError"), result
    return json.loads(result["content"][0]["text"]), result["content"][1:]


assert ask("initialize", protocolVersion="2025-06-18")["serverInfo"]["name"] == "animationnopro"
assert len(ask("tools/list")["tools"]) == len(remote.TOOLS)
for bad in (("nope", {}), ("setup", {"face": "Missing"}), ("process_video", {"path": __file__}), ("place_landmarks", {})):
    assert ask("tools/call", name=bad[0], arguments=bad[1])["isError"], bad
info, _ = use("setup", face="Face", eye_left=eye.name, smoothing=0)
assert info["model"]["face"] == "Face" and info["arkit_keys_found"] == 52 and not info["landmarks_missing"]

# Landmarks from picture pixels: take them away, then put them back the way Claude would.
info, images = use("capture")
assert images[0]["mimeType"] == "image/png" and len(images[0]["data"]) > 5000
pixels, frame_box = info["landmark_pixels"], info["frame"]
truth = {n: e.matrix_world.translation.copy() for n, e in face_live.landmark_empties(face).items()}
for e in face_live.landmark_empties(face).values():
    bpy.data.objects.remove(e)
wanted = {n: pixels[n if n in pixels else n + "_Left"] for n, _, _ in face_live.STEPS}
info, _ = use("place_landmarks", points=wanted, frame=frame_box)
assert not info["missing"]
for n, e in face_live.landmark_empties(face).items():
    assert (e.matrix_world.translation - truth[n]).length < 0.03, n
zoomed, _ = use("capture", crop=[300, 300, 500, 500], frame=frame_box, expression="jawOpen")
assert abs(zoomed["frame"][3] - frame_box[3] * 200 / 768) < 1e-3 and not face.show_only_shape_key

before = snapshot()
use("adjust_expression", expression="mouthSmileLeft", moves={"corner_Left": [0.1, 0, 0]})
after = snapshot()
assert {n for n in keys if abs(after[n] - before[n]).max() > 1e-6} == {"mouthSmileLeft", "mouthSmileRight"}
use("set_channels", channels={"jawOpen": {"gain": 0.5}})
use("retarget", start_frame=1)
assert abs(dict(curve_of("jawOpen"))[13] - 0.4) < 1e-3
info, _ = use("take_summary")
assert info["frames"] == 3 and info["channels"]["jawOpen"]["max"] == 0.8
use("control_rig", action="create")
use("control_rig", action="bake_and_remove")
assert abs(dict(curve_of("jawOpen"))[13] - 0.4) < 1e-3
mcp.stdin.close()
mcp.wait(10)
bpy.ops.face_live.live()
assert not mcp_server.CONTROL.exists(), "turning Live off ends Claude's access"

# Picture for a visual check, when a path is given after "--".
if "--" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
face_live.unregister()
print("FACE_LIVE_TEST_OK")

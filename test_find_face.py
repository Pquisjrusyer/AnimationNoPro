"""Find Landmarks, then eyes and jaw of the user's own model: a sample character without its bones and expressions.
The capture page is played by this script, which knows where the points are.
Run: blender -b --factory-startup --python-exit-code 1 --python test_find_face.py"""
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import face_live
from face_live import State, find_face, remote, shapes
from face_live.autorig import build

# Where the detector sees them on the sample man, in mm: across, up
SEEN = {
    "brow_in_Left": (12, 1617), "brow_in_Right": (-12, 1617), "brow_out_Left": (52, 1617), "brow_out_Right": (-53, 1617),
    "cheek_Left": (43, 1588), "cheek_Right": (-44, 1589), "chin": (3, 1505), "corner_Left": (22, 1537), "corner_Right": (-24, 1537),
    "eye_in_Left": (18, 1606), "eye_in_Right": (-19, 1606), "eye_out_Left": (42, 1609), "eye_out_Right": (-42, 1609),
    "lid_low_Left": (30, 1606), "lid_low_Right": (-30, 1606), "lid_up_Left": (32, 1614), "lid_up_Right": (-33, 1614),
    "lip_low": (0, 1534), "lip_low_side_Left": (11, 1535), "lip_low_side_Right": (-12, 1535), "lip_up": (0, 1540),
    "lip_up_side_Left": (11, 1540), "lip_up_side_Right": (-11, 1540), "nostril_Left": (17, 1568), "nostril_Right": (-18, 1568),
}
JAW = Vector((0.0715, -0.065, 1.585))

face_live.register()
context, scene = bpy.context, bpy.context.scene
p = scene.face_live
p.port = 19900 + bpy.app.version[0] * 10 + bpy.app.version[1]
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)

# --- the user's own model: skin, teeth, lashes and brows in one object, both eyes in another, then hair and clothes ---
sample = face_live.add_sample(scene, "man")
own = bpy.data.objects.new("Own", sample.data.copy())
scene.collection.objects.link(own)
own.shape_key_clear()
own.vertex_groups.clear()
own.matrix_world = sample.matrix_world
model = [own]
for obj in [o for o in sample.users_collection[0].objects if o.type == "MESH" and o != sample]:
    model.append(bpy.data.objects.new("Own " + obj.name, obj.data.copy()))
    scene.collection.objects.link(model[-1])
    model[-1].vertex_groups.clear()
    model[-1].matrix_world = obj.matrix_world
for obj in list(sample.users_collection[0].objects):
    bpy.data.objects.remove(obj)
names = [m.name.split()[-1] for m in own.data.materials]
build.select(context, own, [own])
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="DESELECT")
own.active_material_index = names.index("Eyes")
bpy.ops.object.material_slot_select()
bpy.ops.mesh.separate(type="SELECTED")
bpy.ops.object.mode_set(mode="OBJECT")
eyes = next(o for o in scene.objects if o not in model)
eyes.name = "Eyeballs"
build.select(context, own, model)
assert bpy.ops.autorig.use() == {"FINISHED"} and p.face == own and p.head.get("autorig") == "HUMAN"
skeleton = p.head

# --- the page ---
assert bpy.ops.face_live.live() == {"FINISHED"}
url = State.server.url.replace("localhost", "127.0.0.1")  # Windows tries IPv6 first, which takes 2 seconds


def get(path=""):
    with urllib.request.urlopen(url + path, timeout=5) as answer:
        return answer.read()


def post(data):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(data).encode()), timeout=5) as answer:
            return answer.status
    except urllib.error.HTTPError as error:
        return error.code


def on_picture(place, frame, view):
    right, look = remote.VIEWS[view]
    offset = place - Vector(frame[:3])
    return offset.dot(right) / frame[3] + 0.5, 0.5 - offset.z / frame[3]


def answer(frame, view):
    """The 478 points of the detector on one picture, flat."""
    points = np.array([on_picture(Vector((0, -0.15, 1.57)), frame, view)] * find_face.COUNT)
    for name, (x, z) in SEEN.items():
        side = name.rpartition("_")[2]
        index = find_face.SIDE[name.removesuffix("_" + side)][side == "Right"] if side in shapes.SIDES else find_face.CENTER[name]
        points[index] = on_picture(Vector((x / 1000, -0.15, z / 1000)), frame, view)
    points[10] = on_picture(Vector((0, -0.15, 1.68)), frame, view)  # forehead, for the size
    if view == "front_left":
        points[list(find_face.JAW)] = on_picture(JAW, frame, view)
    return points.ravel().tolist()


def page(reply):
    """One look of the page at the pictures Blender offers. reply: (frame, number) -> points or None"""
    job = json.loads(get("config"))["job"]
    assert json.loads(get("config?another"))["job"] is None, "a second page must not do the same job"
    assert post({"state": "error", "message": "late", "job": "older"}) == 200 and State.server.progress[1] != "late"
    for i in range(job["pictures"]):
        assert get(f"picture/{job['id']}/{i}")[:4] == b"\x89PNG"
    code = post({"faces": [reply(frame, i) for i, frame in enumerate(State.search[1])]})
    face_live.tick()
    return code


get("config")  # seen by Blender: no browser is opened
smooth = [poly.use_smooth for poly in own.data.polygons]
assert bpy.ops.face_live.find() == {"FINISHED"} and len(State.search[1]) == 4
for bad in ([None], "no", [[1, 2]] * 4, [[float("nan")] * 956] * 4, [["x"] * 956] * 4, [[9] * 956] * 4):
    assert post({"faces": bad}) == 400, bad
face_live.tick()
assert State.search and not face_live.landmark_empties(own), "bad answers change nothing"
code = page(lambda frame, i: None)
assert code == 200 and State.server.progress[0] == "error" and "No face" in State.server.progress[1], (code, State.server.progress)

assert bpy.ops.face_live.find() == {"FINISHED"}
page(lambda frame, i: answer(frame, "front") if i > 1 else None)  # only seen in the pictures of the head
assert len(State.search[1]) == 2, State.server.progress
page(lambda frame, i: answer(frame, ("front", "front_left")[i]))
assert State.server.progress[0] == "done" and State.search is None, State.server.progress
assert json.loads(get("config"))["job"] is None, "a page that is opened again does not repeat the job"
context.view_layer.update()
marks = {n: e.matrix_world.translation.copy() for n, e in face_live.landmark_empties(own).items()}
for name, (x, z) in SEEN.items():
    if name != "chin":
        assert abs(marks[name].x * 1000 - x) < 1 and abs(marks[name].z * 1000 - z) < 1, (name, marks[name])
assert abs(marks["chin"].x) < 1e-3, "the chin is below the middle of the lips"
assert abs(marks["lid_up_Left"].y + 0.144) < 0.004, "on the skin, not on the lashes"
assert all((marks["jaw_" + s] - Vector((JAW.x * x, JAW.y, JAW.z))).length < 0.004 for s, x in (("Left", 1), ("Right", -1)))
assert [poly.use_smooth for poly in own.data.polygons] == smooth and skeleton.data.pose_position == "POSE"
assert p.eye_left == p.eye_right == eyes and not p.teeth, "eyes in one object are found, the teeth are part of the face"

# --- expressions ---
assert bpy.ops.face_live.generate() == {"FINISHED"}
rest = np.array([v.co for v in own.data.vertices])
part = np.full(len(rest), -1)
names = [m.name.split()[-1] if m else "" for m in own.data.materials]
for poly in own.data.polygons:
    part[list(poly.vertices)] = poly.material_index


def moved(obj, key):
    keys = obj.data.shape_keys.key_blocks
    return face_live.key_coords(keys[key]) - face_live.key_coords(keys[0])


teeth = np.flatnonzero(part == names.index("Teeth"))
drop = moved(own, "jawOpen")[teeth, 2]
low = rest[teeth, 2] < 1.532
assert (drop[low] < -0.005).mean() > 0.9 and (abs(drop[rest[teeth, 2] > 1.545]) < 1e-3).all(), "only the lower teeth go down"
eye_x = np.array([v.co.x for v in eyes.data.vertices])
turn = np.linalg.norm(moved(eyes, "eyeLookOutLeft"), axis=1)
assert turn[eye_x < 0].max() < 1e-6 < turn[eye_x > 0].max(), "each eye turns by itself"
blink = moved(own, "eyeBlinkLeft")
lid = shapes.nearest_vertices(shapes.basis_world(own), marks, shapes.islands(rest, shapes.edges_of(own)))["lid_up_Left"]
assert abs(rest[lid, 2] + blink[lid, 2] - marks["lid_low_Left"].z) < 0.0015, "the lid closes"
brow = [i for i in np.flatnonzero(part == names.index("Eyebrows")) if rest[i, 0] > 0] if "Eyebrows" in names else []
assert not len(brow) or np.linalg.norm(blink[brow], axis=1).max() < 0.004, "the brows stay"


# --- bones ---
def weights(obj, name):
    group = obj.vertex_groups[name].index
    return {v.index: g.weight for v in obj.data.vertices for g in v.groups if g.group == group}


def check_bones():
    bones = skeleton.data.bones
    assert all(name in bones and bones[name].parent.name == "head" and bones[name].use_deform for name in build.FACE)
    assert set(weights(eyes, "eye_l")) == {i for i, x in enumerate(eye_x) if x > 0} and set(weights(eyes, "eye_l").values()) == {1.0}
    assert len(weights(own, "jaw")) > 200
    deform = {g.index for g in own.vertex_groups if g.name in bones}
    sums = [sum(g.weight for g in v.groups if g.group in deform) for v in own.data.vertices]
    assert min(sums) > 0.99 and max(sums) < 1.01, (min(sums), max(sums))


def at(obj, i):
    context.view_layer.update()
    return obj.evaluated_get(context.evaluated_depsgraph_get()).data.vertices[i].co.copy()


check_bones()
front = int(np.argmin([v.co.y if v.co.x > 0 else 9 for v in eyes.data.vertices]))
tooth = int(teeth[np.argmin(rest[teeth, 2])])
was = at(eyes, front), at(own, tooth)
skeleton.pose.bones["eye_l"].matrix_basis = Matrix.Rotation(0.4, 4, "Z")
skeleton.pose.bones["jaw"].matrix_basis = Matrix.Rotation(-0.3, 4, "X")
assert (at(eyes, front) - was[0]).length > 0.003 and (at(own, tooth) - was[1]).length > 0.01, "the bones move them"
for name in build.FACE:
    skeleton.pose.bones[name].matrix_basis = Matrix()

# --- with controls, and everything made a second time ---
build.select(context, own, model)
assert bpy.ops.autorig.controls() == {"FINISHED"}
build.follow_controls(skeleton, True)
p.overwrite = True
assert bpy.ops.face_live.generate() == {"FINISHED"} and build.follows_controls(skeleton)
rig = build.controls_of(skeleton)
shown = rig.data.collections["Eyes and Jaw"]
assert {b.name for b in shown.bones} == {f"{build.FOLLOW} {name}" for name in build.FACE} and shown.is_visible
was = at(eyes, front)
rig.pose.bones[build.FOLLOW + " eye_l"].matrix_basis = Matrix.Rotation(0.4, 4, "Z")
assert (at(eyes, front) - was).length > 0.003, "the control turns the eye"
rig.pose.bones[build.FOLLOW + " eye_l"].matrix_basis = Matrix()
build.follow_controls(skeleton, False)
build.select(context, own, [*model, eyes])
assert bpy.ops.autorig.weights() == {"FINISHED"}
check_bones()
print("FACE_LIVE_FIND_OK")
bpy.ops.face_live.live()
face_live.unregister()

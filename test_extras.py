"""Bone faces, custom expressions and iPhone packets.
Run: blender -b --factory-startup --python-exit-code 1 --python test_extras.py"""
import base64
import math
import socket
import struct
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import face_live
from face_live import State, bones, iphone, remote, shapes

face_live.register()
iphone.HOST = "127.0.0.1"  # no firewall question while testing
scene = bpy.context.scene
props = scene.face_live
from testface import eye, face, mesh, points, surface

for n, (x, z) in points.items():
    face_live.place_landmark(bpy.context, face, n, 2 * surface(x, z))
bpy.context.view_layer.update()
props.port = 18900 + bpy.app.version[0] * 10 + bpy.app.version[1]
props.smoothing = 0

# --- a game-style skeleton: centimeters, lying on its back, like an FBX import
bpy.data.objects.remove(bpy.data.objects["Cube"])
armature = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
scene.collection.objects.link(armature)
armature.matrix_world = Matrix.LocRotScale(Vector((0.3, 0, 0)), Matrix.Rotation(math.pi / 2, 3, "X"), Vector((.01,) * 3))
bpy.context.view_layer.update()
to_rig = armature.matrix_world.inverted()
bpy.context.view_layer.objects.active = armature
bpy.ops.object.mode_set(mode="EDIT")
SPOTS = {"jaw": (0, -0.85), "lip.low": (0, -0.55), "lip.up": (0, -0.45), "eye.L": None, "sealed": (0, 1.0)}
for side, x in (("L", 1), ("R", -1)):
    SPOTS |= {f"corner.{side}": (0.38 * x, -0.5), f"brow.{side}": (0.35 * x, 0.55), f"cheek.{side}": (0.5 * x, -0.1),
              f"lid.{side}": (0.4 * x, 0.42)}
edit = armature.data.edit_bones
head = edit.new("head")
head.head, head.tail = to_rig @ Vector((0, 1.5, 0)), to_rig @ Vector((0, 1.5, 1))
for name, spot in SPOTS.items():
    bone = edit.new(name)
    place = eye.matrix_world.translation if spot is None else 2 * surface(*spot)
    # The jaw turns about its hinge; the others sit on the skin.
    bone.head = to_rig @ (Vector((0, 1.0, -0.2)) if name == "jaw" else place)
    bone.tail = to_rig @ (place if name == "jaw" else place + Vector((0, -0.2, 0)))
    bone.parent = edit["jaw"] if name == "lip.low" else head
bpy.ops.object.mode_set(mode="OBJECT")
armature.pose.bones["sealed"].constraints.new("LIMIT_ROTATION")
RADIUS = {"jaw": 0.5, "sealed": 0.1}
co = np.array([v.co for v in mesh.vertices])
weight = {n: np.exp(-((co[:, [0, 2]] - s) ** 2).sum(1) / RADIUS.get(n, 0.16) ** 2) for n, s in SPOTS.items() if s}
# The slit separates the lips.
weight["jaw"] *= co[:, 2] < -0.5
weight["lip.low"] *= co[:, 2] < -0.5
weight["lip.up"] *= co[:, 2] > -0.5
total = sum(weight.values())
weight["head"] = np.maximum(1 - total, 0)
total = np.maximum(total, 1)
for n, w in weight.items():
    group = face.vertex_groups.new(name=n)
    for i in np.flatnonzero(w / total > 1e-3):
        group.add([int(i)], float(w[i] / total[i]), "REPLACE")
face.modifiers.new("Armature", "ARMATURE").object = armature
eye.parent, eye.parent_type, eye.parent_bone = armature, "BONE", "eye.L"
bpy.context.view_layer.update()
eye.matrix_world = Matrix.Translation((0.8, 0.5, 0.6))
bpy.context.view_layer.update()


def skin(obj=face):
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([obj.matrix_world @ v.co for v in evaluated.data.vertices])


rest, eye_rest = skin(), skin(eye)
props.face, props.eye_left, props.head = face, eye, armature
try:
    bpy.ops.face_live.bone_poses()
    raise SystemExit("a head bone is needed")
except RuntimeError as error:
    assert "head bone" in str(error)
props.head_bone = "head"
assert bpy.ops.face_live.bone_poses() == {"FINISHED"}
poses = bones.load(armature)
assert not mesh.shape_keys and len(bpy.data.meshes) == 3, [m.name for m in bpy.data.meshes]
assert {"jawOpen", "mouthSmileLeft", "browInnerUp", "eyeBlinkLeft", "eyeLookUpLeft"} <= set(poses)
assert not any({"sealed", "head"} & set(pose) for pose in poses.values()), "constrained bones and the head stay out"
assert set(poses["eyeLookUpLeft"]) >= {"eye.L"}
assert abs(math.degrees(np.linalg.norm(poses["eyeLookUpLeft"]["eye.L"][3:6])) - 25) < 0.5, "the eye turns by 25 degrees"


def at(points_, x, z):
    return Vector(points_[int(np.argmin(np.linalg.norm(rest - 2 * surface(x, z), axis=1)))]) - 2 * surface(x, z)


def show(**values):
    face_live.apply(props, values)
    return skin()


# The bones must do what the shape keys would do on the same face.
twin = face.copy()
twin.data = mesh.copy()
scene.collection.objects.link(twin)
twin.modifiers.clear()
marks = {n: e.matrix_world.translation.copy() for n, e in face_live.landmark_empties(face).items()}
shapes.generate(twin, marks, {"Left": eye.copy()}, strength=1.0)
errors = {}
for name in ("jawOpen", "mouthSmileLeft", "browInnerUp", "browOuterUpLeft", "mouthPucker"):
    want = (face_live.key_coords(shapes.key_map(twin)[name]) - co) * 2
    got = show(**{name: 1.0}) - rest
    errors[name] = round(float(np.linalg.norm(got - want) / np.linalg.norm(want)), 2)
    assert (got * want).sum() > 0
print("BONE_ERRORS", errors)
assert errors["jawOpen"] < 0.4 and errors["mouthSmileLeft"] < 0.5 and errors["mouthPucker"] < 0.5, errors
assert max(errors.values()) < 0.85, errors  # one small brow bone cannot follow the wide brow shapes
half = show(jawOpen=0.5)
assert at(half, 0, -0.56).z < -0.05 and at(half, 0, -0.44).length < 0.05
assert abs(show() - rest).max() < 1e-5, "no expression: the face is at rest"

# --- poses made by hand, mirrored to the other side
props.expression = "mouthDimpleLeft"
corner = armature.pose.bones["corner.L"]
corner.location = (3, 1, 0)
assert bpy.ops.face_live.pose(action="SAVE") == {"FINISHED"}
saved = bones.load(armature)
assert set(saved["mouthDimpleLeft"]) == {"corner.L"} and set(saved["mouthDimpleRight"]) == {"corner.R"}
assert bpy.ops.face_live.pose(action="REST") == {"FINISHED"} and corner.location.length == 0
left, right = show(mouthDimpleLeft=1.0) - rest, show(mouthDimpleRight=1.0) - rest
i, j = (int(np.argmin(np.linalg.norm(rest - 2 * surface(x, -0.5), axis=1))) for x in (0.4, -0.4))
assert np.linalg.norm(left[i]) > 0.01 and np.allclose(left[i] * (-1, 1, 1), right[j], atol=1e-4), (left[i], right[j])
bpy.ops.face_live.bone_poses()
assert bones.load(armature)["mouthDimpleLeft"] == saved["mouthDimpleLeft"], "hand-made poses survive a second run"
show()

# --- baking on bones, head rotation on the same armature
frames = [(0.0, {"jawOpen": 0.0}, None), (0.5, {"jawOpen": 1.0}, None), (1.0, {"jawOpen": 0.0}, None)]
full = show(jawOpen=1.0)
show()
turn = Matrix.Rotation(0.2, 3, "Z").to_quaternion()
text = face_live.store_take([(t, v, {"head": turn}) for t, v, _ in frames], ({}, {}))
props.take = text
scene.frame_set(1)
assert bpy.ops.face_live.retarget() == {"FINISHED"}
armature.pose.bones["head"].matrix_basis = Matrix()
curve = face_live.find_curve(armature.pose.bones["jaw"], "rotation_quaternion", 1)
assert len(curve.keyframe_points) == 3
assert face_live.find_curve(armature.pose.bones["head"], "rotation_quaternion", 0), "one action holds the head too"
scene.frame_set(13)
armature.pose.bones["head"].matrix_basis = Matrix()
assert abs(skin() - full).max() < 1e-3


# --- Claude's tools on a bone face
def ask(name, /, **args):
    answer = remote.call(name, args)
    assert "result" in answer, answer
    return answer["result"]


def picture(**args):
    """Pixels, because the files also hold the time they were made."""
    file = Path(tempfile.gettempdir()) / f"face_live_test_{props.port}.png"
    file.write_bytes(base64.b64decode(ask("capture", **args)["_image"]))
    image = bpy.data.images.load(str(file))
    out = np.array(image.pixels)
    bpy.data.images.remove(image)
    file.unlink()
    return out


def differ(a, b):
    return (abs(a - b) > 0.02).mean()


action = armature.animation_data.action
still, jaw, pucker, first, last = picture(), picture(expression="jawOpen"), picture(expression="mouthPucker"), picture(frame_number=1), picture(frame_number=13)
print("PICTURES", *(round(float(differ(a, b)), 4) for a, b in ((still, jaw), (still, pucker), (jaw, pucker), (first, last), (still, picture()))))
assert min(differ(still, jaw), differ(still, pucker), differ(jaw, pucker)) > 0.003, "rest and expressions, although the bones are animated"
assert differ(first, last) > 0.003, "a frame shows the animation"
assert differ(still, picture()) == 0
assert armature.animation_data.action == action and armature.animation_data.action_slot
armature.pose.bones["head"].matrix_basis = Matrix()
assert abs(skin() - full).max() < 1e-3, "the capture leaves the animation as it was"
state = ask("status")
assert state["bone_poses"] == len(bones.load(armature)) >= 49 and "jaw" in state["face_bones"] and "head" not in state["face_bones"]
armature.animation_data_clear()
before = show(jawOpen=1.0)
ask("adjust_bone_pose", expression="jawOpen", bones={"jaw": {"turn": [10, 0, 0]}})
after = show(jawOpen=1.0)
chin = int(np.argmin(np.linalg.norm(rest - 2 * surface(0, -0.85), axis=1)))
hinge = np.array((0, 1.0, -0.2))
expected = np.array(Matrix.Rotation(math.radians(10), 3, "X") @ Vector(before[chin] - hinge)) + hinge
assert np.linalg.norm(after[chin] - expected) < 0.03, ("+X turns about the hinge, in world axes", expected, after[chin])
ask("adjust_bone_pose", expression="mouthLeft", bones={"corner.L": {"move": [0.1, 0, 0]}}, mirror=False)
poses = bones.load(armature)
assert ask("adjust_bone_pose", expression="cheekSquintLeft", bones={"cheek.L": {"move": [0, 0, .1]}})["changed"] == ["cheekSquintLeft", "cheekSquintRight"]
show()
bones.save(armature, poses)
for bad in ({"expression": "nope", "bones": {}}, {"expression": "jawOpen", "bones": {"head": {}}},
            {"expression": "jawOpen", "bones": {"jaw": {"move": [9, 0, 0]}}}, {"expression": "jawOpen", "bones": {"jaw": {"turn": [math.nan, 0, 0]}}}):
    assert "error" in remote.call("adjust_bone_pose", bad), bad
show()

# --- custom expressions: a corrective that needs two channels, and one for the hand only
props.head = None
assert bpy.ops.face_live.generate() == {"FINISHED"}
for bad in ("jawOpen", "JawOpen", " ", "Basis"):
    try:
        bpy.ops.face_live.custom_add(name=bad)
        raise SystemExit(f"accepted {bad!r}")
    except RuntimeError:
        pass
assert bpy.ops.face_live.custom_add(name="openSmile", first="jawOpen", second="mouthSmileLeft") == {"FINISHED"}
assert bpy.ops.face_live.custom_add(name="angry") == {"FINISHED"}
assert props.expression == "angry" and props.custom["openSmile"].first == "jawOpen"
blocks = mesh.shape_keys.key_blocks
props.expression = "openSmile"
assert bpy.ops.face_live.edit() == {"FINISHED"}
handle = face_live.edit_handles(face)["corner_Left"]
handle.matrix_basis.translation += Vector((0, 0, 0.2))
bpy.context.view_layer.update()
face_live.edit_tick()
assert bpy.ops.face_live.edit_end(save=True) == {"FINISHED"}
assert abs(face_live.key_coords(blocks["openSmile"]) - co).max() > 0.09, "the editor reshapes custom expressions"
face_live.apply(props, {"jawOpen": 0.5, "mouthSmileLeft": 0.8})
assert abs(blocks["openSmile"].value - 0.4) < 1e-5 and blocks["angry"].value == 0
face_live.apply(props, {"jawOpen": 0.0, "mouthSmileLeft": 0.8})
assert blocks["openSmile"].value == 0
props.take = face_live.store_take([(t, {"jawOpen": v, "mouthSmileLeft": 1.0}, {}) for t, v in ((0, 0), (.5, 1))], ({}, {}))
scene.frame_set(1)
bpy.ops.face_live.retarget()
assert abs(face_live.find_curve(blocks["openSmile"], "value").evaluate(13) - 1) < 1e-5
assert bpy.ops.face_live.rig() == {"FINISHED"}
panel = props.rig
panel.pose.bones["custom_angry"].location.y = 0.6
scene.frame_set(13)
assert abs(blocks["openSmile"].value - 1) < 1e-3 and abs(blocks["angry"].value - 0.6) < 1e-5, "custom sliders"
bpy.context.view_layer.objects.active = face
assert bpy.ops.face_live.rig_bake() == {"FINISHED"}
assert abs(face_live.find_curve(blocks["openSmile"], "value").evaluate(13) - 1) < 1e-3
assert ask("custom_expression", name="sneer", follows="noseSneerLeft", gain=0.5)["custom_expressions"] == ["openSmile", "angry", "sneer"]
assert "error" in remote.call("custom_expression", {"name": "sneer", "follows": "nothing"})
face_live.apply(props, {"noseSneerLeft": 0.8})
assert abs(blocks["sneer"].value - 0.4) < 1e-5 and ask("status")["custom_expressions"]["sneer"]["gain"] == 0.5
assert ask("adjust_expression", expression="sneer", moves={"nostril_Left": [0, 0, .1]})["changed"] == ["sneer"]
assert ask("custom_expression", name="sneer", remove=True)["custom_expressions"] == ["openSmile", "angry"]
props.custom_index = 0
assert bpy.ops.face_live.custom_remove() == {"FINISHED"} and props.custom.keys() == ["angry"]
assert "openSmile" in blocks and props.expression == "jawOpen"
mesh.shape_keys.animation_data_clear()

# --- iPhone packets, in the layouts the two apps document
def live_link(values, count=61, version=6):
    device, subject = b"0A1B2C3D-0000-1111-2222-333344445555", b"iPhone"
    numbers = [values.get(n, 0.0) for n in iphone.LIVE_LINK] + [values.get(n, 0.0) for n in ("yaw", "pitch", "roll")] + [0.0] * 6
    return (struct.pack("!Bi", version, len(device)) + device + struct.pack("!i", len(subject)) + subject
            + struct.pack("!ifiiB", 100, 0.5, 60, 1, count) + struct.pack("!61f", *numbers))


assert len(iphone.LIVE_LINK) == 52 and set(iphone.LIVE_LINK) == set(shapes.ARKIT)
values, matrix, _ = iphone.parse_live_link(live_link({"tongueOut": 0.75, "jawOpen": 0.5, "yaw": 0.3}))
assert abs(values["tongueOut"] - 0.75) < 1e-6 and values["jawOpen"] == 0.5
turned = face_live.head_rotation(matrix) @ Vector((0, -1, 0))
assert turned.x > 0.29, ("yaw turns the face to its left", turned)
nod = face_live.head_rotation(iphone.parse_live_link(live_link({"pitch": 0.3}))[1]) @ Vector((0, -1, 0))
assert nod.z > 0.29, ("positive pitch looks up", nod)
whole = live_link({})
assert iphone.parse_live_link(whole[:60]) is None, "a packet without a face"
for bad in (b"", b"\x06", whole[:-4], live_link({}, version=5), live_link({}, count=60), live_link({"jawOpen": math.nan})):
    try:
        iphone.parse_live_link(bad)
        raise SystemExit(f"accepted {bad[:9]}")
    except ValueError:
        pass
for join in "-&":
    text = "mouthSmile_R{0}32|tongueOut{0}50|trackingStatus{0}1|browInnerUp{0}-3|=head#0,20,0,.1,.2,.3|rightEye#1,2,3|leftEye#1,2,3|"
    values, matrix, _ = iphone.parse_facial_mocap(text.format(join).encode())
    assert values == {"mouthSmileRight": 0.32, "tongueOut": 0.5, "browInnerUp": 0.0}, values
    assert abs(math.degrees(face_live.head_rotation(matrix).angle) - 20) < 1e-3
for bad in (b"", b"hello", b"jawOpen-1|=head#a,b,c|", b"\xff\xfe"):
    try:
        iphone.parse_facial_mocap(bad)
        raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass

# --- over a real socket; other ports, so nothing real on this computer is disturbed
ports = {props.port + 1: iphone.parse_live_link, props.port + 2: iphone.parse_facial_mocap}
real, iphone.Receiver.__init__.__defaults__ = iphone.Receiver.__init__.__defaults__, ("", ports)
assert bpy.ops.face_live.iphone() == {"FINISHED"}
sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def wait(test, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        face_live.tick()
        if test():
            return True
        time.sleep(0.01)


sender.sendto(b"noise", ("127.0.0.1", props.port + 1))
sender.sendto(live_link({"tongueOut": 0.75}), ("127.0.0.1", props.port + 1))
assert wait(lambda: abs(blocks["tongueOut"].value - 0.75) < 1e-5) and "127.0.0.1" in State.message
receiver = State.phone
receiver.receive("10.0.0.9", live_link({"tongueOut": 0.1}), iphone.parse_live_link)
face_live.tick()
assert abs(blocks["tongueOut"].value - 0.75) < 1e-5, "a second phone cannot cut in"
# Every frame is recorded, also when several arrive between two updates.
State.server.commands.append("record")
face_live.tick()
for k in range(5):
    receiver.receive("127.0.0.1", live_link({"jawOpen": k / 10}), iphone.parse_live_link)
face_live.tick()
assert len(State.take) == 5
State.take = None
bpy.ops.face_live.live()
assert State.phone is None and receiver.closed
props.iphone = "not an address"
try:
    bpy.ops.face_live.iphone()
    raise SystemExit("accepted a bad address")
except RuntimeError:
    pass
bpy.ops.face_live.live()
iphone.Receiver.__init__.__defaults__ = real
face_live.unregister()
print("FACE_LIVE_EXTRAS_OK")

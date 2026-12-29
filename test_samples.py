"""Sample characters, body motion, replay, voice and the list of takes.
Run: blender -b --factory-startup --python-exit-code 1 --python test_samples.py"""
import base64
import math
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).parent))
import face_live
from face_live import State, body, live, mcp_server, remote, shapes

face_live.register()
scene = bpy.context.scene
props = scene.face_live
props.port = 19700 + bpy.app.version[0] * 10 + bpy.app.version[1]
props.smoothing = 0
POINTS = [body.SHOULDER, body.ELBOW, body.WRIST, 6, 8, 10, body.HIP]


def points(left, right=None, sure=1.0, hips=1.0):
    """Blender positions of shoulder, elbow, wrist, pinky, index, thumb, hip -> what the phone sends. right: left mirrored."""
    left = [Vector(p) for p in left]
    right = [Vector(p) for p in right] if right else [Vector((-p.x, p.y, p.z)) for p in left]
    out = [0.0] * (body.POINTS * 4)
    for first, a, b in zip(POINTS, left, right):
        for i, p in enumerate((a, b)):
            out[(first + i) * 4:(first + i) * 4 + 4] = p.x, -p.z, p.y, hips if first == body.HIP else sure
    return out


def legs(left, right=None, sure=1.0):
    """Blender positions of knee, ankle, heel, toe -> the points of the legs as the phone sends them. right: left mirrored."""
    left = [Vector(p) for p in left]
    right = [Vector(p) for p in right] if right else [Vector((-p.x, p.y, p.z)) for p in left]
    return [v for pair in zip(left, right) for p in pair for v in (p.x, -p.z, p.y, sure)]


def placed(pose, low, x, away, up=0.0):
    """points() and legs() of somebody with the hips there, counted from the camera -> what the phone sends as "r"."""
    out, hips = [x, -up, away], [(pose[48 + k] + pose[52 + k]) / 2 for k in range(3)]
    for i in (8, 12):  # both ankles
        right, down, back = (low[i + k] - hips[k] + out[k] for k in range(3))
        out += right / back, down / back
    return out


def hand(side, turn=Quaternion(), **curls):
    """What the phone sends for a hand: turned from the T-pose, with the joints of some fingers bent by an angle."""
    way, spots = 1 if side == "L" else -1, [Vector()]
    for finger, y in zip(body.FINGERS, (-.03, -.03, -.01, .01, .03)):
        along = body.thumb(1) if finger == "thumb" else Vector((1, 0, 0))
        spots.append(Vector((.03 if finger == "thumb" else .09, y, 0)))
        for k in range(3):
            along = Quaternion((0, 1, 0), curls.get(finger, 0)) @ along
            spots.append(spots[-1] + along * .03)
    spots = [turn @ Vector((p.x * way, p.y, p.z)) for p in spots]
    return [v for p in spots for v in (p.x, -p.z, p.y)]


def direction(bone):
    """World direction of a bone as it is posed now, from its tip or the next joint."""
    bpy.context.view_layer.update()
    pose = props.head.pose.bones[bone]
    return (props.head.matrix_world.to_3x3() @ (pose.tail - pose.head)).normalized()


def near(a, b, degrees):
    return math.degrees(Vector(a).angle(Vector(b))) < degrees


T_POSE = [(.18, 0, 1.4), (.45, 0, 1.4), (.7, 0, 1.4), (.8, .03, 1.4), (.8, -.03, 1.4), (.75, -.05, 1.4), (.1, 0, .9)]
FORWARD = [(.18, 0, 1.4), (.45, 0, 1.4), (.45, -.25, 1.4), (.48, -.35, 1.4), (.42, -.35, 1.4), (.4, -.3, 1.4), (.1, 0, .9)]
UP = [(.18, 0, 1.4), (.45, 0, 1.4), (.45, 0, 1.65), (.45, .03, 1.75), (.45, -.03, 1.75), (.42, -.05, 1.7), (.1, 0, .9)]
STRAIGHT = [(.1, 0, .5), (.1, 0, .1), (.1, .05, .03), (.1, -.15, .03)]
FORWARD_LEG = [(.1, -.4, .9), (.1, -.4, .5), (.1, -.35, .43), (.1, -.55, .43)]  # thigh level, shin down
OPEN_LEG = [(.383, 0, .617), (.666, 0, .334), (.666, .05, .264), (.666, -.15, .264)]  # 45 degrees to the side

# --- joints: a T-pose is no rotation, and mirroring swaps the sides
for name, q in body.turns(points(T_POSE)).items():
    assert q.rotation_difference(Quaternion()).angle < 1e-3, (name, q)
bent = body.turns(points(FORWARD, [(-p[0], p[1], p[2]) for p in T_POSE]))
flipped = body.mirrored(bent)
expected = body.turns(points(T_POSE, [(-p[0], p[1], p[2]) for p in FORWARD]))
assert all(flipped[n].rotation_difference(expected[n]).angle < 1e-3 for n in expected), "mirror"
assert body.turns(points(T_POSE, sure=.2)) == {} and set(body.turns(points(T_POSE, hips=.1))) >= {"chest", "forearm.L"}

# --- legs: standing is no rotation, they need the whole leg in the picture, and mirroring swaps the sides
measured, body.DEPTH = body.DEPTH, dict.fromkeys(body.DEPTH, (1, 0))  # these points have no error of the detector


def seen(pose, low, x=0, away=3, up=0):
    return body.turns(points(pose), low, placed(points(pose), low, x, away, up))


still = seen(T_POSE, legs(STRAIGHT), .1, 3, -.2)
steps = {f"{n}.{s}" for n in ("step", "ray") for s in "LR"}
assert set(still) == {"chest", *steps, *body.STANDING, *(f"{j}.{s}" for j in ("upper_arm", "forearm") for s in "LR")}
assert all(still[n].rotation_difference(Quaternion()).angle < 1e-3 for n in body.STANDING), still
assert (still["step.L"] - Vector((.2, 3, -1))).length < 1e-6, "sideways, away from the camera, up"
assert not set(body.STANDING) & set(body.turns(points(T_POSE), legs(STRAIGHT, sure=.2), (0, 0, 3))), "no guessed legs"
step = seen(T_POSE, legs(FORWARD_LEG, [(-x, y, z) for x, y, z in OPEN_LEG]), .3)
for joint, way in (("thigh.L", (0, -1, 0)), ("shin.L", (0, 0, -1)), ("thigh.R", (-.7, 0, -.7)), ("shin.R", (-.7, 0, -.7))):
    assert near(step[joint] @ -body.UP, way, 1), (joint, step[joint] @ -body.UP)
assert near(step["foot.L"] @ body.FRONT, (0, -1, 0), 1) and near(step["thigh.L"] @ body.ACROSS, (1, 0, 0), 1)
other = seen(T_POSE, legs(OPEN_LEG, [(-x, y, z) for x, y, z in FORWARD_LEG]), -.3)
assert all(body.mirrored(step)[n].rotation_difference(other[n]).angle < 1e-3 for n in body.STANDING), "mirrored legs"
assert all((body.mirrored(step)[n] - other[n]).length < 1e-6 for n in steps)
hyper = [(.1, .1, .5), (.1, 0, .1), *STRAIGHT[2:]]  # the knee behind the line from hip to ankle: an error of the depth
assert near(body.turns(points(T_POSE), legs(hyper))["shin.L"] @ -body.UP, (0, 0, -1), 1), "knees do not bend forwards"

# --- the neutral pose: who stood straight stands straight, and steps count from there, in the direction of the person
for camera in (0, .3, .5, 1):  # its height over the ankles: from high enough it sees where on the floor they are
    base = seen(T_POSE, legs(STRAIGHT), .2, 3, .8 - camera)
    for x, away, up, expected in ((.2, 3, 0, (0, 0, 0)), (.7, 2, 0, (.5, -1, 0)), (.2, 3, .4, (0, 0, .4))):  # stands, walks, jumps
        found = body.neutral(seen(T_POSE, legs(STRAIGHT), x, away, .8 - camera + up), base)
        spot = (found["step.L"] + found["step.R"]) / 2
        assert (spot - Vector(expected)).length < 1e-3, (camera, expected, spot)
tilted = Matrix.Rotation(-.3, 3, "X")  # the camera looks up or down, and the detector sees bent knees
crooked = lambda spots: [tilted @ Vector(p) for p in spots]
base = seen(crooked(T_POSE), legs(crooked([(.1, -.05, .5), (.1, .02, .1), *STRAIGHT[2:]])))
found = body.neutral(base, base)
for name, way in body.LINES.items():
    assert abs(body.tilt(way, found[name] @ way)) < 1e-3, (name, "straight at the neutral pose")
assert (found["step.L"] + found["step.R"]).length < 1e-3
bow = [Matrix.Rotation(.8, 3, "X") @ (Vector(p) - Vector((0, 0, .9))) + Vector((0, 0, .9)) for p in T_POSE]
found = body.neutral(seen(crooked(bow), legs(crooked(STRAIGHT))), base)
assert abs(body.tilt(body.UP, found["chest"] @ body.UP) - .8) < .1, "bowing"
half = body.neutral(body.turns(points(crooked(T_POSE))), base)
assert abs(body.tilt(body.UP, half["chest"] @ body.UP)) < 1e-3, "without legs nobody knows whether the person bows"
body.DEPTH = measured
stands = body.neutral(seen(T_POSE, legs(STRAIGHT)), seen(T_POSE, legs(STRAIGHT)))
assert all(abs(body.tilt(way, stands[n] @ way)) < 1e-3 for n, way in body.LINES.items()), "errors of the depth are gone"

# --- hands: flat in the T-pose is no rotation, a bent finger moves alone, and mirroring swaps the sides
for side in "LR":
    flat = body.hands({side: hand(side)})
    assert set(flat) == {f"hand.{side}"} | {f"{f}{n}.{side}" for f in body.FINGERS for n in "123"}
    assert all(q.rotation_difference(Quaternion()).angle < 1e-3 for q in flat.values()), flat
    pointing = body.hands({side: hand(side, middle=1.0, ring=1.0, pinky=1.0)})
    for finger, first in (("index", 0), ("middle", body.full(1)), ("pinky", body.full(1))):
        way = 1 if side == "L" else -1
        assert abs((pointing[f"{finger}1.{side}"] @ Vector((way, 0, 0))).angle(Vector((way, 0, 0))) - first) < 1e-3, finger
        assert (pointing[f"{finger}1.{side}"] @ Vector((way, 0, 0))).z <= 1e-6, "fingers bend towards the palm"
spin = Quaternion((1, .3, -.5, .2)).normalized()
left = body.hands({"L": hand("L", spin, ring=.8)})
right = body.hands({"R": hand("R", Quaternion((spin.w, spin.x, -spin.y, -spin.z)), ring=.8)})
assert all(body.mirrored(left)[n].rotation_difference(right[n]).angle < 1e-3 for n in right), "mirrored hands"

# --- the characters
JOINTS = {"head", "neck", "chest", "hips"} | {f"{j}.{s}" for j in (*body.STEMS, *(f + n for f in body.FINGERS for n in "123")) for s in "LR"}
# Raised hands with the palms to the camera, middle finger bent
RAISED = {s: body.between(Vector((0, 0, 1)), Vector((-way, 0, 0)), Vector((way, 0, 0)), body.FRONT) for s, way in (("L", 1), ("R", -1))}
SHOWN = {s: hand(s, q, middle=1.0) for s, q in RAISED.items()}


def check_raised(rig):
    """The hands of this armature look like SHOWN."""
    bpy.context.view_layer.update()
    joints, world = body.find(rig, "head"), rig.matrix_world
    assert set(joints) == JOINTS, (rig.name, JOINTS ^ set(joints))
    for s, way in (("L", 1), ("R", -1)):
        bone = lambda joint: rig.pose.bones[joints[f"{joint}.{s}"][0]]
        along = lambda joint: world.to_3x3() @ (bone(joint).tail - bone(joint).head)
        wrist, index, pinky = (world @ bone(j).head for j in ("hand", "index1", "pinky1"))
        assert near((pinky - wrist).cross(index - wrist) * way, (0, -1, 0), 4), (rig.name, s, "palm to the camera")
        assert near(along("index1"), (0, 0, 1), 3) and near(along("index3"), (0, 0, 1), 3), (rig.name, s, along("index1"))
        assert near(along("middle1"), (0, -math.sin(body.full(1)), math.cos(body.full(1))), 3), (rig.name, s, along("middle1"))
        assert near(along("thumb2"), RAISED[s] @ body.thumb(way), 3), (rig.name, s, along("thumb2"))


for kind, other in (("man", "woman"), ("woman", "man")):
    assert bpy.ops.face_live.sample(kind=kind) == {"FINISHED"}
    face, rig = props.face, props.head
    assert set(shapes.key_map(face)) == set(shapes.ARKIT), "all 52 expressions"
    assert set(body.find(rig, "head")) == JOINTS
    assert len(body.find(rig, "head")["chest"]) == 3
    assert near(direction("upperarm_l"), (.25, 0, -1), 12) and near(direction("lowerarm_r"), (-.1, -.3, -1), 12), "arms hang down"
    shown = {c["face_live_sample"]: not c.hide_viewport for c in scene.collection.children if "face_live_sample" in c}
    assert shown[kind] and not shown.get(other)
    deps = bpy.context.evaluated_depsgraph_get()
    still = np.array([v.co for v in face.evaluated_get(deps).data.vertices])
    for expression in ("jawOpen", "eyeBlinkLeft", "tongueOut", "eyeLookUpRight", "browInnerUp"):
        face_live.apply(props, {expression: 1.0})
        bpy.context.view_layer.update()
        moved = abs(np.array([v.co for v in face.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices]) - still).max()
        assert moved > .002, (kind, expression, moved)
        face_live.apply(props, {expression: 0.0})
    for pose, upper, fore in ((T_POSE, (1, 0, 0), (1, 0, 0)), (FORWARD, (1, 0, 0), (0, -1, 0)), (UP, (1, 0, 0), (0, 0, 1))):
        turns = body.turns(points(pose))
        face_live.apply(props, {}, turns)
        assert near(direction("upperarm_l"), upper, 3) and near(direction("lowerarm_l"), fore, 3), (pose, direction("upperarm_l"), direction("lowerarm_l"))
        assert near(direction("upperarm_r"), (-upper[0], *upper[1:]), 3) and near(direction("lowerarm_r"), (-fore[0], *fore[1:]), 3)
    # Leaning to the left: the shoulders tilt, and the arms still point where the person points them.
    lean = Matrix.Rotation(.3, 3, "Y")
    face_live.apply(props, {}, body.turns(points([lean @ Vector(p) for p in T_POSE], [lean @ Vector((-p[0], p[1], p[2])) for p in T_POSE])))
    assert near(direction("spine_03"), lean @ Vector((0, 0, 1)), 20) and near(direction("upperarm_l"), lean @ Vector((1, 0, 0)), 3)
    face_live.apply(props, {}, body.turns(points(UP)) | body.hands(SHOWN))
    check_raised(rig)
    # The head points where the head of the person points, whatever the chest does.
    before = props.head.pose.bones["head"].bone.matrix_local.to_quaternion()
    look = Quaternion((0, 0, 1), .5)
    face_live.apply(props, {}, {"head": look, "chest": Quaternion((0, 0, 1), -.2)})
    bpy.context.view_layer.update()
    turned = props.head.pose.bones["head"].matrix.to_quaternion() @ before.inverted()
    assert turned.rotation_difference(look).angle < 1e-3, turned
    # Legs: they point where the legs of the person point, and the lowest sole is on the floor.
    foot = lambda side, bones=("foot", "ball"): [rig.matrix_world @ rig.pose.bones[f"{b}_{side}"].head for b in bones]
    face_live.apply(props, {}, body.RELAXED | body.STANDING)
    bpy.context.view_layer.update()
    ground = min(p.z for p in foot("l"))
    rest = lambda name: rig.matrix_world @ rig.data.bones[name].head_local
    size, middle = (rest("pelvis").z - ground) / body.TALL, (rest("foot_l") + rest("foot_r")) / 2
    for pose, floor_side in ((legs(FORWARD_LEG, [(-x, y, z) for x, y, z in STRAIGHT]), "r"), (legs(OPEN_LEG), "l"), (legs(FORWARD_LEG), "l")):
        found = seen(T_POSE, pose) | {"step.L": Vector((.55, -.9, .05)), "step.R": Vector((.35, -.9, .05))}
        face_live.apply(props, {}, found)
        for joint, name in (("thigh", "thigh"), ("shin", "calf")):
            for s in "LR":
                assert near(direction(f"{name}_{s.lower()}"), found[f"{joint}.{s}"] @ -body.UP, 3), (kind, joint, s)
        assert abs(min(p.z for s in "lr" for p in foot(s)) - ground) < .005, (kind, "on the floor")
        assert abs(min(p.z for p in foot(floor_side)) - ground) < .005
        stands = "r" if floor_side == "r" else "lr"  # the feet on the floor go where the camera saw them
        spot = sum((foot(s)[0] for s in stands), Vector()) / len(stands) - middle
        assert (spot.xy - Vector((.35 if floor_side == "r" else .45, -.9)) * size).length < .01, ("steps", spot, size)
    face_live.apply(props, {}, body.RELAXED | body.STANDING | {"step.L": Vector((0, 0, .4)), "step.R": Vector((0, 0, .5))})
    bpy.context.view_layer.update()
    assert abs(min(p.z for s in "lr" for p in foot(s)) - ground - .4 * size) < .02, "jumping"
    bowed = body.STANDING | {"hips": Quaternion((1, 0, 0), .5), "chest": Quaternion((1, 0, 0), 1.0)}
    face_live.apply(props, {}, body.RELAXED | bowed)
    assert near(direction("spine_03"), (0, -math.sin(1), math.cos(1)), 20) and near(direction("thigh_l"), (0, 0, -1), 3), "bowing"
    face_live.apply(props, {}, body.RELAXED | body.STANDING | {"head": Quaternion(), "step.L": Vector(), "step.R": Vector()})
    assert rig.pose.bones["pelvis"].location.length < .03, rig.pose.bones["pelvis"].location
assert len([c for c in scene.collection.children if "face_live_sample" in c]) == 2
assert bpy.ops.face_live.sample(kind="man") == {"FINISHED"} and len(scene.collection.children) == 3 - ("Collection" not in scene.collection.children)
man = props.face
assert scene.objects["Cube"].hide_get(), "the default cube does not cover the sample"

# --- fingers and legs of other rigs: their names, and an armature that is turned on its side like imported files
leg_names = {
    "Mixamo": lambda s, n: f"mixamorig:{'Left' if s == 'L' else 'Right'}{('UpLeg', 'Leg', 'Foot')[n]}",
    "Rigify": lambda s, n: f"DEF-{('thigh', 'shin', 'foot')[n]}.{s}",
    "MakeHuman": lambda s, n: f"{('upperleg01', 'lowerleg01', 'foot')[n]}.{s}",
    "Character Creator": lambda s, n: f"CC_Base_{s}_{('Thigh', 'Calf', 'Foot')[n]}",
    "VRoid": lambda s, n: f"J_Bip_{s}_{('UpperLeg', 'LowerLeg', 'Foot')[n]}",
}
names = {
    "Mixamo": lambda s, k, f, n: f"mixamorig:{'Left' if s == 'L' else 'Right'}Hand{f.title()}{n}",
    "Rigify": lambda s, k, f, n: f"DEF-{'' if k == 1 else 'f_'}{f}.0{n}.{s}",
    "MakeHuman": lambda s, k, f, n: f"finger{k}-{n}.{s}",
    "Character Creator": lambda s, k, f, n: f"CC_Base_{s}_{'Mid' if k == 3 else f.title()}{n}",
    "VRoid": lambda s, k, f, n: f"J_Bip_{s}_{'Little' if k == 5 else f.title()}{n}",
}
for kind, name in names.items():
    rig = props.head.copy()
    rig.name, rig.data = kind, props.head.data.copy()
    scene.collection.objects.link(rig)
    rig.data.transform(Matrix.Rotation(-math.pi / 2, 4, "X"))
    rig.rotation_euler.x = math.pi / 2
    for k, finger in enumerate(body.FINGERS, 1):
        for n in "123":
            for s in "LR":
                rig.data.bones[f"{finger}_0{n}_{s.lower()}"].name = name(s, k, finger, n)
    for s in "LR":
        for n, old in enumerate(("thigh", "calf", "foot")):
            rig.data.bones[f"{old}_{s.lower()}"].name = leg_names[kind](s, n)
    rig.data.bones["pelvis"].name = "Any Name"
    bpy.context.view_layer.update()
    body.apply(rig, "head", body.turns(points(UP)) | body.hands(SHOWN))
    check_raised(rig)
    before = rig.matrix_world @ rig.pose.bones["Any Name"].head
    found = body.STANDING | {"thigh.L": body.between(Vector((0, -1, 0)), body.ACROSS, -body.UP, body.ACROSS)}
    body.apply(rig, "head", body.STANDING)
    bpy.context.view_layer.update()
    height = min((rig.matrix_world @ rig.pose.bones[leg_names[kind](s, 2)].head).z for s in "LR")
    body.apply(rig, "head", found | {"step.L": Vector(), "step.R": Vector((.3, -.6, 0))})
    bpy.context.view_layer.update()
    at = lambda n, s="L": rig.matrix_world @ rig.pose.bones[leg_names[kind](s, n)].head
    assert near(at(1) - at(0), (0, -1, 0), 3) and near(at(2) - at(1), (0, 0, -1), 3), (kind, "legs")
    assert abs(at(2, "R").z - height) < .01, (kind, "on the floor")
    moved = rig.matrix_world @ rig.pose.bones["Any Name"].head - before
    assert moved.x > .25 and moved.y < -.5 and abs(moved.z) < .03, (kind, "steps", moved)
    bpy.data.armatures.remove(rig.data)

# --- what the phone may send
assert live.parse_frame({"b": {}, "p": [1.0] * 56, "l": [1.0] * 32, "r": [1.0] * 7})[2] == (([1.0] * 56, [1.0] * 32, [1.0] * 7), {})
assert live.parse_frame({"b": {}, "p": [1.0] * 56})[2] == (([1.0] * 56, (), None), {}), "from an app before 1.6"
assert live.parse_frame({"b": {}, "h": {"R": SHOWN["R"]}})[2] == (None, {"R": SHOWN["R"]}) and live.parse_frame({"b": {}})[2] is None
for bad in (*({"b": {}, "h": h} for h in ({"L": [1.0] * 62}, {"L": [math.inf] * 63}, {"L": "no"}, [1])), {"b": {}, "p": [1.0] * 55}, {"b": {}, "p": [math.nan] * 56}, {"b": {}, "p": "no"},
            {"b": {}, "p": [1.0] * 56, "l": [1.0] * 31}, {"b": {}, "p": [1.0] * 56, "l": [math.inf] * 32}, {"b": {}, "r": [1.0] * 3}, {"b": {}, "r": "no"}):
    try:
        live.parse_frame(bad)
        raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass

# --- live, record, replay
assert bpy.ops.face_live.live() == {"FINISHED"}
server = State.server
CLOCK = 7000.0
now = [0.0]  # the test does not wait for real seconds to pass
live.time = SimpleNamespace(perf_counter=lambda: 50 + now[0], monotonic=time.monotonic)
face_matrix = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def send(seconds, jaw, pose=None, hands=None, low=None, x=0, away=3):
    """jaw None: no face in the picture. low: the legs"""
    now[0] = seconds
    data = {"b": {}, "clock": CLOCK + seconds} | ({"b": {"jawOpen": jaw}, "m": face_matrix} if jaw is not None else {})
    data |= {"p": points(pose), **({"l": low, "r": placed(points(pose), low, x, away)} if low else {})} if pose else {}
    server.accept(data | ({"h": hands} if hands else {}))


def tick(times=1):
    for _ in range(times):
        face_live.tick()


jaw = man.data.shape_keys.key_blocks["jawOpen"]
send(0, .4, FORWARD)
tick()
assert abs(jaw.value - .4) < 1e-6 and near(direction("lowerarm_l"), (0, -1, 0), 3)
server.accept({"cmd": "neutral"})
tick()
server.accept({"cmd": "record"})
tick()
assert server.state()["rec"]
send(1, 0.0, T_POSE)
send(1.5, 1.0)  # a frame without the body: halfway between its neighbors
send(2, 0.0, FORWARD)
tick()
# The voice starts a second before the first picture and goes on after the last one.
rate = 8000
samples = [0] * rate + [i + 1 for i in range(rate)] + [-5] * 4000
sound = struct.pack(f"<{len(samples)}h", *samples)
for bad in ({"voice": "%%", "rate": rate}, {"voice": "", "rate": 1}, {"voice": 5, "rate": rate}, {"voice": "AA==", "rate": rate, "first": True, "clock": 1.0}):
    try:
        server.accept(bad)
        raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass
pieces = [sound[i:i + 9000] for i in range(0, len(sound), 9000)]
for i, piece in enumerate(pieces):
    server.accept({"voice": base64.b64encode(piece).decode(), "rate": rate, "first": i == 0, "clock": CLOCK, "done": False})
server.accept({"cmd": "record"})
tick()
take = props.take
assert State.take is None and State.playing and scene.use_preview_range
assert (scene.frame_preview_start, scene.frame_preview_end) == (1, 25)
assert "face_live_sound" not in take
server.accept({"voice": "", "rate": rate, "done": True})
tick()
voice = take["face_live_sound"]
data = voice.packed_file.data
got = np.frombuffer(data[data.index(b"data") + 8:], "<i2")
assert len(got) == rate and abs(int(got[0]) - 1) <= 8 and abs(int(got[-1]) - rate) <= 8, ("cut to the take", len(got), got[0], got[-1])
strips = [s for s in scene.sequence_editor.strips if s.get("face_live")]
assert len(strips) == 1 and strips[0].sound == voice and scene.sync_mode == "AUDIO_SYNC"
assert round(getattr(strips[0], "left_handle", None) or strips[0].frame_final_start) == 1
tick()
assert server.state()["take"] == take.name and server.state()["play"]

scene.frame_set(13)
assert abs(jaw.value - 1) < 1e-5, jaw.value
middle = direction("lowerarm_l")
assert near(middle, (.7, -.7, 0), 12), ("gaps are filled", middle)
scene.frame_set(25)
assert near(direction("lowerarm_l"), (0, -1, 0), 3)
send(3, .7)
tick()
assert abs(jaw.value - .7) > .1, "live frames wait while the take plays"
server.accept({"cmd": "play"})
tick()
send(4, .7)
tick()
assert not State.playing and not scene.use_preview_range and scene.frame_current == 1 and jaw.value > .4

# --- a second take, the list, the other character
server.accept({"cmd": "record"})
tick()
for t in (5, 5.5):
    send(t, .2 + (t - 5), T_POSE)
tick()
server.accept({"cmd": "record"})
tick()
second = props.take
assert second != take and State.playing and face_live.is_shown(props, second)
assert not [s for s in scene.sequence_editor.strips if s.get("face_live")], "the second take has no voice"
take.name = "Hello"
props.take_index = bpy.data.texts.find("Hello")
assert props.take == take and props.take_index == bpy.data.texts.find("Hello")
tick()
assert State.playing and face_live.is_shown(props, take) and scene.frame_preview_end == 25, "choosing another take plays it"
assert [s.sound for s in scene.sequence_editor.strips if s.get("face_live")] == [voice]
notes = bpy.data.texts.new("Notes")
props.take_index = bpy.data.texts.find("Notes")
assert props.take == take, "other texts are not takes"
assert bpy.ops.face_live.sample(kind="woman") == {"FINISHED"} and not State.playing and not face_live.is_shown(props, take)
assert bpy.ops.face_live.play() == {"FINISHED"} and State.playing and face_live.is_shown(props, take)
scene.frame_set(13)
assert abs(props.face.data.shape_keys.key_blocks["jawOpen"].value - 1) < 1e-5
assert bpy.ops.face_live.play() == {"FINISHED"} and not State.playing

# --- the body is lost: the arms go down, they do not freeze
send(10, 0, UP)
tick()
assert near(direction("lowerarm_l"), (0, 0, 1), 3)
send(11.5, 0)
tick()
assert near(direction("lowerarm_l"), (.1, -.3, -1), 12)
assert bpy.ops.face_live.take_remove() == {"FINISHED"} and "Hello" not in bpy.data.texts and props.take == second

# --- body and hands arrive in turns: the fingers stay until the hand is lost for a while
bent = lambda: math.degrees(direction("middle_01_l").angle(direction("index_01_l")))
send(20, 0, UP)
send(20.05, 0, hands=SHOWN)
tick()
check_raised(props.head)
send(20.1, 0, UP)
tick()
check_raised(props.head)
send(20.9, 0, UP)
tick()
assert bent() < 25 and near(direction("index_01_l"), (0, 0, 1), 30), "a lost hand relaxes"
server.accept({"cmd": "record"})
tick()
OPEN = {s: hand(s, q) for s, q in RAISED.items()}
for i in range(9):
    send(30 + i / 24, 0, None if i % 2 else UP, (OPEN if i < 4 else SHOWN) if i % 2 else None)
tick()
server.accept({"cmd": "neutral"})  # on a frame without hands or on one without the body: both keep the chest
tick()
assert set(State.neutral[1]) == {"head", "chest"}
server.accept({"cmd": "record"})
tick()
assert State.playing and scene.frame_preview_end == 9
scene.frame_set(4)
assert bent() < 5, bent()
scene.frame_set(8)
check_raised(props.head)
assert bpy.ops.face_live.take_remove() == {"FINISHED"} and props.take == second

# --- legs live: steps count from the first picture with legs, and legs that leave the picture stand again
body.DEPTH = dict.fromkeys(body.DEPTH, (1, 0))
pelvis = props.head.pose.bones["pelvis"]
size = (pelvis.bone.head_local.z - min(props.head.data.bones[b].head_local.z for b in ("foot_l", "ball_l"))) / body.TALL
place = lambda: props.head.matrix_world.to_3x3() @ (pelvis.bone.matrix_local.to_3x3() @ pelvis.location) / size  # meters of the person
STAND, RAISE = legs(STRAIGHT), legs(FORWARD_LEG, [(-x, y, z) for x, y, z in STRAIGHT])
send(40, 0, T_POSE, low=STAND, x=.2)
tick()
assert place().length < .02, place()
send(40.1, 0, T_POSE, low=RAISE, x=.5, away=2)
tick()
assert near(direction("thigh_l"), (0, -1, 0), 3) and abs(place().x - .3) < .05 and abs(place().y + 1) < .1, place()
send(40.9, 0, T_POSE)
tick()
assert near(direction("thigh_l"), (0, 0, -1), 6) and abs(place().x - .3) < .05, "stands where the person was"

# --- a take with legs, where the face is away for a moment and the legs come late
server.accept({"cmd": "record"})
tick()
for i in range(25):
    t = i / 12
    look = .8 if i < 10 else .2 if i > 14 else None
    send(50 + t, look, T_POSE, low=(RAISE if i > 18 else STAND) if i > 11 else None, x=.2, away=3 - max(i - 18, 0) / 6)
tick()
server.accept({"cmd": "record"})
tick()
jaw = props.face.data.shape_keys.key_blocks["jawOpen"]
start = scene.frame_preview_start
curve = [(scene.frame_set(start + 2 * i), round(jaw.value, 3), direction("thigh_l"), place())[1:] for i in range(25)]
assert curve[9][0] == .8 and .3 < curve[12][0] < .7 and curve[15][0] == .2, ("no closed mouth while the face is away", [c[0] for c in curve])
assert near(curve[0][1], (0, 0, -1), 6) and near(curve[24][1], (0, -1, 0), 3), "standing, then the leg is up"
assert curve[0][2].length < .02 and abs(curve[24][2].y + 1) < .12, (curve[0][2], curve[24][2])
frames, neutral = face_live.load_take(props.take)
assert any(len(turns.get("step.L", ())) == 3 for _, _, turns in frames)
assert bpy.ops.face_live.take_remove() == {"FINISHED"} and props.take == second
assert bpy.ops.face_live.live() == {"FINISHED"} and not State.server
body.DEPTH = measured

# --- Claude's tools
answer = remote.call("sample", {"character": "man"})["result"]
assert answer["model"]["face"] == "Sample Man" and answer["arkit_keys_found"] == 52 and answer["settings"]["body"]
assert answer["takes"] == [second.name] and "error" in remote.call("sample", {"character": "dog"})
assert remote.call("retarget", {"take": second.name})["result"] and "error" in remote.call("retarget", {"take": "Notes"})
assert {t["name"] for t in mcp_server.TOOLS} == set(remote.TOOLS)

# --- takes of version 0.4: the head rotation is a list, nothing else is known
old = bpy.data.texts.new(face_live.TAKE_PREFIX)
old.from_string('[{},[1.0,0.0,0.0,0.0]]\n[0.0,{"jawOpen":0.0},[1.0,0.0,0.0,0.0]]\n[2.0,{"jawOpen":1.0},null]')
props.take = old
assert bpy.ops.face_live.play() == {"FINISHED"} and scene.frame_preview_end == 49
assert bpy.ops.face_live.play() == {"FINISHED"}

face_live.unregister()
print("FACE_LIVE_SAMPLES_OK")

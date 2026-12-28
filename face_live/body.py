# SPDX-License-Identifier: GPL-3.0-or-later
"""Neck, spine, shoulders, arms, hands and fingers of the character, from the body and hands the phone sees.

Every joint is one world rotation, counted from a T-pose that faces -Y: arms to the sides, palms down. That makes a take
independent of the rest pose and bone rolls of the armature it is put on.
"""
import math
import re

from mathutils import Matrix, Quaternion, Vector

from . import bones

POINTS = 14  # MediaPipe pose points 11 to 24, four numbers each: x, y, z in meters and how sure the detector is
SHOULDER, ELBOW, WRIST, HIP = 0, 2, 4, 12  # left ones, the right one follows
HAND = 21  # MediaPipe hand points: the wrist, then four per finger
FINGERS = {"thumb": ("thumb",), "index": ("index",), "middle": ("middle", "mid"), "ring": ("ring",), "pinky": ("pinky", "little")}
FRONT = Vector((0, -1, 0))  # where the index finger side of a hand points in the T-pose
SIDES = (("L", 0, 1), ("R", 1, -1))  # name, offset of its points, direction of the arm in the T-pose
SURE = 0.5


def thumb(way):
    return Vector((0.77 * way, -0.55, -0.33)).normalized()


def frame(first, second):
    """Orthonormal axes: along first, then towards second."""
    x = first.normalized()
    z = x.cross(second).normalized()
    return Matrix((x, z.cross(x), z)).transposed()


def between(first, second, first_rest, second_rest):
    return (frame(first, second) @ frame(first_rest, second_rest).transposed()).to_quaternion()


def ramp(x, low, high):
    return min(max((x - low) / (high - low), 0.0), 1.0)


def turns(numbers):
    """Pose points -> {joint: rotation}. Joints that are out of the picture are missing."""
    rows = [numbers[i * 4:i * 4 + 4] for i in range(POINTS)]
    at = [Vector((x, z, -y)) for x, y, z, _ in rows]  # MediaPipe: Y down, Z away from the camera
    sure = [row[3] for row in rows]
    out = {}
    if min(sure[:2]) < SURE:
        return out
    up = at[0] + at[1] - at[HIP] - at[HIP + 1]
    up = Vector((up.x, 0, up.z)).normalized()  # shortcut: no bowing. The depth of the hips is a guess, off by 40 degrees when the arms hang
    up = Vector((0, 0, 1)).lerp(up, ramp(min(sure[HIP:]), SURE, 0.9))  # a selfie does not show the hips
    out["chest"] = between(at[0] - at[1], up, Vector((1, 0, 0)), Vector((0, 0, 1)))
    for side, i, way in SIDES:
        if min(sure[ELBOW + i], sure[WRIST + i]) < SURE:
            continue
        along, hinge = Vector((way, 0, 0)), Vector((0, 0, -way))
        upper, lower = (at[ELBOW + i] - at[i]).normalized(), (at[WRIST + i] - at[ELBOW + i]).normalized()
        # The bend of the elbow shows how the arm is rolled. A straight arm does not, so it takes the shortest way there.
        axis = upper.cross(lower)
        short = along.rotation_difference(upper) @ hinge
        axis = short.lerp(axis.normalized(), ramp(axis.length, 0.15, 0.5))
        if axis.length < 0.1:
            axis = short
        arm = between(upper, axis, along, hinge)
        fore = between(lower, axis, along, hinge)
        out["upper_arm." + side], out["forearm." + side] = arm, fore
    return out


def full(angle):
    """The detector shows straight fingers a little bent and a fist half open. Measured on photos and on the samples."""
    return angle if angle < 0 else max(0.0, angle - 0.14) * 1.35


def hands(found):
    """{side: the 21 points of a hand, three numbers each} -> rotations of the hand and its finger bones."""
    out = {}
    for side, _, way in SIDES:
        if side not in found:
            continue
        numbers = found[side]
        at = [Vector((numbers[i], numbers[i + 2], -numbers[i + 1])) for i in range(0, HAND * 3, 3)]
        hand = between((at[5] + at[17]) / 2 - at[0], at[5] - at[17], Vector((way, 0, 0)), FRONT)
        back = hand.inverted()
        bends = {}
        for k, finger in enumerate(FINGERS):
            joints = at[1 + 4 * k:5 + 4 * k]
            parts = [back @ (b - a).normalized() for a, b in zip(joints, joints[1:])]
            if finger == "thumb":
                for i, part in enumerate(parts):
                    out[f"thumb{i + 1}.{side}"] = hand @ thumb(way).rotation_difference(part)
                continue
            first = parts[0]
            flex = math.atan2(-first.z, first.x * way)
            # The knuckle bends and spreads, the other two joints only bend. That keeps noise from twisting fingers.
            bends[finger] = (
                min(max(full(flex), -0.5), 1.6), min(max(math.asin(min(max(-first.y, -1), 1)), -0.5), 0.5),
                *(min(full(a.angle(b, 0.0)), 1.9) for a, b in zip(parts, parts[1:])),
            )
        out |= {"hand." + side: hand} | bent(hand, side, way, bends)
    return out


def bent(hand, side, way, bends):
    out = {}
    for finger, (flex, spread, *more) in bends.items():
        q = hand @ Quaternion((0, 1, 0), way * flex) @ Quaternion((0, 0, 1), -way * spread)
        out[f"{finger}1.{side}"] = q
        for i, angle in enumerate(more):
            q = q @ Quaternion((0, 1, 0), way * angle)
            out[f"{finger}{i + 2}.{side}"] = q
    return out


def follow(turns, side):
    """A hand nobody sees: in line with the forearm, fingers relaxed."""
    way, hand = 1 if side == "L" else -1, turns["forearm." + side]
    easy = {finger: (0.25, 0, 0.45, 0.3) for finger in FINGERS if finger != "thumb"}
    return {f"thumb{i}.{side}": hand for i in (1, 2, 3)} | {"hand." + side: hand} | bent(hand, side, way, easy)


def hanging():
    points = {SHOULDER: (.18, 0, 1.4), ELBOW: (.27, .03, 1.13), WRIST: (.3, -.06, .88), HIP: (.1, 0, .9)}
    numbers = [0.0] * (POINTS * 4)
    for first, (x, y, z) in points.items():
        numbers[first * 4:first * 4 + 8] = x, -z, y, 1, -x, -z, y, 1
    out = turns(numbers)
    return out | follow(out, "L") | follow(out, "R")


RELAXED = hanging()


def neutral(found, base):
    """Undo how head and camera were turned when the neutral pose was taken. Arms out of the picture hang down."""
    out = dict(found)
    if "chest" in base:
        out = {name: base["chest"].inverted() @ q for name, q in found.items()}
    if "chest" in found:
        for side in "LR":
            if "forearm." + side not in found:
                out |= {name: q for name, q in RELAXED.items() if name.endswith("." + side)}
    if "head" in found:
        out["head"] = found["head"] @ base["head"].inverted() if "head" in base else found["head"]
    return out


def mirrored(found):
    swap = {"L": "R", "R": "L"}
    return {n[:-1] + swap[n[-1]] if n[-2] == "." else n: Quaternion((q.w, q.x, -q.y, -q.z)) for n, q in found.items()}


# --- the armature ------------------------------------------------------------------------------

STEMS = {
    "upper_arm": ("upperarm", "arm", "upperarm01", "shldrbend"),
    "forearm": ("lowerarm", "forearm", "lowerarm01", "forearmbend"),
    "hand": ("hand", "wrist"),
}


def find(armature, head_bone):
    """{joint: [bones, from the root on]} by the names of the usual rigs: Unreal, Mixamo, Rigify, MakeHuman, Character Creator, VRoid."""
    names = {}
    for bone in armature.data.bones:
        name = re.sub(r"[^a-z0-9]", "", bone.name.lower())
        names.setdefault(re.sub(r"^(mixamorig\d*|def|ccbase|jbip|bip0*1)", "", name), bone.name)
    out = {}
    for joint, stems in STEMS.items():
        for side, long in (("l", "left"), ("r", "right")):
            for stem in stems:
                match = next((names[n] for n in (stem + side, side + stem, long + stem, stem + long) if n in names), None)
                if match:
                    out[f"{joint}.{side.upper()}"] = [match]
                    break
    for k, (finger, words) in enumerate(FINGERS.items()):
        for n in "123":
            for side, long in (("l", "left"), ("r", "right")):
                known = [f"finger{k + 1}{n}{side}"] + [
                    form for word in words for m in (n, "0" + n)
                    for form in (side + word + m, long + "hand" + word + m, long + word + m, word + m + side, "f" + word + m + side)
                ]
                match = next((names[name] for name in known if name in names), None)
                if match:
                    out[f"{finger}{n}.{side.upper()}"] = [match]
    head = armature.data.bones.get(head_bone)
    above = [b.name for b in head.parent_recursive] if head else []
    out["neck"] = [n for n in reversed(above) if "neck" in n.lower()]
    out["chest"] = [n for n in above if re.search("spine|chest|abdomen", n.lower())][:3][::-1]
    out["head"] = [head.name] if head else []
    return {joint: found for joint, found in out.items() if found}


def to_t_pose(armature, joints):
    """{joint of an arm: rotation that brings its bone from the rest pose of this armature into the T-pose}"""
    base, out = armature.matrix_world.to_quaternion(), {}
    bone = lambda joint: armature.data.bones[joints[joint][0]]
    along = lambda joint: base @ (bone(joint).tail_local - bone(joint).head_local)
    for joint in joints:
        if joint[-2] == ".":
            way = Vector((1 if joint[-1] == "L" else -1, 0, 0))
            out[joint] = along(joint).rotation_difference(way)
    for side, _, way in SIDES:
        wrist, index, pinky = "hand." + side, "index1." + side, "pinky1." + side
        if not {wrist, index, pinky} <= set(joints):
            continue
        a, b = bone(index).head_local, bone(pinky).head_local
        flat = between(Vector((way, 0, 0)), FRONT, base @ ((a + b) / 2 - bone(wrist).head_local), base @ (a - b))
        out[wrist] = flat
        for joint in joints:
            if joint[-3:] in ("1." + side, "2." + side, "3." + side):
                goal = thumb(way) if joint.startswith("thumb") else Vector((way, 0, 0))
                out[joint] = (flat @ along(joint)).rotation_difference(goal) @ flat
    return out


def solve(armature, joints, found, aligned=None):
    """{bone: its rotation} for the joints of one frame. aligned: from to_t_pose(), when many frames are solved."""
    aligned = aligned or to_t_pose(armature, joints)
    found = dict(found)
    for side in "LR":
        fore, hand = found.get("forearm." + side), found.get("hand." + side)
        if fore and hand:  # a real forearm shares the turn of the hand, from palm down over thumb up to palm up
            twist = (fore.inverted() @ hand).to_swing_twist("X")[1]
            twist = (twist + math.pi) % (2 * math.pi) - math.pi
            found["forearm." + side] = fore @ Quaternion((1, 0, 0), (twist - 2 * math.pi if twist > 1.4 else twist) / 2)
    head = found.get("head")
    if head and "chest" not in found:
        found["chest"] = Quaternion().slerp(head, 0.15)  # nobody turns the head alone
    chest = found.get("chest")
    if head:
        found["neck"] = (chest or Quaternion()).slerp(head, 0.5)
    base = armature.matrix_world.to_quaternion()
    rest = lambda bone: bone.matrix_local.to_quaternion()
    wanted = {}
    for joint, names in joints.items():
        q = found.get(joint)
        if not q:
            continue
        for i, name in enumerate(names):
            bone = armature.data.bones[name]
            turn = q
            if joint[-2] == ".":
                turn = q @ aligned[joint]
            elif joint == "chest":
                turn = Quaternion().slerp(q, (i + 1) / len(names))
            elif joint == "neck":
                turn = (chest or Quaternion()).slerp(head, 0.5 * (i + 1) / len(names))
            wanted[name] = base.inverted() @ turn @ base @ rest(bone)
    posed, out = {}, {}

    def turned(bone):
        """Rotation of a bone in the armature, with the new pose of the bones above it."""
        if bone.name not in posed:
            still = turned(bone.parent) @ rest(bone.parent).inverted() @ rest(bone) if bone.parent else rest(bone)
            if bone.name in wanted:
                out[bone.name] = still.inverted() @ wanted[bone.name]
            basis = out.get(bone.name) or armature.pose.bones[bone.name].matrix_basis.to_quaternion()
            posed[bone.name] = still @ basis
        return posed[bone.name]

    for name in wanted:
        turned(armature.data.bones[name])
    return out


def apply(armature, head_bone, found):
    for name, q in solve(armature, find(armature, head_bone), found).items():
        bones.set_rotation(armature.pose.bones[name], q)

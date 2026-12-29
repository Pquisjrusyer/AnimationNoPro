# SPDX-License-Identifier: GPL-3.0-or-later
"""Neck, spine, shoulders, arms, hands, fingers, hips, legs and feet of the character, from the body and hands the phone sees.

Every joint is one world rotation, counted from a T-pose that faces -Y: arms to the sides, palms down, legs straight. That
makes a take independent of the rest pose and bone rolls of the armature it is put on. "step" and "ray" are no rotations but
where the ankles are, in meters, and which way the camera sees them.
"""
import math
import re

from mathutils import Matrix, Quaternion, Vector

from . import bones

POINTS = 14  # MediaPipe pose points 11 to 24, four numbers each: x, y, z in meters and how sure the detector is
LEGS = 8  # and 25 to 32
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE, HEEL, TOE = 0, 2, 4, 12, 14, 16, 18, 20  # left ones, the right one follows
HAND = 21  # MediaPipe hand points: the wrist, then four per finger
FINGERS = {"thumb": ("thumb",), "index": ("index",), "middle": ("middle", "mid"), "ring": ("ring",), "pinky": ("pinky", "little")}
FRONT = Vector((0, -1, 0))  # where the index finger side of a hand and the toes point in the T-pose
UP, ACROSS = Vector((0, 0, 1)), Vector((1, 0, 0))
SIDES = (("L", 0, 1), ("R", 1, -1))  # name, offset of its points, direction of the arm in the T-pose
SURE = 0.5
TALL = 0.9  # height of the hips of the person in front of the camera, in the meters of the detector
# With the whole body in the picture, the detector squeezes the depth of a direction and shifts it: somebody who stands
# straight seems to lean forward with bent knees. Measured on the two samples, seen from two heights: the factor and the shift.
DEPTH = {"trunk": (0.75, -0.18), "thigh": (0.9, 0.05), "shin": (1.0, 0.33), "upper_arm": (0.9, 0.15)}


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


def deepened(direction, part):
    """The direction with the depth it really has."""
    squeeze, shift = DEPTH[part]
    d = direction.normalized()
    y = min(max((d.y - shift) / squeeze, -1.0), 1.0)
    rest = math.sqrt(1 - y * y) / max(math.hypot(d.x, d.z), 1e-6)
    return Vector((d.x * rest, y, d.z * rest))


def mix(first, second, part):
    return first.lerp(second, part) if len(first) == 3 else first.slerp(second, part)


def turns(numbers, legs=(), place=None):
    """Pose points -> {joint: rotation}. Joints that are out of the picture are missing."""
    numbers = [*numbers, *legs]
    rows = [numbers[i:i + 4] for i in range(0, len(numbers), 4)]
    at = [Vector((x, z, -y)) for x, y, z, _ in rows]  # MediaPipe: Y down, Z away from the camera
    sure = [row[3] for row in rows]
    out = {}
    if min(sure[:2]) < SURE:
        return out
    # Somebody seen from the side hides one leg behind the other: one that is seen is enough.
    whole = ramp(max(min(sure[HIP + i], sure[KNEE + i], sure[ANKLE + i]) for i in (0, 1)), SURE, 0.8) if legs else 0.0
    trunk = at[0] + at[1] - at[HIP] - at[HIP + 1]
    up = Vector((trunk.x, 0, trunk.z)).normalized()  # shortcut: no bowing without legs. The depth of the hips is a guess then
    up = UP.lerp(up, ramp(min(sure[HIP:HIP + 2]), SURE, 0.9))  # a selfie does not show the hips
    if whole:
        up = up.lerp(deepened(trunk, "trunk"), whole)
    out["chest"] = between(at[0] - at[1], up, ACROSS, UP)
    if whole:
        out |= stand(at, up)
        if place:
            hips = (at[HIP] + at[HIP + 1]) / 2
            for i, side in enumerate("LR"):
                out["step." + side] = Vector((place[0], place[2], -place[1])) + at[ANKLE + i] - hips
                out["ray." + side] = Vector((place[3 + 2 * i], 1, -place[4 + 2 * i]))
    for side, i, way in SIDES:
        if min(sure[ELBOW + i], sure[WRIST + i]) < SURE:
            continue
        along, hinge = Vector((way, 0, 0)), Vector((0, 0, -way))
        upper, lower = (at[ELBOW + i] - at[i]).normalized(), (at[WRIST + i] - at[ELBOW + i]).normalized()
        if whole:
            upper = upper.lerp(deepened(upper, "upper_arm"), whole).normalized()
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


def stand(at, up):
    """Hips, legs and feet."""
    across = at[HIP] - at[HIP + 1]
    out = {"hips": between(across, up, ACROSS, UP)}
    ahead = Vector((across.y, -across.x, 0)).normalized()
    for i, side in enumerate("LR"):
        hip, knee, ankle = at[HIP + i], at[KNEE + i], at[ANKLE + i]
        upper, lower = deepened(knee - hip, "thigh"), deepened(ankle - knee, "shin")
        # The bend of the knee shows how the leg is rolled. A straight leg does not, so it follows the hips.
        short = (out["hips"] @ -UP).rotation_difference(upper) @ out["hips"] @ ACROSS
        axis = upper.cross(lower)
        if axis.dot(short) < 0:  # knees do not bend forwards, that is an error of the depth
            upper = lower = (upper + lower).normalized()
            axis = short
        else:
            axis = short.lerp(axis.normalized(), ramp(axis.length, 0.15, 0.5))
        out["thigh." + side], out["shin." + side] = between(upper, axis, -UP, ACROSS), between(lower, axis, -UP, ACROSS)
        # How high the toes are is seen well. Where they point is mostly a guess towards the camera, so it leans on the hips.
        toes = (at[TOE + i] - at[HEEL + i]).normalized()
        flat = Vector((toes.x, toes.y, 0)).normalized().lerp(ahead, 0.7).normalized() * math.sqrt(1 - min(toes.z ** 2, 0.9))
        out["foot." + side] = between(Vector((flat.x, flat.y, toes.z)), across, FRONT, ACROSS)
    return out


STANDING = {name: Quaternion() for name in ("hips", "thigh.L", "thigh.R", "shin.L", "shin.R", "foot.L", "foot.R")}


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


def tilt(way, seen):
    """The angle around the axis from right to left."""
    return math.atan2(ACROSS.dot(way.cross(seen)), way.dot(seen))


LINES = {name: FRONT if "foot" in name else -UP if "." in name else UP for name in ("chest", *STANDING)}
KEPT = {"head", "step.L", "step.R", "ray.L", "ray.R", *LINES}  # what the neutral pose is about


def only_steps(found):
    return {name: found[name] for name in ("step.L", "step.R")}


def upright(base):
    """How person and camera were turned at the neutral pose."""
    if "hips" not in base:
        return base["chest"]
    # Errors of the depth pull trunk and shins to different sides. The line from the ankles to the shoulders is straight.
    line = base["chest"] @ UP * 0.5
    for name in ("thigh.L", "thigh.R", "shin.L", "shin.R"):
        line += base[name] @ UP * 0.2
    return between(base["chest"] @ ACROSS, line, ACROSS, UP)


def steps(found, base, back):
    """Where the ankles are, counted from the neutral pose: to the side, back, and up."""
    start = back @ (base["step.L"] + base["step.R"]) / 2
    out = {side: back @ found["step." + side] - start for side in "LR"}  # by the size of the person: too far away for one who bows
    if "hips" not in base:  # nobody knows how the camera is turned, so all heights may be errors
        for spot in out.values():
            spot.z = 0
        return {"step." + side: spot for side, spot in out.items()}
    # The view of the camera meets the floor there. That needs a camera above the ankles and a person who does not jump.
    rays = {(side, now): back @ turns["ray." + side] for side in "LR" for now, turns in enumerate((base, found))}
    up = min(spot.z for spot in out.values())
    part = ramp(-start.z, 0.3, 0.7) * (1 - ramp(up, 0.08, 0.2)) if max(ray.z for ray in rays.values()) < -0.05 else 0
    if part:
        floor = {key: ray * (start.z / ray.z) for key, ray in rays.items()}
        for side in "LR":
            spot = floor[side, 1] - (floor["L", 0] + floor["R", 0]) / 2
            out[side] = out[side].lerp(Vector((spot.x, spot.y, up)), part)
    return {"step." + side: spot for side, spot in out.items()}


def neutral(found, base):
    """Undo how head and camera were turned when the neutral pose was taken. Arms out of the picture hang down."""
    back = upright(base).inverted() if "chest" in base else Quaternion()
    out = {name: back @ q for name, q in found.items() if "ray" not in name and "step" not in name}
    if "hips" in base:  # the person stood straight, whatever the depth says
        for name, way in LINES.items():
            if name in out:
                out[name] = out[name] @ Quaternion(ACROSS, -tilt(way, back @ base[name] @ way))
        if "chest" in found and "hips" not in found:  # without legs nobody knows whether the person bows
            out["chest"] = Quaternion(ACROSS, -tilt(UP, back @ found["chest"] @ UP)) @ back @ found["chest"]
    if "step.L" in found:
        out |= steps(found, base if "step.L" in base else only_steps(found), back)
    if "chest" in found:
        for side in "LR":
            if "forearm." + side not in found:
                out |= {name: q for name, q in RELAXED.items() if name.endswith("." + side)}
    if "head" in found:
        out["head"] = found["head"] @ base["head"].inverted() if "head" in base else found["head"]
    return out


def mirrored(found):
    swap = {"L": "R", "R": "L"}
    flip = lambda q: Vector((-q.x, q.y, q.z)) if len(q) == 3 else Quaternion((q.w, q.x, -q.y, -q.z))
    return {n[:-1] + swap[n[-1]] if n[-2] == "." else n: flip(q) for n, q in found.items()}


# --- the armature ------------------------------------------------------------------------------

STEMS = {
    "upper_arm": ("upperarm", "arm", "upperarm01", "shldrbend"),
    "forearm": ("lowerarm", "forearm", "lowerarm01", "forearmbend"),
    "hand": ("hand", "wrist"),
    "thigh": ("thigh", "upleg", "upperleg", "upperleg01"),
    "shin": ("calf", "shin", "leg", "lowerleg", "lowerleg01"),
    "foot": ("foot",),
}
NEXT = {"upper_arm": "forearm", "forearm": "hand", "thigh": "shin", "shin": "foot"}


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
    if {"thigh.L", "thigh.R"} <= set(out):  # the nearest bone that carries both legs and the head
        lines = [{b.name for b in armature.data.bones[out["thigh." + side][0]].parent_recursive} for side in "LR"]
        out["hips"] = [n for n in above if n in lines[0] and n in lines[1]][:1]
    out["neck"] = [n for n in reversed(above) if "neck" in n.lower()]
    out["chest"] = [n for n in above if re.search("spine|chest|abdomen", n.lower()) and n not in out.get("hips", ())][:3][::-1]
    out["head"] = [head.name] if head else []
    return {joint: found for joint, found in out.items() if found}


def tip(bone):
    return bone.children[0].head_local if len(bone.children) == 1 else bone.tail_local


def to_t_pose(armature, joints):
    """{joint of an arm or leg: rotation that brings its bone from the rest pose of this armature into the T-pose}"""
    base, out = armature.matrix_world.to_quaternion(), {}
    bone = lambda joint: armature.data.bones[joints[joint][0]]

    def along(joint):  # up to the next joint: in imported files the tips of bones may point anywhere
        after = NEXT.get(joint[:-2], "") + joint[-2:]
        return base @ ((bone(after).head_local if after in joints else tip(bone(joint))) - bone(joint).head_local)

    for joint in joints:
        if joint[-2] != ".":
            continue
        way = Vector((1 if joint[-1] == "L" else -1, 0, 0))
        if joint[:-2] in ("thigh", "shin"):
            way = -UP
        elif joint[:-2] == "foot":  # the sole is flat on the floor, whatever the bone does
            flat = along(joint)
            flat.z = 0
            out[joint] = flat.rotation_difference(FRONT)
            continue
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
    """({bone: its rotation}, {the hips: their location}) for the joints of one frame. aligned: from to_t_pose(), when many
    frames are solved."""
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
                turn = found.get("hips", Quaternion()).slerp(q, (i + 1) / len(names))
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
    if "hips" not in found or "hips" not in joints or not {"foot.L", "foot.R"} <= set(joints):
        return out, {}

    # Where the soles are while the hips stay in place: the lowest one goes to the floor.
    hips, world = armature.data.bones[joints["hips"][0]], armature.matrix_world
    height = lambda spot: (world @ spot).z

    def moved(bone, spot):
        """A spot of a bone at rest -> in the armature, with the new pose of the bones above it, up to the hips."""
        start = bone.head_local if bone == hips else moved(bone.parent, bone.head_local)
        return start + turned(bone) @ rest(bone).inverted() @ (spot - bone.head_local)

    soles, floor = [], min(height(p) for side in "LR" for p in ends(armature, joints["foot." + side][0]))
    up = world.inverted().to_3x3() @ UP
    for side in "LR":
        foot = armature.data.bones[joints["foot." + side][0]]
        for spot in ends(armature, foot.name):
            soles.append(height(moved(foot, spot - up * (height(spot) - floor))))
    offset, scale = Vector(), (height(hips.head_local) - floor) / TALL
    if "step.L" in found:  # the ankle of the lower foot goes to where the camera saw it, so it does not slide while the hips move
        feet = [armature.data.bones[joints["foot." + side][0]] for side in "LR"]
        middle = world @ ((feet[0].head_local + feet[1].head_local) / 2)
        now = [world @ moved(foot, foot.head_local) for foot in feet]
        left, right = (middle + found["step." + side] * scale - spot for side, spot in zip("LR", now))
        offset = left.lerp(right, ramp(now[0].z - now[1].z, -0.05 * scale, 0.05 * scale))
        jump = min(found["step.L"].z, found["step.R"].z)
        offset.z = jump * scale * ramp(jump, 0.08, 0.2)  # small heights are errors
    offset.z += floor - min(soles)
    return out, {hips.name: rest(hips).inverted() @ (world.inverted().to_3x3() @ offset)}


def ends(armature, foot):
    """The ankle and the ball of the foot, at rest."""
    bone = armature.data.bones[foot]
    return bone.head_local, tip(bone)


def apply(armature, head_bone, found):
    rotations, locations = solve(armature, find(armature, head_bone), found)
    for name, q in rotations.items():
        bones.set_rotation(armature.pose.bones[name], q)
    for name, spot in locations.items():
        armature.pose.bones[name].location = spot

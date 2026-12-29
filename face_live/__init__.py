# SPDX-License-Identifier: GPL-3.0-or-later
import csv
import json
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from functools import partial
from pathlib import Path

import bpy
import bpy.utils.previews
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

# Blender keeps the parts of a switched-off add-on in memory: a version installed then would run with old parts.
for part in [name for name in sys.modules if name.startswith(__name__ + ".")]:
    del sys.modules[part]
    globals().pop(part.rpartition(".")[2], None)

from . import autorig, body, bones, find_face, iphone, live, mcp_server, phone, qr, remote, rig, shapes, update


class State:
    server = None
    phone = None  # iphone.Receiver, while an iPhone may send
    app = None  # phone.PhoneServer, while the AnimationNoPro app may connect
    pictures = None  # previews collection with the QR code for the app
    sequence = 0  # frames received
    # "turns" are {"head": rotation, the joints named in body.py, and "step.L", "step.R": where the ankles are}
    raw = ({}, {})  # last unprocessed (values, turns)
    facing = {}  # last seen turns the neutral pose needs, which do not come with every frame
    neutral = ({}, {})
    smooth = None  # last applied (values, turns)
    take = None  # [(time, values, turns)], unprocessed, while recording
    posed = 0.0  # when the phone last saw the body
    stood = 0.0  # when it last saw the legs
    recorded = None  # (name of the take, its first and last time), waiting for its sound
    playing = False  # a take plays on the model, so live frames are not shown
    sound = ""  # name of the one that belongs to the video being processed
    rest = {}  # {(object name, bone name): rest rotation}
    message = ""
    newer = ""  # number of a newer add-on on GitHub
    edit = None  # the running expression edit, see FACELIVE_OT_edit
    search = None  # (face, frames of the pictures the capture page looks at now), while landmarks are looked for


# --- applying values ---------------------------------------------------------

def targets(props):
    parts = (props.face, props.eye_left, props.eye_right, props.teeth, props.tongue)
    return list(dict.fromkeys(o for o in parts if o))


def head_target(props):
    """The object or pose bone that receives the head rotation."""
    obj = props.head
    if obj and props.head_bone and obj.type == "ARMATURE":
        return obj.pose.bones.get(props.head_bone)
    return obj


def head_rotation(matrix):
    """MediaPipe matrix (column-major, Y up, Z to the camera) -> rotation of a face looking along -Y."""
    m = Matrix([[matrix[c * 4 + r] for c in range(3)] for r in range(3)])
    q = m.normalized().to_quaternion()
    return Quaternion((q.w, q.x, -q.z, q.y))


def swap_side(name):
    if name.endswith("Left"):
        return name[:-4] + "Right"
    if name.endswith("Right"):
        return name[:-5] + "Left"
    return name


def channel_map(props):
    return {c.name: c for c in props.channels}


def read_turns(matrix, pose):
    points, hands = pose or (None, {})
    turns = (body.turns(*points) if points else {}) | body.hands(hands)
    if matrix:
        turns["head"] = head_rotation(matrix)
    return turns


def normalized(props, values, turns, neutral):
    """Neutral pose, mirror and gain."""
    base, base_turns = neutral
    channels = channel_map(props)
    out = {}
    for name, value in values.items():
        rest = min(base.get(name, 0.0), 0.95)
        name = swap_side(name) if props.mirror else name
        gain = props.gain * (channels[name].gain if name in channels else 1.0)
        out[name] = min(max((value - rest) / (1.0 - rest) * gain, 0.0), 1.0)
    turns = body.neutral(turns, base_turns)
    return out, body.mirrored(turns) if props.mirror else turns


def blend(old, new, keep):
    """Exponential smoothing step between two (values, turns) frames."""
    values = {n: old[0].get(n, v) * keep + v * (1.0 - keep) for n, v in new[0].items()}
    turns = {n: body.mix(old[1][n], q, 1.0 - keep) if n in old[1] else q for n, q in new[1].items()}
    return values, old[1] | turns


AWAY = 0.5  # seconds after which a hand that is not seen follows its arm, and legs that are not seen stand


def gaps(seen, count):
    """[(sighting before or None, sighting after or None, the rows between them)]"""
    return [
        (a, b, range(0 if a is None else a + 1, count if b is None else b)) for a, b in zip([None, *seen], [*seen, None])
    ]


def fill_gaps(times, rows):
    """The phone looks at body and hands in turns, and less often than at the face. While somebody bows, the face is missing."""
    for a, b, between in gaps([i for i, (values, _) in enumerate(rows) if values], len(rows)):
        if a is not None or b is not None:
            old, new = (rows[a if a is not None else b][0], rows[b if b is not None else a][0])
            for i in between:
                part = 0 if a is None or b is None else (times[i] - times[a]) / (times[b] - times[a])
                rows[i] = {n: v + (new.get(n, v) - v) * part for n, v in old.items()}, rows[i][1]
    for name in {n for _, turns in rows for n in turns} - {"head"}:
        limb = name == "chest" or "arm" in name or "step" in name or name in body.STANDING
        for a, b, between in gaps([i for i, (_, turns) in enumerate(rows) if name in turns], len(rows)):
            inside = a is not None and b is not None
            start, end = rows[b if a is None else a][1][name], rows[a if b is None else b][1][name]
            short = between and times[between[-1] + (b is not None)] - times[between[0] - (a is not None)] < AWAY
            for i in between:
                if inside and (limb or short):
                    rows[i][1][name] = body.mix(start, end, (times[i] - times[a]) / (times[b] - times[a]))
                elif short or "step" in name:
                    rows[i][1][name] = start
                elif name in body.STANDING:  # before the legs come into the picture and after they left it
                    apart = abs(times[i] - times[b if a is None else a])
                    rows[i][1][name] = body.mix(start, body.STANDING[name], min(apart / AWAY, 1.0))
    for _, turns in rows:
        for side in "LR":
            if "forearm." + side in turns and "hand." + side not in turns:
                turns |= body.follow(turns, side)


def with_custom(props, values):
    """Add the custom expressions: strength x first channel x second channel."""
    out = dict(values)
    for c in props.custom:
        parts = [n for n in (c.first, c.second) if n != "NONE"]
        if parts and c.name not in out and all(n in values for n in parts):
            out[c.name] = min(c.gain * float(np.prod([values[n] for n in parts])), 1.0)
    return out


def expression_keys(props, obj):
    """{expression: shape key}, custom expressions included."""
    found = shapes.key_map(obj)
    blocks = obj.data.shape_keys.key_blocks if found or (obj and obj.type == "MESH" and obj.data.shape_keys) else {}
    return found | {c.name: blocks[c.name] for c in props.custom if c.name in blocks}


def target_keys(props, obj):
    """[(shape key, expressions that drive it)]. A name typed in the channel list wins over automatic matching."""
    found = expression_keys(props, obj)
    blocks = obj.data.shape_keys.key_blocks if obj.data.shape_keys else {}
    for name, channel in channel_map(props).items():
        if channel.target and channel.target in blocks:
            found[name] = blocks[channel.target]
    grouped = {}
    for name, key in found.items():
        grouped.setdefault(key.name, (key, []))[1].append(name)
    return list(grouped.values())


def key_value(names, values):
    """Several channels on one key (a single Blink, for example): the strongest wins. None when none is present."""
    return max((values[n] for n in names if n in values), default=None)


def moves_body(props):
    head = props.head
    return bool(props.body and head and head.type == "ARMATURE" and props.head_bone in head.data.bones)


def head_turn(props, delta):
    """The rotation to set on the head, on top of the one it had when Live started."""
    target = head_target(props)
    rest = State.rest.setdefault((props.head.name, props.head_bone), target.matrix_basis.to_quaternion())
    if isinstance(target, bpy.types.PoseBone):
        axes = props.head.matrix_world.to_quaternion() @ target.bone.matrix_local.to_quaternion()
        delta = axes.inverted() @ delta @ axes
    return delta @ rest


def active_rig(props):
    return props.rig if props.rig and props.rig.users_scene else None


def apply(props, values, turns=None):
    values = with_custom(props, values)
    panel = active_rig(props)
    if panel:
        for (control, axis), value in rig.to_controls(values, rig.extras(panel)).items():
            panel.pose.bones[control].location[axis] = value
    bones.apply(props.head, values)
    for obj in targets(props):
        for key, names in target_keys(props, obj):
            value = key_value(names, values)
            if value is not None:
                key.value = value
    if turns and moves_body(props):
        body.apply(props.head, props.head_bone, turns)
    elif turns and "head" in turns and head_target(props):
        bones.set_rotation(head_target(props), head_turn(props, turns["head"]))


# --- baking --------------------------------------------------------------------

def copy_action(id_data):
    """Work on a copy, so earlier takes and other animation stay available."""
    anim = id_data.animation_data or id_data.animation_data_create()
    old = anim.action
    if old:
        slot = anim.action_slot.identifier if anim.action_slot else None
        old.use_fake_user = True
        anim.action = old.copy()
        if slot:
            anim.action_slot = anim.action.slots[slot]


def find_curve(owner, prop, index=0):
    anim = owner.id_data.animation_data
    if not anim or not anim.action or not anim.action_slot:
        return None
    path = owner.path_from_id(prop)
    return next((
        found
        for layer in anim.action.layers
        for strip in layer.strips
        for bag in [strip.channelbag(anim.action_slot)] if bag
        for found in [bag.fcurves.find(path, index=index)] if found
    ), None)


def reduce_keys(frames, values, tolerance):
    """Drop keys that a straight line between the kept ones reproduces within tolerance."""
    x, y = np.asarray(frames, float), np.asarray(values, float)
    keep, spans = {0, len(x) - 1}, [(0, len(x) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        error = np.abs(np.interp(x[a + 1:b], x[[a, b]], y[[a, b]]) - y[a + 1:b])
        worst = int(error.argmax())
        if error[worst] > tolerance:
            middle = a + 1 + worst
            keep.add(middle)
            spans += [(a, middle), (middle, b)]
    kept = sorted(keep)
    return x[kept].tolist(), y[kept].tolist()


def bake_curve(owner, prop, index, frames, values, tolerance=0.0):
    if tolerance > 0:
        frames, values = reduce_keys(frames, values, tolerance)
    owner.keyframe_insert(prop, index=index, frame=frames[0])
    curve = find_curve(owner, prop, max(index, 0))
    points = curve.keyframe_points
    points.clear()
    points.add(len(frames))
    points.foreach_set("co", [c for pair in zip(frames, values) for c in pair])
    for point in points:
        point.interpolation = "LINEAR"
    curve.update()


def bake(props, take, fps, start):
    """take: [(seconds, values, turns)]"""
    frames = [start + (t - take[0][0]) * fps for t, _, _ in take]
    take = [(t, with_custom(props, values), turns) for t, values, turns in take]
    count = 0
    panel = active_rig(props)
    if panel:
        rows = [rig.to_controls(values, rig.extras(panel)) for _, values, _ in take]
        copy_action(panel)
        for control, axis in dict.fromkeys(slot for row in rows for slot in row):
            column = [row.get((control, axis), 0.0) for row in rows]
            bake_curve(panel.pose.bones[control], "location", axis, frames, column, props.reduce)
            count += 1
    for obj in targets(props) if not panel else ():
        used = [(k, names) for k, names in target_keys(props, obj) if any(n in v for _, v, _ in take for n in names)]
        if not used:
            continue
        copy_action(obj.data.shape_keys)
        for key, names in used:
            bake_curve(key, "value", -1, frames, [key_value(names, v) or 0.0 for _, v, _ in take], props.reduce)
            count += 1
    turned, places = solve_turns(props, frames, [turns for _, _, turns in take])
    posed = any(name in values for name in bones.load(props.head) for _, values, _ in take)
    if posed or turned:
        copy_action(props.head)
    if posed:
        count += bake_bones(props, [values for _, values, _ in take], frames)
    for target, keys in turned:
        rows, last = [], None
        for _, q in keys:
            if last:
                q.make_compatible(last)  # q and -q are the same rotation, but not to a curve between them
            last = q
            bones.set_rotation(target, q)
            quaternion = target.rotation_mode == "QUATERNION"
            rows.append(tuple(target.rotation_quaternion if quaternion else target.rotation_euler))
        for axis, column in enumerate(zip(*rows)):
            prop = "rotation_quaternion" if quaternion else "rotation_euler"
            bake_curve(target, prop, axis, [f for f, _ in keys], column, props.reduce)
            count += 1
    for bone, keys in places:
        for axis, column in enumerate(zip(*(spot for _, spot in keys))):
            bake_curve(bone, "location", axis, [f for f, _ in keys], column, props.reduce)
            count += 1
    return count


def solve_turns(props, frames, rows):
    """[(object or pose bone, [(frame, its rotation)])], and the same with the location of the hips"""
    out, places = {}, {}
    if moves_body(props):
        joints = body.find(props.head, props.head_bone)
        aligned = body.to_t_pose(props.head, joints)
        for frame, turns in zip(frames, rows):
            for found, kept in zip(body.solve(props.head, joints, turns, aligned), (out, places)):
                for name, value in found.items():
                    kept.setdefault(name, (props.head.pose.bones[name], []))[1].append((frame, value))
    elif head_target(props):
        keys = [(frame, head_turn(props, turns["head"])) for frame, turns in zip(frames, rows) if "head" in turns]
        if keys:
            out["head"] = head_target(props), keys
    return list(out.values()), list(places.values())


def bake_bones(props, rows, frames):
    names, table = bones.mix(props.head, rows)
    count = 0
    for i, name in enumerate(names):
        bone = props.head.pose.bones.get(name)
        if not bone:
            continue
        moved = np.abs(table[:, i]).max(axis=0) > 1e-7
        columns = []
        for numbers in table[:, i].tolist():
            bones.write(bone, numbers)
            quaternion = bone.rotation_mode == "QUATERNION"
            columns.append((*bone.location, *(bone.rotation_quaternion if quaternion else bone.rotation_euler), *bone.scale))
        columns = list(zip(*columns))
        turn = "rotation_quaternion" if quaternion else "rotation_euler"
        size = 4 if quaternion else 3
        for prop, first, length, used in (
            ("location", 0, 3, moved[:3]), (turn, 3, size, moved[3:6]), ("scale", 3 + size, 3, moved[6:]),
        ):
            for axis in range(length if used.any() else 0):
                bake_curve(bone, prop, axis, frames, columns[first + axis], props.reduce)
                count += 1
    return count


# --- takes: the raw capture, kept in the .blend so it can be retargeted again ------------------

TAKE_PREFIX = "FaceLive take"  # name of old takes


def store_take(frames, neutral):
    """frames: [(seconds, values, turns)]"""
    line = lambda *row: json.dumps(row, separators=(",", ":"))
    pack = lambda turns: {n: [round(v, 6) for v in q] for n, q in turns.items()}
    text = bpy.data.texts.new("Take")
    text.use_fake_user = True
    text["face_live_seconds"] = float(frames[-1][0] - frames[0][0])
    text.from_string("\n".join(
        [line(neutral[0], pack(neutral[1]))] + [line(round(t, 5), values, pack(turns)) for t, values, turns in frames]
    ))
    return text


def load_take(text):
    rows = [json.loads(line.body) for line in text.lines if line.body]
    # Takes made before version 0.5 only have the rotation of the head, as a list.
    read = lambda v: Vector(v) if len(v) == 3 else Quaternion(v)
    unpack = lambda q: {n: read(v) for n, v in (q if isinstance(q, dict) else {"head": q} if q else {}).items()}
    (values, turns), *frames = rows
    return [(t, v, unpack(q)) for t, v, q in frames], (values, unpack(turns))


def retarget(scene, text):
    """Bake a stored take on the current model with the current settings, starting at the current frame."""
    props = scene.face_live
    frames, neutral = load_take(text)
    if "step.L" not in neutral[1]:  # without a neutral pose the character starts where it stands
        neutral[1].update(next((body.only_steps(turns) for _, _, turns in frames if "step.L" in turns), {}))
    rows = [normalized(props, values, turns, neutral) for _, values, turns in frames]
    fill_gaps([t for t, _, _ in frames], rows)
    # Forward then backward, so smoothing does not delay the motion.
    for order in (range(1, len(rows)), range(len(rows) - 2, -1, -1)):
        for i in order:
            rows[i] = blend(rows[i - order.step], rows[i], props.smoothing)
    take = [(t, *row) for (t, _, _), row in zip(frames, rows)]
    text["face_live_seconds"] = float(frames[-1][0] - frames[0][0])
    text["face_live_start"] = scene.frame_current
    for other in bpy.data.texts:
        if is_take(None, other):
            other["face_live_shown"] = props.face.name if props.face and other == text else ""
    place_sound(scene, text)
    return bake(props, take, scene_fps(scene), scene.frame_current)


def place_sound(scene, text):
    """Put the voice of the take under it on the timeline, instead of the one of the take shown before."""
    sound = text.get("face_live_sound")
    editor = scene.sequence_editor_create() if sound else scene.sequence_editor
    for strip in [s for s in editor.strips if s.get("face_live")] if editor else ():
        editor.strips.remove(strip)
    if not sound:
        return
    packed = sound.packed_file
    path = Path(tempfile.mkdtemp()) / "voice.wav" if packed else Path(bpy.path.abspath(sound.filepath))
    if packed:
        path.write_bytes(packed.data)
    try:
        channel = max((s.channel for s in editor.strips), default=0) + 1
        strip = editor.strips.new_sound(sound.name, str(path), channel, scene.frame_current)
    except RuntimeError:
        return  # the video file was moved
    finally:
        if packed:
            shutil.rmtree(path.parent, ignore_errors=True)
    copy, strip.sound = strip.sound, sound
    if copy != sound and not copy.users:
        bpy.data.sounds.remove(copy)
    strip["face_live"] = True
    scene.sync_mode = "AUDIO_SYNC"  # lips and voice stay together, slow computers skip frames


def store_voice(text, voice, first, last):
    """Cut the sound to the take and keep it in the .blend."""
    began, rate, samples = voice
    skip = round((first - began) * rate) * 2
    sound = bytes(-skip) + samples if skip < 0 else samples[skip:]
    sound = sound[:round((last - first) * rate) * 2]
    if not sound:
        return
    folder = Path(tempfile.mkdtemp())
    with wave.open(str(folder / "voice.wav"), "wb") as file:
        file.setparams((1, 2, rate, 0, "NONE", ""))
        file.writeframes(sound)
    data = bpy.data.sounds.load(str(folder / "voice.wav"))
    data.pack()
    data.name = text.name + " voice"
    text["face_live_sound"] = data
    shutil.rmtree(folder, ignore_errors=True)


def is_shown(props, text):
    """This take is the animation on the current model."""
    return bool(props.face and text.get("face_live_shown") == props.face.name)


def show_take(scene, text):
    """Put the take on the model, unless it is there already. Returns its first and last frame."""
    if not is_shown(scene.face_live, text):
        if "face_live_start" in text:
            scene.frame_set(text["face_live_start"])
        retarget(scene, text)
    start = text["face_live_start"]
    return start, start + max(1, round(text["face_live_seconds"] * scene_fps(scene)))


def screen_playing():
    return any(w.screen.is_animation_playing for w in bpy.context.window_manager.windows)


def play(scene, on):
    """Play the take on the model, over and over, or go back to the live face."""
    props, text = scene.face_live, scene.face_live.take
    if on:
        autorig.free(props.head)
        start, end = show_take(scene, text)
        scene.use_preview_range = True
        scene.frame_preview_start, scene.frame_preview_end = start, end
    elif State.playing:
        start = scene.frame_preview_start
        scene.use_preview_range = False
    else:
        return
    State.playing = on
    windows = bpy.context.window_manager.windows
    if windows and screen_playing() != on:
        with bpy.context.temp_override(window=windows[0]):
            bpy.ops.screen.animation_play()
    scene.frame_set(start)
    State.message = "Playing the take" if on else "Live"


def finish_take(scene, frames, neutral, sound=None):
    text = store_take(frames, neutral)
    if sound:
        text["face_live_sound"] = sound
    scene.face_live.take = text
    count = retarget(scene, text)
    if count:
        State.message = f"Baked {len(frames)} frames to {count} channels"
    else:
        State.message = f"Stored {len(frames)} frames, the model has no matching shape keys or bone poses"
    return count


def scene_fps(scene):
    return scene.render.fps / scene.render.fps_base


# --- live ------------------------------------------------------------------------

def toggle_record(scene):
    server = State.server
    if State.take is None:
        play(scene, False)
        autorig.free(scene.face_live.head)
        State.take, State.recorded = [], None
        server.voices.clear()
        server.recording = True
        State.message = "Recording..."
        return
    take, State.take = State.take, None
    server.recording = False
    if not take:
        State.message = "No frames were received to record"
        return
    finish_take(scene, take, State.neutral)
    State.recorded = scene.face_live.take.name, take[0][0], take[-1][0]
    play(scene, True)


def tick():
    server = State.server
    if not server:
        return None
    scene = bpy.context.scene
    props = scene.face_live
    if State.playing and props.take and not is_shown(props, props.take):
        play(scene, True)  # another one was chosen in the list
    server.take = props.take.name if props.take else ""
    server.fps, server.message, server.playing = scene_fps(scene), State.message, State.playing
    server.face = props.face.name if props.face else ""
    if State.app:
        server.details = autorig.for_phone(scene) | {
            "takes": [[t.name, round(t.get("face_live_seconds", 0), 1)] for t in bpy.data.texts if is_take(None, t)]}
    fresh = [server.frames.popleft() for _ in range(len(server.frames))]
    for arrived, values, matrix, pose in fresh:
        State.raw = (values, read_turns(matrix, pose))
        State.facing |= {n: q for n, q in State.raw[1].items() if n in body.KEPT}
        if "step.L" in State.raw[1] and "step.L" not in State.neutral[1]:  # without a neutral pose it starts where it stands
            State.neutral[1].update(body.only_steps(State.raw[1]))
        frame = normalized(props, *State.raw, State.neutral)
        if pose and pose[0]:
            State.posed = arrived
        elif State.posed and arrived - State.posed > 1:
            frame = frame[0], body.RELAXED | frame[1]
        if "hips" in frame[1]:
            State.stood = arrived
        elif State.stood and arrived - State.stood > AWAY:
            State.facing = {n: q for n, q in State.facing.items() if n in ("head", "chest")}
            frame = frame[0], body.STANDING | frame[1]
        for side in "LR":
            known = (State.smooth[1] if State.smooth else {}) | frame[1]
            if "hand." + side in frame[1]:
                State.held[side] = arrived
            elif "forearm." + side in known and arrived - State.held.get(side, 0) > AWAY:
                frame = frame[0], frame[1] | body.follow(known, side)
        State.smooth = blend(State.smooth, frame, props.smoothing) if State.smooth else frame
        if State.take is not None:
            State.take.append((arrived, *State.raw))
    if fresh:
        if not State.playing:
            apply(props, *State.smooth)
        if not State.sequence:
            State.message = "Receiving" + (f" from {State.phone.sender}" if State.phone and State.phone.sender else "")
            redraw()
        State.sequence += len(fresh)
    while server.commands:
        command = server.commands.popleft()
        if command == "neutral":
            State.neutral = State.raw[0] or State.neutral[0], dict(State.facing)
            State.message = "Neutral pose set"
        elif command == "play":
            if State.playing or (props.take and State.take is None):
                play(scene, not State.playing)
        else:
            toggle_record(scene)
        redraw()
    while server.takes:
        play(scene, False)
        frames = [(t, values, read_turns(m, pose)) for t, values, m, pose in server.takes.popleft()]
        finish_take(scene, frames, State.neutral, bpy.data.sounds.get(State.sound))
        State.sound = ""
        redraw()
    if State.search and server.job and server.faces:
        look_closer(bpy.context)
        redraw()
    if server.voices and State.recorded:  # it arrives a moment after the last picture
        name, first, last = State.recorded
        State.recorded, text = None, bpy.data.texts.get(name)
        if text:
            store_voice(text, server.voices.pop(), first, last)
        if text and is_shown(props, text):
            now = scene.frame_current
            scene.frame_set(text["face_live_start"])
            place_sound(scene, text)
            scene.frame_set(now)
        redraw()
    while server.calls:
        item = server.calls.popleft()
        try:
            item[3] = remote.call(item[0], item[1])
        finally:
            item[3] = item[3] or {"error": "The tool failed, see Blender's console"}
            item[2].set()
        redraw()
    return 1 / 60


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def start_live(port):
    State.server = live.Server(port)
    State.sequence, State.raw, State.neutral = 0, ({}, {}), ({}, {})
    State.smooth, State.take, State.rest = None, None, {}
    State.facing = {}
    State.posed, State.stood, State.held, State.recorded, State.playing, State.sound = 0.0, 0.0, {}, None, False, ""
    State.message = "Waiting for frames"
    bpy.app.timers.register(tick, persistent=True)


def stop_live():
    server, State.server = State.server, None
    receiver, State.phone = State.phone, None
    if receiver:
        receiver.close()
    app, State.app = State.app, None
    if app:
        app.close()
        bpy.utils.previews.remove(State.pictures)
        State.pictures = None
    if server:
        if server.control:
            mcp_server.CONTROL.unlink(missing_ok=True)
        server.close()
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)


# --- operators ---------------------------------------------------------------------

APP = "app.facelive.mocap"  # Android package, see android/AndroidManifest.xml


def landmark_empties(face):
    return {c["face_live"]: c for c in face.children if "face_live" in c}


def place_landmark(context, face, name, position):
    empty = landmark_empties(face).get(name)
    if not empty:
        empty = bpy.data.objects.new("FL_" + name, None)
        empty["face_live"] = name
        empty.empty_display_type = "SPHERE"
        empty.empty_display_size = 1.0
        empty.show_in_front = True
        context.scene.collection.objects.link(empty)
        empty.parent = face
        empty.matrix_parent_inverse = face.matrix_world.inverted()
    size = max(face.dimensions) * 0.008
    empty.matrix_basis = Matrix.LocRotScale(position, None, Vector((size,) * 3))


def neutral_tree(context, face):
    """Surface of the face at rest, in object space. Animation or live values must not move the landmarks."""
    pinned = face.show_only_shape_key, face.active_shape_key_index
    face.show_only_shape_key, face.active_shape_key_index = True, 0
    context.view_layer.update()
    try:
        return BVHTree.FromObject(face, context.evaluated_depsgraph_get())
    finally:
        face.show_only_shape_key, face.active_shape_key_index = pinned
        context.view_layer.update()


STEPS = [(n, label, False) for n, label in shapes.CENTER] + [(n, label, True) for n, label in shapes.SIDE]


class FACELIVE_OT_landmarks(bpy.types.Operator):
    """Click the points one by one on the character's left half (+X side); the other half is mirrored"""
    bl_idname = "face_live.landmarks"
    bl_label = "Place Landmarks"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        face = context.scene.face_live.face
        ready = face and context.area and context.area.type == "VIEW_3D" and context.mode == "OBJECT"
        return bool(ready and not State.edit)

    def invoke(self, context, event):
        self.face = context.scene.face_live.face
        self.tree = neutral_tree(context, self.face)
        self.area = context.area
        self.step = 0
        self.center = 0.0
        self.show()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def show(self, note=""):
        _, label, side = STEPS[self.step]
        where = " on the character's LEFT side" if side else ""
        self.area.header_text_set(
            f"{note}[{self.step + 1}/{len(STEPS)}] Click the {label}{where}   |   Backspace: go back   |   Esc: exit"
        )

    def finish(self, result):
        self.area.header_text_set(None)
        return {result}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            return self.finish("FINISHED" if self.step else "CANCELLED")
        if event.type == "BACK_SPACE" and event.value == "PRESS":
            self.step = max(self.step - 1, 0)
            self.show()
            return {"RUNNING_MODAL"}
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"}

        inside = lambda r: 0 <= event.mouse_x - r.x < r.width and 0 <= event.mouse_y - r.y < r.height
        window = next(r for r in self.area.regions if r.type == "WINDOW")
        if not inside(window) or any(inside(r) for r in self.area.regions if r.type != "WINDOW"):
            return {"PASS_THROUGH"}
        mouse = (event.mouse_x - window.x, event.mouse_y - window.y)
        view = self.area.spaces.active.region_3d
        origin = view3d_utils.region_2d_to_origin_3d(window, view, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(window, view, mouse)
        problem = self.place(context, origin, direction)
        if self.step == len(STEPS):
            self.report({"INFO"}, "All landmarks placed. You can move any of them before generating shape keys")
            return self.finish("FINISHED")
        self.show(problem)
        return {"RUNNING_MODAL"}

    def place(self, context, origin, direction):
        """Ray in world space. Returns a problem to show, or an empty string."""
        world = self.face.matrix_world
        to_local = world.inverted()
        hit = self.tree.ray_cast(to_local @ origin, (to_local.to_3x3() @ direction).normalized())[0]
        if hit is None:
            return "That missed the face. "
        hit = world @ hit
        name, _, side = STEPS[self.step]
        if name == "lip_up":
            self.center = hit.x
        if not side:
            place_landmark(context, self.face, name, hit)
        else:
            if hit.x <= self.center:
                return "That is the character's RIGHT side. "
            mirrored = Vector((2 * self.center - hit.x, hit.y, hit.z))
            place_landmark(context, self.face, name + "_Left", hit)
            place_landmark(context, self.face, name + "_Right", world @ self.tree.find_nearest(to_local @ mirrored)[0])
        self.step += 1
        return ""


def look_for_face(context, views):
    """Hand pictures of the model to the capture page; look_closer goes on when it has answered."""
    p = context.scene.face_live
    State.server.start_pictures(find_face.photograph(p.face, p.head, views))
    State.search = p.face, [frame for _, frame in views]


def look_closer(context):
    """The page has found faces in the pictures: take close ones, or place the landmarks when these were the close ones."""
    p, server = context.scene.face_live, State.server
    (face, frames), found = State.search, server.faces
    State.search = server.faces = None
    try:
        if p.face != face:
            raise ValueError("Another face was chosen meanwhile")
        if len(frames) > 2:
            return look_for_face(context, find_face.close_views(face, p.head, frames, found))
        find_face.place(face, p.head, frames, found)
        find_face.choose_parts(context.scene)
        server.progress = ("done", "Landmarks found. Check them, move wrong ones, then Generate")
    except (ValueError, RuntimeError, ReferenceError) as error:
        server.progress = ("error", str(error))
        return
    try:
        bpy.ops.ed.undo_push(message="Find Landmarks")
    except RuntimeError:
        pass  # no undo stack in background mode


class FACELIVE_OT_find(bpy.types.Operator):
    """Find all landmarks on a human face without clicks. A browser page opens and looks at pictures of the model, nothing leaves this computer"""
    bl_idname = "face_live.find"
    bl_label = "Find Landmarks"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.face_live.face and context.mode == "OBJECT" and not State.edit and State.take is None)

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        server = State.server
        if server.progress[0] in ("waiting", "running") and server.page_open():
            self.report({"ERROR"}, "The capture page is still busy with another job")
            return {"CANCELLED"}
        play(context.scene, False)
        look_for_face(context, find_face.first_views(context.scene.face_live.face))
        if not server.page_open():
            bpy.ops.wm.url_open(url=server.url)
        return {"FINISHED"}


class FACELIVE_OT_generate(bpy.types.Operator):
    """Create the 52 ARKit shape keys from the landmarks"""
    bl_idname = "face_live.generate"
    bl_label = "Generate 52 Shape Keys"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.face_live.face and context.mode == "OBJECT" and not State.edit)

    def execute(self, context):
        p = context.scene.face_live
        context.view_layer.update()
        landmarks = {n: e.matrix_world.translation.copy() for n, e in landmark_empties(p.face).items()}
        found = {}
        try:
            count = shapes.generate(
                p.face, landmarks, {"Left": p.eye_left, "Right": p.eye_right}, p.teeth, p.tongue,
                p.strength, p.overwrite, found,
            )
            if p.head and p.head.get("autorig") in ("HUMAN", "BUST"):
                autorig.add_face_bones(context, p.head, p.face, landmarks, found)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        note = "" if count else " (they exist already, enable Overwrite to redo them)"
        if len(found["eyes"]) < 2:
            note += ". No eyes found: choose them under 1. Model, then generate again with Overwrite"
        self.report({"INFO"}, f"Wrote {count} shape keys{note}")
        return {"FINISHED"}


def ensure_live(operator, context):
    port = context.scene.face_live.port
    try:
        if not State.server:
            start_live(port)
    except OSError as error:
        operator.report({"ERROR"}, f"Could not open port {port}: {error}")
    return bool(State.server)


def start_video(context, path, neutral=None, region=None, audio=True):
    """Send a video file to the capture page; the take is baked at the current frame when it finishes."""
    file = Path(bpy.path.abspath(path))
    if file.suffix.lower() not in {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}:
        raise ValueError(f"Not a video file: {file.name}")
    if not file.is_file():
        raise ValueError(f"No such file: {file}")
    if neutral is not None and not 0 <= float(neutral) < 86400:
        raise ValueError("neutral_time must be a time in seconds")
    if region is not None and (len(region) != 3 or not all(0 < float(v) <= 1 for v in region)):
        raise ValueError("region must be [center_x, center_y, size], each above 0 and up to 1")
    server = State.server
    if server.progress[0] in ("waiting", "running") and server.page_open():
        raise ValueError("Another video is being processed")
    play(context.scene, False)
    State.neutral, State.smooth = ({}, {}), None
    server.start_job(str(file), neutral, region, bool(context.scene.face_live.body))
    State.sound = add_audio(context.scene, file) if audio else ""
    if not server.page_open():
        bpy.ops.wm.url_open(url=server.url)


def add_audio(scene, file):
    """Put the video's sound on the timeline at the current frame. Videos without sound are fine."""
    strips = scene.sequence_editor_create().strips
    for strip in [s for s in strips if s.get("face_live")]:
        strips.remove(strip)
    try:
        strip = strips.new_sound(file.name, str(file), max((s.channel for s in strips), default=0) + 1, scene.frame_current)
    except RuntimeError:
        return ""
    strip["face_live"] = True
    return strip.sound.name


def hide_default_cube(scene):
    """The cube of a new scene would cover the sample."""
    cube = scene.objects.get("Cube")
    if cube and cube.type == "MESH" and len(cube.data.vertices) == 8 and cube.matrix_world == Matrix() and not cube.animation_data:
        cube.hide_set(True)
        cube.hide_render = True


def use_model(scene, meshes, face, head, bone):
    """Capture this model from now on."""
    props = scene.face_live
    play(scene, False)
    if props.face != face:
        props.channels.clear()
    props.face, props.head, props.head_bone, props.body = face, head, bone, True
    for part in ("eye_left", "eye_right", "teeth", "tongue"):
        if getattr(props, part) not in meshes:
            setattr(props, part, None)
    State.smooth, State.rest = None, {}
    for collection in scene.collection.children:  # a sample would stand in the same place
        if collection.get("face_live_sample") and face.name not in collection.all_objects:
            collection.hide_viewport = collection.hide_render = True


def add_sample(scene, kind):
    """Bring in a sample character, or show the one that is there, and choose it as the model."""
    props, wanted = scene.face_live, None
    for collection in scene.collection.children:
        if collection.get("face_live_sample"):
            collection.hide_viewport = collection.hide_render = collection["face_live_sample"] != kind
            if collection["face_live_sample"] == kind:
                wanted = collection
    if not wanted:
        with bpy.data.libraries.load(str(Path(__file__).with_name(f"sample_{kind}.blend"))) as (inside, chosen):
            chosen.collections = inside.collections[:1]
        wanted = chosen.collections[0]
        wanted["face_live_sample"] = kind
        scene.collection.children.link(wanted)
        hide_default_cube(scene)
    props.face = next(o for o in wanted.objects if o.type == "MESH" and o.data.shape_keys)
    props.eye_left = props.eye_right = props.teeth = props.tongue = props.rig = None
    props.head = next(o for o in wanted.objects if o.type == "ARMATURE")
    props.head_bone, props.body = "head", True
    props.channels.clear()
    State.smooth, State.rest = None, {}
    if not is_shown(props, props.take) if props.take else True:
        body.apply(props.head, props.head_bone, body.RELAXED)
    return props.face


class FACELIVE_OT_sample(bpy.types.Operator):
    """Add a ready character that moves with your face, head and arms, and choose it as the model"""
    bl_idname = "face_live.sample"
    bl_label = "Sample Character"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(name="Character", items=[("man", "Man", ""), ("woman", "Woman", "")])

    @classmethod
    def poll(cls, context):
        return not State.edit and State.take is None and context.mode == "OBJECT"

    def execute(self, context):
        play(context.scene, False)
        face = add_sample(context.scene, self.kind)
        space = context.space_data
        if space and space.type == "VIEW_3D":
            space.shading.type = "MATERIAL"
            view = space.region_3d
            view.view_perspective = "PERSP"
            view.view_rotation = Euler((1.5708, 0, 0)).to_quaternion()
            top = max(v.co.z for v in face.data.vertices)
            view.view_location = face.matrix_world @ Vector((0, 0, top - 0.33))
            view.view_distance = 1.6
        return {"FINISHED"}


class FACELIVE_OT_play(bpy.types.Operator):
    """Play the chosen take on the model, over and over. Press again to go back to the live face"""
    bl_idname = "face_live.play"
    bl_label = "Play Take"

    @classmethod
    def poll(cls, context):
        return State.playing or (context.scene.face_live.take and context.scene.face_live.face and State.take is None and not State.edit)

    def execute(self, context):
        try:
            play(context.scene, not State.playing)
        except (ValueError, TypeError, IndexError) as error:
            self.report({"ERROR"}, f"The take is damaged: {error}")
            return {"CANCELLED"}
        return {"FINISHED"}


class FACELIVE_OT_take_remove(bpy.types.Operator):
    """Delete the chosen take and its voice. Animation already on the model stays"""
    bl_idname = "face_live.take_remove"
    bl_label = "Delete Take"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene.face_live.take and State.take is None

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        play(context.scene, False)
        p = context.scene.face_live
        text, sound = p.take, p.take.get("face_live_sound")
        bpy.data.texts.remove(text)
        if sound and sound.packed_file and not any(s.type == "SOUND" and s.sound == sound for s in all_strips(context.scene)):
            bpy.data.sounds.remove(sound)
        p.take = next((t for t in reversed(bpy.data.texts) if is_take(None, t)), None)
        return {"FINISHED"}


def all_strips(scene):
    return scene.sequence_editor.strips_all if scene.sequence_editor else ()


class FACELIVE_OT_export(bpy.types.Operator, ExportHelper):
    """Save the chosen take as an MP4 video with its voice, seen the way this view shows it now"""
    bl_idname = "face_live.export"
    bl_label = "Export Video"
    filename_ext = ".mp4"
    filter_glob: StringProperty(default="*.mp4", options={"HIDDEN"})
    size: EnumProperty(name="Size", items=[
        ("1080x1080", "Square 1080 x 1080", ""), ("1920x1080", "Wide 1920 x 1080", ""), ("1080x1920", "Tall 1080 x 1920", "Phones, stories and reels"),
    ])

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return bool(FACELIVE_OT_play.poll(context) and context.scene.face_live.take and space and space.type == "VIEW_3D")

    def execute(self, context):
        play(context.scene, False)
        try:
            export_video(context, self.filepath, *map(int, self.size.split("x")))
        except (RuntimeError, ValueError, TypeError, IndexError) as error:
            self.report({"ERROR"}, f"Could not make the video: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved {self.filepath}")
        return {"FINISHED"}


def export_video(context, path, width, height):
    scene, space = context.scene, context.space_data
    start, end = show_take(scene, scene.face_live.take)
    render, image, video = scene.render, scene.render.image_settings, scene.render.ffmpeg
    region, view = next(r for r in context.area.regions if r.type == "WINDOW"), space.region_3d
    zoom = max(region.width, region.height) / region.height * height / max(width, height)  # as much from top to bottom as in the view
    framing = {"PERSP": (space, "lens", min(space.lens * zoom, 250)), "ORTHO": (view, "view_distance", view.view_distance / zoom)}
    wanted = [
        (render, "filepath", path), (render, "use_file_extension", False),
        (render, "resolution_x", width), (render, "resolution_y", height), (render, "resolution_percentage", 100),
        (scene, "use_preview_range", False), (scene, "frame_start", start), (scene, "frame_end", end), (scene, "frame_step", 1),
        *([(image, "media_type", "VIDEO")] if hasattr(image, "media_type") else []), (image, "file_format", "FFMPEG"),
        (video, "format", "MPEG4"), (video, "codec", "H264"), (video, "constant_rate_factor", "HIGH"), (video, "audio_codec", "AAC"),
        (space.overlay, "show_overlays", False), (space, "show_gizmo", False),
        *([framing[view.view_perspective]] if view.view_perspective in framing else []),
    ]
    now = scene.frame_current
    before = [(owner, name, getattr(owner, name)) for owner, name, _ in wanted]
    try:
        for owner, name, value in wanted:
            setattr(owner, name, value)
        bpy.ops.render.opengl(animation=True, view_context=True)
    finally:
        for owner, name, value in before:  # same order: an end before the start would push the start away
            setattr(owner, name, value)
        scene.frame_set(now)


class FACELIVE_OT_video(bpy.types.Operator, ImportHelper):
    """Capture the face in a video file and bake it on the model from the current frame, with sound"""
    bl_idname = "face_live.video"
    bl_label = "Capture from Video"
    filter_glob: StringProperty(default="*.mp4;*.mov;*.webm;*.mkv;*.m4v;*.avi", options={"HIDDEN"})
    use_neutral: BoolProperty(name="Use Neutral Pose", default=True)
    neutral: FloatProperty(name="Neutral at (s)", default=0.0, min=0.0, description="Second of the video where the face is relaxed")
    audio: BoolProperty(name="Add Sound", default=True)

    @classmethod
    def poll(cls, context):
        return not State.edit

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        try:
            start_video(context, self.filepath, self.neutral if self.use_neutral else None, None, self.audio)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def blender_python():
    """The Python that ships with Blender: the user needs nothing else installed."""
    for name in ("python.exe", "python3", f"python{sys.version_info[0]}.{sys.version_info[1]}"):
        found = Path(sys.prefix) / "bin" / name
        if found.is_file():
            return str(found)
    return shutil.which("python3") or shutil.which("python") or "python"


class FACELIVE_OT_claude(bpy.types.Operator):
    """Let Claude control AnimationNoPro on this computer, and copy the setup command to the clipboard (run it once)"""
    bl_idname = "face_live.claude"
    bl_label = "Connect Claude"

    @classmethod
    def poll(cls, context):
        return not (State.server and State.server.control)

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        server = State.server
        token = secrets.token_urlsafe(24)
        try:
            mcp_server.CONTROL.parent.mkdir(exist_ok=True)
            mcp_server.CONTROL.write_text(json.dumps({"port": server.server_port, "token": token}), "utf-8")
        except OSError as error:
            self.report({"ERROR"}, f"Could not write {mcp_server.CONTROL}: {error}")
            return {"CANCELLED"}
        server.control = token
        context.window_manager.clipboard = (
            f'claude mcp add --scope user animationnopro "{blender_python()}" "{mcp_server.__file__}"'
        )
        self.report({"INFO"}, "Claude may connect. First time: paste the clipboard into a terminal, then restart Claude")
        return {"FINISHED"}


class FACELIVE_OT_live(bpy.types.Operator):
    """Start or stop receiving live face data"""
    bl_idname = "face_live.live"
    bl_label = "Toggle Live"

    @classmethod
    def poll(cls, context):
        return not State.edit

    def execute(self, context):
        props = context.scene.face_live
        if State.server:
            if State.take:
                toggle_record(context.scene)
            play(context.scene, False)
            stop_live()
            relaxed = body.RELAXED if moves_body(props) else {}
            apply(props, dict.fromkeys(shapes.ARKIT, 0.0), relaxed | {"head": Quaternion()} if State.rest or relaxed else None)
            return {"FINISHED"}
        return {"FINISHED"} if ensure_live(self, context) else {"CANCELLED"}


class FACELIVE_OT_browser(bpy.types.Operator):
    """Start Live and open the capture page on this computer: webcam, video file or the RGB MoCap window (Chrome or Edge)"""
    bl_idname = "face_live.browser"
    bl_label = "Webcam or RGB MoCap Window"

    @classmethod
    def poll(cls, context):
        return not State.edit

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        bpy.ops.wm.url_open(url=State.server.url)
        return {"FINISHED"}


def start_app():
    if not State.app:
        State.app = phone.PhoneServer(State.server)
        side, pixels = qr.pixels(qr.qr(State.app.link))
        State.pictures = bpy.utils.previews.new()
        picture = State.pictures.new("qr")
        picture.image_size = side, side
        picture.image_pixels_float = pixels
    return State.app


class FACELIVE_OT_app(bpy.types.Operator):
    """Start Live and show a QR code. Scan it with the AnimationNoPro app to connect over Wi-Fi, or with the phone's camera to get the app"""
    bl_idname = "face_live.app"
    bl_label = "Android App (Wi-Fi)"

    @classmethod
    def poll(cls, context):
        return not State.edit

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        try:
            app = start_app()
        except OSError as error:
            self.report({"ERROR"}, f"Could not open port {phone.PORT}: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, "Scan the QR code in the panel with the AnimationNoPro app. No app yet? Scan it with the phone's camera")
        return {"FINISHED"}


class FACELIVE_OT_android(bpy.types.Operator):
    """Connect the Android phone on the USB cable: installs or updates the AnimationNoPro app, opens it and pairs it (needs USB debugging)"""
    bl_idname = "face_live.android"
    bl_label = "Android App (USB)"

    @classmethod
    def poll(cls, context):
        return not State.edit

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        adb = context.scene.face_live.adb or shutil.which("adb")
        if not adb:
            self.report({"ERROR"}, "adb was not found. Set the path to adb in the AnimationNoPro panel")
            return {"CANCELLED"}

        def run(*args, timeout=20):
            done = subprocess.run(
                [bpy.path.abspath(adb), *args], capture_output=True, text=True, errors="replace", timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if done.returncode:
                raise OSError((done.stderr or done.stdout).strip())
            return done.stdout

        try:
            app = start_app()
            port = f"tcp:{phone.PORT}"
            run("reverse", port, port)
            try:
                run("install", "-r", str(phone.APK), timeout=120)  # -r also updates it
            except OSError as error:
                if "VERSION_DOWNGRADE" not in str(error):  # the phone may have a newer one from GitHub
                    raise
            run("shell", "am", "start", "-n", f"{APP}/.Main", "--es", "code", app.code)
        except (OSError, subprocess.TimeoutExpired) as error:
            self.report({"ERROR"}, f"Android phone: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, "Opened the AnimationNoPro app on the phone")
        return {"FINISHED"}


def start_phone(props):
    """Listen to iPhone apps. Returns what the user has to do on the phone."""
    if State.phone:
        State.phone.close()
        State.phone = None
    State.phone = iphone.Receiver(State.server.push, props.iphone.strip())
    State.sequence = 0
    State.message = "Waiting for the iPhone"
    note = f"Live Link Face: add the target {State.phone.own}, port 11111"
    if not State.phone.address:
        note += ". For iFacialMocap, enter the iPhone's address in the panel first"
    if State.phone.busy:
        note += f". Another program uses port {State.phone.busy[0]}"
    return note


class FACELIVE_OT_iphone(bpy.types.Operator):
    """Start Live and receive from Live Link Face or iFacialMocap on an iPhone in the same Wi-Fi network"""
    bl_idname = "face_live.iphone"
    bl_label = "iPhone App"

    @classmethod
    def poll(cls, context):
        return not State.edit

    def execute(self, context):
        if not ensure_live(self, context):
            return {"CANCELLED"}
        try:
            note = start_phone(context.scene.face_live)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, f"Could not listen for the iPhone: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, note)
        return {"FINISHED"}


class FACELIVE_OT_command(bpy.types.Operator):
    """Take the neutral pose, or start and stop recording"""
    bl_idname = "face_live.command"
    bl_label = "Live Command"
    command: StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return bool(State.server)

    def execute(self, context):
        if self.command not in live.COMMANDS:
            return {"CANCELLED"}
        State.server.commands.append(self.command)
        return {"FINISHED"}


# --- expression editor --------------------------------------------------------------

def edit_handles(face):
    return {c["face_live_edit"]: c for c in face.children if "face_live_edit" in c}


def key_coords(key):
    coords = np.empty(len(key.data) * 3, dtype=np.float32)
    key.data.foreach_get("co", coords)
    return coords.reshape(-1, 3)


def store_coords(face, key, coords):
    key.data.foreach_set("co", coords.astype(np.float32).ravel())
    face.data.update()


def handle_offsets(edit, handles):
    """World offset of every handle, one row each, in the order of the weight matrix."""
    rows = {n: np.array(h.matrix_world.translation) - edit["start"][n] for n, h in handles.items()}
    if edit["symmetric"]:
        for name in edit["order"]:
            if name.endswith("_Right"):
                rows[name] = rows[swap_side(name)] * (-1, 1, 1)
    return np.array([rows[n] for n in edit["order"]])


def deform(edit, face, original, offsets):
    to_local = np.array(face.matrix_world.to_3x3().inverted())
    return original + edit["weights"] @ offsets @ to_local.T


def edit_tick():
    """Follow the handles while they are dragged. Undo moves them too, so nothing else needs tracking."""
    edit = State.edit
    if not edit:
        return None
    face = bpy.data.objects.get(edit["face"])
    handles = edit_handles(face) if face else {}
    key = expression_keys(bpy.context.scene.face_live, face).get(edit["name"]) if face else None
    if not key or set(handles) != set(edit["start"]) or len(key.data) != len(edit["original"]):
        State.edit = None  # undone past the start, or something it needs was deleted
        if face and face.type == "MESH":
            face.show_only_shape_key, face.active_shape_key_index = edit["view"]
        redraw()
        return None
    offsets = handle_offsets(edit, handles)
    if edit["last"] is None or not np.array_equal(offsets, edit["last"]):
        edit["last"] = offsets
        store_coords(face, key, deform(edit, face, edit["original"], offsets))
    return 1 / 30


def remove_handles(face):
    for handle in edit_handles(face).values():
        bpy.data.objects.remove(handle)
    for empty in landmark_empties(face).values():
        empty.hide_set(False)


@persistent
def forget_edit(*_):
    State.edit = None


class FACELIVE_OT_edit(bpy.types.Operator):
    """Show handles that reshape the chosen expression"""
    bl_idname = "face_live.edit"
    bl_label = "Edit Expression"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ready = context.scene.face_live.face and context.mode == "OBJECT"
        return bool(ready and not State.edit and not State.server)

    def execute(self, context):
        p = context.scene.face_live
        face, name = p.face, p.expression
        key = expression_keys(p, face).get(name)
        if not key:
            self.report({"ERROR"}, f"The model has no {name} shape key. Generate the shape keys first")
            return {"CANCELLED"}
        remove_handles(face)  # left over from an undone or interrupted edit
        context.view_layer.update()
        landmarks = {n: e.matrix_world.translation.copy() for n, e in landmark_empties(face).items()}
        missing = set(shapes.LANDMARKS) - set(landmarks)
        if missing:
            self.report({"ERROR"}, f"{len(missing)} landmarks are missing. Place the landmarks first")
            return {"CANCELLED"}
        try:
            vert, weights = shapes.handle_weights(face, landmarks, p.edit_radius)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        one_sided = swap_side(name) != name
        symmetric = p.edit_mirror and not one_sided
        size = max(face.dimensions) * 0.006
        for handle, v in vert.items():
            if symmetric and handle.endswith("_Right"):
                continue  # driven by the left handle
            position = face.matrix_world @ key.data[v].co
            empty = bpy.data.objects.new("FL_edit_" + handle, None)
            empty["face_live_edit"] = handle
            empty.empty_display_type = "CUBE"
            empty.empty_display_size = 1.0
            empty.show_in_front = True
            empty.lock_rotation = empty.lock_scale = (True, True, True)
            context.scene.collection.objects.link(empty)
            empty.parent = face
            empty.matrix_parent_inverse = face.matrix_world.inverted()
            empty.matrix_basis = Matrix.LocRotScale(position, None, Vector((size,) * 3))
        for empty in landmark_empties(face).values():
            empty.hide_set(True)
        for obj in context.selected_objects:
            obj.select_set(False)
        context.view_layer.update()
        start = {n: np.array(h.matrix_world.translation) for n, h in edit_handles(face).items()}

        State.edit = {
            "face": face.name, "name": name, "order": list(vert), "weights": weights, "start": start,
            "original": key_coords(key), "last": None, "symmetric": symmetric,
            "other": swap_side(name) if p.edit_mirror and one_sided else None,
            "view": (face.show_only_shape_key, face.active_shape_key_index),
        }
        # Pinning shows this key alone at full strength without touching any value or animation.
        face.active_shape_key_index = face.data.shape_keys.key_blocks.find(key.name)
        face.show_only_shape_key = True
        bpy.app.timers.register(edit_tick)
        return {"FINISHED"}


class FACELIVE_OT_edit_end(bpy.types.Operator):
    """Save or cancel the expression edit"""
    bl_idname = "face_live.edit_end"
    bl_label = "Finish Editing"
    bl_options = {"REGISTER", "UNDO"}
    save: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return bool(State.edit and context.mode == "OBJECT")

    def execute(self, context):
        context.view_layer.update()
        edit_tick()  # take the last movement; also drops the edit if it is no longer valid
        edit, State.edit = State.edit, None
        if not edit:
            self.report({"WARNING"}, "The edit is no longer active, nothing more was saved")
            return {"CANCELLED"}
        face = bpy.data.objects[edit["face"]]
        keys = expression_keys(context.scene.face_live, face)
        if not self.save:
            store_coords(face, keys[edit["name"]], edit["original"])
        elif edit["other"] in keys:
            # The same movement with left and right swapped, added to what the other key already has.
            order = edit["order"]
            swapped = edit["last"][[order.index(swap_side(n)) for n in order]] * (-1, 1, 1)
            other = keys[edit["other"]]
            store_coords(face, other, deform(edit, face, key_coords(other), swapped))
        remove_handles(face)
        face.show_only_shape_key, face.active_shape_key_index = edit["view"]
        self.report({"INFO"}, ("Saved " if self.save else "Cancelled editing ") + edit["name"])
        return {"FINISHED"}


# --- expressions made of bones ---------------------------------------------------------

def face_bones(context, props):
    """Pose bones an expression may use: everything below the head bone, and what the user selected."""
    armature = props.head
    head = armature.data.bones.get(props.head_bone)
    names = {b.name for b in head.children_recursive} if head else set()
    if context.mode == "POSE":
        names |= {b.name for b in context.selected_pose_bones or () if b.id_data == armature}
    return [b for b in armature.pose.bones if b.name in names and b.name != props.head_bone]


class FACELIVE_OT_bone_poses(bpy.types.Operator):
    """Make the 52 expressions from the bones below the head bone, using the landmarks. For faces without shape keys"""
    bl_idname = "face_live.bone_poses"
    bl_label = "Generate 52 Bone Poses"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        p = context.scene.face_live
        return bool(p.face and p.head and p.head.type == "ARMATURE" and context.mode == "OBJECT" and not State.edit)

    def execute(self, context):
        p = context.scene.face_live
        if p.head_bone not in p.head.data.bones:
            self.report({"ERROR"}, "Choose the head bone first. The face bones are the ones below it")
            return {"CANCELLED"}
        context.view_layer.update()
        landmarks = {n: e.matrix_world.translation.copy() for n, e in landmark_empties(p.face).items()}
        try:
            made, blocked = bones.generate(
                p.head, p.head_bone, p.face, landmarks, {"Left": p.eye_left, "Right": p.eye_right}, p.teeth, p.tongue,
                p.strength,
            )
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        old = bones.load(p.head)
        bones.save(p.head, old | made if p.overwrite else made | old)
        note = f". Skipped {len(blocked)} bones moved by constraints" if blocked else ""
        self.report({"INFO"}, f"Made {len(made) if p.overwrite else len(set(made) - set(old))} bone poses" + note)
        return {"FINISHED"}


class FACELIVE_OT_pose(bpy.types.Operator):
    """Show the chosen expression on the bones, save the current pose as that expression, or return to rest"""
    bl_idname = "face_live.pose"
    bl_label = "Expression Pose"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(items=[(n, n.title(), "") for n in ("SHOW", "SAVE", "REST")], options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        head = context.scene.face_live.head
        return bool(head and head.type == "ARMATURE" and context.mode in {"OBJECT", "POSE"} and not State.server)

    def execute(self, context):
        p = context.scene.face_live
        poses, name = bones.load(p.head), p.expression
        if self.action == "SAVE":
            pose = {b.name: bones.numbers_of(b.matrix_basis) for b in face_bones(context, p)}
            pose = {b: numbers for b, numbers in pose.items() if not bones.is_still(numbers)}
            if not pose:
                self.report({"ERROR"}, "No face bone is posed. Move bones below the head bone, or select the ones you moved")
                return {"CANCELLED"}
            poses[name] = pose
            if p.edit_mirror and swap_side(name) != name:
                poses[swap_side(name)] = bones.flipped(pose)
            bones.save(p.head, poses)
            self.report({"INFO"}, f"Saved {name} with {len(pose)} bones")
            return {"FINISHED"}
        if self.action == "SHOW" and name not in poses:
            self.report({"ERROR"}, f"{name} has no bone pose yet. Pose the bones and press Save Pose")
            return {"CANCELLED"}
        for bone in face_bones(context, p):
            bone.matrix_basis = Matrix()
        bones.apply(p.head, {name: 1.0} if self.action == "SHOW" else {})
        return {"FINISHED"}


# --- custom expressions ------------------------------------------------------------------

class FACELIVE_OT_custom_add(bpy.types.Operator):
    """Add an expression of your own, beyond the 52. It can follow one capture channel, or two together (a corrective)"""
    bl_idname = "face_live.custom_add"
    bl_label = "Add Custom Expression"
    bl_options = {"REGISTER", "UNDO"}
    name: StringProperty(name="Name", maxlen=50, description="An existing shape key with this name is used as it is")
    first: EnumProperty(name="Follows", items=lambda self, context: SOURCES)
    second: EnumProperty(name="Together With", items=lambda self, context: SOURCES)

    @classmethod
    def poll(cls, context):
        return bool(context.scene.face_live.face and context.mode == "OBJECT" and not State.edit)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        p, name = context.scene.face_live, self.name.strip()
        taken = {shapes.normalize(n) for n in (*shapes.ARKIT, *p.custom.keys())}
        if not name or shapes.normalize(name) in taken:
            self.report({"ERROR"}, "Enter a name that no other expression has")
            return {"CANCELLED"}
        keys = p.face.data.shape_keys
        if keys and name == keys.reference_key.name:
            self.report({"ERROR"}, f"{name} is the face at rest")
            return {"CANCELLED"}
        if keys or not bones.load(p.head):  # a bone face gets its pose from Save Pose instead
            if not keys:
                p.face.shape_key_add(name="Basis", from_mix=False)
            if name not in p.face.data.shape_keys.key_blocks:
                p.face.shape_key_add(name=name, from_mix=False).value = 0.0
        item = p.custom.add()
        item.name, item.first, item.second = name, self.first, self.second
        p.custom_index = len(p.custom) - 1
        p.expression = name
        return {"FINISHED"}


class FACELIVE_OT_custom_remove(bpy.types.Operator):
    """Remove the custom expression from the list. Its shape key stays on the model"""
    bl_idname = "face_live.custom_remove"
    bl_label = "Remove Custom Expression"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        p = context.scene.face_live
        return 0 <= p.custom_index < len(p.custom) and not State.edit

    def execute(self, context):
        p = context.scene.face_live
        p.expression = "jawOpen"  # the list is stored by position, so nothing may point past its end
        p.custom.remove(p.custom_index)
        p.custom_index = max(min(p.custom_index, len(p.custom) - 1), 0)
        return {"FINISHED"}


def read_csv(path):
    """Live Link Face CSV -> take. Timecode is HH:MM:SS:FF.fraction."""
    names = {n.lower(): n for n in shapes.ARKIT}
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            hours, minutes, seconds, frame = (float(v) for v in row["Timecode"].split(":"))
            values = {names[c.lower()]: float(v) for c, v in row.items() if c and c.lower() in names and v}
            rows.append((hours * 3600 + minutes * 60 + seconds, frame, values))
    # shortcut: the file does not state its rate, assume 30 or 60 fps; add a setting if another rate shows up.
    rate = 60 if any(frame >= 30 for _, frame, _ in rows) else 30
    return [(second + frame / rate, values, {}) for second, frame, values in rows]


class FACELIVE_OT_csv(bpy.types.Operator, ImportHelper):
    """Import a Live Link Face or Face Landmark Link CSV at the current frame"""
    bl_idname = "face_live.csv"
    bl_label = "Import CSV"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".csv"
    filter_glob: StringProperty(default="*.csv", options={"HIDDEN"})

    def execute(self, context):
        try:
            take = read_csv(self.filepath)
        except (OSError, ValueError, KeyError, AttributeError) as error:
            self.report({"ERROR"}, f"Could not read the CSV: {error!r}")
            return {"CANCELLED"}
        if not take:
            self.report({"ERROR"}, "The CSV is empty")
            return {"CANCELLED"}
        count = finish_take(context.scene, take, ({}, {}))
        self.report({"INFO"}, f"Imported {len(take)} frames to {count} channels")
        return {"FINISHED"}


class FACELIVE_OT_retarget(bpy.types.Operator):
    """Bake the chosen take on the current model from the current frame, with the current settings"""
    bl_idname = "face_live.retarget"
    bl_label = "Retarget to Model"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.face_live.take and not State.edit)

    def execute(self, context):
        try:
            count = retarget(context.scene, context.scene.face_live.take)
        except (ValueError, TypeError, IndexError) as error:
            self.report({"ERROR"}, f"The take is damaged: {error}")
            return {"CANCELLED"}
        if not count:
            self.report({"ERROR"}, "The model has no matching shape keys or bone poses. Generate them or map the channels first")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Retargeted {count} channels")
        return {"FINISHED"}


class FACELIVE_OT_channels(bpy.types.Operator):
    """List the 52 channels to map shape keys and set each strength. Press again to reset them"""
    bl_idname = "face_live.channels"
    bl_label = "Map Channels"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        p = context.scene.face_live
        p.channels.clear()
        found = shapes.key_map(p.face)
        for name in shapes.ARKIT:
            channel = p.channels.add()
            channel.name = name
            channel.target = found[name].name if name in found else ""
        return {"FINISHED"}


def driven_pairs(props):
    return [pair for obj in targets(props) for pair in target_keys(props, obj)]


class FACELIVE_OT_rig(bpy.types.Operator):
    """Create slider controls for hand animation. Existing shape key animation moves onto them"""
    bl_idname = "face_live.rig"
    bl_label = "Create Control Rig"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        p = context.scene.face_live
        return bool(p.face and not active_rig(p) and not State.edit and context.mode == "OBJECT")

    def execute(self, context):
        p = context.scene.face_live
        pairs = driven_pairs(p)
        if not pairs:
            self.report({"ERROR"}, "The model has no ARKit shape keys")
            return {"CANCELLED"}
        curves = {name: curve for key, names in pairs for curve in [find_curve(key, "value")] if curve for name in names}
        p.face.show_only_shape_key = False  # a pinned key would hide what the rig does
        panel = rig.build(context, p.face, [c.name for c in p.custom])
        skipped = rig.add_drivers(panel, pairs)
        p.rig = panel
        if curves:
            start = int(min(c.range()[0] for c in curves.values()))
            end = int(max(c.range()[1] for c in curves.values()) + 0.999)
            frames = range(start, end + 1)
            rows = [rig.to_controls({n: c.evaluate(f) for n, c in curves.items()}, rig.extras(panel)) for f in frames]
            for control, axis in dict.fromkeys(slot for row in rows for slot in row):
                column = [row[control, axis] for row in rows]
                bake_curve(panel.pose.bones[control], "location", axis, list(frames), column, p.reduce)
        note = f", skipped {skipped} keys that already have a driver" if skipped else ""
        self.report({"INFO"}, "Control rig created. Move the controls in Pose Mode" + note)
        return {"FINISHED"}


class FACELIVE_OT_rig_bake(bpy.types.Operator):
    """Move the animation from the control rig back to the shape keys and remove the rig, for export"""
    bl_idname = "face_live.rig_bake"
    bl_label = "Bake Rig to Shape Keys"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(active_rig(context.scene.face_live) and not State.edit and context.mode == "OBJECT")

    def execute(self, context):
        p = context.scene.face_live
        panel, pairs = p.rig, driven_pairs(p)
        extra = rig.extras(panel)
        slots = {(c, axis) for c, axis, _ in rig.source(extra).values()}
        curves = {(c, a): find_curve(panel.pose.bones[c], "location", a) for c, a in slots}
        animated = [c for c in curves.values() if c]
        still = {(c, a): panel.pose.bones[c].location[a] for c, a in slots}
        rig.remove_drivers(panel, pairs)
        p.rig = None
        if animated:
            start = int(min(c.range()[0] for c in animated))
            end = int(max(c.range()[1] for c in animated) + 0.999)
            fps = scene_fps(context.scene)
            at = lambda f: {slot: c.evaluate(f) if c else still[slot] for slot, c in curves.items()}
            bake(p, [((f - start) / fps, rig.to_values(at(f), extra), {}) for f in range(start, end + 1)], fps, start)
        else:
            apply(p, rig.to_values(still, extra))
        data, action = panel.data, panel.animation_data.action if panel.animation_data else None
        if action:
            action.use_fake_user = True  # the hand animation stays recoverable
        bpy.data.objects.remove(panel)
        bpy.data.armatures.remove(data)
        self.report({"INFO"}, "Baked to shape keys and removed the control rig")
        return {"FINISHED"}


# --- interface ------------------------------------------------------------------------

def look_for_update():
    try:
        State.newer = update.newer()
    except OSError:
        pass  # no internet: the button in the panel says so when pressed


def install_update(file, version):
    """Runs from a timer, because installing removes the operator that was pressed."""
    problem = "Blender could not install it"
    try:
        bpy.ops.extensions.package_install_files(filepath=str(file), repo=__package__.split(".")[1], enable_on_install=True)
    except RuntimeError as error:
        problem = error
    now = sys.modules.get(__package__)  # the new add-on, or this one when nothing was replaced: Blender does not tell
    if now and now.update.VERSION != version:
        now.State.message = f"Update failed: {problem}"
        now.redraw()


class FACELIVE_OT_update(bpy.types.Operator):
    """Look for a newer AnimationNoPro on GitHub, then install it. Stops Live; your scene, takes and settings stay"""
    bl_idname = "face_live.update"
    bl_label = "Check for Updates"

    @classmethod
    def poll(cls, context):
        return State.take is None and not State.edit

    def execute(self, context):
        if not bpy.app.online_access:
            self.report({"ERROR"}, "Blender may not go online. Turn on Preferences > System > Network > Allow Online Access")
            return {"CANCELLED"}
        try:
            if not State.newer:
                State.newer = update.newer()
                self.report({"INFO"}, f"AnimationNoPro {State.newer} is ready" if State.newer else "AnimationNoPro is up to date")
                return {"FINISHED"}
            # shortcut: Blender waits during the download (6 MB), use a thread when the add-on gets much bigger
            file = update.download(State.newer, bpy.app.tempdir)
        except OSError as error:
            self.report({"ERROR"}, f"Could not reach GitHub: {error}")
            return {"CANCELLED"}
        bpy.app.timers.register(partial(install_update, file, State.newer))
        self.report({"INFO"}, f"Installing AnimationNoPro {State.newer}")
        return {"FINISHED"}


def is_mesh(self, obj):
    return obj.type == "MESH"


def is_take(self, text):
    return "face_live_seconds" in text or text.name.startswith(TAKE_PREFIX)


class FaceLiveChannel(bpy.types.PropertyGroup):
    target: StringProperty(name="Shape key", description="Leave empty to match by name")
    gain: FloatProperty(name="Strength", default=1.0, min=0.0, max=5.0)


SOURCES = [("NONE", "Nothing", "Animated by hand only", 0)] + [(n, n, "", i + 1) for i, n in enumerate(shapes.ARKIT)]


class FaceLiveCustom(bpy.types.PropertyGroup):
    first: EnumProperty(name="Follows", items=SOURCES)
    second: EnumProperty(name="Together With", items=SOURCES, description="The expression shows only when both channels do")
    gain: FloatProperty(name="Strength", default=1.0, min=0.0, max=5.0)


EXPRESSIONS = [(n, n, "", i) for i, n in enumerate(sorted(shapes.ARKIT))]


def expression_items(self, context):
    """Custom ones come last, so the stored position of the others never changes."""
    # Blender does not keep these strings alive, so the list has to stay referenced here.
    expression_items.kept = EXPRESSIONS + [(c.name, c.name, "", len(EXPRESSIONS) + i) for i, c in enumerate(self.custom)]
    return expression_items.kept


class FACELIVE_UL_custom(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0):
        layout.label(text=item.name)


class FACELIVE_UL_takes(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="SPEAKER" if "face_live_sound" in item else "BLANK1")
        side = row.row()
        side.alignment = "RIGHT"
        side.label(text=f"{item.get('face_live_seconds', 0):.1f} s")

    def filter_items(self, context, data, propname):
        return [self.bitflag_filter_item if is_take(None, text) else 0 for text in getattr(data, propname)], []


def get_take_index(self):
    return bpy.data.texts.find(self.take.name) if self.take else -1


def set_take_index(self, index):
    if 0 <= index < len(bpy.data.texts) and is_take(None, bpy.data.texts[index]):
        self.take = bpy.data.texts[index]


class FACELIVE_UL_channels(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.label(text=item.name)
        keys = data.face.data.shape_keys if data.face else None
        if keys:
            row.prop_search(item, "target", keys, "key_blocks", text="")
        row.prop(item, "gain", text="")


class FaceLiveProps(bpy.types.PropertyGroup):
    face: PointerProperty(name="Face", type=bpy.types.Object, poll=is_mesh)
    eye_left: PointerProperty(name="Left Eye", type=bpy.types.Object, poll=is_mesh)
    eye_right: PointerProperty(name="Right Eye", type=bpy.types.Object, poll=is_mesh)
    teeth: PointerProperty(name="Lower Teeth", type=bpy.types.Object, poll=is_mesh)
    tongue: PointerProperty(name="Tongue", type=bpy.types.Object, poll=is_mesh)
    strength: FloatProperty(name="Strength", default=1.0, min=0.1, max=3.0)
    overwrite: BoolProperty(name="Overwrite Existing", description="Replaces ARKit keys, including any hand sculpting on them")
    custom: CollectionProperty(type=FaceLiveCustom)
    custom_index: IntProperty()
    expression: EnumProperty(name="Expression", items=expression_items, default=sorted(shapes.ARKIT).index("jawOpen"))
    edit_mirror: BoolProperty(name="Mirror", default=True, description="Edit one side, the other follows")
    edit_radius: FloatProperty(
        name="Radius", default=0.6, min=0.1, max=3.0, description="In mouth widths"
    )
    head: PointerProperty(name="Head", type=bpy.types.Object, description="Object or armature that receives the head rotation. An armature can also carry the expressions")
    head_bone: StringProperty(name="Head Bone", description="Bones below this one count as face bones")
    body: BoolProperty(
        name="Move Body", description="Neck and spine follow the head. Shoulders, arms, hands, fingers and, when the feet are in "
        "the picture, hips and legs follow the phone while Body is on in the app. Leave it off when other motion capture moves the body",
    )
    gain: FloatProperty(name="Gain", default=1.0, min=0.1, max=3.0)
    smoothing: FloatProperty(name="Smoothing", default=0.3, min=0.0, max=0.95)
    mirror: BoolProperty(name="Swap Left/Right")
    rig: PointerProperty(name="Control Rig", type=bpy.types.Object)
    reduce: FloatProperty(
        name="Reduce Keys", default=0.0, min=0.0, max=0.2, precision=3,
        description="Allowed error. 0 keeps every keyframe, 0.01 is lighter with no visible difference",
    )
    take: PointerProperty(name="Take", type=bpy.types.Text, poll=is_take)
    take_index: IntProperty(get=get_take_index, set=set_take_index)
    channels: CollectionProperty(type=FaceLiveChannel)
    channel_index: IntProperty()
    port: IntProperty(name="Port", default=8765, min=1024, max=65535)
    iphone: StringProperty(name="iPhone Address", description="Needed for iFacialMocap, which shows it on its screen. Other senders are then ignored")
    adb: StringProperty(name="adb", subtype="FILE_PATH", description="Leave empty when adb is in PATH")


class FACELIVE_PT_panel(bpy.types.Panel):
    bl_label = "AnimationNoPro"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnimationNoPro"

    def draw(self, context):
        p = context.scene.face_live
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        if State.newer:
            box = layout.box()
            box.label(text=f"AnimationNoPro {State.newer} is ready", icon="IMPORT")
            box.operator("face_live.update", text="Update")

        box = layout.box()
        box.label(text="1. Model (facing -Y)")
        row = box.row(align=True)
        row.operator("face_live.sample", text="Sample Man").kind = "man"
        row.operator("face_live.sample", text="Sample Woman").kind = "woman"
        box.operator("autorig.use", icon="USER")
        for name in ("face", "eye_left", "eye_right", "teeth", "tongue", "head"):
            box.prop(p, name)
        armature = p.head if p.head and p.head.type == "ARMATURE" else None
        if armature:
            box.prop_search(p, "head_bone", armature.data, "bones")
            box.prop(p, "body")

        header, box = layout.panel("face_live_autorig")
        header.label(text="2. Rig")
        if box:
            autorig.draw(box, context.scene.autorig)

        header, box = layout.panel("face_live_keys", default_closed=True)  # only for your own model
        header.label(text="3. Shape Keys or Bone Poses")
        if box:
            placed = len(landmark_empties(p.face)) if p.face else 0
            box.operator("face_live.find", icon="VIEWZOOM")
            if State.server and "pictures" in (State.server.job or {}):
                box.label(text=State.server.progress[1], icon="ERROR" if State.server.progress[0] == "error" else "INFO")
            box.operator("face_live.landmarks", text=f"Place Landmarks ({placed}/{len(shapes.LANDMARKS)})")
            box.prop(p, "strength")
            box.prop(p, "overwrite")
            box.operator("face_live.generate")
            if armature:
                box.operator("face_live.bone_poses")

        header, box = layout.panel("face_live_expressions", default_closed=True)  # only for your own model
        header.label(text="4. Expressions")
        if box:
            column = box.column()
            column.enabled = not State.edit
            for name in ("expression", "edit_mirror", "edit_radius"):
                column.prop(p, name)
            if State.edit:
                box.label(text="Move the square handles (G key)")
                row = box.row(align=True)
                row.operator("face_live.edit_end", text="Save").save = True
                row.operator("face_live.edit_end", text="Cancel").save = False
            else:
                box.operator("face_live.edit")
            if armature:
                row = box.row(align=True)
                for action, text in (("SHOW", "Show Pose"), ("SAVE", "Save Pose"), ("REST", "Rest")):
                    row.operator("face_live.pose", text=text).action = action
            row = box.row()
            row.template_list("FACELIVE_UL_custom", "", p, "custom", p, "custom_index", rows=2)
            column = row.column(align=True)
            column.operator("face_live.custom_add", text="", icon="ADD")
            column.operator("face_live.custom_remove", text="", icon="REMOVE")
            if 0 <= p.custom_index < len(p.custom):
                for name in ("first", "second", "gain"):
                    box.prop(p.custom[p.custom_index], name)

        box = layout.box()
        box.label(text="5. Capture")
        box.operator("face_live.video", icon="FILE_MOVIE")
        box.operator("face_live.browser")
        box.operator("face_live.app")
        if State.app:
            column = box.column(align=True)
            if State.app.connected:
                column.label(text="Phone connected", icon="CHECKMARK")
            else:
                column.template_icon(State.pictures["qr"].icon_id, scale=10)
                column.label(text="Scan with the AnimationNoPro app,")
                column.label(text="or with the camera to get the app")
                column.label(text=f"Address: {State.app.addresses[0]}   Code: {State.app.code}")
        box.operator("face_live.android")
        box.operator("face_live.iphone")
        box.prop(p, "iphone")
        box.operator("face_live.csv")
        if State.server:
            row = box.row(align=True)
            row.operator("face_live.command", text="Set Neutral").command = "neutral"
            recording = State.take is not None
            row.operator(
                "face_live.command", text="Stop Recording" if recording else "Record", depress=recording
            ).command = "record"
            box.operator("face_live.live", text="Stop Live", depress=True)
        else:
            box.prop(p, "port")
            box.prop(p, "adb")
        if State.phone:
            box.label(text=f"This computer: {State.phone.own}")
        if State.message:
            box.label(text=State.message)

        box = layout.box()
        box.label(text="6. Takes")
        row = box.row()
        row.template_list("FACELIVE_UL_takes", "", bpy.data, "texts", p, "take_index", rows=3)
        row.column(align=True).operator("face_live.take_remove", text="", icon="TRASH")
        text = "Play Take" if not State.playing else "Back to Live" if State.server else "Stop"
        box.operator("face_live.play", text=text, icon="PAUSE" if State.playing else "PLAY", depress=State.playing)
        box.operator("face_live.export", icon="RENDER_ANIMATION")
        for name in ("gain", "smoothing", "reduce", "mirror"):
            box.prop(p, name)
        box.operator("face_live.channels", text="Reset Channels" if p.channels else "Map Channels")
        if p.channels:
            box.template_list("FACELIVE_UL_channels", "", p, "channels", p, "channel_index", rows=6)
        box.operator("face_live.retarget")

        box = layout.box()
        box.label(text="7. Face Controls")
        box.operator("face_live.rig_bake" if active_rig(p) else "face_live.rig")

        box = layout.box()
        box.label(text="8. Claude")
        connected = bool(State.server and State.server.control)
        box.operator("face_live.claude", text="Claude Is Connected" if connected else "Connect Claude")

        box = layout.box()
        box.label(text=f"9. Version {update.VERSION}")
        if not State.newer:
            box.operator("face_live.update")


CLASSES = (
    FaceLiveChannel, FaceLiveCustom, FaceLiveProps, FACELIVE_UL_channels, FACELIVE_UL_custom, FACELIVE_UL_takes, FACELIVE_OT_bone_poses, FACELIVE_OT_find,
    FACELIVE_OT_sample, FACELIVE_OT_play, FACELIVE_OT_take_remove, FACELIVE_OT_export,
    FACELIVE_OT_pose, FACELIVE_OT_custom_add, FACELIVE_OT_custom_remove, FACELIVE_OT_iphone, FACELIVE_OT_landmarks, FACELIVE_OT_generate, FACELIVE_OT_live, FACELIVE_OT_app, FACELIVE_OT_android,
    FACELIVE_OT_command, FACELIVE_OT_edit, FACELIVE_OT_edit_end, FACELIVE_OT_browser, FACELIVE_OT_video, FACELIVE_OT_claude,
    FACELIVE_OT_retarget, FACELIVE_OT_channels, FACELIVE_OT_rig, FACELIVE_OT_rig_bake, FACELIVE_OT_csv, FACELIVE_OT_update, FACELIVE_PT_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.face_live = PointerProperty(type=FaceLiveProps)
    autorig.register()
    bpy.app.handlers.load_post.append(forget_edit)
    if bpy.app.online_access and not bpy.app.background:
        threading.Thread(target=look_for_update, daemon=True).start()


def unregister():
    stop_live()
    State.edit = None
    bpy.app.handlers.load_post.remove(forget_edit)
    autorig.unregister()
    del bpy.types.Scene.face_live
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools that Claude may call. Every call runs on Blender's main thread and is limited to this list."""
import base64
import math
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from . import autorig, bones, shapes

# view: (axis to the right in the picture, direction the camera looks)
VIEWS = {"front": (Vector((1, 0, 0)), Vector((0, 1, 0))), "left": (Vector((0, 1, 0)), Vector((-1, 0, 0))),
         "right": (Vector((0, -1, 0)), Vector((1, 0, 0))),
         "front_left": (Vector((.5, .75 ** .5, 0)), Vector((-.75 ** .5, .5, 0)))}  # 60 degrees towards the left side
SIZE = 768


def addon():
    from . import __name__ as name
    import sys
    return sys.modules[name]


def find(name, kind=None):
    obj = bpy.context.scene.objects.get(name) if isinstance(name, str) else None
    if not obj or (kind and obj.type != kind):
        raise ValueError(f"No {kind or 'object'} named {name!r} in the scene")
    return obj


def need_face():
    face = bpy.context.scene.face_live.face
    if not face:
        raise ValueError("No face is set. Call setup first")
    return face


def run(operator, **options):
    """Run one of the add-on's operators; its error reports arrive as RuntimeError."""
    if not operator.poll():
        raise ValueError("Not possible now: leave Edit or Pose Mode and finish any running expression edit")
    if operator(**options) != {"FINISHED"}:
        raise ValueError("Blender cancelled the operation")


def world_box(obj):
    """Of the face at rest: obj.bound_box follows the animation, and every picture would be framed differently."""
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    world = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    return Vector(co.min(0)), Vector(co.max(0))


def status(args):
    scene, face_live = bpy.context.scene, addon()
    p, state = scene.face_live, face_live.State
    name = lambda o: o.name if o else None
    objects = [
        {"name": o.name, "type": o.type, "vertices": len(o.data.vertices) if o.type == "MESH" else None,
         "shape_keys": len(o.data.shape_keys.key_blocks) if o.type == "MESH" and o.data.shape_keys else 0,
         "size": [round(v, 3) for v in o.dimensions]}
        for o in scene.objects if o.type in {"MESH", "ARMATURE"}
    ]
    return {
        "model": {n: name(getattr(p, n)) for n in ("face", "eye_left", "eye_right", "teeth", "tongue", "head")}
                 | {"head_bone": p.head_bone},
        "landmarks_missing": sorted(set(shapes.LANDMARKS) - set(face_live.landmark_empties(p.face))) if p.face else None,
        "arkit_keys_found": len(shapes.key_map(p.face)) if p.face else 0,
        "bone_poses": len(bones.load(p.head)), "face_bones": [b.name for b in bones_of_face()][:200],
        "custom_expressions": {c.name: {"follows": c.first, "together_with": c.second, "gain": round(c.gain, 3)} for c in p.custom},
        "control_rig": name(face_live.active_rig(p)),
        "takes": [t.name for t in bpy.data.texts if face_live.is_take(None, t)],
        "settings": {"gain": p.gain, "smoothing": round(p.smoothing, 3), "reduce": round(p.reduce, 4), "mirror": p.mirror, "body": p.body},
        "frame": scene.frame_current, "frame_range": [scene.frame_start, scene.frame_end],
        "fps": face_live.scene_fps(scene),
        "job": state.server.job_state() if state.server else None, "live_frames_received": state.sequence, "recording": state.take is not None, "playing": state.playing,
        "android_connected": bool(state.app and state.app.connected), "iphone": state.phone.sender if state.phone else "",
        "message": state.message, "objects": objects[:200],
    }


def setup(args):
    p = bpy.context.scene.face_live
    for slot in ("face", "eye_left", "eye_right", "teeth", "tongue"):
        if slot in args:
            setattr(p, slot, find(args[slot], "MESH") if args[slot] else None)
    if "head" in args:
        p.head = find(args["head"]) if args["head"] else None
        p.head_bone = ""
    if args.get("head_bone"):
        if not p.head or p.head.type != "ARMATURE" or args["head_bone"] not in p.head.pose.bones:
            raise ValueError(f"No bone named {args['head_bone']!r} on the head armature")
        p.head_bone = args["head_bone"]
    for option in ("gain", "smoothing", "reduce", "mirror", "strength", "body"):
        if option in args:
            setattr(p, option, args[option])
    return status({})


def sample(args):
    run(bpy.ops.face_live.sample, kind=args["character"])
    return status({})


def frame_of(args, face):
    """Picture center (world) and width. Defaults to the face object's box."""
    if args.get("frame"):
        x, y, z, size = (float(v) for v in args["frame"])
        if size <= 0:
            raise ValueError("frame size must be positive")
        return Vector((x, y, z)), size
    low, high = world_box(face)
    return (low + high) / 2, max(high - low) * 1.05


def view_of(args):
    if args.get("view", "front") not in VIEWS:
        raise ValueError("view must be one of " + ", ".join(VIEWS))
    return VIEWS[args.get("view", "front")]


def bones_of_face():
    p = bpy.context.scene.face_live
    return addon().face_bones(bpy.context, p) if p.head and p.head.type == "ARMATURE" and p.head_bone else []


@contextmanager
def posed(armature, expression):
    """Show head and face bones at rest or in one expression. The pose and the animation are back afterwards."""
    if not armature or armature.type != "ARMATURE" or not bpy.context.scene.face_live.head_bone:
        yield
        return
    head = armature.pose.bones[bpy.context.scene.face_live.head_bone]
    before = [(b, b.matrix_basis.copy()) for b in (head, *bones_of_face())]
    data = armature.animation_data
    if data and data.use_tweak_mode:
        raise ValueError("Leave Tweak Mode in the NLA editor first")
    action, slot, nla = (data.action, data.action_slot, data.use_nla) if data else (None, None, None)
    try:
        if data:
            data.action, data.use_nla = None, False
        for bone, _ in before:
            bone.matrix_basis = Matrix()
        bones.apply(armature, {expression: 1.0} if expression else {})
        bpy.context.view_layer.update()
        yield
    finally:
        for bone, matrix in before:
            bone.matrix_basis = matrix
        if data:
            data.use_nla = nla
            if action:
                data.action = action
                data.action_slot = slot


def capture(args):
    face, p = need_face(), bpy.context.scene.face_live
    right, look = view_of(args)
    center, size = frame_of(args, face)
    if args.get("crop"):  # pixels of a picture taken with this frame
        x0, y0, x1, y1 = (float(v) for v in args["crop"])
        if x1 <= x0 or y1 <= y0:
            raise ValueError("crop must be [left, top, right, bottom]")
        center = center + right * ((x0 + x1) / 2 / SIZE - .5) * size + Vector((0, 0, 1)) * (.5 - (y0 + y1) / 2 / SIZE) * size
        size *= max(x1 - x0, y1 - y0) / SIZE
    user_scene, user_frame = bpy.context.scene, bpy.context.scene.frame_current
    frame = int(args.get("frame_number", user_frame))
    scene = bpy.data.scenes.new("FL capture")
    camera_data = bpy.data.cameras.new("FL capture")
    camera = bpy.data.objects.new("FL capture", camera_data)
    pinned = face.show_only_shape_key, face.active_shape_key_index
    depth = max(face.dimensions) * 4 + size
    try:
        for obj in dict.fromkeys(filter(None, (face, p.eye_left, p.eye_right, p.teeth, p.tongue))):
            scene.collection.objects.link(obj)
        scene.collection.objects.link(camera)
        camera_data.type, camera_data.ortho_scale = "ORTHO", size
        camera_data.clip_end = depth * 2
        camera.location = center - look * depth
        camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
        scene.camera = camera
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.show_cavity = True
        scene.view_settings.view_transform = "Standard"
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        scene.render.resolution_percentage = 100
        scene.frame_set(frame)
        user_scene.frame_set(frame)  # the render takes the pose of armatures from here
        expression = args.get("expression")
        key = addon().expression_keys(p, face).get(expression)
        if expression and not key and expression not in bones.load(p.head):
            raise ValueError(f"The face has no shape key or bone pose for {expression!r}")
        still = expression or "frame_number" not in args
        if still and face.data.shape_keys:  # one expression, or the face at rest
            face.active_shape_key_index = face.data.shape_keys.key_blocks.find(key.name) if key else 0
            face.show_only_shape_key = True
        with posed(p.head if still else None, expression), tempfile.TemporaryDirectory() as folder:
            scene.render.filepath = str(Path(folder) / "view.png")
            scene.render.image_settings.file_format = "PNG"
            bpy.ops.render.render(write_still=True, scene=scene.name)
            picture = base64.b64encode(Path(scene.render.filepath).read_bytes()).decode()
    finally:
        face.show_only_shape_key, face.active_shape_key_index = pinned
        bpy.data.scenes.remove(scene)
        bpy.data.objects.remove(camera)
        bpy.data.cameras.remove(camera_data)
        user_scene.frame_set(user_frame)
    marks = {}
    for name, empty in addon().landmark_empties(face).items():
        offset = empty.matrix_world.translation - center
        marks[name] = [round((offset.dot(right) / size + .5) * SIZE), round((.5 - offset.z / size) * SIZE)]
    return {"frame": [round(v, 5) for v in (*center, size)], "view": args.get("view", "front"),
            "picture_size": SIZE, "landmark_pixels": marks, "_image": picture}


def place_landmarks(args, tree=None):
    face, face_live = need_face(), addon()
    right, look = view_of(args)
    if not args.get("frame"):
        raise ValueError("Pass the frame returned by the capture that the pixels were read from")
    center, size = frame_of(args, face)
    tree = tree or face_live.neutral_tree(bpy.context, face)
    world, local = face.matrix_world, face.matrix_world.inverted()
    side_names = {n for n, _ in shapes.SIDE}
    hits = {}
    for name, (px, py) in args["points"].items():
        if name not in shapes.LANDMARKS and name not in side_names:
            raise ValueError(f"Unknown landmark {name!r}")
        # Lid and lip edges border a gap: a ray just off the edge misses, or lands deep inside the head.
        # Look around the pixel and take the closest hit that lies on the outer surface. Lower edges only look
        # down and upper edges up, so a point never jumps across the gap.
        way = 1 if "_low" in name else -1 if "_up" in name else 0
        found = []
        for radius in (0, 2, 4, 7, 10):
            for turn in range(8 if radius else 1):
                if way * math.sin(turn * math.pi / 4) < -1e-6:
                    continue
                x, y = float(px) + radius * math.cos(turn * math.pi / 4), float(py) + radius * math.sin(turn * math.pi / 4)
                spot = center + right * (x / SIZE - .5) * size + Vector((0, 0, 1)) * (.5 - y / SIZE) * size
                origin = spot - look * (max(face.dimensions) * 4 + size)
                hit = tree.ray_cast(local @ origin, (local.to_3x3() @ look).normalized())[0]
                if hit is not None:
                    found.append((world @ hit, (world @ hit - origin).length))
        if not found:
            raise ValueError(f"{name} at {px}, {py} misses the face. Nothing was placed")
        surface = min(d for _, d in found) + size * .05
        hits[name] = next(point for point, d in found if d <= surface)
    placed = face_live.landmark_empties(face)
    if "lip_up" in hits:
        middle = hits["lip_up"].x
    elif "lip_up" in placed:
        middle = placed["lip_up"].matrix_world.translation.x
    else:
        raise ValueError("Place lip_up first, it defines the middle of the face")
    for name, point in hits.items():
        if name in side_names:  # one side given: mirror it
            other = tree.find_nearest(local @ Vector((2 * middle - point.x, point.y, point.z)))[0]
            pair = [point, world @ other]
            left, right_point = pair if point.x > middle else pair[::-1]
            face_live.place_landmark(bpy.context, face, name + "_Left", left)
            face_live.place_landmark(bpy.context, face, name + "_Right", right_point)
        else:
            face_live.place_landmark(bpy.context, face, name, point)
    bpy.context.view_layer.update()
    return {"placed": sorted(hits), "missing": sorted(set(shapes.LANDMARKS) - set(face_live.landmark_empties(face)))}


def find_landmarks(args):
    need_face()
    run(bpy.ops.face_live.find)
    return {"message": "Looking for the face. Call status until its job is done, then check the points with capture"}


def generate_shape_keys(args):
    need_face()
    p = bpy.context.scene.face_live
    p.overwrite = bool(args.get("overwrite", False))
    try:
        run(bpy.ops.face_live.generate)
    finally:
        p.overwrite = False
    return {"arkit_keys_found": len(shapes.key_map(p.face)), "message": "Check key expressions with capture"}


def generate_bone_poses(args):
    need_face()
    p = bpy.context.scene.face_live
    p.overwrite = bool(args.get("overwrite", False))
    try:
        run(bpy.ops.face_live.bone_poses)
    finally:
        p.overwrite = False
    return {"bone_poses": sorted(bones.load(p.head)), "message": "Check key expressions with capture"}


def adjust_bone_pose(args):
    need_face()
    face_live, p = addon(), bpy.context.scene.face_live
    name, usable = args["expression"], {b.name: b for b in bones_of_face()}
    if name not in shapes.ARKIT and name not in p.custom:
        raise ValueError(f"Unknown expression {name!r}")
    marks = face_live.landmark_empties(p.face)
    if not {"corner_Left", "corner_Right"} <= set(marks):
        raise ValueError("Place the landmarks first, moves are measured in mouth widths")
    width = (marks["corner_Left"].matrix_world.translation - marks["corner_Right"].matrix_world.translation).length
    poses = bones.load(p.head)
    pose = dict(poses.get(name, {}))
    for bone_name, change in args["bones"].items():
        if bone_name not in usable:
            raise ValueError(f"Unknown face bone {bone_name!r}. Use: {', '.join(usable)}")
        move = Vector([float(v) for v in change.get("move", (0, 0, 0))]) * width
        turn = [math.radians(float(v)) for v in change.get("turn", (0, 0, 0))]
        if not all(map(math.isfinite, (*move, *turn))) or move.length > 2 * width:
            raise ValueError("Moves are in mouth widths and must stay within 2")
        rest = p.head.matrix_world @ usable[bone_name].bone.matrix_local
        axes, old = rest.to_quaternion(), pose.get(bone_name, [0.0] * 9)
        spin = axes.inverted() @ Euler(turn).to_quaternion() @ axes @ Quaternion(old[3:6])
        pose[bone_name] = [*(Vector(old[:3]) + rest.to_3x3().inverted() @ move), *spin.to_exponential_map(), *old[6:]]
    poses[name] = pose
    changed = [name]
    opposite = face_live.swap_side(name)
    if args.get("mirror", True) and opposite != name:
        poses[opposite] = bones.flipped(pose)
        changed.append(opposite)
    bones.save(p.head, poses)
    return {"changed": changed}


def custom_expression(args):
    p, name = bpy.context.scene.face_live, args["name"]
    if args.get("remove"):
        if name not in p.custom:
            raise ValueError(f"No custom expression named {name!r}")
        p.custom_index = p.custom.find(name)
        run(bpy.ops.face_live.custom_remove)
    else:
        if name not in p.custom:
            run(bpy.ops.face_live.custom_add, name=name)
        item = p.custom[name]
        for option, prop in (("follows", "first"), ("together_with", "second"), ("gain", "gain")):
            if option in args:
                setattr(item, prop, args[option] or "NONE" if prop != "gain" else args[option])
    return {"custom_expressions": p.custom.keys()}


def adjust_expression(args):
    face, face_live = need_face(), addon()
    if face_live.State.edit:
        raise ValueError("The user is editing an expression by hand")
    name, mirror = args["expression"], args.get("mirror", True)
    keys = face_live.expression_keys(bpy.context.scene.face_live, face)
    if name not in keys:
        raise ValueError(f"The face has no shape key for {name!r}")
    marks = {n: e.matrix_world.translation.copy() for n, e in face_live.landmark_empties(face).items()}
    if set(shapes.LANDMARKS) - set(marks):
        raise ValueError("Landmarks are missing")
    vert, weights = shapes.handle_weights(face, marks, float(args.get("radius", .6)))
    order = list(vert)
    width = (marks["corner_Left"] - marks["corner_Right"]).length
    offsets = np.zeros((len(order), 3))
    for handle, move in args["moves"].items():
        if handle not in vert:
            raise ValueError(f"Unknown handle {handle!r}. Use: {', '.join(order)}")
        offsets[order.index(handle)] = np.array([float(v) for v in move]) * width
    if not np.isfinite(offsets).all() or np.abs(offsets).max() > 2 * width:
        raise ValueError("Moves are in mouth widths and must stay within 2")
    opposite = face_live.swap_side(name)
    swapped = offsets[[order.index(face_live.swap_side(n)) for n in order]] * (-1, 1, 1)
    edit = {"weights": weights}
    if mirror and opposite == name:
        for i, handle in enumerate(order):
            if handle.endswith("_Right") and handle not in args["moves"]:
                offsets[i] = swapped[i]
    changed = {name: offsets}
    if mirror and opposite != name and opposite in keys:
        changed[opposite] = swapped
    for key_name, move in changed.items():
        key = keys[key_name]
        face_live.store_coords(face, key, face_live.deform(edit, face, face_live.key_coords(key), move))
    return {"changed": list(changed)}


def set_channels(args):
    p = bpy.context.scene.face_live
    if not p.channels:
        run(bpy.ops.face_live.channels)
    blocks = need_face().data.shape_keys
    for name, change in args["channels"].items():
        if name not in p.channels:
            raise ValueError(f"Unknown ARKit channel {name!r}")
        if "target" in change:
            if change["target"] and (not blocks or change["target"] not in blocks.key_blocks):
                raise ValueError(f"The face has no shape key {change['target']!r}")
            p.channels[name].target = change["target"] or ""
        if "gain" in change:
            p.channels[name].gain = change["gain"]
    return {"shape_keys": [k.name for k in blocks.key_blocks] if blocks else [],
            "channels": {c.name: {"target": c.target, "gain": round(c.gain, 3)} for c in p.channels}}


def rig(args):
    action, p = args["action"], bpy.context.scene.autorig
    windows = bpy.context.window_manager.windows
    with bpy.context.temp_override(window=windows[0]) if windows else nullcontext():  # a timer has no window
        if args.get("objects"):
            meshes = [find(name, "MESH") for name in args["objects"]]
            autorig.build.select(bpy.context, meshes[0], meshes)
        if action in ("controls", "mocap"):
            if not p.skeleton or autorig.build.follows_controls(p.skeleton) != (action == "controls"):
                run(bpy.ops.autorig.follow)
        elif action in ("use", "turn", "bake"):
            run(getattr(bpy.ops.autorig, action))
        else:
            raise ValueError("action must be use, turn, controls, mocap or bake")
    return {"found": p.note, "skeleton": p.skeleton.name if p.skeleton else None} | status({})["model"]


def process_video(args):
    addon().start_video(bpy.context, args["path"], args.get("neutral_time"), args.get("region"), args.get("audio", True))
    return {"message": "Started in the browser. Poll status until job.state is done or error"}


def live(args):
    face_live, command = addon(), args["command"]
    server, message = face_live.State.server, "ok"
    if command == "open_page":
        bpy.ops.wm.url_open(url=server.url)
    elif command in ("neutral", "record", "play"):
        server.commands.append(command)
    elif command == "android":
        face_live.start_app()
        message = ("Ask the user to scan the QR code in the AnimationNoPro panel with the AnimationNoPro app, on the same Wi-Fi. "
                   "Without the app, the phone's camera opens the download page from the same code")
    elif command == "iphone":
        p = bpy.context.scene.face_live
        p.iphone = args.get("address", p.iphone)
        message = face_live.start_phone(p)
    else:
        raise ValueError("command must be open_page, android, iphone, neutral, record or play")
    return {"message": message}


def pick_take(args):
    face_live, p = addon(), bpy.context.scene.face_live
    if args.get("take"):
        text = bpy.data.texts.get(args["take"])
        if not text or not face_live.is_take(None, text):
            raise ValueError(f"No take named {args['take']!r}")
        p.take = text
    if not p.take:
        raise ValueError("There is no take yet")
    return p.take


def retarget(args):
    pick_take(args)
    if "start_frame" in args:
        bpy.context.scene.frame_set(int(args["start_frame"]))
    run(bpy.ops.face_live.retarget)
    return {"message": "Baked. Check a few frames with capture(frame_number=...)"}


def play_take(args):
    face_live, scene = addon(), bpy.context.scene
    need_face()
    if face_live.State.take is not None:
        raise ValueError("Stop the recording first")
    pick_take(args)
    face_live.play(scene, False)
    face_live.play(scene, True)
    return {"message": "Playing"}


def take_summary(args):
    frames, neutral = addon().load_take(pick_take(args))
    columns = {n: np.array([v.get(n, 0.0) for _, v, _ in frames]) for n in shapes.ARKIT}
    times = np.array([t for t, _, _ in frames]) - frames[0][0]
    return {
        "take": bpy.context.scene.face_live.take.name, "frames": len(frames), "seconds": round(float(times[-1]), 3),
        "longest_gap_seconds": round(float(np.diff(times).max()), 3) if len(times) > 1 else 0,
        "neutral_set": bool(neutral[0]),
        "channels": {n: {"min": round(float(c.min()), 3), "median": round(float(np.median(c)), 3),
                         "max": round(float(c.max()), 3), "peak_at": round(float(times[c.argmax()]), 2)}
                     for n, c in columns.items() if c.max() > 0.02},
    }


def control_rig(args):
    if args["action"] not in ("create", "bake_and_remove"):
        raise ValueError("action must be create or bake_and_remove")
    run(bpy.ops.face_live.rig if args["action"] == "create" else bpy.ops.face_live.rig_bake)
    return {"message": "ok"}


TOOLS = {f.__name__: f for f in (
    status, setup, sample, capture, find_landmarks, place_landmarks, generate_shape_keys, adjust_expression, generate_bone_poses,
    adjust_bone_pose, custom_expression, set_channels,
    process_video, live, retarget, play_take, take_summary, control_rig, rig,
)}
READ_ONLY = {"status", "capture", "take_summary", "live", "process_video", "find_landmarks"}


def call(name, args):
    """-> {"result": ...} or {"error": text}"""
    try:
        if name not in TOOLS or not isinstance(args, dict):
            raise ValueError(f"Unknown tool {name!r}")
        result = TOOLS[name](args)
    except KeyError as error:
        return {"error": f"Missing or unknown value: {error}"}
    except (ValueError, TypeError, RuntimeError, OSError) as error:
        return {"error": str(error)}
    if name not in READ_ONLY:
        try:
            bpy.ops.ed.undo_push(message=f"AnimationNoPro: {name}")
        except RuntimeError:
            pass  # no undo stack in background mode
    return {"result": result}

# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the landmarks of a face without clicks.

Blender takes pictures of the model and the capture page looks for a face in them, with the detector it also uses for the
camera. First from the front in several sizes, to find the head of a whole body. Then close up, from the front and from the
side, for the points.
"""
import base64
import math
from collections import Counter
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import remote, shapes

COUNT = 478  # points of the detector for one face
CENTER = {"lip_up": 12, "lip_low": 15, "chin": 199}
SIDE = {  # (character's left, right), measured on heads whose landmarks are known
    "corner": (291, 61), "lip_up_side": (271, 41), "lip_low_side": (403, 179), "nostril": (278, 48), "cheek": (347, 118),
    "eye_in": (382, 155), "eye_out": (263, 33), "lid_up": (386, 159), "lid_low": (374, 145), "brow_in": (285, 55),
    "brow_out": (276, 46),
}
JAW = (323, 454)  # seen from the side, the hinge is halfway between them
NOSE = 1


@contextmanager
def at_rest(face, head):
    """Shape keys start from the unposed model, so the landmarks must too."""
    skeletons = {m.object.data for m in face.modifiers if m.type == "ARMATURE" and m.object}
    if head and head.type == "ARMATURE":
        skeletons.add(head.data)
    before = {data: data.pose_position for data in skeletons}
    try:
        for data in skeletons:
            data.pose_position = "REST"
        bpy.context.view_layer.update()
        yield
    finally:
        for data, position in before.items():
            data.pose_position = position
        bpy.context.view_layer.update()


def photograph(face, head, views):
    """views: [(view, frame)] -> PNG files"""
    smooth = np.empty(len(face.data.polygons), bool)
    face.data.polygons.foreach_get("use_smooth", smooth)
    try:
        if not smooth.all():  # the detector often misses a face with visible facets
            face.data.polygons.foreach_set("use_smooth", np.ones_like(smooth))
            face.data.update()
        with at_rest(face, head):
            return [base64.b64decode(remote.capture({"view": view, "frame": frame})["_image"]) for view, frame in views]
    finally:
        if not smooth.all():
            face.data.polygons.foreach_set("use_smooth", smooth)
            face.data.update()


def first_views(face):
    """The whole object, then squares below its highest point: the head may be a small part of it."""
    low, high = remote.world_box(face)
    middle, size = (low + high) / 2, high - low
    points = np.array(shapes.basis_world(face))
    top = points[points[:, 2] > high.z - size.z * .1]
    x = float(top[:, 0].min() + top[:, 0].max()) / 2
    return [("front", [*middle, max(size) * 1.05])] + [
        ("front", [x, middle.y, high.z - size.z * (part / 2 - .02), size.z * part]) for part in (.6, .35, .2)]


def close_views(face, head, frames, found):
    """Around the largest face in the first pictures."""
    seen = [(np.ptp(points, axis=0).max(), frame, points) for frame, points in zip(frames, found) if points is not None]
    if not seen:
        raise ValueError("No face was found on the model. It must look along -Y, the front view. Otherwise use Place Landmarks")
    part, frame, points = max(seen, key=lambda s: s[0])
    x, y, z, size = frame
    spot = lambda u, v: Vector((x + (u - .5) * size, y, z + (.5 - v) * size))
    span = float(part) * size
    with at_rest(face, head):
        tree, world = remote.addon().neutral_tree(bpy.context, face), face.matrix_world.inverted()
        nose = spot(*points[NOSE]) - Vector((0, max(face.dimensions) * 4, 0))
        hit = tree.ray_cast(world @ nose, (world.to_3x3() @ Vector((0, 1, 0))).normalized())[0]
    if hit is None:
        raise ValueError("The nose was not found on the model. Use Place Landmarks")
    center = spot(*(points.min(0) + points.max(0)) / 2)
    center.y = (face.matrix_world @ hit).y + span * .7  # the middle of the head stays in the picture from every side
    frame = [*center, span * 1.9]
    return [("front", frame), ("front_left", frame)]


def skin_tree(face, rays):
    """Like neutral_tree, but only the skin: eyes, lashes and teeth can be parts of the same object."""
    pinned = face.show_only_shape_key, face.active_shape_key_index
    face.show_only_shape_key, face.active_shape_key_index = True, 0
    bpy.context.view_layer.update()
    solid = face.evaluated_get(bpy.context.evaluated_depsgraph_get())
    try:
        mesh = solid.to_mesh()
        points = [v.co.copy() for v in mesh.vertices]
        polygons = [p.vertices[:] for p in mesh.polygons]
        part = shapes.islands(np.array(points), np.array([e.vertices[:] for e in mesh.edges]))
    finally:
        solid.to_mesh_clear()
        face.show_only_shape_key, face.active_shape_key_index = pinned
        bpy.context.view_layer.update()
    tree = BVHTree.FromPolygons(points, polygons)
    hits = [tree.ray_cast(*ray)[2] for ray in rays]
    votes = Counter(part[polygons[i][0]] for i in hits if i is not None)
    if not votes:
        raise ValueError("The points of the face miss the model. Use Place Landmarks")
    skin = votes.most_common(1)[0][0]
    return BVHTree.FromPolygons(points, [p for p in polygons if part[p[0]] == skin])


def place(face, head, frames, found):
    front, side = found
    if front is None:
        raise ValueError("The face was lost in the close picture. Use Place Landmarks")
    pixel = lambda points, i: (points[i] * remote.SIZE).tolist()
    points = {n: pixel(front, i) for n, i in CENTER.items()}
    points["chin"][0] = (points["lip_up"][0] + points["lip_low"][0]) / 2  # shading pulls it to one side
    points |= {f"{n}_{s}": pixel(front, i) for n, pair in SIDE.items() for s, i in zip(shapes.SIDES, pair)}
    with at_rest(face, head):
        x, y, z, size = frames[0]
        world = face.matrix_world.inverted()
        look = (world.to_3x3() @ Vector((0, 1, 0))).normalized()
        start = y - max(face.dimensions) * 4 - size
        tree = skin_tree(face, [
            (world @ Vector((x + (px / remote.SIZE - .5) * size, start, z + (.5 - py / remote.SIZE) * size)), look)
            for name, (px, py) in points.items() if not name.startswith(("lid", "eye"))])
        remote.place_landmarks({"points": points, "frame": frames[0], "view": "front"}, tree)
        view, seen = ("front", front) if side is None else ("front_left", side)
        jaw = ((seen[JAW[0]] + seen[JAW[1]]) / 2 * remote.SIZE).tolist()
        remote.place_landmarks({"points": {"jaw": jaw}, "frame": frames[0], "view": view}, tree)


def choose_parts(scene):
    """Eyes, teeth and tongue that are objects of their own, where the user has not chosen them."""
    p, marks = scene.face_live, remote.addon().landmark_empties(scene.face_live.face)
    lm = {n: e.matrix_world.translation.copy() for n, e in marks.items()}
    low, high = (np.array([f(v[a] for v in lm.values()) for a in range(3)]) for f in (min, max))
    for obj in scene.objects:
        if obj.type != "MESH" or obj == p.face or "face_live" in obj or not obj.data.vertices or not obj.visible_get():
            continue
        points = np.array(shapes.basis_world(obj))
        if (points.max(0) < low).any() or (points.min(0) > high).any():
            continue  # not in the face
        found = shapes.inner_parts(points, shapes.islands(points, shapes.edges_of(obj)), lm)
        slots = {"eye_left": "Left" in found, "eye_right": "Right" in found}
        slots["tongue" if "tongue" in obj.name.lower() else "teeth"] = "mouth" in found
        for slot, fits in slots.items():
            if fits and not getattr(p, slot):
                setattr(p, slot, obj)


def check(faces, count):
    """What the page found -> [array of points or None]. Raises ValueError on bad input."""
    if not isinstance(faces, list) or len(faces) != count:
        raise ValueError("bad faces")
    try:
        found = [np.array([float(v) for v in face]).reshape(COUNT, 2) if face else None for face in faces]
    except (TypeError, OverflowError) as error:
        raise ValueError("bad number") from error
    if any(points is not None and not (np.isfinite(points).all() and np.abs(points).max() < 4) for points in found):
        raise ValueError("bad number")
    return found

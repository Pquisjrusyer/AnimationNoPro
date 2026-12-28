# SPDX-License-Identifier: GPL-3.0-or-later
"""Faces moved by bones: every expression is a stored pose, and poses are mixed by weight.

The poses live on the armature object as JSON: {expression: {bone: [location, rotation vector, scale - 1]}},
nine numbers in the bone's own axes. The armature's rest pose is the neutral face.
"""
import json
from functools import lru_cache

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import shapes

PROPERTY = "face_live_poses"


def load(armature):
    return json.loads(armature.get(PROPERTY, "{}")) if armature and armature.type == "ARMATURE" else {}


def save(armature, poses):
    armature[PROPERTY] = json.dumps(poses, separators=(",", ":"))


@lru_cache(maxsize=4)
def table(text):
    """-> (expressions, bones, array of expressions x bones x 9)"""
    poses = json.loads(text)
    bones = list(dict.fromkeys(b for pose in poses.values() for b in pose))
    still = [0.0] * 9
    return list(poses), bones, np.array([[pose.get(b, still) for b in bones] for pose in poses.values()])


def mix(armature, rows):
    """rows: [{expression: weight}] -> (bones, array of rows x bones x 9)"""
    text = armature.get(PROPERTY, "") if armature and armature.type == "ARMATURE" else ""
    expressions, bones, poses = table(text) if text else ([], [], None)
    if not bones:
        return [], None
    weights = np.array([[values.get(e, 0.0) for e in expressions] for values in rows])
    return bones, np.tensordot(weights, poses, 1)


def set_rotation(target, q):
    if target.rotation_mode == "AXIS_ANGLE":
        target.rotation_mode = "QUATERNION"
    if target.rotation_mode == "QUATERNION":
        target.rotation_quaternion = q
    else:
        target.rotation_euler = q.to_euler(target.rotation_mode, target.rotation_euler)


def write(bone, numbers):
    bone.location = numbers[:3]
    set_rotation(bone, Quaternion(numbers[3:6]))
    bone.scale = [1 + v for v in numbers[6:]]


def numbers_of(matrix):
    location, turn, scale = matrix.decompose()
    return [round(v, 6) for v in (*location, *turn.to_exponential_map(), *(s - 1 for s in scale))]


def is_still(numbers):
    return max(map(abs, numbers)) < 1e-5


def apply(armature, values):
    bones, rows = mix(armature, [values])
    for i, name in enumerate(bones):
        bone = armature.pose.bones.get(name)
        if bone:
            write(bone, rows[0, i].tolist())


def flipped(pose):
    """The same pose on the other side, the way Blender pastes a flipped pose."""
    return {bpy.utils.flip_name(b): [-n[0], n[1], n[2], n[3], -n[4], -n[5], *n[6:]] for b, n in pose.items()}


# --- poses from landmarks ---------------------------------------------------------

def rigid(source, target, weight, pivots=None):
    """Rotation and translation that best carry source onto target (weighted least squares)."""
    a, b = pivots or (weight @ source / weight.sum(), weight @ target / weight.sum())
    spread = (source - a).T @ ((target - b) * weight[:, None])
    # Directions the points say nothing about must not turn.
    spread += np.eye(3) * (1e-3 * (weight @ ((source - a) ** 2).sum(axis=1)) + 1e-12)
    u, _, vt = np.linalg.svd(spread)
    turn = vt.T @ np.diag((1, 1, np.sign(np.linalg.det(vt.T @ u.T)))) @ u.T
    return turn, b - turn @ a


def skin(armature, names, parts):
    """(world points, weight of every named bone on every point) for all parts together."""
    points, weights = [], []
    for obj in parts:
        count = len(obj.data.vertices)
        own, total = np.zeros((count, len(names))), np.zeros(count)
        if obj.parent == armature and obj.parent_type == "BONE":
            if obj.parent_bone in names:
                own[:, names.index(obj.parent_bone)] = 1.0
            total[:] = 1.0
        else:
            bones = armature.data.bones
            groups = {g.index: g.name for g in obj.vertex_groups if g.name in bones and bones[g.name].use_deform}
            for v in obj.data.vertices:
                for g in v.groups:
                    if g.group in groups:
                        total[v.index] += g.weight
                        if groups[g.group] in names:
                            own[v.index, names.index(groups[g.group])] = g.weight
        points.append(np.array(shapes.basis_world(obj)))
        weights.append(own / np.maximum(total, 1e-9)[:, None])
    return np.vstack(points), np.vstack(weights)


def fit(armature, names, points, weights, offsets):
    """World offsets of the skin -> {bone: numbers}. names are ordered parents first."""
    to_world, rest = armature.matrix_world, armature.data.bones
    moving = np.abs(offsets).max(axis=1) > 1e-7
    reached = {n: np.flatnonzero(weights[:, i] > 0.01) for i, n in enumerate(names)}
    used = [n for n in names if moving[reached[n]].any()]
    turns = {n: (np.eye(3), np.zeros(3)) for n in names}

    def parent_turn(bone):
        while bone.parent:
            bone = bone.parent
            if bone.name in turns:
                return turns[bone.name]
        return np.eye(3), np.zeros(3)

    share = {n: np.zeros((len(reached[n]), 3)) for n in used}
    total = np.zeros_like(offsets)
    for _ in range(12):  # each bone in turn takes what the others leave over
        for n in used:
            index = reached[n]
            weight, p = weights[index, names.index(n)], points[index]
            total[index] -= share[n]
            pivots = None
            if rest[n].use_connect:  # cannot leave its parent's tip
                joint, (r, t) = np.array(to_world @ rest[n].head_local), parent_turn(rest[n])
                pivots = joint, r @ joint + t
            r, t = turns[n] = rigid(p, p + (offsets[index] - total[index]) / weight[:, None], weight ** 2, pivots)
            share[n] = (p @ r.T + t - p) * weight[:, None]
            total[index] += share[n]

    out, posed = {}, {}

    def pose_matrix(bone):
        """Where the bone ends up, in armature space."""
        if bone.name not in posed:
            if bone.name in used:
                r, t = turns[bone.name]
                move = Matrix.Translation(t) @ Matrix(r.tolist()).to_4x4()
                posed[bone.name] = to_world.inverted() @ move @ to_world @ bone.matrix_local
            elif bone.parent:
                posed[bone.name] = pose_matrix(bone.parent) @ bone.parent.matrix_local.inverted() @ bone.matrix_local
            else:
                posed[bone.name] = bone.matrix_local
        return posed[bone.name]

    for n in names:
        bone = rest[n]
        chain = {"parent_matrix": pose_matrix(bone.parent), "parent_matrix_local": bone.parent.matrix_local} if bone.parent else {}
        numbers = numbers_of(bone.convert_local_to_pose(pose_matrix(bone), bone.matrix_local, invert=True, **chain))
        numbers = ([0.0] * 3 if bone.use_connect else numbers[:3]) + numbers[3:6] + [0.0] * 3
        if not is_still(numbers):
            out[n] = numbers
    return out


def generate(armature, head_bone, face, landmarks, eyes, teeth, tongue, strength):
    """({expression: pose}, names of bones left out because constraints move them)"""
    parts = list(dict.fromkeys(o for o in (face, *eyes.values(), teeth, tongue) if o))
    weighted = {g.name for o in parts for g in o.vertex_groups} | {o.parent_bone for o in parts if o.parent == armature}
    below = [b.name for b in armature.data.bones[head_bone].children_recursive if b.name in weighted]
    blocked = [n for n in below if any(c.enabled for c in armature.pose.bones[n].constraints)]
    names = [n for n in below if n not in blocked]
    if not names:
        raise ValueError(
            f"No free bones below {head_bone} move this face. On a rig with controls, pose them and use Save Pose"
        )
    # The shape keys are made on copies: the user's meshes stay as they are.
    copies = {}
    try:
        for obj in parts:
            copy = copies[obj] = obj.copy()
            copy.data = obj.data.copy()
            copy.shape_key_clear()
            copy.parent, copy.matrix_world = None, obj.matrix_world.copy()
        shapes.generate(
            copies[face], landmarks, {s: copies.get(o) for s, o in eyes.items()}, copies.get(teeth), copies.get(tongue),
            strength, True,
        )
        points, weights = skin(armature, names, parts)
        poses = {}
        for name in shapes.ARKIT:
            offsets = []
            for obj in parts:
                key = shapes.key_map(copies[obj]).get(name)
                move = np.zeros((len(obj.data.vertices), 3))
                if key:
                    ends = np.empty((2, len(move) * 3), np.float32)
                    key.data.foreach_get("co", ends[0])
                    key.id_data.reference_key.data.foreach_get("co", ends[1])
                    move = (ends[0] - ends[1]).reshape(-1, 3) @ np.array(obj.matrix_world.to_3x3()).T
                offsets.append(move)
            pose = fit(armature, names, points, weights, np.vstack(offsets).astype(float))
            if pose:
                poses[name] = pose
    finally:
        for copy in copies.values():
            mesh = copy.data
            bpy.data.objects.remove(copy)
            bpy.data.meshes.remove(mesh)
    return poses, blocked

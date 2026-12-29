# SPDX-License-Identifier: GPL-3.0-or-later
"""Skeleton, weights and control rig in Blender.

The mesh hangs on a plain skeleton with the bone names of Unreal's mannequin. Motion capture moves it directly, and games can
use it as it is. The control rig is made by Rigify, which comes with Blender; the skeleton follows it while it is switched on.
"""
import math

import addon_utils
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from .solid import Solid

FOLLOW = "AnimationNoPro"  # name of the constraints
SIDES = {"l": "L", "r": "R"}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# bone: (parent, joint at its tip)
HUMAN = {
    "root": (None, None), "pelvis": ("root", "spine_01"), "spine_01": ("pelvis", "spine_02"), "spine_02": ("spine_01", "spine_03"),
    "spine_03": ("spine_02", "neck_01"), "neck_01": ("spine_03", "head"), "head": ("neck_01", "head_top"),
}
for _s in SIDES:
    HUMAN |= {
        f"clavicle_{_s}": ("spine_03", f"upperarm_{_s}"), f"upperarm_{_s}": (f"clavicle_{_s}", f"lowerarm_{_s}"),
        f"lowerarm_{_s}": (f"upperarm_{_s}", f"hand_{_s}"), f"hand_{_s}": (f"lowerarm_{_s}", f"knuckles_{_s}"),
        f"thigh_{_s}": ("pelvis", f"calf_{_s}"), f"calf_{_s}": (f"thigh_{_s}", f"foot_{_s}"),
        f"foot_{_s}": (f"calf_{_s}", f"ball_{_s}"), f"ball_{_s}": (f"foot_{_s}", f"toe_{_s}"),
    }
    for _f in FINGERS:
        HUMAN |= {
            f"{_f}_01_{_s}": (f"hand_{_s}", f"{_f}_02_{_s}"), f"{_f}_02_{_s}": (f"{_f}_01_{_s}", f"{_f}_03_{_s}"),
            f"{_f}_03_{_s}": (f"{_f}_02_{_s}", f"{_f}_tip_{_s}"),
        }
ANIMAL = {
    "root": (None, None), "pelvis": ("root", "spine_01"), "spine_01": ("pelvis", "spine_02"), "spine_02": ("spine_01", "spine_03"),
    "spine_03": ("spine_02", "spine_04"), "spine_04": ("spine_03", "neck_01"), "neck_01": ("spine_04", "neck_02"),
    "neck_02": ("neck_01", "head"), "head": ("neck_02", "head_top"), "tail_01": ("pelvis", "tail_02"), "tail_02": ("tail_01", "tail_03"),
    "tail_03": ("tail_02", "tail_04"), "tail_04": ("tail_03", "tail_top"),
}
for _s in SIDES:
    ANIMAL |= {
        f"clavicle_{_s}": ("spine_04", f"upperarm_{_s}"), f"upperarm_{_s}": (f"clavicle_{_s}", f"lowerarm_{_s}"),
        f"lowerarm_{_s}": (f"upperarm_{_s}", f"hand_{_s}"), f"hand_{_s}": (f"lowerarm_{_s}", f"paw_{_s}"), f"paw_{_s}": (f"hand_{_s}", f"tip_{_s}"),
        **{name: HUMAN[name] for name in (f"thigh_{_s}", f"calf_{_s}", f"foot_{_s}", f"ball_{_s}")},
    }
BUST = {"root": (None, None), "spine_03": ("root", "neck_01"), "neck_01": ("spine_03", "head"), "head": ("neck_01", "head_top")}
PROP = {"root": (None, None), "body": ("root", "body_top")}
BONES = {"HUMAN": HUMAN, "ANIMAL": ANIMAL, "BUST": BUST, "PROP": PROP}


def sides(pairs):
    return {f"{a}_{s}": f"{b}.{S}" for s, S in SIDES.items() for a, b in pairs}


# skeleton bone: bone of Rigify's template
_HUMAN = {
    "root": "root", "pelvis": "spine", "spine_01": "spine.001", "spine_02": "spine.002", "spine_03": "spine.003",
    "neck_01": "spine.004", "head": "spine.006", "body": "spine",
} | sides((
    ("clavicle", "shoulder"), ("upperarm", "upper_arm"), ("lowerarm", "forearm"), ("hand", "hand"),
    ("thigh", "thigh"), ("calf", "shin"), ("foot", "foot"), ("ball", "toe"),
    *((f"{f}_0{n}", f"{'thumb' if f == 'thumb' else 'f_' + f}.0{n}") for f in FINGERS for n in "123"),
))
_ANIMAL = {
    "root": "root", "pelvis": "spine.004", "spine_01": "spine.005", "spine_02": "spine.006", "spine_03": "spine.007", "spine_04": "spine.008",
    "neck_01": "spine.009", "neck_02": "spine.010", "head": "spine.011", "tail_01": "spine.003", "tail_02": "spine.002", "tail_03": "spine.001", "tail_04": "spine",
} | sides((
    ("clavicle", "shoulder"), ("upperarm", "front_thigh"), ("lowerarm", "front_shin"), ("hand", "front_foot"), ("paw", "front_toe"),
    ("thigh", "thigh"), ("calf", "shin"), ("foot", "foot"), ("ball", "toe"),
))
RIGIFY = {"HUMAN": _HUMAN, "ANIMAL": _ANIMAL, "BUST": _HUMAN, "PROP": _HUMAN}
PIVOT = {"HUMAN": "spine_02", "ANIMAL": "spine_04"}  # the bone at whose start Rigify bends the spine, the torso control carries that point
LOOSE = {("ANIMAL", "spine.003"), ("BUST", "spine.004")}  # chains that Rigify cannot join to the spine: a tail behind the hips, a neck on one bone
FACE = ("eye_l", "eye_r", "jaw")  # added when the face gets its expressions
LONE = {"BUST": "spine.003", "PROP": "spine"}  # bones that get one plain control instead of the spine of the template


def arrays(context, objects):
    """Vertices in the world and triangles of some meshes, as they look now."""
    deps, spots, faces, count = context.evaluated_depsgraph_get(), [], [], 0
    for obj in objects:
        seen = obj.evaluated_get(deps)
        mesh = seen.to_mesh()
        mesh.calc_loop_triangles()
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
        world = np.array(seen.matrix_world)
        spots.append(co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3])
        faces.append(tri.reshape(-1, 3) + count)
        count += len(mesh.vertices)
        seen.to_mesh_clear()
    return np.concatenate(spots), np.concatenate(faces)


def bend(joints):
    """Elbows point back and knees to the front, at least a little: a straight limb would not know which way to bend."""
    for s in SIDES:
        if "upperarm_" + s not in joints:
            return
        for a, b, c, way in (("upperarm_", "lowerarm_", "hand_", 1), ("thigh_", "calf_", "foot_", -1)):
            a, b, c = (joints[n + s] for n in (a, b, c))
            along = c - a
            line = a + along * ((b - a).dot(along) / along.dot(along))
            missing = .02 * along.length - (b.y - line.y) * way
            if missing > 0:
                b.y += missing * way


def usual_joints(context, kind, co):
    """The joints of Rigify's template as big as the model, for a model whose own could not be found."""
    template = new_template(context, kind, "AnimationNoPro Template")
    names, bones = RIGIFY[kind], template.data.bones
    out = {n: np.array(bones[names[n]].head_local) for n in BONES[kind] if names[n] in bones}
    for name, (_, end) in BONES[kind].items():
        if end and end not in out and name in out:
            out[end] = np.array(bones[names[name]].tail_local)
    drop(template)
    spots = np.array(list(out.values()))
    low, high = co.min(0), co.max(0)
    factor = (high[2] - low[2]) / np.ptp(spots[:, 2])
    base = np.array([0, (spots[:, 1].min() + spots[:, 1].max()) / 2, spots[:, 2].min()])
    ground = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    return {n: (v - base) * factor + ground for n, v in out.items()}


def make_skeleton(context, name, kind, joints):
    """joints: {name: position in the world}"""
    joints = {n: Vector(v) for n, v in joints.items()}
    center = joints.get("pelvis") or joints.get("spine_03") or joints["body"]
    foot = Vector((center.x, center.y, min(v.z for v in joints.values())))
    joints = {n: v - foot for n, v in joints.items()}
    if kind == "HUMAN":
        bend(joints)
    tall = max(v.z for v in joints.values())
    joints["root"] = Vector()
    for s, way in (("l", 1), ("r", -1)):
        if "upperarm_" + s not in joints:
            continue
        shoulder = joints["upperarm_" + s]
        if kind == "ANIMAL":  # the shoulder blade
            joints["clavicle_" + s] = shoulder + Vector((-.5 * shoulder.x, .08 * tall, .17 * tall))
            continue
        joints["clavicle_" + s] = Vector((joints["neck_01"].x + way * .014 * tall, joints["neck_01"].y - .01 * tall, shoulder.z + .015 * tall))
        ends = [joints[f"{f}_01_{s}"] for f in FINGERS[1:] if f"{f}_01_{s}" in joints]
        joints["knuckles_" + s] = sum(ends, Vector()) / len(ends) if ends else joints["hand_" + s].lerp(joints["tip_" + s], .5)
    data = bpy.data.armatures.new(name)
    rig = bpy.data.objects.new(name, data)
    rig.location = foot
    context.scene.collection.objects.link(rig)
    select(context, rig, [rig])
    bpy.ops.object.mode_set(mode="EDIT")
    for bone, (parent, end) in BONES[kind].items():
        if bone not in joints:
            continue
        b = data.edit_bones.new(bone)
        b.head = joints[bone]
        b.tail = joints[end] if end else Vector((0, .1 * tall, 0))
        b.use_deform = parent is not None
        if parent:
            b.parent = data.edit_bones[parent]
            b.use_connect = (b.parent.tail - b.head).length < 1e-4 * tall
        b.align_roll(Vector((0, 0, 1)) if abs(b.vector.normalized().z) < .7 else Vector((0, -1, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")
    data.use_mirror_x = True
    data.display_type = "OCTAHEDRAL"
    rig.show_in_front = True
    rig["autorig"] = kind
    return rig


# --- weights -----------------------------------------------------------------------------------

def closed_skin(co, tri, detail):
    """A closed mesh around the model. Returns it and how big its faces are."""
    mesh = bpy.data.meshes.new("AnimationNoPro skin")
    mesh.from_pydata(co.tolist(), [], tri.tolist())
    whole = bmesh.new()  # imported models are often cut along their UV seams, and busts are open below
    whole.from_mesh(mesh)
    bmesh.ops.remove_doubles(whole, verts=whole.verts, dist=1e-5 * float(np.ptp(co, 0).max()))
    bmesh.ops.holes_fill(whole, edges=[e for e in whole.edges if e.is_boundary], sides=0)
    whole.to_mesh(mesh)
    whole.free()
    skin = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(skin)
    close = skin.modifiers.new("Skin", "REMESH")
    close.mode = "VOXEL"  # as fine as the fingers need, but with 40000 points at most
    close.voxel_size = max(float(np.ptp(co, 0).max()) / detail, (sum(f.area for f in mesh.polygons) / 40000) ** .5)
    cube = close.voxel_size
    select(bpy.context, skin, [skin])
    bpy.ops.object.modifier_apply(modifier=close.name)
    return skin, cube


def block_skin(co, tri):
    """The same made of cubes. Coarser, but it also closes models with many open layers."""
    solid = Solid(co, tri)
    spots, faces = solid.shell()
    mesh = bpy.data.meshes.new("AnimationNoPro skin")
    mesh.from_pydata(spots.tolist(), [], faces.tolist())
    skin = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(skin)
    return skin, solid.size


def heat(context, skin, skeleton, cube):
    """Weights by Blender's heat method. It gives up on small models, so both are as big as a house while it works."""
    bones = bpy.data.objects.new("AnimationNoPro bones", skeleton.data)
    context.scene.collection.objects.link(bones)
    grown = Matrix.Scale(.1 / cube, 4)
    bones.matrix_world, skin.matrix_world = grown @ skeleton.matrix_world, grown
    context.view_layer.update()
    select(context, bones, [skin, bones])
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    skin.modifiers.clear()
    skin.parent, skin.matrix_world = None, Matrix()
    bpy.data.objects.remove(bones)
    return any(v.groups for v in skin.data.vertices)


def add_weights(context, objects, skeleton, detail=200):
    """Bind the meshes to the skeleton. Blender's heat method only works on closed meshes in one piece, so it gets a closed
    skin around the whole model, and every mesh takes the weights of the nearest place of it. Clothes and body then move alike."""
    pose, skeleton.data.pose_position = skeleton.data.pose_position, "REST"
    kept = {(obj, name): take_weights(obj, name) for obj in objects for name in FACE}
    for name in FACE:
        if bone := skeleton.data.bones.get(name):
            bone.use_deform = False  # not found by heat from outside of the head
    co, tri = arrays(context, objects)
    skin, cube = closed_skin(co, tri, detail)
    try:
        if not heat(context, skin, skeleton, cube):
            drop(skin)
            skin, cube = block_skin(co, tri)
            if not heat(context, skin, skeleton, cube):
                raise RuntimeError("Blender found no weights for this model")
        names = [g.name for g in skin.vertex_groups]
        for obj in objects:
            for name in names:
                if old := obj.vertex_groups.get(name):
                    obj.vertex_groups.remove(old)
                obj.vertex_groups.new(name=name)
            select(context, skin, [skin, obj])
            bpy.ops.object.data_transfer(
                data_type="VGROUP_WEIGHTS", vert_mapping="POLYINTERP_NEAREST", layers_select_src="ALL", layers_select_dst="NAME", mix_mode="REPLACE",
            )
            select(context, obj, [obj])
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)  # as many as games allow
            bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
            bpy.ops.object.vertex_group_clean(group_select_mode="ALL", limit=.001)
            stiffen(obj, skeleton)
            bind(obj, skeleton)
            for name in FACE:
                if name in skeleton.data.bones and kept[obj, name]:
                    share(obj, skeleton, name, kept[obj, name])
    finally:
        for name in FACE:
            if bone := skeleton.data.bones.get(name):
                bone.use_deform = True
        skeleton.data.pose_position = pose
        drop(skin)


def stiffen(obj, skeleton):
    """Hair, eyes, teeth, glasses and hats must not bend with the neck. What hangs only on the head and the neck, but does not
    go around the neck like skin or a collar, follows the head alone."""
    names = {g.index: g.name for g in obj.vertex_groups}
    if "head" not in names.values() or "neck_01" not in skeleton.data.bones or not obj.data.vertices:
        return
    neck, around = skeleton.matrix_world @ skeleton.data.bones["neck_01"].head_local, set()
    for vertex in obj.data.vertices:
        part = {names[g.group]: g.weight for g in vertex.groups}
        head = part.get("head", 0)
        if head + part.get("neck_01", 0) + part.get("neck_02", 0) < .5:
            return
        if head < .5:
            place = obj.matrix_world @ vertex.co - neck
            around.add(int(math.degrees(math.atan2(place.y, place.x)) // 45))
    if len(around) < 7:
        for bone in skeleton.data.bones:
            if bone.name != "head" and (group := obj.vertex_groups.get(bone.name)):
                obj.vertex_groups.remove(group)
        obj.vertex_groups["head"].add(range(len(obj.data.vertices)), 1, "REPLACE")


def take_weights(obj, name):
    """Remove a vertex group and return what was in it: {vertex: weight}"""
    group = obj.vertex_groups.get(name)
    if not group:
        return {}
    weights = {v.index: g.weight for v in obj.data.vertices for g in v.groups if g.group == group.index}
    obj.vertex_groups.remove(group)
    return weights


def share(obj, skeleton, name, weights):
    """Give a bone its part of some vertices: {vertex: weight}. The other bones keep the rest."""
    take_weights(obj, name)
    others = {g.index: g for g in obj.vertex_groups if g.name in skeleton.data.bones}
    group = obj.vertex_groups.new(name=name)
    for i, weight in weights.items():
        old = [(others[g.group], g.weight) for g in obj.data.vertices[i].groups if g.group in others]
        total = sum(w for _, w in old)
        for other, w in old:
            if weight < 1 and total:
                other.add([i], w / total * (1 - weight), "REPLACE")
            else:
                other.remove([i])
        group.add([i], weight, "REPLACE")


def add_face_bones(context, skeleton, spots, weights):
    """Eyes and jaw, to pose by hand and for games. Captured expressions move the shape keys instead.
    spots: {bone: (start, end) in the world}, weights: {(bone, mesh): {vertex: weight}}"""
    controls = controls_of(skeleton)
    follows = follows_controls(skeleton)
    follow_controls(skeleton, False)
    hidden = skeleton.hide_get()
    select(context, skeleton, [skeleton])
    bpy.ops.object.mode_set(mode="EDIT")
    bones, local = skeleton.data.edit_bones, skeleton.matrix_world.inverted()
    for name, (start, end) in spots.items():
        bone = bones.get(name) or bones.new(name)
        bone.head, bone.tail = local @ start, local @ end
        bone.parent, bone.use_connect = bones["head"], False
        bone.align_roll(Vector((0, 0, 1)))
    bpy.ops.object.mode_set(mode="OBJECT")
    for (name, obj), part in weights.items():
        if not armature_modifier(obj) and not obj.parent:  # eyes or teeth that were not selected for the rig
            head = obj.vertex_groups.get("head") or obj.vertex_groups.new(name="head")
            head.add(range(len(obj.data.vertices)), 1, "REPLACE")
            bind(obj, skeleton)
        share(obj, skeleton, name, part)
    skeleton.hide_set(hidden)
    if controls:
        add_controls(context, skeleton)
        follow_controls(skeleton, follows)


def armature_modifier(obj):
    return next((m for m in obj.modifiers if m.type == "ARMATURE"), None)


def bind(obj, skeleton):
    modifier = armature_modifier(obj)
    if not modifier:
        modifier = obj.modifiers.new("Armature", "ARMATURE")
        after = [i for i, m in enumerate(obj.modifiers) if m.type in {"SUBSURF", "MULTIRES", "SOLIDIFY", "BEVEL"}]
        if after:
            obj.modifiers.move(len(obj.modifiers) - 1, after[0])
    modifier.object = skeleton
    if not obj.parent:
        obj.parent = skeleton
        obj.matrix_parent_inverse = skeleton.matrix_world.inverted()


def select(context, active, objects):
    if context.object and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in context.selected_objects:
        obj.select_set(False)
    for obj in objects:
        obj.hide_set(False)
        obj.select_set(True)
    context.view_layer.objects.active = active


# --- the control rig ---------------------------------------------------------------------------

def drop(obj):
    """Delete an object of our own with its mesh or armature."""
    data = obj.data
    bpy.data.objects.remove(obj)
    (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.armatures).remove(data)


def new_template(context, kind, name):
    if not addon_utils.check("rigify")[1]:
        addon_utils.enable("rigify", default_set=True)  # like its tick in the preferences, it does not start without one
    from rigify.metarigs import human
    from rigify.metarigs.Basic import basic_quadruped
    data = bpy.data.armatures.new(name)
    template = bpy.data.objects.new(name, data)
    context.scene.collection.objects.link(template)
    select(context, template, [template])
    (basic_quadruped if kind == "ANIMAL" else human).create(template)
    bpy.ops.object.mode_set(mode="OBJECT")
    return template


def fitted_template(context, skeleton):
    """Rigify's template with only the bones that the skeleton has, where the skeleton has them."""
    kind = skeleton["autorig"]
    names = {b.name: RIGIFY[kind][b.name] for b in skeleton.data.bones if b.name in RIGIFY[kind] and b.name != "root"}
    template = new_template(context, kind, skeleton.name + " Template")
    template.matrix_world = skeleton.matrix_world
    if kind in LONE:
        template.pose.bones[LONE[kind]].rigify_type = "basic.super_copy"
    starts = {b.name for b in template.pose.bones if b.rigify_type}
    bpy.ops.object.mode_set(mode="EDIT")
    bones = template.data.edit_bones
    for name in [b.name for b in bones if b.name not in names.values() and not (kind == "HUMAN" and b.name.startswith("heel"))]:
        bones.remove(bones[name])
    for bone in bones:
        bone.use_connect = False
    for name, other in names.items():
        source, bone = skeleton.data.bones[name], bones[other]
        bone.head, bone.tail = source.head_local, source.tail_local
        bone.align_roll(source.matrix_local.to_3x3().col[2])
        bone.parent = bones.get(names.get(source.parent.name, "")) if source.parent else None
    for bone in bones:  # Rigify reads a chain as connected bones, up to the next one with a type of its own
        bone.use_connect = bool(bone.parent) and bone.name not in starts and not bone.name.startswith("heel")
    for s in SIDES.values() if kind == "HUMAN" else ():
        foot, toe, heel = bones["foot." + s], bones["toe." + s], bones["heel.02." + s]
        wide = .16 * (toe.tail - foot.head).length * (1 if s == "L" else -1)
        back = Vector((foot.head.x, foot.head.y + .3 * (foot.head - toe.tail).length, min(toe.tail.z, toe.head.z)))
        heel.head, heel.tail = back - Vector((wide, 0, 0)), back + Vector((wide, 0, 0))
        heel.roll = 0
    bpy.ops.object.mode_set(mode="OBJECT")
    for bone in template.pose.bones:
        if (kind, bone.name) in LOOSE:
            bone.rigify_parameters.connect_chain = False
        if bone.rigify_type.startswith("limbs.") and hasattr(bone.rigify_parameters, "segments"):
            bone.rigify_parameters.segments = bone.rigify_parameters.bbones = 1
    return template


def controls_of(skeleton):
    """The control rig, unless it was deleted."""
    rig = skeleton.get("autorig_controls")
    return rig if rig and rig.users_scene else None


def add_controls(context, skeleton):
    """Make the control rig, or make it again with its animation kept, and let the skeleton follow it."""
    old = controls_of(skeleton)
    motion = old.animation_data if old else None
    if motion and motion.nla_tracks:
        raise ValueError(f"{old.name} has strips in the Nonlinear Animation editor, which Rigify would delete. Move them to an action first")
    action = motion.action if motion else None  # Rigify takes it off
    slot = motion.action_slot if action else None
    switches = {(b.name, key): value for b in old.pose.bones for key, value in b.items() if isinstance(value, (int, float))} if old else {}
    follow_controls(skeleton, False)
    template = fitted_template(context, skeleton)
    from rigify.generate import generate_rig
    try:
        template.data.rigify_rig_basename = skeleton.name + " Controls"
        if old:
            old.hide_set(False)
            template.data.rigify_target_rig = old
        select(context, template, [template])
        generate_rig(context, template)
        rig = template.data.rigify_target_rig
        if not old:
            rig.matrix_world = skeleton.matrix_world
        if action:
            rig.animation_data_create().action = action
            rig.animation_data.action_slot = slot
        for (bone, key), value in switches.items():  # IK or FK and the like
            if bone in rig.pose.bones and key in rig.pose.bones[bone]:
                rig.pose.bones[bone][key] = value
    finally:
        select(context, skeleton, [skeleton])
        drop(template)
    names = RIGIFY[skeleton["autorig"]]
    pairs = {b.name: next((n for n in ("DEF-" + names[b.name], names[b.name]) if n in rig.data.bones), None) for b in skeleton.data.bones if b.name in names}
    face = {name: pairs.get("head") for name in FACE if name in skeleton.data.bones}  # controls themselves: turn them by hand
    add_children(context, rig, {FOLLOW + " " + name: (bone, skeleton, name) for name, bone in (pairs | face).items() if bone})
    hidden = rig.data.collections.get(FOLLOW) or rig.data.collections.new(FOLLOW)
    hidden.is_visible = False
    shown = rig.data.collections.get("Eyes and Jaw") or rig.data.collections.new("Eyes and Jaw") if face else None
    for bone in rig.data.bones:
        if bone.name.startswith(FOLLOW + " "):
            (shown if bone.name.removeprefix(FOLLOW + " ") in face else hidden).assign(bone)
    skeleton["autorig_controls"] = rig
    follow_controls(skeleton, True)
    select(context, rig, [rig])
    return rig


def copy_transforms(bone, target, name):
    follow = bone.constraints.new("COPY_TRANSFORMS")
    follow.name, follow.target, follow.subtarget = FOLLOW, target, name


def add_children(context, rig, wanted):
    """wanted: {new bone: (bone it hangs on, other armature, its bone)}. The new one rests like the bone of the other armature,
    so copying its transforms moves that one by just as much. Rigify turns the bones of arms, legs and fingers around their axis."""
    select(context, rig, [rig])
    rig.data.use_mirror_x = False  # or moving a right bone would move the left one
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    for name, (parent, other, source) in wanted.items():
        rest = other.data.bones[source]
        bone = bones.new(name)
        bone.tail = (0, rest.length, 0)
        bone.matrix = rest.matrix_local
        bone.parent, bone.use_deform = bones[parent], False
    bpy.ops.object.mode_set(mode="OBJECT")


def follow_controls(skeleton, on):
    """The skeleton follows the control rig, or is free for motion capture."""
    rig = controls_of(skeleton)
    for bone in skeleton.pose.bones:
        if old := bone.constraints.get(FOLLOW):
            bone.constraints.remove(old)
        if on and rig and FOLLOW + " " + bone.name in rig.data.bones:
            copy_transforms(bone, rig, FOLLOW + " " + bone.name)
    if rig:
        rig.hide_set(not on)
        skeleton.hide_set(on)  # its bones would lie over the controls


def follows_controls(skeleton):
    return any(FOLLOW in b.constraints for b in skeleton.pose.bones)


# --- motion ------------------------------------------------------------------------------------

def control_of(rig, name):
    """The control that turns a bone of the template: neck and head have names of their own, limbs have one for FK."""
    stem, dot, end = name.partition(".")
    return next((n for n in (f"{stem}_fk{dot}{end}", name) if n in rig.pose.bones), None)


def bake_to_controls(context, skeleton):
    """Put the motion of the skeleton on the controls, so that it can be changed by hand. The take of the skeleton stays."""
    start, end = skeleton.animation_data.action.frame_range
    rig, names = controls_of(skeleton), RIGIFY[skeleton["autorig"]]
    follow_controls(skeleton, False)
    pairs = {control_of(rig, names[b.name]): b.name for b in skeleton.data.bones if b.name in names}
    pairs |= {"neck": "neck_01", "head": "head", "torso": PIVOT.get(skeleton["autorig"])}
    pairs = {c: b for c, b in pairs.items() if c and b and c in rig.pose.bones and b in skeleton.data.bones}
    rig.hide_set(False)
    select(context, rig, [rig])
    if rig.animation_data:
        rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
        if "IK_FK" in bone:
            bone["IK_FK"] = 1.0
        for collection in rig.data.bones[bone.name].collections if bone.name in pairs else ():
            collection.is_visible = True  # hidden bones would not be baked
    actor = skeleton.copy()
    actor.data = skeleton.data.copy()
    context.scene.collection.objects.link(actor)
    add_children(context, actor, {"Control " + control: (name, rig, control) for control, name in pairs.items()})
    select(context, rig, [rig])
    bpy.ops.object.mode_set(mode="POSE")
    try:
        for bone in rig.pose.bones:
            mark(rig, bone, bone.name in pairs)
            if bone.name in pairs:
                copy_transforms(bone, actor, "Control " + bone.name)
        bpy.ops.nla.bake(
            frame_start=math.floor(start), frame_end=math.ceil(end), only_selected=True, visual_keying=True, clear_constraints=False, use_current_action=True, bake_types={"POSE"},
        )
    finally:
        for name in pairs:
            if follow := rig.pose.bones[name].constraints.get(FOLLOW):
                rig.pose.bones[name].constraints.remove(follow)
        bpy.ops.object.mode_set(mode="OBJECT")
        drop(actor)
        follow_controls(skeleton, True)


def mark(rig, bone, on):
    """Select a bone. Blender 5 moved the switch from the bone to the pose bone."""
    (bone if hasattr(bone, "select") else rig.data.bones[bone.name]).select = on

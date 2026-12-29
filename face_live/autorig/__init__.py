# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks at a model, suggests a rig, builds it, paints the weights and makes the model ready for capture."""
import math

import bpy
import numpy as np
from bpy.props import CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Matrix, Vector

from . import build, find
from .. import shapes

KINDS = (
    ("HUMAN", "Human", "Spine, neck, head, arms, legs and the fingers that were found"),
    ("ANIMAL", "Four Legs", "Spine, neck, head, tail and four paws or hooves"),
    ("BUST", "Bust", "Chest, neck and head, for face capture"),
    ("PROP", "Prop", "One bone for a stiff thing"),
)
LABEL = {kind: label for kind, label, _ in KINDS}


def picked(context):
    """The meshes of the model: the selected ones, or the ones that were looked at before."""
    meshes = [o for o in context.view_layer.objects.selected if o.type == "MESH"]
    return meshes or [m.object for m in context.scene.autorig.meshes if m.object and m.object.name in context.scene.objects]


def armature_of(meshes):
    return next((m.object for m in map(build.armature_modifier, meshes) if m and m.object), None)


def look(context, meshes, want=None):
    """Look at the model and write what was found into the panel. Returns the joints."""
    p = context.scene.autorig
    co, tri = build.arrays(context, meshes)
    if len(tri) < 20:
        raise ValueError("Select the meshes of the model first")
    kind, sure, turn, joints = find.look(co, tri, want)
    p.meshes.clear()
    for obj in meshes:
        p.meshes.add().object = obj
    p.kind, p.turn = kind, turn
    note = f"Looks like: {LABEL[kind]} ({sure:.0%} sure)" if not want else f"Rig: {LABEL[kind]}"
    if turn:
        note += "\nIt does not face the front (-Y)"
    elif not joints:
        note += "\nJoints not found: the skeleton gets usual\nproportions, move its joints into place"
    elif kind == "HUMAN":
        count = [sum(f"{f}_01_{s}" in joints for f in build.FINGERS) for s in "lr"]
        note += f"\nFingers: {count[0]} left, {count[1]} right"
        if min(count) < 4:
            note += "\nFingers that touch each other are not found"
    elif kind == "ANIMAL":
        note += "\nCheck the joints: animals differ a lot"
    p.note = note
    return joints, co


def free(skeleton):
    """Let motion capture move the model, if the controls did until now."""
    if skeleton and "autorig" in skeleton and build.follows_controls(skeleton):
        build.follow_controls(skeleton, False)


def add_face_bones(context, skeleton, face, landmarks, found):
    """Bones for the eyes and the jaw that shapes.generate found."""
    chin = landmarks["chin"]
    spots, weights = {"jaw": (found["pivot"], chin)}, {("jaw", face): dict(found["jaw"])}
    for obj, share in found["mouth"]:
        weights.setdefault(("jaw", obj), {}).update(share)
    for side, (obj, index) in found["eyes"].items():
        points = np.array(shapes.basis_world(obj))[index]
        middle, name = Vector((points.min(0) + points.max(0)) / 2), "eye_" + side[0].lower()
        spots[name] = middle, middle - Vector((0, float(np.ptp(points[:, 1])), 0))
        weights[name, obj] = dict.fromkeys(index.tolist(), 1.0)
    active, selected = context.view_layer.objects.active, context.selected_objects[:]
    build.add_face_bones(context, skeleton, spots, weights)
    build.select(context, active, [o for o in selected if not o.hide_get()])


def for_phone(scene):
    head, p = scene.face_live.head, scene.autorig
    controls = head and "autorig" in head and build.controls_of(head)
    return {
        "picked": [o.name for o in bpy.context.view_layer.objects.selected if o.type == "MESH"], "turn": bool(p.turn),
        "rig": head.name if head and head.type == "ARMATURE" else "", "controls": build.follows_controls(head) if controls else None,
    }


class Step:
    """What all buttons share: a message instead of an error when something is not possible."""
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            message = self.run(context, context.scene.autorig)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error).removeprefix("Error: ").strip())
            return {"CANCELLED"}
        if message:
            self.report({"INFO"}, message)
        return {"FINISHED"}


def need_skeleton(p):
    if not p.skeleton or "autorig" not in p.skeleton:
        raise ValueError("Create the skeleton first")
    return p.skeleton


def need_meshes(context):
    meshes = picked(context)
    if not meshes:
        raise ValueError("Select the meshes of the model first")
    return meshes


def make_skeleton(context, p, want=None):
    meshes = need_meshes(context)
    joints, co = look(context, meshes, want)
    if p.turn:
        raise ValueError("The model does not face the front. Press Turn to Front first")
    joints = joints or build.usual_joints(context, p.kind, co)
    old = p.skeleton
    if old and "autorig_controls" not in old and not old.children and armature_of(meshes) != old:
        build.drop(old)  # one that was never used
    p.skeleton = build.make_skeleton(context, max(meshes, key=lambda o: len(o.data.vertices)).name + " Rig", p.kind, joints)
    return meshes


def auto_rig(context, p):
    paint(context, p, make_skeleton(context, p))
    build.add_controls(context, p.skeleton)


def paint(context, p, meshes):
    skeleton = need_skeleton(p)
    other = armature_of(meshes)
    if other and other != skeleton:
        raise ValueError(f"The model already follows the armature {other.name}. Use My Model works with it. To rig it anew, remove its Armature modifier")
    build.add_weights(context, meshes, skeleton)


class AUTORIG_OT_detect(Step, bpy.types.Operator):
    """Look at the selected meshes and suggest a rig. Select the whole model: body, clothes, eyes, hair"""
    bl_idname = "autorig.detect"
    bl_label = "Detect Model"

    def run(self, context, p):
        meshes = need_meshes(context)
        look(context, meshes)
        if armature := armature_of(meshes):
            p.note += f"\nIt already has a rig: {armature.name}"
        return p.note.splitlines()[0]


class AUTORIG_OT_turn(Step, bpy.types.Operator):
    """Turn the model around the vertical axis so that it faces the front view (-Y)"""
    bl_idname = "autorig.turn"
    bl_label = "Turn to Front"

    def run(self, context, p):
        meshes = need_meshes(context)
        tops = set()
        for obj in meshes:
            while obj.parent:
                obj = obj.parent
            tops.add(obj)
        corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
        center = Vector([(min(c[i] for c in corners) + max(c[i] for c in corners)) / 2 for i in range(3)])
        turn = Matrix.Translation(center) @ Matrix.Rotation(math.radians(p.turn), 4, "Z") @ Matrix.Translation(-center)
        for obj in tops:
            obj.matrix_world = turn @ obj.matrix_world
        context.view_layer.update()
        look(context, meshes)


class AUTORIG_OT_skeleton(Step, bpy.types.Operator):
    """Put a skeleton of the chosen type into the model. Then check its joints in Edit Mode before you paint the weights"""
    bl_idname = "autorig.skeleton"
    bl_label = "Create Skeleton"

    def run(self, context, p):
        make_skeleton(context, p, p.kind)


class AUTORIG_OT_joints(Step, bpy.types.Operator):
    """Move the joints in Edit Mode. The other side follows (X-Axis Mirror)"""
    bl_idname = "autorig.joints"
    bl_label = "Move Joints"

    def run(self, context, p):
        skeleton = need_skeleton(p)
        if skeleton.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
            return "Now press Paint Weights and Build Controls again" if skeleton.children else None
        build.select(context, skeleton, [skeleton])
        bpy.ops.object.mode_set(mode="EDIT")


class AUTORIG_OT_weights(Step, bpy.types.Operator):
    """Paint the weights of the model for this skeleton. Replaces the weights of these bones"""
    bl_idname = "autorig.weights"
    bl_label = "Paint Weights"

    def run(self, context, p):
        paint(context, p, need_meshes(context))


class AUTORIG_OT_controls(Step, bpy.types.Operator):
    """Build the control rig with Rigify: IK and FK arms and legs, spine, head and fingers. Press again after you moved joints"""
    bl_idname = "autorig.controls"
    bl_label = "Build Controls"

    def run(self, context, p):
        build.add_controls(context, need_skeleton(p))


class AUTORIG_OT_auto(Step, bpy.types.Operator):
    """All steps at once: detect the selected model, create the skeleton, paint the weights and build the controls"""
    bl_idname = "autorig.auto"
    bl_label = "Auto Rig"

    def run(self, context, p):
        if other := armature_of(need_meshes(context)):
            raise ValueError(f"The model already has a rig: {other.name}. Use My Model works with it")
        auto_rig(context, p)
        return f"{LABEL[p.kind]} rig is ready"


class AUTORIG_OT_follow(Step, bpy.types.Operator):
    """Switch between the control rig and free bones for motion capture. Keys of both stay"""
    bl_idname = "autorig.follow"
    bl_label = "Switch Controls and Mocap"

    def run(self, context, p):
        skeleton = need_skeleton(p)
        if not build.controls_of(skeleton):
            raise ValueError("Build the controls first")
        on = not build.follows_controls(skeleton)
        build.follow_controls(skeleton, on)
        active = build.controls_of(skeleton) if on else skeleton
        build.select(context, active, [active])


def face_of(meshes, armature, head):
    """The mesh with the face: one with expressions, or the biggest that hangs on both the head and the bone below it."""
    def score(obj):
        keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else ()
        groups = {g.name: g.index for g in obj.vertex_groups}
        wanted = {groups.get(head), groups.get(armature.data.bones[head].parent.name if armature.data.bones[head].parent else "")} - {None}
        used = {g.group for v in obj.data.vertices for g in v.groups if g.weight > .3} & wanted
        return "jawOpen" in keys, len(used), len(obj.data.vertices)
    return max(meshes, key=score)


class AUTORIG_OT_use(Step, bpy.types.Operator):
    """Use the selected model for capture: finds its face, head bone and body. A model without a rig gets one first, others keep theirs"""
    bl_idname = "autorig.use"
    bl_label = "Use My Model"

    def run(self, context, p):
        from .. import State, use_model  # not yet there when this file is loaded
        if State.edit or State.take is not None:
            raise ValueError("Finish the recording or the expression edit first")
        meshes = need_meshes(context)
        armature = armature_of(meshes)
        if not armature:
            auto_rig(context, p)
            armature = p.skeleton
        head = next((b.name for b in armature.data.bones if b.name.lower().endswith("head") and b.use_deform), None)
        if not head:
            raise ValueError(f"No head bone found in {armature.name}. Choose it under Head Bone")
        if "autorig" in armature:
            build.follow_controls(armature, False)
            build.select(context, armature, [armature])
            p.skeleton = armature
        face = face_of(meshes, armature, head)
        use_model(context.scene, meshes, face, armature, head)
        if not face.data.shape_keys:
            return "Ready for body capture. For the face go on with 3: Find Landmarks, then Generate"
        return "The model is ready for capture"


class AUTORIG_OT_bake(Step, bpy.types.Operator):
    """Copy the captured motion to the FK controls, one key per frame, to change it by hand. The take stays"""
    bl_idname = "autorig.bake"
    bl_label = "Mocap to Controls"

    def run(self, context, p):
        skeleton = need_skeleton(p)
        if not build.controls_of(skeleton):
            raise ValueError("Build the controls first")
        if not skeleton.animation_data or not skeleton.animation_data.action:
            raise ValueError("The skeleton has no captured motion yet. Record a take first")
        build.bake_to_controls(context, skeleton)
        return "The motion is on the controls"


# --- interface ---------------------------------------------------------------------------------

class AutoRigMesh(bpy.types.PropertyGroup):
    object: PointerProperty(type=bpy.types.Object)


class AutoRigProps(bpy.types.PropertyGroup):
    meshes: CollectionProperty(type=AutoRigMesh)
    kind: EnumProperty(name="Rig", items=KINDS, description="Detect Model suggests one, you can choose another")
    note: StringProperty()
    turn: IntProperty()
    skeleton: PointerProperty(name="Skeleton", type=bpy.types.Object, poll=lambda self, obj: "autorig" in obj)


def draw(layout, p):
    """The part of the panel for rigging"""
    column = layout.column()
    column.scale_y = 1.3
    column.operator("autorig.auto", icon="ARMATURE_DATA")
    for line in p.note.splitlines():
        layout.label(text=line)
    if p.turn:
        layout.operator("autorig.turn", icon="FILE_REFRESH")
    if p.skeleton and build.controls_of(p.skeleton):
        on = build.follows_controls(p.skeleton)
        row = layout.row(align=True)
        row.operator("autorig.follow", text="Controls", depress=on)
        row.operator("autorig.follow", text="Mocap", depress=not on)
        layout.operator("autorig.bake", icon="ACTION")

    header, box = layout.panel("autorig_steps", default_closed=True)
    header.label(text="Step by Step")
    if box:
        box.operator("autorig.detect", icon="VIEWZOOM")
        box.prop(p, "kind")
        box.operator("autorig.skeleton")
        box.prop(p, "skeleton")
        moving = bool(p.skeleton) and p.skeleton.mode == "EDIT"
        box.operator("autorig.joints", text="Done" if moving else "Move Joints", depress=moving)
        box.operator("autorig.weights")
        box.operator("autorig.controls")


CLASSES = (
    AutoRigMesh, AutoRigProps, AUTORIG_OT_detect, AUTORIG_OT_turn, AUTORIG_OT_skeleton, AUTORIG_OT_joints, AUTORIG_OT_weights, AUTORIG_OT_controls,
    AUTORIG_OT_auto, AUTORIG_OT_follow, AUTORIG_OT_use, AUTORIG_OT_bake,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.autorig = PointerProperty(type=AutoRigProps)


def unregister():
    del bpy.types.Scene.autorig
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

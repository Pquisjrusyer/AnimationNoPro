# SPDX-License-Identifier: GPL-3.0-or-later
"""Control panel armature: 2D sliders that drive the ARKit shape keys.

Each control moves one unit along bone X (character's left is +) and Y (up).
"""
import bpy
from mathutils import Matrix, Vector

SIDES = (("Left", 1), ("Right", -1))


def controls(extra=()):
    """{control: (x, z, {(axis, sign): [expression names]})}. extra: custom expressions, in columns on the right."""
    out = {
        "brow_inner": (0, 9, {(1, 1): ["browInnerUp"]}),
        "eyes": (0, 6, {
            (1, 1): ["eyeLookUpLeft", "eyeLookUpRight"], (1, -1): ["eyeLookDownLeft", "eyeLookDownRight"],
            (0, 1): ["eyeLookOutLeft", "eyeLookInRight"], (0, -1): ["eyeLookInLeft", "eyeLookOutRight"],
        }),
        "cheek_puff": (0, 3, {(1, 1): ["cheekPuff"]}),
        "lip_upper": (0, 0, {(1, 1): ["mouthShrugUpper"], (1, -1): ["mouthRollUpper"]}),
        "mouth": (0, -3, {(1, 1): ["mouthPucker"], (0, 1): ["mouthLeft"], (0, -1): ["mouthRight"]}),
        "lip_lower": (0, -6, {(1, 1): ["mouthShrugLower"], (1, -1): ["mouthRollLower"]}),
        "jaw": (0, -9, {(1, -1): ["jawOpen"], (0, 1): ["jawLeft"], (0, -1): ["jawRight"]}),
        "mouth_close": (2.7, -9, {(1, 1): ["mouthClose"]}),
        "mouth_funnel": (5.4, -9, {(1, 1): ["mouthFunnel"]}),
        "jaw_forward": (-2.7, -9, {(1, 1): ["jawForward"]}),
        "tongue": (-5.4, -9, {(1, 1): ["tongueOut"]}),
    }
    for s, x in SIDES:
        out.update({
            "brow_" + s: (2.7 * x, 9, {(1, 1): ["browOuterUp" + s], (1, -1): ["browDown" + s]}),
            "lid_" + s: (2.7 * x, 6, {(1, 1): ["eyeWide" + s], (1, -1): ["eyeBlink" + s], (0, x): ["eyeSquint" + s]}),
            "cheek_" + s: (5.4 * x, 3, {(1, 1): ["cheekSquint" + s]}),
            "nose_" + s: (2.7 * x, 3, {(1, 1): ["noseSneer" + s]}),
            "lip_upper_" + s: (2.7 * x, 0, {(1, 1): ["mouthUpperUp" + s], (1, -1): ["mouthPress" + s]}),
            "corner_" + s: (5.4 * x, -3, {
                (1, 1): ["mouthSmile" + s], (1, -1): ["mouthFrown" + s],
                (0, x): ["mouthStretch" + s], (0, -x): ["mouthDimple" + s],
            }),
            "lip_lower_" + s: (2.7 * x, -6, {(1, -1): ["mouthLowerDown" + s]}),
        })
    for i, name in enumerate(extra):
        out["custom_" + name] = (9 + 2.7 * (i // 7), 9 - 3 * (i % 7), {(1, 1): [name]})
    return out


def source(extra=()):
    """{expression name: (control, axis, sign)}"""
    return {n: (c, *way) for c, (_, _, ways) in controls(extra).items() for way, names in ways.items() for n in names}


def extras(rig):
    """Custom expressions that had a slider when this rig was made."""
    return [n[7:] for n in rig.pose.bones.keys() if n.startswith("custom_")]


def to_controls(values, extra=()):
    """Values -> {(control, axis): location}. Opposite shapes share a slider, so only their difference is kept."""
    out = {}
    for control, (_, _, ways) in controls(extra).items():
        for (axis, sign), names in ways.items():
            present = [values[n] for n in names if n in values]
            if present:
                slot = (control, axis)
                out[slot] = out.get(slot, 0.0) + sign * sum(present) / len(present)
    return out


def to_values(locations, extra=()):
    return {
        n: min(max(sign * locations[control, axis], 0.0), 1.0)
        for n, (control, axis, sign) in source(extra).items() if (control, axis) in locations
    }


def add_drivers(rig, pairs):
    """pairs: [(shape key, ARKit names)]. Keys that already have a driver of the user's are left alone."""
    skipped, places = 0, source(extras(rig))
    for key, names in pairs:
        anim = key.id_data.animation_data
        if anim and anim.drivers.find(key.path_from_id("value")):
            skipped += 1
            continue
        driver = key.driver_add("value").driver
        terms = []
        for i, name in enumerate(names):
            control, axis, sign = places[name]
            variable = driver.variables.new()
            variable.name = f"v{i}"
            variable.type = "TRANSFORMS"
            target = variable.targets[0]
            target.id, target.bone_target = rig, control
            target.transform_type, target.transform_space = ("LOC_X", "LOC_Y")[axis], "LOCAL_SPACE"
            terms.append(f"{sign}*v{i}")
        driver.expression = f"min(1, max(0, {', '.join(terms)}))"
    return skipped


def remove_drivers(rig, pairs):
    for key, _ in pairs:
        anim = key.id_data.animation_data
        curve = anim.drivers.find(key.path_from_id("value")) if anim else None
        if curve and any(t.id == rig for v in curve.driver.variables for t in v.targets):
            key.driver_remove("value")


def build(context, face, extra=()):
    """Create the armature beside the face. Needs object mode."""
    corners = [face.matrix_world @ Vector(c) for c in face.bound_box]
    low = Vector([min(c[a] for c in corners) for a in range(3)])
    high = Vector([max(c[a] for c in corners) for a in range(3)])
    # A full-body mesh is much taller than its head; size the panel from the landmarks' neighborhood instead.
    marks = [c.matrix_world.translation for c in face.children if "face_live" in c]
    if marks:
        low = Vector([min(m[a] for m in marks) for a in range(3)])
        high = Vector([max(m[a] for m in marks) for a in range(3)])
    unit = max(high.z - low.z, 1e-3) / 12
    data = bpy.data.armatures.new("Face Controls")
    rig = bpy.data.objects.new("Face Controls", data)
    context.scene.collection.objects.link(rig)
    rig.matrix_world = Matrix.LocRotScale(
        Vector((high.x + unit * 9, low.y, (low.z + high.z) / 2)), None, Vector((unit,) * 3)
    )
    rig.show_in_front = True
    previous = context.view_layer.objects.active
    context.view_layer.update()
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (x, z, _) in controls(extra).items():
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = (x, 0, z), (x, 0, z + .8)
        bone.align_roll((0, -1, 0))  # bone X stays on world +X, bone Y points up
        bone.use_deform = False
    bpy.ops.object.mode_set(mode="OBJECT")
    context.view_layer.objects.active = previous

    shape = bpy.data.objects.new("FL_widget", bpy.data.meshes.new("FL_widget"))
    ring = [(.45, 0, 0), (.32, .32, 0), (0, .45, 0), (-.32, .32, 0), (-.45, 0, 0), (-.32, -.32, 0), (0, -.45, 0), (.32, -.32, 0)]
    shape.data.from_pydata(ring, [(i, (i + 1) % 8) for i in range(8)], [])
    for name, (_, _, ways) in controls(extra).items():
        bone = rig.pose.bones[name]
        bone.custom_shape = shape
        bone.use_custom_shape_bone_size = False
        bone.rotation_mode = "XYZ"
        bone.lock_location = tuple(all(a != axis for a, _ in ways) for axis in range(3))
        bone.lock_rotation = bone.lock_scale = (True, True, True)
        limit = bone.constraints.new("LIMIT_LOCATION")
        limit.owner_space, limit.use_transform_limit = "LOCAL", True
        for axis, letter in enumerate("xyz"):
            for side, sign in (("min", -1), ("max", 1)):
                setattr(limit, f"use_{side}_{letter}", True)
                setattr(limit, f"{side}_{letter}", float(sign) if (axis, sign) in ways else 0.0)
    return rig

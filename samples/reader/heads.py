# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of made-up people in known expressions, to teach face_live/reader.bin. See "The reader" in README.md.

blender -b --python-exit-code 1 --python samples/reader/heads.py -- FOLDER makehuman|google FIRST COUNT
Every person gets a number, 100 and more for Google. FOLDER needs
  skins/*.jpg, hair/*/*.mhclo   from the MakeHuman system assets (CC0), skins renamed to old_asian_male.jpg and so on
  gnm_openxr_head.npz           from github.com/google/GNM (Apache 2.0)
and gets pictures/NNN_II.jpg and NNN.json: {picture: {expression: 0..1}}.
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

FOLDER, KIND, FIRST, COUNT = sys.argv[sys.argv.index("--") + 1:]
FOLDER = Path(FOLDER)
PICTURES = 66

SIDED = ("browDown", "browOuterUp", "eyeBlink", "eyeSquint", "eyeWide", "cheekSquint", "noseSneer", "mouthSmile", "mouthFrown",
         "mouthDimple", "mouthStretch", "mouthPress", "mouthLowerDown", "mouthUpperUp")
UNITS = [(n + "Left", n + "Right") for n in SIDED] + [(n,) for n in (
    "browInnerUp", "jawOpen", "jawForward", "jawLeft", "jawRight", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "cheekPuff", "tongueOut")]
GAZE = [("eyeLookUpLeft", "eyeLookUpRight"), ("eyeLookDownLeft", "eyeLookDownRight"),
        ("eyeLookOutLeft", "eyeLookInRight"), ("eyeLookInLeft", "eyeLookOutRight")]
NEVER = [{"jawLeft", "jawRight"}, {"mouthLeft", "mouthRight"}, {"eyeBlinkLeft", "eyeWideLeft"}, {"mouthSmileLeft", "mouthPucker"},
         {"mouthFunnel", "mouthPucker"}, {"mouthStretchLeft", "mouthPucker"}, {"mouthClose", "tongueOut"},
         {"browDownLeft", "browOuterUpLeft"}, {"mouthRollLower", "tongueOut"}, {"mouthSmileLeft", "mouthFrownLeft"},
         {"cheekPuff", "jawOpen"}, {"cheekPuff", "tongueOut"}]


def expressions(r):
    """Relaxed four times, then every expression alone, then mixtures."""
    found = [{}] * 4
    for unit in UNITS:
        strength = r.choice([1, 1, .75, .5])
        shown = [r.choice(unit)] if len(unit) == 2 and r.random() < .3 else unit
        values = {n: strength for n in shown}
        if unit[0] == "mouthClose":  # closed lips over an open jaw
            values["jawOpen"] = strength
        if unit[0] == "tongueOut" and r.random() < .7:
            values["jawOpen"] = r.uniform(.3, .9)
        found.append(values)
    while len(found) < PICTURES:
        values = {}
        for unit in r.sample(UNITS, r.choice([1, 2, 2, 3, 3, 4])):
            if any(pair & set(unit) and pair & set(values) for pair in NEVER):
                continue
            strength = round(r.uniform(.15, 1), 2)
            for n in unit if r.random() < .75 else [r.choice(unit)]:
                values[n] = strength
            if unit[0] == "mouthClose":
                values["jawOpen"] = max(values.get("jawOpen", 0), strength)
        if r.random() < .35 and not {"mouthClose", "cheekPuff"} & set(values):
            values["jawOpen"] = round(r.uniform(.1, .9), 2)
        if r.random() < .5:
            values.update({n: round(r.uniform(.2, .9), 2) for n in r.choice(GAZE)})
        if r.random() < .2 and "eyeWideLeft" not in values:
            values["eyeBlinkLeft"] = values["eyeBlinkRight"] = 1
        found.append(values)
    return found


# --- MakeHuman: many shapes of the face, skins, hair, brows. The expressions are the ones of the sample characters ----------

def without_end(name):
    """decr and incr, up and down... are one choice."""
    for a, b in (("-decr", "-incr"), ("-down", "-up"), ("-in", "-out"), ("-backward", "-forward"), ("-concave", "-convex"), ("-compress", "-uncompress")):
        if name.endswith((a, b)):
            return name[:-len(a if name.endswith(a) else b)]
    return name


def material(kind, picture, r):
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = {"Skin": r.uniform(.35, .65), "Eyes": .1, "Teeth": .25, "Tongue": .35}.get(kind, .7)
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(picture))
    most = 2048 if kind == "Skin" else 512
    if max(image.image.size) > most:
        image.image.scale(*(min(v, most) for v in image.image.size))
    links.new(image.outputs["Color"], shader.inputs["Base Color"])
    if kind in ("Eyes", "Eyebrows", "Eyelashes", "Hair"):
        links.new(image.outputs["Alpha"], shader.inputs["Alpha"])
    if kind == "Skin":
        shader.inputs["Subsurface Weight"].default_value = .15
        shader.inputs["Subsurface Radius"].default_value = (.01, .004, .002)
    return mat


def makehuman(number):
    import bmesh
    from bl_ext.user_default.mpfb.services.faceservice import FaceService
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.locationservice import LocationService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    r = random.Random(1000 + number)
    data, shapes = Path(LocationService.get_user_data()), Path(LocationService.get_mpfb_data("targets"))
    man, age = r.random() < .5, r.choice([.35, .45, .5, .5, .55, .65, .75, .9])
    parts = [r.random() ** 2 for _ in range(3)]
    race = {n: v / sum(parts) for n, v in zip(("asian", "caucasian", "african"), parts)}
    macro = TargetService.get_default_macro_info_dict()
    macro.update(gender=min(max((.85 if man else .15) + r.uniform(-.15, .15), 0), 1), age=age, muscle=r.uniform(.3, .8),
                 weight=r.uniform(.25, .85), height=.5, proportions=r.uniform(.3, 1), race=race)
    body = HumanService.create_human(macro_detail_dict=macro)

    choices = {}
    for region, often in (("cheek", .5), ("chin", .45), ("eyebrows", .5), ("eyes", .35), ("forehead", .4), ("head", .3), ("mouth", .4), ("nose", .45), ("asym", .15)):
        for file in sorted((shapes / region).glob("*.target.gz")):
            name = file.name.removesuffix(".target.gz")
            if not name.startswith("r-") and "asym-ear" not in name:
                choices.setdefault((region, often, without_end(name)), []).append(file)
    for (region, often, name), files in choices.items():
        if r.random() > often:
            continue
        file = r.choice(files)
        strength = r.uniform(.1, .4 if region == "asym" else .6) * (.5 if "trans" in name or "scale" in name else 1)
        for one in {file, file.with_name("r-" + file.name[2:]) if file.name.startswith("l-") else file}:
            TargetService.load_target(body, str(one), weight=strength, name="shape " + one.name[:40])

    wanted = f"{max(race, key=race.get)}_{'male' if man else 'female'}"
    skins = [s for s in sorted((FOLDER / "skins").glob("*.jpg")) if wanted in s.stem]
    years = "young" if age < .6 else "middle" if age < .8 else "old"
    skin = r.choice([s for s in skins if s.stem.startswith(years)] or skins)
    files = {"Eyes": data / "eyes/high-poly/high-poly.mhclo", "Tongue": data / "tongue/tongue01/tongue01.mhclo",
             **{kind: r.choice(sorted((data / kind.lower()).glob("*/*.mhclo"))) for kind in ("Eyebrows", "Eyelashes", "Teeth")}}
    if r.random() < .9:
        files["Hair"] = r.choice([f for f in sorted((FOLDER / "hair").glob("*/*.mhclo")) if f.stem not in ("bob01", "bob02")])  # those hide an eye
    parts = {kind: HumanService.add_mhclo_asset(str(file), body, asset_type=kind, subdiv_levels=0) for kind, file in files.items()}
    TargetService.bake_targets(body)
    for file in sorted((data / "targets/faceunits").glob("*.target")):
        TargetService.load_target(body, str(file), weight=0, name=file.stem)
    FaceService.interpolate_targets(body)

    for kind, obj in {"Skin": body, **parts}.items():
        mhmat = r.choice(sorted((data / "eyes/materials").glob("*.mhmat"))) if kind == "Eyes" else None if kind == "Skin" else next(files[kind].parent.glob("*.mhmat"))
        picture = skin if kind == "Skin" else next(
            (mhmat.parent / line.split(None, 1)[1].strip()).resolve() for line in mhmat.read_text("utf-8").splitlines() if line.startswith("diffuseTexture"))
        obj.data.materials.clear()
        obj.data.materials.append(material(kind, picture, r))
        obj.data.polygons.foreach_set("material_index", [0] * len(obj.data.polygons))
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        for modifier in [m for m in obj.modifiers if m.type != "ARMATURE"]:
            obj.modifiers.remove(modifier)
    skin_group = body.vertex_groups["body"].index
    helpers = {v.index for v in body.data.vertices if not any(g.group == skin_group and g.weight > 0 for g in v.groups)}
    mesh = bmesh.new()
    mesh.from_mesh(body.data)
    bmesh.ops.delete(mesh, geom=[v for v in mesh.verts if v.index in helpers], context="VERTS")
    mesh.to_mesh(body.data)
    mesh.free()

    keys = [k for obj in (body, *parts.values()) if obj.data.shape_keys for k in obj.data.shape_keys.key_blocks[1:]]

    def show(values):
        for key in keys:
            key.value = values.get(key.name, 0)
    bpy.context.view_layer.update()
    return show, np.array([parts["Eyes"].matrix_world @ v.co for v in parts["Eyes"].data.vertices]), r


# --- Google GNM Head: other people, and expressions from scans of real ones. It has no skin, so it is painted ----------------

ARKIT = {
    "jawOpen": ["jaw_drop"], "jawForward": ["jaw_thrust"], "jawLeft": ["jaw_sideways_left"], "jawRight": ["jaw_sideways_right"],
    "mouthFunnel": ["lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt"], "mouthPucker": ["lip_pucker_l", "lip_pucker_r"],
    "mouthLeft": ["mouth_left"], "mouthRight": ["mouth_right"], "mouthClose": ["lips_toward"], "mouthRollLower": ["lip_suck_lb", "lip_suck_rb"],
    "mouthRollUpper": ["lip_suck_lt", "lip_suck_rt"], "mouthShrugLower": ["chin_raiser_b"], "mouthShrugUpper": ["chin_raiser_t"],
    "browInnerUp": ["inner_brow_raiser_l", "inner_brow_raiser_r"], "cheekPuff": ["cheek_puff_l", "cheek_puff_r"], "tongueOut": ["tongue_out"],
    "eyeLookOutLeft": ["eyes_look_left_l"], "eyeLookInRight": ["eyes_look_left_r"], "eyeLookInLeft": ["eyes_look_right_l"], "eyeLookOutRight": ["eyes_look_right_r"],
}
for ours, theirs in {
    "eyeBlink": "eyes_closed", "eyeSquint": "lid_tightener", "eyeWide": "upper_lid_raiser", "browDown": "brow_lowerer", "browOuterUp": "outer_brow_raiser",
    "cheekSquint": "cheek_raiser", "noseSneer": "nose_wrinkler", "mouthSmile": "lip_corner_puller", "mouthFrown": "lip_corner_depressor",
    "mouthDimple": "dimpler", "mouthStretch": "lip_stretcher", "mouthPress": "lip_pressor", "mouthLowerDown": "lower_lip_depressor",
    "mouthUpperUp": "upper_lip_raiser", "eyeLookUp": "eyes_look_up", "eyeLookDown": "eyes_look_down",
}.items():
    ARKIT[ours + "Left"], ARKIT[ours + "Right"] = [theirs + "_l"], [theirs + "_r"]


def google(number):
    r, noise, z = random.Random(number), np.random.default_rng(number), np.load(FOLDER / "gnm_openxr_head.npz")
    names = [str(n) for n in z["expression_names"]]
    group = {str(n): g for n, g in zip(z["vertex_group_names"], z["vertex_groups"])}
    moves, people, quads = z["expression_basis"].astype(float), z["vertex_identity_basis"].astype(float), z["quads"]
    base = z["template_vertex_positions"] + np.tensordot(noise.normal(0, .75, len(people)), people, 1)
    quads = quads[~(group["eye_exteriors"][quads] > .5).all(1)]  # the clear skin of the eye would hide the iris

    skin = np.array(r.choice([(.62, .36, .25), (.5, .27, .17), (.35, .17, .1), (.17, .075, .04), (.7, .45, .34)]))
    hair = np.array(r.choice([(.02, .015, .01), (.06, .035, .02), (.2, .12, .05), (.3, .3, .3)]))
    color = np.tile(skin, (len(base), 1)) * noise.normal(1, .03, (len(base), 1))

    def paint(name, paint, strength=1):
        w = (group[name] * strength)[:, None]
        color[:] = color * (1 - w) + np.array(paint) * w
    if r.random() < .8:
        above = base[:, 1] > base[group["eyes"] > .5][:, 1].mean() + .005
        color[(group["skin_exterior"] > .5) & (group["hockey_mask"] < .5) & (group["ears"] < .5) & above] = hair
    thick, dark, lift = r.uniform(.12, .26), r.uniform(.5, .9), r.uniform(-.12, .12)
    for side in ("left", "right"):  # a line through the middle of the region
        v = np.flatnonzero(group[side + "_brow_region"] > .5)
        x, y = base[v, 0], base[v, 1]
        away = np.abs(y - np.polyval(np.polyfit(x, y, 2), x) - lift * np.ptp(y)) / np.ptp(y)
        w = (np.clip((thick - away) / .06, 0, 1) * dark)[:, None]
        color[v] = color[v] * (1 - w) + (hair * .6 + skin * .1) * w
    for lip in ("upper_lip", "lower_lip"):
        paint(lip, skin * [1, .55, .55], r.uniform(.4, .9))
    for name, value in {"mouth_sock": (.12, .02, .02), "gums": (.45, .13, .12), "teeth": (.75, .7, .6), "tongue": (.5, .16, .15), "scleras": (.75, .72, .7),
                        "irises": r.choice([(.07, .03, .01), (.03, .1, .2), (.05, .12, .05)]), "pupils": (0, 0, 0)}.items():
        paint(name, value)

    mesh = bpy.data.meshes.new("Head")
    mesh.from_pydata(base.tolist(), [], quads.tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.color_attributes.new("Paint", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[np.clip(color, 0, 1), np.ones(len(base))].astype(np.float32).ravel())
    mat = bpy.data.materials.new("Paint")
    mat.use_nodes = True
    shader, vertex = mat.node_tree.nodes["Principled BSDF"], mat.node_tree.nodes.new("ShaderNodeVertexColor")
    vertex.layer_name = "Paint"
    shader.inputs["Roughness"].default_value = r.uniform(.4, .65)
    mat.node_tree.links.new(vertex.outputs["Color"], shader.inputs["Base Color"])
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Head", mesh)
    obj.rotation_euler = (math.pi / 2, 0, 0)
    bpy.context.collection.objects.link(obj)

    def show(values):
        strength = np.zeros(len(names))
        for name, value in values.items():
            strength[[names.index(n) for n in ARKIT[name]]] = value
        mesh.vertices.foreach_set("co", (base + np.tensordot(strength, moves, 1)).astype(np.float32).ravel())
        mesh.update()
    bpy.context.view_layer.update()
    return show, base[group["eyes"] > .5] @ np.array(obj.matrix_world)[:3, :3].T, r


# --- camera and light --------------------------------------------------------------------------------------------------------

def shoot(number, show, eyes, r):
    scene, wide = bpy.context.scene, np.ptp(eyes[:, 0])
    middle = Vector(eyes.mean(0)) - Vector((0, 0, wide * .35))
    camera = scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.clip_start = .01
    light = bpy.data.objects.new("Light", bpy.data.lights.new("Light", "AREA"))
    for obj in (camera, light):
        scene.collection.objects.link(obj)
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*[r.uniform(.25, .8)] * 3, 1)
    place = Vector((r.uniform(-8, 8), -r.uniform(5, 12), r.uniform(0, 9))) * wide
    light.location, light.rotation_euler = middle + place, (-place).to_track_quat("-Z", "Y").to_euler()
    light.data.size, light.data.energy = wide * r.uniform(1, 12), place.length ** 2 * r.uniform(2.5, 9)
    far, known = r.uniform(4, 10) * wide, {}
    for i, values in enumerate(expressions(r)):
        show(values)
        near_front = i < 34 and r.random() < .6
        yaw, pitch, roll = (0, 0, 0) if i == 0 else (r.gauss(0, 7 if near_front else 20), r.gauss(0, 5 if near_front else 11), r.gauss(0, 5))
        yaw, pitch = min(max(yaw, -42), 42), min(max(pitch, -24), 24)
        turn = Euler((math.radians(90 - pitch), 0, math.radians(yaw))).to_quaternion()
        camera.rotation_euler = (turn @ Euler((0, 0, math.radians(roll))).to_quaternion()).to_euler()
        camera.location = middle + turn @ Vector((r.uniform(-.1, .1) * wide, r.uniform(-.1, .1) * wide, far))
        camera.data.angle = 2 * math.atan(r.uniform(1.3, 1.7) * wide / far)
        name = f"{number:03d}_{i:02d}.jpg"
        scene.render.filepath = str(FOLDER / "pictures" / name)
        bpy.ops.render.render(write_still=True)
        known[name] = values
    (FOLDER / f"{number:03d}.json").write_text(json.dumps(known), "utf-8")


scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 8
scene.render.resolution_x = scene.render.resolution_y = 512
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.file_format, scene.render.image_settings.quality = "JPEG", 93
for number in range(int(FIRST), int(FIRST) + int(COUNT)):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    shoot(number, *{"makehuman": makehuman, "google": google}[KIND](number))
    print("HEAD", number, "done", flush=True)

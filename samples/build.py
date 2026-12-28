# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes face_live/sample_man.blend and sample_woman.blend from MakeHuman parts (all CC0).

Needs Blender with the MPFB extension 2.0.18, and in its user data folder the unpacked "MakeHuman system assets" and
"Faceunits 01" packs. Use the oldest supported Blender: newer ones can open its files, not the other way round.
Run: blender -b --python-exit-code 1 --python samples/build.py -- man|woman
"""
import sys
import tempfile
from pathlib import Path

import bpy
from bl_ext.user_default.mpfb.services.faceservice import FaceService
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.locationservice import LocationService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

WHO = sys.argv[-1]
MAN = WHO == "man"
NAME = "Sample " + WHO.capitalize()
DATA = Path(LocationService.get_user_data())
PARTS = {
    "Eyes": "eyes/high-poly/high-poly",
    "Eyebrows": "eyebrows/eyebrow001/eyebrow001" if MAN else "eyebrows/eyebrow009/eyebrow009",
    "Eyelashes": "eyelashes/eyelashes01/eyelashes01" if MAN else "eyelashes/eyelashes04/eyelashes04",
    "Teeth": "teeth/teeth_base/teeth_base",
    "Tongue": "tongue/tongue01/tongue01",
    "Hair": "hair/short02/short02" if MAN else "hair/ponytail01/ponytail01",
    "Clothes": "clothes/male_casualsuit01/male_casualsuit01" if MAN else "clothes/female_elegantsuit01/female_elegantsuit01",
}
SKIN = "skins/young_asian_male/young_asian_male" if MAN else "skins/young_asian_female/young_asian_female"
# texture size, roughness, see-through
LOOK = {
    "Skin": (2048, .5, False), "Eyes": (512, .1, True), "Eyebrows": (512, .8, True), "Eyelashes": (512, .8, True),
    "Teeth": (512, .25, False), "Tongue": (512, .35, False), "Hair": (1024, .55, True), "Clothes": (1024, .85, False),
}
LOWER = {"Root", "pelvis", "spine_01"} | {f"{n}_{s}" for n in ("thigh", "calf", "foot", "ball") for s in "lr"}


def picture(path, size, data=False):
    """The texture, smaller and packed as WebP."""
    image = bpy.data.images.load(str(path))
    if image.size[0] > size:
        image.scale(size, round(size * image.size[1] / image.size[0]))
    file = Path(tempfile.gettempdir()) / f"{path.stem}_{WHO}.webp"
    image.file_format = "WEBP"
    image.save(filepath=str(file), quality=88)
    bpy.data.images.remove(image)
    image = bpy.data.images.load(str(file))
    image.name = path.stem
    if data:
        image.colorspace_settings.name = "Non-Color"
    image.pack()
    image.filepath = ""
    file.unlink()
    return image


def material(part, mhmat):
    size, roughness, clear = LOOK[part]
    text = dict(line.split(None, 1) for line in mhmat.read_text("utf-8").splitlines() if len(line.split(None, 1)) == 2)
    mat = bpy.data.materials.new(f"{NAME} {part}")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = roughness
    color = nodes.new("ShaderNodeTexImage")
    color.image = picture((mhmat.parent / text["diffuseTexture"].strip()).resolve(), size)
    color.location = (-400, 300)
    links.new(color.outputs["Color"], shader.inputs["Base Color"])
    if clear:
        links.new(color.outputs["Alpha"], shader.inputs["Alpha"])
    if part == "Skin":
        shader.inputs["Subsurface Weight"].default_value = .15
        shader.inputs["Subsurface Radius"].default_value = (.01, .004, .002)
        shader.inputs["Subsurface Scale"].default_value = 1
    if part == "Clothes" and "normalmapTexture" in text:
        bump = nodes.new("ShaderNodeTexImage")
        bump.image = picture((mhmat.parent / text["normalmapTexture"].strip()).resolve(), size, True)
        bump.location = (-700, -100)
        turn = nodes.new("ShaderNodeNormalMap")
        turn.location = (-400, -100)
        links.new(bump.outputs["Color"], turn.inputs["Color"])
        links.new(turn.outputs["Normal"], shader.inputs["Normal"])
    return mat


def remove_vertices(obj, unwanted):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    names = {g.index: g.name for g in obj.vertex_groups}
    for v in obj.data.vertices:
        v.select = unwanted(v, {names[g.group]: g.weight for g in v.groups if g.weight > 0})
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")


for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
macro = TargetService.get_default_macro_info_dict()
macro.update(gender=float(MAN), age=.5, muscle=.6 if MAN else .5, weight=.5, height=.55 if MAN else .5, proportions=.75,
             race={"asian": .7, "caucasian": .3, "african": 0.0})
body = HumanService.create_human(macro_detail_dict=macro)
rig = HumanService.add_builtin_rig(body, "game_engine")
parts = {
    kind: HumanService.add_mhclo_asset(str(DATA / f"{path}.mhclo"), body, asset_type=kind, subdiv_levels=0)
    for kind, path in PARTS.items()
}
TargetService.bake_targets(body)
FaceService.load_targets(body, load_microsoft_visemes=False, load_arkit_faceunits=True)
FaceService.interpolate_targets(body)

waist = rig.data.bones["thigh_l"].head_local.z - .04
bones = {b.name for b in rig.data.bones}


def below(v, groups):
    groups = {n: w for n, w in groups.items() if n in bones}
    return v.co.z < waist and (not groups or max(groups, key=groups.get) in LOWER)


remove_vertices(body, lambda v, g: "body" not in g or any(n.startswith("Delete.") for n in g) or below(v, g))
remove_vertices(parts["Clothes"], below)

for part, obj in {"Skin": body, **parts}.items():
    if part == "Eyes":
        mhmat = DATA / "eyes/materials/brown.mhmat"
    else:
        mhmat = next((DATA / (SKIN if part == "Skin" else PARTS[part])).parent.glob("*.mhmat"))
    obj.data.materials.clear()
    obj.data.materials.append(material(part, mhmat))
    obj.data.polygons.foreach_set("material_index", [0] * len(obj.data.polygons))
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    for modifier in [m for m in obj.modifiers if m.type != "ARMATURE"]:
        obj.modifiers.remove(modifier)
    for group in [g for g in obj.vertex_groups if g.name not in bones]:
        obj.vertex_groups.remove(group)
    # The legs are gone, so the hips carry what they carried.
    legs = [obj.vertex_groups[n] for n in LOWER - {"pelvis", "spine_01"} if n in obj.vertex_groups]
    if legs:
        hips = obj.vertex_groups.get("pelvis") or obj.vertex_groups.new(name="pelvis")
        at = {g.index for g in legs}
        for v in obj.data.vertices:
            weight = sum(g.weight for g in v.groups if g.group in at)
            if weight:
                hips.add([v.index], weight, "ADD")
        for group in legs:
            obj.vertex_groups.remove(group)

# One mesh carries every expression, so the add-on needs only one object. Hair and clothes stay apart: they can be hidden.
bpy.ops.object.select_all(action="DESELECT")
for obj in (body, *(parts[n] for n in ("Eyes", "Eyebrows", "Eyelashes", "Teeth", "Tongue"))):
    obj.select_set(True)
bpy.context.view_layer.objects.active = body
bpy.ops.object.join()
for obj in (parts["Hair"], parts["Clothes"]):
    if obj.data.shape_keys:
        obj.shape_key_clear()

bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
for name in LOWER - {"Root", "pelvis", "spine_01"}:
    rig.data.edit_bones.remove(rig.data.edit_bones[name])
bpy.ops.object.mode_set(mode="OBJECT")
for bone in rig.pose.bones:
    bone.rotation_mode = "QUATERNION"

collection = bpy.data.collections.new(NAME)
for obj, name in ((body, NAME), (rig, NAME + " Rig"), (parts["Hair"], NAME + " Hair"), (parts["Clothes"], NAME + " Clothes")):
    obj.name = obj.data.name = name
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    collection.objects.link(obj)
    for block in (obj, obj.data):
        for key in list(block.keys()):
            del block[key]
rig.hide_viewport = False
rig.show_in_front = False
rig.hide_set(False) if rig.name in bpy.context.view_layer.objects else None
body.show_only_shape_key, body.active_shape_key_index = False, 0
for key in body.data.shape_keys.key_blocks:
    key.value = 0

keys = [k.name for k in body.data.shape_keys.key_blocks]
print("SAMPLE", NAME, len(body.data.vertices), "vertices", len(keys) - 1, "expressions", [m.name for m in body.data.materials])
target = Path(__file__).resolve().parent.parent / "face_live" / f"sample_{WHO}.blend"
bpy.data.libraries.write(str(target), {collection}, path_remap="NONE", fake_user=False, compress=True)
print("WROTE", target, target.stat().st_size)

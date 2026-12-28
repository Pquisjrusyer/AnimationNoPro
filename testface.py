"""The face used by the tests: a curved sheet with a mouth slit and two eye openings, facing -Y, scaled by 2."""
import bpy
from mathutils import Vector

NX, NZ = 81, 101


def surface(x, z):
    return Vector((x, 0.5 * x * x + 0.15 * z * z, z))


# A curved sheet with a mouth slit and two eye openings.
def hole(x, z):
    mouth = abs(x) < 0.35 and abs(z + 0.5) < 0.02
    eye = ((abs(x) - 0.4) / 0.18) ** 2 + ((z - 0.3) / 0.07) ** 2 < 1
    return mouth or eye


verts = [surface(-1 + 2 * i / (NX - 1), -1.25 + 2.5 * j / (NZ - 1)) for j in range(NZ) for i in range(NX)]
faces = []
for j in range(NZ - 1):
    for i in range(NX - 1):
        a = j * NX + i
        quad = (a, a + 1, a + NX + 1, a + NX)
        c = sum((verts[k] for k in quad), Vector()) / 4
        if not hole(c.x, c.z):
            faces.append(quad)
mesh = bpy.data.meshes.new("Face")
mesh.from_pydata(verts, [], faces)
mesh.validate()
face = bpy.data.objects.new("Face", mesh)
face.scale = (2, 2, 2)  # shape keys must be right under an object scale too
bpy.context.scene.collection.objects.link(face)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(0.8, 0.5, 0.6))
eye = bpy.context.object
bpy.context.view_layer.update()

side = {
    "corner": (0.36, -0.5), "lip_up_side": (0.18, -0.47), "lip_low_side": (0.18, -0.53), "nostril": (0.12, -0.2),
    "cheek": (0.5, -0.1), "eye_in": (0.22, 0.3), "eye_out": (0.58, 0.3), "lid_up": (0.4, 0.375),
    "lid_low": (0.4, 0.225), "brow_in": (0.15, 0.55), "brow_out": (0.6, 0.55), "jaw": (0.95, -0.1),
}
points = {"lip_up": (0, -0.47), "lip_low": (0, -0.53), "chin": (0, -0.85)}
for n, (x, z) in side.items():
    points[n + "_Left"], points[n + "_Right"] = (x, z), (-x, z)

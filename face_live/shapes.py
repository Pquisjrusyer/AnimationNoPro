# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the 52 ARKit shape keys from a few landmarks.

World axes are assumed: the face looks along -Y, Z is up, the character's left is +X.
Falloff follows the mesh surface (geodesic), so touching lips and eyelids still separate.
"""
import heapq
import math
import re

import numpy as np
from mathutils import Matrix, Vector, kdtree

SIDES = ("Left", "Right")
ARKIT = (
    "browInnerUp cheekPuff jawForward jawLeft jawOpen jawRight mouthClose mouthFunnel mouthLeft "
    "mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper tongueOut"
).split() + [
    base + side
    for base in (
        "browDown browOuterUp cheekSquint eyeBlink eyeLookDown eyeLookIn eyeLookOut eyeLookUp eyeSquint "
        "eyeWide mouthDimple mouthFrown mouthLowerDown mouthPress mouthSmile mouthStretch mouthUpperUp noseSneer"
    ).split()
    for side in SIDES
]

# (id, label). Side landmarks are clicked on the character's left and mirrored.
CENTER = [("lip_up", "middle of the upper lip edge"), ("lip_low", "middle of the lower lip edge"), ("chin", "chin")]
SIDE = [
    ("corner", "mouth corner"),
    ("lip_up_side", "upper lip, halfway to the corner"),
    ("lip_low_side", "lower lip, halfway to the corner"),
    ("nostril", "nostril wing"),
    ("cheek", "cheekbone"),
    ("eye_in", "inner eye corner"),
    ("eye_out", "outer eye corner"),
    ("lid_up", "middle of the upper lid edge"),
    ("lid_low", "middle of the lower lid edge"),
    ("brow_in", "inner end of the eyebrow"),
    ("brow_out", "outer end of the eyebrow"),
    ("jaw", "jaw hinge, in front of the ear"),
]
LANDMARKS = [n for n, _ in CENTER] + [f"{n}_{s}" for n, _ in SIDE for s in SIDES]


def normalize(name):
    """eyeBlink_L, EyeBlinkLeft and eye_blink_left all become eyeblinkleft."""
    name = re.sub(r"[_.\- ]L$", "Left", name)
    name = re.sub(r"[_.\- ]R$", "Right", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def key_map(obj):
    """ARKit name -> existing shape key."""
    keys = obj.data.shape_keys if obj and obj.type == "MESH" else None
    if not keys:
        return {}
    found = {normalize(k.name): k for k in keys.key_blocks}
    return {n: found[n.lower()] for n in ARKIT if n.lower() in found}


def falloff(x, flat=0.0):
    if x <= flat:
        return 1.0
    if x >= 1.0:
        return 0.0
    t = (x - flat) / (1.0 - flat)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def geodesic(neighbors, sources, limit):
    dist = {s: 0.0 for s in sources}
    heap = [(0.0, s) for s in dist]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for other, length in neighbors[v]:
            nd = d + length
            if nd < limit and nd < dist.get(other, math.inf):
                dist[other] = nd
                heapq.heappush(heap, (nd, other))
    return dist


def surface_graph(face, pts):
    neighbors = [[] for _ in pts]
    links = {tuple(sorted(e.vertices)) for e in face.data.edges}
    for polygon in face.data.polygons:
        if len(polygon.vertices) == 4:  # diagonals make the falloff round instead of diamond-shaped
            a, b, c, d = polygon.vertices
            links |= {(min(a, c), max(a, c)), (min(b, d), max(b, d))}
    for a, b in links:
        length = (pts[a] - pts[b]).length
        neighbors[a].append((b, length))
        neighbors[b].append((a, length))
    return neighbors


def nearest_vertices(pts, lm):
    tree = kdtree.KDTree(len(pts))
    for i, p in enumerate(pts):
        tree.insert(p, i)
    tree.balance()
    return {n: tree.find(lm[n])[1] for n in LANDMARKS}


def handle_weights(face, lm, radius):
    """({handle: vertex}, matrix) so that matrix @ handle offsets = vertex offsets.

    Each handle's vertex follows its handle exactly; handles left in place pin the skin.
    radius is in mouth widths.
    """
    pts = basis_world(face)
    vert = nearest_vertices(pts, lm)
    vert = {n: v for n, v in vert.items() if not n.startswith("jaw_")}
    neighbors = surface_graph(face, pts)
    limit = radius * (lm["corner_Left"] - lm["corner_Right"]).length
    if limit < 1e-6:
        raise ValueError("The mouth corner landmarks are at the same place")
    kernel = np.zeros((len(pts), len(vert)))
    for column, v in enumerate(vert.values()):
        for i, d in geodesic(neighbors, {v}, limit).items():
            r = d / limit
            kernel[i, column] = (1 - r) ** 4 * (4 * r + 1)
    # pinv copes with two landmarks that share a vertex.
    return vert, kernel @ np.linalg.pinv(kernel[list(vert.values())], rcond=1e-3)


def smooth(deltas, edges, count, iterations):
    """Average each offset with its neighbors. Works along edges, so it never crosses the lip line."""
    field = np.zeros((count, 3))
    if deltas:
        field[list(deltas)] = list(deltas.values())
    a, b = np.concatenate((edges, edges[:, ::-1])).T
    degree = np.maximum(np.bincount(a, minlength=count), 1)
    for _ in range(iterations):
        mean = np.stack([np.bincount(a, field[b, k], count) for k in range(3)], axis=1) / degree[:, None]
        field = (field + mean) / 2
    return {int(i): Vector(field[i]) for i in np.flatnonzero(np.abs(field).max(axis=1) > 1e-7)}


def write_key(obj, name, world_deltas, overwrite):
    """world_deltas: {vertex index: world-space Vector}"""
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)
    key = key_map(obj).get(name)
    if key and not overwrite:
        return False
    if not key:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.value = 0.0  # Blender 5 adds keys at full strength
    key.slider_min, key.slider_max = 0.0, 1.0
    basis = obj.data.shape_keys.reference_key.data
    coords = [c for p in basis for c in p.co]
    to_local = obj.matrix_world.to_3x3().inverted()
    for i, delta in world_deltas.items():
        for axis, value in enumerate(to_local @ delta):
            coords[i * 3 + axis] += value
    key.data.foreach_set("co", coords)
    obj.data.update()
    return True


def basis_world(obj):
    keys = obj.data.shape_keys
    points = keys.reference_key.data if keys else obj.data.vertices
    return [obj.matrix_world @ p.co for p in points]


def moved(points, matrix):
    return {i: matrix @ p - p for i, p in enumerate(points)}


def around(pivot, angle, axis):
    return Matrix.Translation(pivot) @ Matrix.Rotation(angle, 4, axis) @ Matrix.Translation(-pivot)


def box_center(points):
    return Vector([(min(p[a] for p in points) + max(p[a] for p in points)) / 2 for a in range(3)])


def generate(face, lm, eyes=None, teeth=None, tongue=None, strength=1.0, overwrite=False):
    """lm: {landmark: world Vector}. eyes: {"Left": obj, "Right": obj}. Returns the number of keys written."""
    missing = [n for n in LANDMARKS if n not in lm]
    if missing:
        raise ValueError("Missing landmarks: " + ", ".join(missing))
    eyes = {s: o for s, o in (eyes or {}).items() if o}
    pts = basis_world(face)
    W = (lm["corner_Left"] - lm["corner_Right"]).length
    if W < 1e-6 or any((lm[f"eye_in_{s}"] - lm[f"eye_out_{s}"]).length < 1e-6 for s in SIDES):
        raise ValueError("Mouth corner or eye corner landmarks are at the same place")

    neighbors = surface_graph(face, pts)
    edges = np.array([e.vertices[:] for e in face.data.edges])
    vert = nearest_vertices(pts, lm)
    cache = {}
    # Enough passes to spread over about a tenth of the mouth width, whatever the mesh density.
    spacing = [length for n in ("lip_up", "lip_low", "chin", "corner_Left") for _, length in neighbors[vert[n]]]
    if not spacing:
        raise ValueError("A landmark sits on a loose vertex that is not connected to the face")
    passes = min(max(round(2 * (0.1 * W / (sum(spacing) / len(spacing))) ** 2), 2), 60)

    def dist(names, limit):
        k = (names, limit)
        if k not in cache:
            cache[k] = geodesic(neighbors, {vert[n] for n in names}, limit)
        return cache[k]

    def move(out, names, delta, radius=0.5):
        delta = Vector(delta) * W * strength
        for i, d in dist(tuple(names), radius * W).items():
            out[i] = out.get(i, Vector()) + delta * falloff(d / (radius * W))

    # --- jaw -----------------------------------------------------------------
    lower = ("chin", "lip_low", "lip_low_side_Left", "lip_low_side_Right")
    upper = ("lip_up", "lip_up_side_Left", "lip_up_side_Right", "nostril_Left", "nostril_Right")
    reach = 1.8 * W
    d_low, d_up = dist(lower, reach), dist(upper, 2 * reach)
    jaw = {}
    for i, a in d_low.items():
        b = d_up.get(i, 2 * reach)
        jaw[i] = (1.0 - falloff(b / (a + b) if a + b else 1.0)) * falloff(a / reach, 0.35)
    pivot = (lm["jaw_Left"] + lm["jaw_Right"]) / 2
    jaw_matrix = around(pivot, math.radians(20) * strength, "X")
    jaw_open = {i: (jaw_matrix @ pts[i] - pts[i]) * w for i, w in jaw.items()}
    jaw_open = smooth(jaw_open, edges, len(pts), passes)
    jaw_moves = {
        "jawForward": Vector((0, -0.15, 0)) * W * strength,
        "jawLeft": Vector((0.15, 0, 0)) * W * strength,
        "jawRight": Vector((-0.15, 0, 0)) * W * strength,
    }

    shapes = {n: {} for n in ARKIT}
    shapes["jawOpen"] = jaw_open
    for n, delta in jaw_moves.items():
        shapes[n] = {i: delta * w for i, w in jaw.items()}
    lower_lip = dist(lower[1:], 0.5 * W)
    shapes["mouthClose"] = {i: -jaw_open[i] * falloff(d / (0.5 * W), 0.3) for i, d in lower_lip.items() if i in jaw_open}

    # --- mouth, both sides ----------------------------------------------------
    UP, LOW = upper[:3], lower[1:]
    corners = ("corner_Left", "corner_Right")
    move(shapes["mouthFunnel"], UP, (0, -0.16, 0.05))
    move(shapes["mouthFunnel"], LOW, (0, -0.16, -0.05))
    move(shapes["mouthPucker"], UP, (0, -0.2, 0))
    move(shapes["mouthPucker"], LOW, (0, -0.2, 0))
    move(shapes["mouthLeft"], UP + LOW + corners, (0.2, 0, 0), 0.7)
    move(shapes["mouthRight"], UP + LOW + corners, (-0.2, 0, 0), 0.7)
    move(shapes["mouthRollUpper"], UP, (0, 0.07, -0.05), 0.3)
    move(shapes["mouthRollLower"], LOW, (0, 0.07, 0.05), 0.3)
    move(shapes["mouthShrugUpper"], UP, (0, -0.04, 0.07))
    move(shapes["mouthShrugLower"], LOW + ("chin",), (0, -0.04, 0.08))
    move(shapes["browInnerUp"], ("brow_in_Left", "brow_in_Right"), (0, 0, 0.17), 0.6)

    # --- each side -------------------------------------------------------------
    for s in SIDES:
        x = 1 if s == "Left" else -1
        L = lambda name: (f"{name}_{s}",)
        move(shapes["mouthFunnel"], L("corner"), (-0.14 * x, -0.05, 0), 0.4)
        move(shapes["mouthPucker"], L("corner"), (-0.28 * x, -0.1, 0), 0.45)
        move(shapes["cheekPuff"], L("cheek"), (0.12 * x, -0.12, -0.05), 0.8)
        move(shapes["mouthSmile" + s], L("corner"), (0.13 * x, 0.04, 0.18), 0.6)
        move(shapes["mouthSmile" + s], L("cheek"), (0, -0.03, 0.05), 0.6)
        move(shapes["mouthFrown" + s], L("corner"), (0.02 * x, 0, -0.17), 0.5)
        move(shapes["mouthDimple" + s], L("corner"), (0.08 * x, 0.06, 0), 0.4)
        move(shapes["mouthStretch" + s], L("corner"), (0.18 * x, 0.04, -0.05), 0.55)
        move(shapes["mouthPress" + s], L("lip_up_side"), (0, 0.02, -0.03), 0.35)
        move(shapes["mouthPress" + s], L("lip_low_side"), (0, 0.02, 0.03), 0.35)
        move(shapes["mouthLowerDown" + s], L("lip_low_side"), (0, 0, -0.14), 0.45)
        move(shapes["mouthUpperUp" + s], L("lip_up_side"), (0, 0, 0.14), 0.45)
        move(shapes["noseSneer" + s], L("nostril"), (0, 0, 0.1), 0.45)
        move(shapes["noseSneer" + s], L("lip_up_side"), (0, 0, 0.04), 0.4)
        move(shapes["cheekSquint" + s], L("cheek"), (0, -0.03, 0.12), 0.6)
        move(shapes["browDown" + s], L("brow_in"), (-0.05 * x, -0.02, -0.14), 0.5)
        move(shapes["browDown" + s], L("brow_out"), (0, 0, -0.06), 0.45)
        move(shapes["browOuterUp" + s], L("brow_out"), (0, 0, 0.17), 0.6)

        inner, outer = lm[f"eye_in_{s}"], lm[f"eye_out_{s}"]
        lid_up, lid_low = lm[f"lid_up_{s}"], lm[f"lid_low_{s}"]
        width = (outer - inner).length
        axis = (outer - inner) / width
        gap = lid_low - lid_up
        band = max(gap.length * 1.5, width * 0.3)
        d_upper = dist(L("lid_up"), 1.5 * width)
        d_lower = dist(L("lid_low"), 1.5 * width)
        upper_lid, lower_lid = {}, {}
        for i in set(d_upper) | set(d_lower):
            t = (pts[i] - inner).dot(axis) / width
            lens = 4 * t * (1 - t)
            if lens <= 0:
                continue
            is_upper = d_upper.get(i, math.inf) < d_lower.get(i, math.inf)
            mid = lid_up if is_upper else lid_low
            line = inner.lerp(outer, t).lerp(mid, lens)
            (upper_lid if is_upper else lower_lid)[i] = lens * falloff(abs(pts[i].z - line.z) / band)

        ball = None
        if s in eyes:
            eye_pts = basis_world(eyes[s])
            center = box_center(eye_pts)
            ball = (center, max((p - center).length for p in eye_pts) * 1.02)

        def lids(name, up, low):
            out = shapes[name + s]
            for weights, amount in ((upper_lid, up), (lower_lid, low)):
                for i, w in weights.items():
                    delta = gap * w * amount
                    if ball and delta.length > 0:
                        # Slide the lid over the eyeball instead of through it.
                        offset = pts[i] + delta - ball[0]
                        if 0 < offset.length < ball[1] <= (pts[i] - ball[0]).length * 1.1:
                            delta = ball[0] + offset.normalized() * ball[1] - pts[i]
                    out[i] = out.get(i, Vector()) + delta

        lids("eyeBlink", 1.0, 0.0)
        lids("eyeSquint", 0.2, -0.3)
        lids("eyeWide", -0.35, 0.1)
        lids("eyeLookDown", 0.4, 0.1)
        lids("eyeLookUp", -0.2, -0.05)

    for name, deltas in shapes.items():
        # Lids must meet exactly, and the jaw shapes that cancel each other are already smooth.
        if not name.startswith("eye") and name not in ("jawOpen", "mouthClose"):
            shapes[name] = smooth(deltas, edges, len(pts), passes)
    count = sum(write_key(face, n, shapes[n], overwrite) for n in ARKIT)

    # --- separate parts ---------------------------------------------------------
    for s, eye in eyes.items():
        eye_pts = basis_world(eye)
        center = box_center(eye_pts)
        out = 1 if s == "Left" else -1
        for name, angle, ax in (
            ("eyeLookUp", -25, "X"), ("eyeLookDown", 25, "X"),
            ("eyeLookOut", 30 * out, "Z"), ("eyeLookIn", -30 * out, "Z"),
        ):
            count += write_key(eye, name + s, moved(eye_pts, around(center, math.radians(angle), ax)), overwrite)
    for part in filter(None, (teeth, tongue)):
        part_pts = basis_world(part)
        count += write_key(part, "jawOpen", moved(part_pts, jaw_matrix), overwrite)
        for n, delta in jaw_moves.items():
            count += write_key(part, n, {i: delta for i in range(len(part_pts))}, overwrite)
    if tongue:
        part_pts = basis_world(tongue)
        front, back = min(p.y for p in part_pts), max(p.y for p in part_pts)
        depth = max(back - front, 1e-6)
        count += write_key(
            tongue, "tongueOut",
            {i: Vector((0, -0.6, -0.1)) * W * strength * ((back - p.y) / depth) for i, p in enumerate(part_pts)},
            overwrite,
        )
    return count

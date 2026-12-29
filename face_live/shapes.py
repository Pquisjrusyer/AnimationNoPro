# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the 52 ARKit shape keys from a few landmarks.

World axes are assumed: the face looks along -Y, Z is up, the character's left is +X.
Falloff follows the mesh surface (geodesic), so touching lips and eyelids still separate.
"""
import heapq
import math
import re
from collections import Counter

import numpy as np
from mathutils import Matrix, Vector, kdtree
from mathutils.bvhtree import BVHTree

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


def islands(points, edges):
    """A number for every vertex, the same for all that hang together. Vertices in one place count as joined: models for
    games are split along the seams of their textures."""
    size = max(np.ptp(points, axis=0).max(), 1e-9)
    _, first, same = np.unique(np.round(points / size * 1e6), axis=0, return_index=True, return_inverse=True)
    a, b = np.concatenate((edges.reshape(-1, 2), np.stack((np.arange(len(points)), first[same.reshape(-1)]), axis=1))).T
    root = np.arange(len(points))
    while (root[a] != root[b]).any():
        ends = root[a], root[b]
        np.minimum.at(root, np.maximum(*ends), np.minimum(*ends))
        while (root[root] != root).any():
            root = root[root]
    return root


def edges_of(obj):
    return np.array([e.vertices[:] for e in obj.data.edges], int).reshape(-1, 2)


def nearest_vertices(pts, lm, part):
    """part: from islands(). Lashes and eyes can be nearer to a landmark than the skin it is meant for."""
    def nearest(chosen):
        tree = kdtree.KDTree(len(chosen))
        for i in chosen:
            tree.insert(pts[i], i)
        tree.balance()
        return {n: tree.find(lm[n])[1:] for n in LANDMARKS}
    anywhere = nearest(range(len(pts)))
    skin = Counter(part[i] for i, _ in anywhere.values()).most_common(1)[0][0]
    on_skin = nearest(np.flatnonzero(part == skin).tolist())
    near = (lm["corner_Left"] - lm["corner_Right"]).length * 0.2
    return {n: (on_skin if on_skin[n][1] < near else anywhere)[n][0] for n in LANDMARKS}


def boxes(points, part):
    """-> (numbers of the pieces, their lowest and highest corners)"""
    order = np.argsort(part, kind="stable")
    names, starts = np.unique(part[order], return_index=True)
    return names, np.minimum.reduceat(points[order], starts), np.maximum.reduceat(points[order], starts)


def on_jaw(points, part, lm):
    """How much every vertex of teeth, gums and tongue moves with the lower jaw. One piece can hold both rows of teeth."""
    width, mouth = (lm["corner_Left"] - lm["corner_Right"]).length, (lm["lip_up"].z + lm["lip_low"].z) / 2
    names, low, high = boxes(points, part)
    low, high = (low[:, 2] - mouth) / width, (high[:, 2] - mouth) / width
    lower, upper = (low + high < 0) & (high < 0.3), (low + high >= 0) & (low > -0.3)
    index = np.searchsorted(names, part)
    share = np.clip(0.5 - ((points[:, 2] - mouth) / width - 0.1) / 0.06, 0, 1)  # the lower gums end a little above the lips
    return np.where(lower[index], 1.0, np.where(upper[index], 0.0, share))


def inner_parts(points, part, lm, skin=None):
    """Eyeballs and what is in the mouth, among the pieces of a mesh: {"Left", "Right", "mouth": vertex numbers}"""
    names, low, high = boxes(points, part)
    middle, size, free, out = (low + high) / 2, high - low, names != skin, {}
    for s in SIDES:
        width = (lm[f"eye_in_{s}"] - lm[f"eye_out_{s}"]).length
        lids = np.mean([lm[f"{n}_{s}"] for n in ("eye_in", "eye_out", "lid_up", "lid_low")], axis=0)
        x, y, z = ((middle - lids) / width).T
        wide, _, tall = (size / width).T
        # About as big as the opening, round, and behind it: not lashes, brows or glasses.
        ball = free & (abs(x) < 0.5) & (abs(z) < 0.5) & (y > -0.1) & (y < 1.2) & (wide < 1.7 * tall) & (tall < 1.7 * wide) \
            & (np.minimum(wide, tall) > 0.35) & (np.maximum(wide, tall) < 2.2)
        if ball.any():  # with the iris and pupil in it
            box = low[ball].min(axis=0) - 0.05 * width, high[ball].max(axis=0) + 0.05 * width
            ball |= free & (low >= box[0]).all(axis=1) & (high <= box[1]).all(axis=1)
            out[s] = np.flatnonzero(np.isin(part, names[ball]))
    width, mouth = (lm["corner_Left"] - lm["corner_Right"]).length, (lm["lip_up"] + lm["lip_low"]) / 2
    x, y, z = ((middle - np.array(mouth)) / width).T
    wide, _, tall = (size / width).T
    inside = free & (abs(x) < 0.7) & (y > 0) & (y < 1.8) & (abs(z) < 0.6) & (wide < 1.6) & (tall < 1.4)
    if inside.any():
        out["mouth"] = np.flatnonzero(np.isin(part, names[inside]))
    return out


def attached(pts, part, skin, taken, width):
    """Lashes, brows and beards move like the skin they grow on: {vertex: vertex of the skin}"""
    points = np.array(pts)
    names, low, high = boxes(points, part)
    small = (np.ptp((low, high), axis=0).max(axis=1) < 2.5 * width) & ~np.isin(names, [skin, *part[taken]])
    tree = kdtree.KDTree(len(pts))
    for i in np.flatnonzero(part == skin).tolist():
        tree.insert(pts[i], i)
    tree.balance()
    out = {}
    for name in names[small]:
        piece = np.flatnonzero(part == name).tolist()
        near = {i: tree.find(pts[i])[1:] for i in piece}
        root = min(d for _, d in near.values())
        if root > 0.1 * width:
            continue
        roots = [i for i in piece if near[i][1] < root + 0.04 * width]
        ends = points[roots]
        for i in piece:  # the tips follow their roots
            out[i] = near[roots[int(((ends - points[i]) ** 2).sum(axis=1).argmin())]][0]
    return out


def handle_weights(face, lm, radius):
    """({handle: vertex}, matrix) so that matrix @ handle offsets = vertex offsets.

    Each handle's vertex follows its handle exactly; handles left in place pin the skin.
    radius is in mouth widths.
    """
    pts = basis_world(face)
    vert = nearest_vertices(pts, lm, islands(np.array(pts), edges_of(face)))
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


def lid_edges(tree, inner, outer, lid_up, lid_low):
    """Heights of the edges of both lids along the eye, from its inner to its outer corner: (parts of the way, upper, lower).
    Seen from the front, the skin jumps back where the opening begins and forth where it ends."""
    width = (outer - inner).length
    steps, top, bottom = np.linspace(0, 1, 33), [], []
    for t in steps:
        base, lens = inner.lerp(outer, t), 4 * t * (1 - t)
        above, below = base.lerp(lid_up, lens).z, base.lerp(lid_low, lens).z  # without an opening, as in a drawn eye
        rows = np.linspace(above + 0.15 * width, below - 0.15 * width, 80)
        hits = [tree.ray_cast(Vector((base.x, base.y - 3 * width, z)), Vector((0, 1, 0)))[0] for z in rows]
        jump = np.diff([min(hit.y - base.y, width) if hit else width for hit in hits])
        start = int(jump.argmax())
        end = start + int(jump[start:].argmin())
        if jump[start] > 0.03 * width and jump[end] < -0.03 * width:
            above, below = rows[start:start + 2].mean(), rows[end:end + 2].mean()
        elif 0 < len(top) and lens < 0.6:  # the lids meet in the corner
            above = below = (above + below) / 2
        top.append(above)
        bottom.append(below)
    return steps, top, bottom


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
    """points: {number: position}"""
    return {i: matrix @ p - p for i, p in points.items()}


def around(pivot, angle, axis):
    return Matrix.Translation(pivot) @ Matrix.Rotation(angle, 4, axis) @ Matrix.Translation(-pivot)


def box_center(points):
    points = list(points)
    return Vector([(min(p[a] for p in points) + max(p[a] for p in points)) / 2 for a in range(3)])


def generate(face, lm, eyes=None, teeth=None, tongue=None, strength=1.0, overwrite=False, found=None):
    """lm: {landmark: world Vector}. eyes: {"Left": obj, "Right": obj}. Eyes and teeth that are parts of the face object are
    found without help. Returns the number of keys written. found: a dict that receives what bones for eyes and jaw need."""
    missing = [n for n in LANDMARKS if n not in lm]
    if missing:
        raise ValueError("Missing landmarks: " + ", ".join(missing))
    eyes = {s: o for s, o in (eyes or {}).items() if o}
    pts = basis_world(face)
    W = (lm["corner_Left"] - lm["corner_Right"]).length
    if W < 1e-6 or any((lm[f"eye_in_{s}"] - lm[f"eye_out_{s}"]).length < 1e-6 for s in SIDES):
        raise ValueError("Mouth corner or eye corner landmarks are at the same place")

    neighbors = surface_graph(face, pts)
    edges = edges_of(face)
    part = islands(np.array(pts), edges)
    vert = nearest_vertices(pts, lm, part)
    skin = part[vert["chin"]]
    skin_tree = BVHTree.FromPolygons(pts, [p.vertices[:] for p in face.data.polygons if part[p.vertices[0]] == skin])
    inner = inner_parts(np.array(pts), part, lm, skin)
    names, low, high = boxes(np.array(pts), part)
    heights = dict(zip(names.tolist(), ((low + high)[:, 2] / 2).tolist()))
    follow = attached(pts, part, skin, np.concatenate([[], *inner.values()]).astype(int), W)
    mouth = [(face, dict(zip(inner["mouth"].tolist(), on_jaw(np.array(pts), part, lm)[inner["mouth"]].tolist())))] if "mouth" in inner else []
    for obj in filter(None, (teeth, tongue)):
        points = np.array(basis_world(obj))
        share = on_jaw(points, islands(points, edges_of(obj)), lm) if obj == teeth else np.ones(len(points))
        mouth.append((obj, dict(enumerate((share if share.any() else share + 1).tolist()))))
    pieces = {s: (face, inner[s]) for s in SIDES if s in inner}  # side: (object, vertices of the eye)
    for s, obj in eyes.items():
        points = np.array(basis_world(obj))
        shared = eyes.get("Left") == eyes.get("Right")  # both eyes in one object
        here = (points[:, 0] > (lm["lip_up"].x + lm["lip_low"].x) / 2) == (s == "Left")
        pieces[s] = obj, np.flatnonzero(here if shared else np.ones(len(points), bool))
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

    shapes, separate = {n: {} for n in ARKIT}, []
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
        edges_at = lid_edges(skin_tree, inner, outer, lid_up, lid_low)
        upper_lid, lower_lid = {}, {}

        def add_to_lid(i, stiff=False):
            """The move of this vertex when its lid closes all the way."""
            t = (pts[i] - inner).dot(axis) / width
            lens = 4 * t * (1 - t)
            if lens <= 0:
                return
            top, bottom = (float(np.interp(t, edges_at[0], z)) for z in edges_at[1:])
            is_upper = pts[i].z > (top + bottom) / 2
            weight = 1 if stiff else falloff(abs(pts[i].z - (top if is_upper else bottom)) / band, 0.1)
            (upper_lid if is_upper else lower_lid)[i] = Vector((gap.x * lens, gap.y * lens, bottom - top)) * weight

        for i in set(dist(L("lid_up"), 1.5 * width)) | set(dist(L("lid_low"), 1.5 * width)):
            add_to_lid(i)
        lids_z, brow_z = (lid_up.z + lid_low.z) / 2, (lm[f"brow_in_{s}"].z + lm[f"brow_out_{s}"].z) / 2
        for i in follow:  # lashes keep their form
            if abs(heights[part[i]] - lids_z) < min(abs(heights[part[i]] - brow_z), 0.5 * width):
                add_to_lid(i, True)

        ball = None
        if s in pieces:
            eye, eye_index = pieces[s]
            eye_all = basis_world(eye)
            eye_pts = {i: eye_all[i] for i in eye_index.tolist()}
            center = box_center(eye_pts.values())
            radius = max((p - center).length for p in eye_pts.values())
            ball = BVHTree.FromPolygons(eye_all, [p.vertices[:] for p in eye.data.polygons if p.vertices[0] in eye_pts])

        def outside(spot):
            """How far a place is from the surface of the eye, which bulges in front of the iris. Negative inside."""
            way = (spot - center).normalized()
            hit = ball.ray_cast(center + way * radius * 3, -way)[0]
            return (spot - center).length - (hit - center).length if hit else radius

        def lids(name, up, low):
            out = shapes[name + s]
            for weights, amount in ((upper_lid, up), (lower_lid, low)):
                for i, move_all in weights.items():
                    delta = move_all * amount
                    if ball and delta.length > 0:
                        # Slide the lid over the eyeball instead of through it.
                        before = outside(pts[i])
                        missing = min(before, 0) + 0.05 * radius - outside(pts[i] + delta)
                        if missing > 0 and before > -0.1 * radius:
                            delta += (pts[i] + delta - center).normalized() * missing
                    out[i] = out.get(i, Vector()) + delta

        lids("eyeBlink", 1.0, 0.0)
        lids("eyeSquint", 0.2, -0.3)
        lids("eyeWide", -0.35, 0.1)
        lids("eyeLookDown", 0.4, 0.1)
        lids("eyeLookUp", -0.2, -0.05)
        if ball:
            for name, angle, ax in (
                ("eyeLookUp", -25, "X"), ("eyeLookDown", 25, "X"), ("eyeLookOut", 30 * x, "Z"), ("eyeLookIn", -30 * x, "Z"),
            ):
                turned = moved(eye_pts, around(center, math.radians(angle), ax))
                if eye == face:
                    shapes[name + s].update(turned)
                else:
                    separate.append((eye, name + s, turned))

    for name, deltas in shapes.items():
        # Lids must meet exactly, and the jaw shapes that cancel each other are already smooth.
        if not name.startswith("eye") and name not in ("jawOpen", "mouthClose"):
            shapes[name] = smooth(deltas, edges, len(pts), passes)
    # --- teeth and tongue ---------------------------------------------------------
    for obj, share in mouth:
        part_pts = basis_world(obj)
        turned = {"jawOpen": {i: (jaw_matrix @ part_pts[i] - part_pts[i]) * w for i, w in share.items() if w}}
        turned |= {n: {i: delta * w for i, w in share.items() if w} for n, delta in jaw_moves.items()}
        for n, deltas in turned.items():
            if obj == face:
                shapes[n].update(deltas)
            else:
                separate.append((obj, n, deltas))
    for deltas in (*(shapes[n] for n in ARKIT if not n.startswith("eye")), jaw):
        deltas.update({i: deltas[k] for i, k in follow.items() if k in deltas})
    count = sum(write_key(face, n, shapes[n], overwrite) for n in ARKIT)
    count += sum(write_key(obj, n, deltas, overwrite) for obj, n, deltas in separate)
    if found is not None:
        found.update(jaw=jaw, pivot=pivot, mouth=mouth, eyes=pieces)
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

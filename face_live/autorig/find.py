# SPDX-License-Identifier: GPL-3.0-or-later
"""What kind of model it is, and where its joints are. Needs only NumPy.

The distances were measured on 36 bodies with known joints: men, women and children, thin to heavy, arms up and down.
They count in body units: a person whose neck is at 0.859 is 1 tall, so a big head or long hair changes nothing else.
Short or long legs and arms are measured on their own.
"""
import numpy as np

from .solid import Solid

NECK, ELBOW, WRIST, ANKLE, BALL = .859, .273, .121, .130, .046  # the last four: way from the finger or toe tip
ARM, UPPER_ARM, CROTCH = .407, .145, .453
# Where the three joints of a finger lie on the way from its tip to the wrist, last joint first
FINGERS = {"thumb": (.26, .575, .82), "index": (.16, .29, .435), "middle": (.15, .305, .50), "ring": (.17, .33, .515), "pinky": (.16, .28, .44)}


class Limb:
    """The way from an end of the model to its middle."""
    def __init__(self, solid, way, center, reach):
        """way: how far every cube is from the end, center: how far from the middle, reach: half as thick as a slice may be."""
        self.solid, self.d, self.reach = solid, way, reach
        way = self.d + center
        step = np.where(np.isinf(self.d), -1, self.d / solid.size).astype(int)
        order = np.lexsort((way, step))
        steps, first = np.unique(step[order], return_index=True)
        self.path = {int(s): order[i] for s, i in zip(steps, first) if s >= 0}

    def section(self, r):
        """The cubes of a slice across the limb."""
        s = self.solid
        spot = s.at[self.path[min(int(r / s.size), max(self.path))]]
        band = np.flatnonzero(abs(self.d - r) <= s.size)
        return band[((s.at[band] - spot) ** 2).sum(1) < self.reach ** 2]

    def middle(self, r):
        cells = self.section(r)
        return self.solid.at[cells].mean(0) if len(cells) else self.solid.at[self.path[min(int(r / self.solid.size), max(self.path))]]


def ends(solid):
    """The real ends. A knee, an elbow or the back of a shoulder lies on the way to one, so it is none."""
    center, first, fields = solid.tips()
    tall = np.ptp(solid.at[:, 2])
    real = [a for a in fields if not any(first[a] + fields[a][b] < first[b] + .1 * tall for b in fields if first[b] > first[a])]
    out = []
    for tip in real:  # heel and toes are one end
        if not any(fields[tip][other] < .13 * tall for other in out):
            out.append(tip)
    return first, {tip: fields[tip] for tip in out}


def kind(solid, tips):
    """HUMAN, BUST, ANIMAL or PROP, and how sure that is from 0 to 1. Works for models that look to any side."""
    at, low, tall = solid.at[tips], solid.at[:, 2].min(), np.ptp(solid.at[:, 2])
    height = (at[:, 2] - low) / tall
    ground, raised = at[height < .12], at[height >= .12]
    wide, deep = np.ptp(solid.at[:, :2], axis=0)
    side = 0 if wide > deep else 1
    base = solid.cells[abs(solid.at[:, 2] - low - .08 * tall) < .5 * solid.size][:, side]
    legs = len(np.unique(base)) < .8 * (np.ptp(base) + 1) if len(base) else True  # a bust has corners too, but nothing between them is open
    if len(ground) >= 4 and legs and max(wide, deep) > .6 * tall:
        return "ANIMAL", .9 if len(ground) == 4 else .6
    middle = ground[:, side].mean() if len(ground) else 0
    if len(ground) == 2 and (raised[:, side] > middle + .12 * tall).any() and (raised[:, side] < middle - .12 * tall).any():
        return "HUMAN", .95 if len(raised) <= 3 else .7
    if collar(solid) is not None and (len(ground) < 2 or not legs):
        return "BUST", .7
    return "PROP", .5


def front(solid, tips, what):
    """How many degrees the model must turn, seen from above and against the clock, to look to -Y."""
    at = solid.at
    low, tall = at[:, 2].min(), np.ptp(at[:, 2])
    long = 0 if np.ptp(at[:, 0]) > np.ptp(at[:, 1]) else 1
    if what == "ANIMAL":  # two of three signs: the end with the head is bigger, it is higher, and the toes point there
        feet = at[[t for t in tips if at[t][2] < low + .12 * tall]]
        before, after = at[at[:, long] < feet[:, long].min()], at[at[:, long] > feet[:, long].max()]
        toes = 0
        for foot in feet:
            near = at[(abs(at[:, :2] - foot[:2]) < .15 * tall).all(1)]
            flat, ankle = near[near[:, 2] < low + .03 * tall][:, long], near[abs(near[:, 2] - low - .12 * tall) < .02 * tall][:, long]
            if len(flat) and len(ankle):
                toes += flat.min() + flat.max() - ankle.min() - ankle.max()
        higher = before[:, 2].max(initial=low) > after[:, 2].max(initial=low)
        ahead = sum((len(before) > len(after), higher, toes < 0)) >= 2
        look = long
    elif what == "HUMAN":  # the toes are ahead of the ankles
        look = 1 - long
        flat = at[at[:, 2] < low + .025 * tall][:, look]
        ankle = at[(at[:, 2] > low + .06 * tall) & (at[:, 2] < low + .1 * tall)][:, look]
        ahead = (flat.min() + flat.max()) < (ankle.min() + ankle.max())
    else:
        return 0
    return ((0 if ahead else 180) if look == 1 else (90 if ahead else 270))


def collar(solid):
    """Height of the neck of a bust: a thin place with something wider above and below."""
    count = np.bincount(solid.cells[:, 2])[solid.cells[:, 2].min():]
    a, b = int(.3 * len(count)), int(.9 * len(count))
    if b - a < 5:
        return None
    thin = a + int(count[a:b].argmin())
    if count[thin] and count[thin:].max() > 1.25 * count[thin] and count[:thin + 1].max() > 1.5 * count[thin]:
        return solid.at[:, 2].min() + thin * solid.size


def human(solid, center, tips):
    """tips: from ends(). {joint: position} of a person who stands upright and faces -Y, arms away from the body. Left is +X."""
    s, at, size = solid, solid.at, solid.size
    low, tall = at[:, 2].min(), np.ptp(at[:, 2])
    height = lambda i: (at[i][2] - low) / tall
    feet = sorted((t for t in tips if height(t) < .12), key=lambda t: at[t][0])
    hands = sorted((t for t in tips if t not in feet), key=lambda t: at[t][0])
    if len(feet) != 2 or len(hands) < 2:
        raise ValueError("Hands or feet are missing")
    feet = [feet[-1], feet[0]]
    hands = [hands[-1], hands[0]]
    mid = float(np.mean([at[t][0] for t in feet + hands]))

    # The neck is the thinnest slice below the head. Arms that are held up do not count.
    inner = abs(at[:, 0] - mid) < .1 * tall
    layer = solid.cells[:, 2]
    count = np.bincount(layer[inner], minlength=layer.max() + 1)
    level = lambda z: int((z - s.low[2]) / size)
    a, b = level(low + .6 * tall), level(low + .95 * tall)
    neck = s.low[2] + (a + int(count[a:b].argmin()) + .5) * size
    unit = (neck - low) / NECK

    # The legs part where the middle is not filled any more. Thighs that touch fill it a little.
    column = np.bincount(layer[abs(at[:, 0] - mid) < 1.1 * size], minlength=layer.max() + 1)
    top = level(low + .62 * unit)
    column = column > .5 * np.median(column[level(low + .56 * unit):top + 1])
    empty = np.flatnonzero(~column[:top])
    crotch = s.low[2] + ((empty.max() + 1 if len(empty) else 0) + .5) * size
    crotch = float(np.clip(crotch, low + .2 * unit, low + .56 * unit))
    trunk = (neck - crotch) / (NECK - CROTCH)
    if not .88 < trunk / unit < 1.14:  # not the legs of a person
        unit = trunk

    def spine_y(z):
        return at[inner & (abs(at[:, 2] - z) < size)][:, 1].mean()

    out, arms = {}, {}
    for side, foot, hand in (("l", feet[0], hands[0]), ("r", feet[1], hands[1])):
        way = 1 if side == "l" else -1
        leg, arm = Limb(s, tips[foot], center, .11 * unit), Limb(s, tips[hand], center, .075 * unit)
        out["toe_" + side] = at[foot]
        out["ball_" + side], ankle = leg.middle(BALL * unit), leg.middle(ANKLE * unit)
        hip = np.array([mid + way * .062 * unit, 0, crotch + .05 * unit])
        hip[1] = spine_y(hip[2]) + .006 * unit
        slack = np.flatnonzero((abs(at[:, 2] - (ankle[2] * .49 + hip[2] * .51)) < size) & (way * (at[:, 0] - mid) > 0))
        slack = slack[leg.d[slack] < .6 * unit]
        out["calf_" + side], out["foot_" + side], out["thigh_" + side] = at[slack].mean(0), ankle, hip
        # The shoulder is inside the body, where nothing can be seen. Its height goes with the neck, its width with the elbow.
        shoulder = np.array([mid + way * .105 * unit, spine_y(neck - .07 * unit), neck - .07 * unit])
        long = arm.d[s.nearest(shoulder)[0]] / ARM
        for joint, r in (("tip", 0), ("hand", WRIST), ("lowerarm", ELBOW)):
            out[f"{joint}_{side}"] = arm.middle(r * long)
        elbow = out["lowerarm_" + side]
        rise = np.linalg.norm(shoulder[1:] - elbow[1:])
        inward = np.sqrt(max((UPPER_ARM * long) ** 2 - rise ** 2, 0))
        shoulder[0] = mid + way * np.clip(way * (elbow[0] - mid) - inward, .085 * unit, .135 * unit)
        out["upperarm_" + side] = shoulder
        arms[side] = long, tips[hand]
    spine = lambda z, back=.004: np.array([mid, spine_y(z) + back * unit, z])  # the spine lies near the back
    hips = (out["thigh_l"][2] + out["thigh_r"][2]) / 2
    base = neck - .012 * unit
    out["pelvis"] = spine(hips + .009 * unit)
    for name, part in (("spine_01", .135), ("spine_02", .275), ("spine_03", .42)):
        out[name] = spine(hips + part * (base - hips), .032)
    top = at[inner][:, 2].max()
    out["neck_01"], out["head"] = spine(base, .006), spine(base + np.clip(.39 * (top - base), .05 * unit, .13 * unit), .012)
    out["head_top"] = np.array([mid, out["head"][1], top])
    return out, arms


def hand(co, tri, close, wrist, tip, long, count=80):
    """The hand alone, with much smaller cubes. Its open end at the wrist gets a lid. Returns the solid and the cubes at the wrist.
    close: which vertices belong to the hand and not to a leg beside it."""
    along = (tip - wrist) / np.linalg.norm(tip - wrist)
    ahead = (co - wrist) @ along
    part = tri[((ahead > -.012 * long) & close)[tri].all(1)]
    edges = np.sort(np.concatenate((part[:, :2], part[:, 1:], part[:, ::2])), axis=1)
    edges, used = np.unique(edges, axis=0, return_counts=True)
    rim = edges[used == 1]
    rim = rim[ahead[rim].max(1) < .02 * long]
    if len(rim):
        part = np.concatenate((part, np.column_stack((rim, np.full(len(rim), len(co))))))
        co = np.concatenate((co, co[rim].mean((0, 1))[None]))
    used, part = np.unique(part, return_inverse=True)
    solid = Solid(co[used], part.reshape(-1, 3), count)
    return solid, np.flatnonzero((solid.at - wrist) @ along < .004 * long)


def fingertips(solid, base, long):
    """Numbers of the cubes at the ends of the fingers."""
    d = solid.distance(base)
    first = d = np.where(np.isinf(d), -1, d)
    tips, fields = [], []
    while len(tips) < 9:
        tip = int(d.argmax())
        if d[tip] < .022 * long:
            break
        tips.append(tip)
        fields.append(solid.distance([tip]))
        d = np.where(first < 0, -1, np.minimum(d, fields[-1]))
    real = [i for i, a in enumerate(tips) if first[a] > .045 * long
            and not any(first[a] + fields[i][b] < first[b] + .02 * long for b in tips if first[b] > first[a])]
    return {tips[i]: fields[i] for i in real}, first


def fingers(co, tri, close, joints, side, long):
    """{joint: position} of the fingers, empty when they are not apart from each other."""
    wrist = joints["hand_" + side]
    solid, base = hand(co, tri, close, wrist, joints["tip_" + side], long)
    if not len(base):
        return {}
    tips, first = fingertips(solid, base, long)
    if not 3 <= len(tips) <= 5:
        return {}
    # In the plane of the hand the tips form a fan. The thumb is the end of it with the widest gap.
    spots = list(tips)
    way = solid.at[spots] - wrist
    flat = np.linalg.svd(way - way.mean(0))[2]
    ahead = way.mean(0) / np.linalg.norm(way.mean(0))
    across = np.cross(flat[2], ahead)
    angle = np.arctan2(way @ across, way @ ahead)
    order = np.argsort(angle)
    gaps = np.diff(angle[order])
    if gaps[0] < gaps[-1]:
        order = order[::-1]
    out = {}
    for name, i in zip(FINGERS, order):
        limb = Limb(solid, tips[spots[i]], first, .0125 * long)
        out[f"{name}_tip_{side}"] = solid.at[spots[i]]
        for number, part in zip("321", FINGERS[name]):
            out[f"{name}_0{number}_{side}"] = limb.middle(part * first[spots[i]])
    return out


def animal(solid, center, tips):
    """The same for an animal on four legs. Measured on the wolf, cat and horse of Rigify, in heights of the back."""
    at, size = solid.at, solid.size
    low, tall = at[:, 2].min(), np.ptp(at[:, 2])
    feet = sorted((t for t in tips if at[t][2] < low + .12 * tall), key=lambda t: at[t][1])
    if len(feet) < 4:
        raise ValueError("Legs are missing")
    pairs = [sorted(two, key=lambda t: -at[t][0]) for two in (feet[:2], feet[-2:])]  # front, hind: left, right
    ahead, behind = (np.mean([at[t][1] for t in two]) for two in pairs)
    mid = float(np.mean([at[t][0] for two in pairs for t in two]))
    inner = abs(at[:, 0] - mid) < 2 * size

    def back(y):
        return at[inner & (abs(at[:, 1] - np.clip(y, ahead, behind)) < 1.5 * size)][:, 2].max()

    unit = back((ahead + behind) / 2) - low
    out = {}
    for two, names, heights, top, knee in (
        (pairs[0], ("paw", "hand", "lowerarm", "upperarm"), (.05, .2, .5, .75), -.09, .1),
        (pairs[1], ("ball", "foot", "calf", "thigh"), (.05, .35, .6, .87), -.09, -.06),
    ):
        for side, tip in zip("lr", two):
            leg = tips[tip]
            own = np.flatnonzero((leg < .8 * unit) & (abs(at[:, 0] - at[tip][0]) < .12 * unit) & (abs(at[:, 1] - at[tip][1]) < .4 * unit))

            def middle(z):
                band = own[abs(at[own][:, 2] - low - z * unit) < size]
                return at[band].mean(0) if len(band) else np.array([at[tip][0], at[tip][1], low + z * unit])

            lower = [middle(z) for z in heights[:2]]
            if names[0] == "ball":  # the heel is where the leg reaches furthest back
                line = np.array([middle(z) for z in np.arange(.22, .46, .02)])
                if line[:, 1].max() > line[[0, -1], 1].max() + .01 * unit:
                    lower[1] = line[line[:, 1].argmax()]
            x = lower[1][0]
            joint = np.array([x, lower[0][1] + top * unit, low + heights[3] * unit])
            bent = np.array([x, joint[1] + knee * unit, low + heights[2] * unit])
            tail = "toe" if names[0] == "ball" else "tip"
            out[f"{tail}_{side}"] = np.array([lower[0][0], at[own][at[own][:, 2] < low + .05 * unit][:, 1].min(), low])
            for name, place in zip(names, (*lower, bent, joint)):
                out[f"{name}_{side}"] = place

    # The spine lies a little below the back, from behind the hips to before the shoulders.
    hips, chest = out["thigh_l"][1] + .1 * unit, out["upperarm_l"][1] - .045 * unit
    for name, part in (("pelvis", 0), ("spine_01", .16), ("spine_02", .36), ("spine_03", .54), ("spine_04", .7), ("neck_01", 1)):
        y = hips + part * (chest - hips)
        out[name] = np.array([mid, y, back(y) - .12 * unit])
    high = [t for t in tips if t not in feet]
    before = at[:, 1] < chest
    if not before.any():
        raise ValueError("The head is missing")
    muzzle = int(np.where(before & (at[:, 2] > low + .4 * unit), at[:, 1], np.inf).argmin())
    head = Limb(solid, solid.distance([muzzle]), center, .2 * unit)
    out["head_top"], out["head"] = at[muzzle].copy(), head.middle(.27 * unit)
    out["neck_02"] = (out["neck_01"] + out["head"]) / 2
    for name in ("head_top", "head", "neck_02"):
        out[name][0] = mid
    tail = max(high, key=lambda t: at[t][1], default=None)
    if tail is not None and at[tail][1] > hips:
        way = Limb(solid, tips[tail], center, .12 * unit)
        start = next((r for r in range(max(way.path) + 1) if r in way.path and at[way.path[r]][1] < hips + .05 * unit), max(way.path)) * size
        for n in range(4):
            out[f"tail_0{n + 1}"] = way.middle(start * (1 - n / 4))
        out["tail_top"] = at[tail]
    return out


def bust(solid, center, tips):
    """A head with a neck and shoulders."""
    at = solid.at
    neck = collar(solid)
    if neck is None:
        raise ValueError("The neck is missing")
    band = at[abs(at[:, 2] - neck) < 1.5 * solid.size]
    x, y, top = band[:, 0].mean(), band[:, 1].mean(), at[:, 2].max()
    return {
        "spine_03": np.array([x, y, at[:, 2].min()]), "neck_01": np.array([x, y, neck]),
        "head": np.array([x, y, neck + .3 * (top - neck)]), "head_top": np.array([x, y, top]),
    }


def prop(solid, center, tips):
    low, high = solid.at.min(0), solid.at.max(0)
    x, y, _ = (low + high) / 2
    return {"body": np.array([x, y, low[2]]), "body_top": np.array([x, y, high[2]])}


def look(co, tri, want=None):
    """(kind, how sure, degrees to turn it to the front, {joint: position}). want: this kind, whatever it looks like.
    There are no joints when the model must be turned first, or when they cannot be found."""
    solid = Solid(co, tri)
    first, tips = ends(solid)
    what, sure = kind(solid, list(tips))
    turn = front(solid, tips, what)
    what = want or what
    if turn:
        return what, sure, turn, {}
    try:
        if what != "HUMAN":
            return what, sure, 0, {"ANIMAL": animal, "BUST": bust, "PROP": prop}[what](solid, first, tips)
        joints, arms = human(solid, first, tips)
        cube = solid.nearest(co)
        for side, (long, way) in arms.items():
            joints |= fingers(co, tri, way[cube] < .16 * long, joints, side, long)
        return what, sure, 0, joints
    except (ValueError, IndexError):  # an empty place where a joint should be
        return what, sure, 0, {}

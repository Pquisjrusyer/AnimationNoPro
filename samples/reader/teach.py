# SPDX-License-Identifier: GPL-3.0-or-later
"""Teaches face_live/reader.bin with what the detector saw: python samples/reader/teach.py FOLDER (needs numpy).

First three rounds, each with a third of the people left out, tell how well it reads people it never saw and how much every
expression has to be amplified. Then it learns from everybody.
"""
import json
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(sys.argv[1])
TARGET = Path(__file__).resolve().parent.parent.parent / "face_live" / "reader.bin"
INPUTS = """browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight
eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft
eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft
mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft
mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight
mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight""".split()  # the detector's order
OUTPUTS = [n for n in INPUTS if "Look" not in n] + ["tongueOut"]
VALUES, POINTS, SEEN = len(INPUTS), 478, 2952  # numbers of a picture that are used: the values and 3 for each point, and all
USED = VALUES + POINTS * 3
SPREAD = np.r_[np.full(VALUES, .12), np.full(POINTS * 3, .03)].astype(np.float32)  # usual size of a change
WIDTH, DIRECTIONS, STEPS, NOISE = 96, 128, 1500, .6
STARTS = (0, 7)
LEAST = .2     # an expression that follows the truth less than this is left to the detector and to the lessons
MOST = 3       # amplification
QUIET = 92     # what stays below this percentile of the pictures without the expression counts as nothing. 75 gives three times the false movement


def other(name):
    return name[:-4] + "Right" if name.endswith("Left") else name[:-5] + "Left" if name.endswith("Right") else name


def load():
    """Rows: numbers, the relaxed face, truth, person. A person has every picture without and with the automatic fit."""
    x, rest, y, who = [], [], [], []
    for file in sorted(FOLDER.glob("[0-9]*.f32")):
        known = json.loads(file.with_suffix(".json").read_text("utf-8"))
        rows = np.fromfile(file, np.float32).reshape(len(known), 2, SEEN)[:, :, :USED]
        truth = np.array([[known[n].get(c, 0) for c in OUTPUTS] for n in sorted(known)], np.float32)
        for fit in (0, 1):
            seen = np.isfinite(rows[:, fit]).all(1)
            if not seen[:4].any():  # the first four are relaxed
                continue
            x.append(rows[seen, fit]); y.append(truth[seen]); who += [int(file.stem)] * int(seen.sum())
            rest.append(np.tile(rows[:4, fit][seen[:4]][0], (int(seen.sum()), 1)))
    return np.concatenate(x), np.concatenate(rest), np.concatenate(y), np.array(who)


def mirror_of(x):
    """The same picture seen in a mirror: where every number comes from, and its sign."""
    usual = x[:, VALUES:].mean(0).reshape(POINTS, 3)
    twin = ((usual[:, None] * [-1, 1, 1] - usual[None]) ** 2).sum(2).argmin(1)
    return (np.r_[[INPUTS.index(other(n)) for n in INPUTS], VALUES + (twin[:, None] * 3 + np.arange(3)).ravel()],
            np.r_[np.ones(VALUES), np.tile([-1, 1, 1], POINTS)].astype(np.float32))


class Net:
    """out = direct(x) + second(tanh(first(x))), learned on the main directions of x"""
    def __init__(self, x, y, seed):
        r = np.random.default_rng(seed)
        sizes, axes = np.linalg.eigh(x.T @ x / len(x))
        axes = (axes[:, ::-1][:, :DIRECTIONS] / np.sqrt(sizes[::-1][:DIRECTIONS] + sizes[-1] * 1e-4)).astype(np.float32)
        q = x @ axes
        a = q - q.mean(0)
        direct = np.linalg.solve(a.T @ a + .02 * len(a) * np.eye(DIRECTIONS), a.T @ (y - y.mean(0)))
        p = [r.normal(0, DIRECTIONS ** -.5, (DIRECTIONS, WIDTH)), np.zeros(WIDTH), np.zeros((WIDTH, y.shape[1])), y.mean(0) - q.mean(0) @ direct, direct]
        p = [v.astype(np.float32) for v in p]
        slow, square = [np.zeros_like(v) for v in p], [np.zeros_like(v) for v in p]
        for step in range(1, STEPS + 1):  # Adam
            some = r.integers(0, len(q), 256)
            x_, y_ = q[some] + r.normal(0, NOISE, (256, DIRECTIONS)).astype(np.float32), y[some]
            inner = np.tanh(x_ @ p[0] + p[1])
            out = inner @ p[2] + p[3] + x_ @ p[4]
            error = np.where((y_ == 0) & (out < 0), 0, out - y_) / 256  # below zero is as good as zero
            back = error @ p[2].T * (1 - inner ** 2)
            rate = 2e-3 * min(1, 2 * (1 - step / STEPS) + .02)
            for i, g in enumerate((x_.T @ back, back.sum(0), inner.T @ error, error.sum(0), x_.T @ error)):
                slow[i] = .9 * slow[i] + .1 * g
                square[i] = .999 * square[i] + .001 * g ** 2
                p[i] = (p[i] - rate * (slow[i] / (1 - .9 ** step) / (np.sqrt(square[i] / (1 - .999 ** step)) + 1e-8) + 1e-4 * p[i] * (i != 3))).astype(np.float32)
        self.first, self.start, self.second, self.end, self.direct = axes @ p[0], p[1], p[2], p[3], axes @ p[4]

    def __call__(self, x):
        return np.tanh(x @ self.first + self.start) @ self.second + self.end + x @ self.direct


class Reader:
    """One net for brows and eyes, one for nose, cheeks, jaw and mouth. Each only sees its part of the face. Both are taught
    twice from another start, and the mean is used: it is a little more exact than one. All four are written as one."""
    def __init__(self, x, y, usual):
        height, hidden = usual[VALUES:].reshape(POINTS, 3)[:, 1], 2 * len(STARTS) * WIDTH
        self.first, self.direct = np.zeros((USED, hidden), np.float32), np.zeros((USED, len(OUTPUTS)), np.float32)
        self.second, self.start, self.end = np.zeros((hidden, len(OUTPUTS)), np.float32), np.zeros(hidden, np.float32), np.zeros(len(OUTPUTS), np.float32)
        parts = (height > -.45, ("brow", "eye", "nose", "cheek")), (height < -.25, ("mouth", "jaw", "cheek", "nose"))
        for k, ((points, names), seed) in enumerate((part, seed) for part in parts for seed in STARTS):
            use = np.r_[[i for i, n in enumerate(INPUTS) if n.startswith(names)], VALUES + np.flatnonzero(np.repeat(points, 3))].astype(int)
            tell = [i for i, n in enumerate(OUTPUTS) if n.startswith(("brow", "eye")) == (names[0] == "brow")]
            net, units = Net(x[:, use], y[:, tell], seed), slice(k * WIDTH, (k + 1) * WIDTH)
            self.first[use, units], self.start[units] = net.first, net.start
            self.second[units, tell] = net.second / len(STARTS)
            self.end[tell] += net.end / len(STARTS)
            self.direct[np.ix_(use, tell)] += net.direct / len(STARTS)

    __call__ = Net.__call__


def follows(read, y):
    return np.array([np.corrcoef(np.clip(a, 0, 1) + 1e-9 * np.arange(len(a)), b)[0, 1] if b.any() else 0 for a, b in zip(read.T, y.T)])


def table(numbers):
    """A float for each column and a byte for each cell"""
    scale = np.maximum(np.abs(numbers).max(0), 1e-9) / 127
    return scale.astype("<f4").tobytes() + np.round(numbers / scale).astype(np.int8).tobytes()


def main():
    x, rest, y, who = load()
    people = np.unique(who)
    print(len(people), "people,", len(x), "pictures")
    usual = np.mean([rest[who == p][0] for p in people], 0)
    twin, sign = mirror_of(rest)
    swapped = [OUTPUTS.index(other(n)) for n in OUTPUTS]
    change = (x - rest) / SPREAD
    both = lambda rows: (np.concatenate([change[rows], change[rows][:, twin] * sign]), np.concatenate([y[rows], y[rows][:, swapped]]))

    read = np.zeros_like(y)
    for part in range(3):
        left_out = np.isin(who, people[part::3])
        read[left_out] = Reader(*both(~left_out), usual)(change[left_out])
    detector = np.zeros_like(y)
    detector[:, :-1] = (x - rest)[:, [INPUTS.index(n) for n in OUTPUTS[:-1]]]

    good, low, gain = follows(read, y), np.zeros(len(OUTPUTS)), np.zeros(len(OUTPUTS))
    for i in range(len(OUTPUTS)):
        low[i] = max(np.percentile(read[y[:, i] == 0, i], QUIET), 0)
        on = y[:, i] >= .7
        gain[i] = min(max(min(1, .3 + good[i]) * y[on, i].mean() / max(np.clip(read[on, i] - low[i], 0, None).mean(), 1e-6), 1), MOST)
    good, low, gain = ((v + v[swapped]) / 2 for v in (good, low, gain))
    final = np.clip((read - low) * gain, 0, 1)
    keep = [i for i in range(len(OUTPUTS)) if good[i] >= LEAST]
    print(f"{'':20} {'right':>12} {'false':>14} {'follows':>12}   people never seen; in brackets the detector alone")
    a, b = follows(final, y), follows(detector, y)
    for i, name in enumerate(OUTPUTS):
        on, off = y[:, i] >= .7, y[:, i] == 0
        print(f"{name:20} {(final[on, i] / y[on, i]).mean():5.2f} ({(np.clip(detector[on, i], 0, 1) / y[on, i]).mean():.2f}) "
              f"{final[off, i].mean():6.3f} ({np.clip(detector[off, i], 0, 1).mean():.3f}) {a[i]:5.2f} ({b[i]:.2f})", "" if i in keep else "left out")

    shown, final = (y >= .7).any(1), np.where(np.isin(np.arange(len(OUTPUTS)), keep), final, np.clip(detector, 0, 1))
    for name, v in (("detector", np.clip(detector, 0, 1)), ("reader", final)):
        right = np.mean([(v[y[:, i] >= .7, i] / y[y[:, i] >= .7, i]).mean() for i in range(len(OUTPUTS))])
        false = sum(v[y[:, i] == 0, i].mean() for i in range(len(OUTPUTS)))
        first = (y[shown, v[shown].argmax(1)] >= .3).mean()
        print(f"{name}: right {right:.2f}, false {false:.2f} over all expressions, the strongest one is right in {first:.0%}")

    net = Reader(*both(np.ones(len(x), bool)), usual)
    head = json.dumps({"inputs": INPUTS, "outputs": [OUTPUTS[i] for i in keep], "hidden": len(net.start)}).encode() + b"\n"
    TARGET.write_bytes(head + b"".join(v.astype("<f4").tobytes() for v in (net.start, ((net.end - low) * gain)[keep]))
                       + table(net.first / SPREAD[:, None]) + table((net.direct / SPREAD[:, None] * gain)[:, keep]) + table((net.second * gain)[:, keep]))
    print("wrote", TARGET, TARGET.stat().st_size, "bytes")


main()

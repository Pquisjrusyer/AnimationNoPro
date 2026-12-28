# SPDX-License-Identifier: GPL-3.0-or-later
"""QR code for one short text: always version 5 (37 modules), error correction L, mask 0."""

SIZE, DATA, CHECK = 37, 108, 26  # modules a side, data bytes, Reed-Solomon bytes


def check_bytes(data):
    exp, value = [], 1
    for _ in range(255):
        exp.append(value)
        value = value << 1 ^ (0x11D if value & 0x80 else 0)
    log = {v: i for i, v in enumerate(exp)}

    def times(a, b):
        return exp[(log[a] + log[b]) % 255] if a and b else 0

    generator = [1]
    for i in range(CHECK):
        generator = [a ^ times(b, exp[i]) for a, b in zip([*generator, 0], [0, *generator])]
    rest = [*data, *[0] * CHECK]
    for i in range(len(data)):
        factor = rest[i]
        for j, g in enumerate(generator):
            rest[i + j] ^= times(g, factor)
    return rest[-CHECK:]


def qr(text):
    """-> rows from the top, True for a dark module."""
    data = text.encode()
    if len(data) > DATA - 2:
        raise ValueError("text too long")
    bits = f"0100{len(data):08b}" + "".join(f"{b:08b}" for b in data) + "0000"
    words = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    words += ([0xEC, 0x11] * DATA)[:DATA - len(words)]
    stream = iter("".join(f"{b:08b}" for b in [*words, *check_bytes(words)]))

    grid = {}  # (row, column) -> dark

    def square(row, column, reach, light):
        """Rings around a center; the rings in `light` are white."""
        for y in range(-reach, reach + 1):
            for x in range(-reach, reach + 1):
                if 0 <= row + y < SIZE and 0 <= column + x < SIZE:
                    grid[row + y, column + x] = max(abs(x), abs(y)) not in light

    for i in range(8, SIZE - 8):
        grid[6, i] = grid[i, 6] = i % 2 == 0
    for row, column in ((3, 3), (3, SIZE - 4), (SIZE - 4, 3)):
        square(row, column, 4, (2, 4))
    square(30, 30, 2, (1,))
    kind = [bit == "1" for bit in reversed("111011111000100")]  # format: level L, mask 0
    for i, dark in enumerate(kind):
        first = (i, 8) if i < 6 else (i + 1, 8) if i < 8 else (8, 7) if i == 8 else (8, 14 - i)
        grid[first] = dark
        grid[(8, SIZE - 1 - i) if i < 8 else (SIZE - 15 + i, 8)] = dark
    grid[SIZE - 8, 8] = True

    right, up = SIZE - 1, True
    while right > 0:
        if right == 6:
            right = 5  # the vertical timing line has no data
        for row in range(SIZE - 1, -1, -1) if up else range(SIZE):
            for column in (right, right - 1):
                if (row, column) not in grid:
                    grid[row, column] = (next(stream, "0") == "1") != ((row + column) % 2 == 0)
        right, up = right - 2, not up
    return [[grid[row, column] for column in range(SIZE)] for row in range(SIZE)]


def pixels(rows, scale=8, border=4):
    """-> (side, RGBA floats from the bottom row up), the layout of Blender images."""
    white, black = [1.0] * 4, [0.0, 0.0, 0.0, 1.0]
    side = (len(rows) + 2 * border) * scale
    edge = white * side * border * scale
    out = list(edge)
    for row in reversed(rows):
        margin = white * border * scale
        out += (margin + [v for dark in row for v in (black if dark else white) * scale] + margin) * scale
    return side, out + edge

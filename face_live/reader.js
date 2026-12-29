// SPDX-License-Identifier: GPL-3.0-or-later
// The detector finds the points of the face well, but its own values miss most of what brows, eyes and lips do.
// A small network reads the expressions from the points instead. It learned from pictures of made-up people whose expressions
// are known (samples/reader), and compares every picture with the relaxed face of the same person.
import { unturned } from "./lessons.js";

const POINTS = 478;
const CALM = 4, GAP = 10;  // the relaxed face is the average of the calmest pictures, which are that many pictures apart

let net = null;  // {inputs, outputs, hidden, first, second, direct, start, end}

// reader.bin: one line of JSON, then the numbers. A table is stored as one float for each column and a byte for each cell.
export function unpack(data) {
  const end = new Uint8Array(data).indexOf(10), { inputs, outputs, hidden } = JSON.parse(new TextDecoder().decode(data.slice(0, end)));
  const size = inputs.length + POINTS * 3;
  let from = end + 1;
  const floats = count => new Float32Array(data.slice(from, from += count * 4));
  const table = (rows, columns) => {
    const scale = floats(columns), cells = new Int8Array(data, from, rows * columns);
    from += rows * columns;
    return Float32Array.from(cells, (v, i) => v * scale[i % columns]);
  };
  return {
    inputs, outputs, hidden, start: floats(hidden), end: floats(outputs.length),
    first: table(size, hidden), direct: table(size, outputs.length), second: table(hidden, outputs.length),
  };
}

const average = list => list[0].map((_, i) => list.reduce((sum, x) => sum + x[i], 0) / list.length);

export class Reader {
  constructor() { this.clear(); }

  static async load() { net ??= unpack(await (await fetch(new URL("reader.bin", import.meta.url))).arrayBuffer()); }
  static use(data) { net = unpack(data); }

  // Someone else, or other points for the same face
  clear() {
    this.rest = null;     // the relaxed face in numbers, set by the user
    this.calm = [];       // [{sum, x}], until then the calmest pictures
    this.mean = null;     // of those
    this.seen = 0;
    this.last = null;     // numbers of the last picture
    this.resting = null;  // of all pictures while the user looks relaxed
  }

  // Replace the values of the detector by those the points tell. Where the eyes look stays as it is.
  read(points, m, b) {
    const { inputs, outputs, hidden, first, second, direct, start, end } = net, x = this.last = new Float32Array(inputs.length + POINTS * 3);
    inputs.forEach((name, i) => { x[i] = b[name]; });
    unturned(points, m, x, inputs.length);
    this.resting?.push(x);
    if (!this.rest) this.watch(x);
    const rest = this.rest ?? this.mean ?? x, inner = start.slice(), out = end.slice();
    for (let i = 0, a = 0, c = 0; i < x.length; i++) {
      const d = x[i] - rest[i];
      for (let j = 0; j < hidden; j++) inner[j] += d * first[a++];
      for (let j = 0; j < out.length; j++) out[j] += d * direct[c++];
    }
    for (let i = 0, c = 0; i < hidden; i++) {
      const v = Math.tanh(inner[i]);
      for (let j = 0; j < out.length; j++) out[j] += v * second[c++];
    }
    outputs.forEach((name, j) => { b[name] = +Math.min(Math.max(out[j], 0), 1).toFixed(4); });
  }

  // Keep the calmest pictures, as the detector itself sees them
  watch(x) {
    if (this.seen++ % GAP !== 3) return;  // the first looks at a face are not exact
    const sum = net.inputs.reduce((all, name, i) => name.startsWith("eyeLook") ? all : all + x[i], 0);
    if (this.calm.length === CALM && sum >= this.calm[CALM - 1].sum) return;
    this.calm = [...this.calm.slice(0, CALM - 1), { sum, x }].sort((a, c) => a.sum - c.sum);
    this.mean = average(this.calm.map(c => c.x));
  }

  // The user looks relaxed now. Half a second, longer on a slow device. Of a picture that stands still there is only the last look.
  async settle() {
    const seen = this.resting = [];
    for (let i = 0; i < 30 && (i < 5 || seen.length && seen.length < 5); i++) await new Promise(r => setTimeout(r, 100));
    this.resting = null;
    if (seen.length) this.rest = seen[0].map((_, i) => seen.map(x => x[i]).sort((a, b) => a - b)[seen.length >> 1]);  // a blink does not count
    else this.rest = this.last;
  }
}

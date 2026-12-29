// SPDX-License-Identifier: GPL-3.0-or-later
// The detector misses cheeks, nose, jaw and tongue, and most of the brows and lips. It learns them from the user, who shows
// every expression once. A ridge regression on the mesh, the detector's own values and the shading of the skin tells them apart.
const both = (...names) => names.flatMap(n => [n + "Left", n + "Right"]);
// side: the user may take left for right. These points of the mesh show which way it went (1 is the user's left).
export const LESSONS = Object.fromEntries([
  ["relax", "Relax your face and blink", [], { seconds: 2.5 }],
  ["talk", "Talk and turn your head a little", [], { seconds: 6 }],
  ["smile", "Smile", []],
  ["open", "Open your mouth", []],
  ["pucker", "Kiss", []],
  ["funnel", "Say \"sh\", lips forward", ["mouthFunnel"]],
  ["browsUp", "Brows up", ["browInnerUp", ...both("browOuterUp")]],
  ["browsDown", "Brows down, angry", both("browDown")],
  ["eyesWide", "Eyes wide open", both("eyeWide")],
  ["squint", "Squint your eyes", both("eyeSquint", "cheekSquint")],
  ["lookUp", "Look up, head still", both("eyeLookUp")],
  ["lookDown", "Look down, head still", both("eyeLookDown")],
  ["lookLeft", "Look left, head still", ["eyeLookOutLeft", "eyeLookInRight"], { side: 1, points: [468, 473], other: "lookRight" }],
  ["lookRight", "Look right, head still", ["eyeLookInLeft", "eyeLookOutRight"], { side: -1, points: [468, 473], other: "lookLeft" }],
  ["sneer", "Wrinkle your nose", both("noseSneer")],
  ["puff", "Puff your cheeks", ["cheekPuff"]],
  ["mouthLeft", "Mouth to the left", ["mouthLeft"], { side: 1, points: [13, 14], other: "mouthRight" }],
  ["mouthRight", "Mouth to the right", ["mouthRight"], { side: -1, points: [13, 14], other: "mouthLeft" }],
  ["jawLeft", "Jaw to the left", ["jawLeft"], { side: 1, points: [152], other: "jawRight" }],
  ["jawRight", "Jaw to the right", ["jawRight"], { side: -1, points: [152], other: "jawLeft" }],
  ["jawForward", "Jaw forward", ["jawForward"]],
  ["frown", "Mouth corners down", both("mouthFrown")],
  ["press", "Press your lips together", both("mouthPress")],
  ["roll", "Hide your lips", ["mouthRollLower", "mouthRollUpper"]],
  ["stretch", "Pull the mouth wide, no smile", both("mouthStretch")],
  ["upper", "Show the upper teeth", both("mouthUpperUp")],
  ["lower", "Show the lower teeth", both("mouthLowerDown")],
  ["shrug", "Push the chin up", ["mouthShrugLower", "mouthShrugUpper"]],
  ["tongue", "Tongue out", ["tongueOut"]],
].map(([id, text, names, more], at) => [id, { id, text, names, at, seconds: 1.5, ...more }]));

const PATCH = 128, MESH = 468, MOUTH = 21, PARTS = 3;  // picture of the face in pixels, points of the mesh without the irises
const KEEP = { relax: 15, talk: 45 };  // examples per lesson, 12 for the others
const TALKED = /^(mouth|browInner|browOuter|eyeSquint|cheekSquint)/;  // may also happen in the lesson "talk"
const sideOf = name => /^(mouth|jaw)(Left|Right)$/.test(name) ? 0 : name.endsWith("Left") ? 1 : name.endsWith("Right") ? -1 : 0;
const average = list => list.reduce((a, b) => a + b, 0) / list.length;
const at = (list, part) => [...list].sort((a, b) => a - b)[Math.floor(list.length * part)];
const STORE = "/face-live-lessons";

// The mesh without the turn of the head: right, up and forward from the middle between the eyes, 1 is as far as from eye to eye.
export function unturned(points, m, out, n) {
  const [A, B] = [points[33], points[263]], half = [0, 1, 2].map(k => (A[k] + B[k]) / 2), wide = Math.hypot(...A.map((v, k) => v - B[k]));
  const axes = [0, 4, 8].map(k => { const long = Math.hypot(m[k], m[k + 1], m[k + 2]) * wide; return [m[k] / long, -m[k + 1] / long, -m[k + 2] / long]; });
  for (const p of points) for (const a of axes) out[n++] = (p[0] - half[0]) * a[0] + (p[1] - half[1]) * a[1] + (p[2] - half[2]) * a[2];
  return n;
}

// Cholesky factor of K + lift on its diagonal, then the solution for every target
export function solve(K, pick, targets) {
  const n = pick.length, L = pick.map(i => Float64Array.from(pick, j => K[i][j]));
  const lift = .02 * average(L.map((row, i) => row[i]));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let sum = L[i][j] + (i === j ? lift : 0);
    for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(sum) : sum / L[j][j];
  }
  return targets.map(target => {
    const a = Float64Array.from(pick, target);
    for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) a[i] -= L[i][k] * a[k]; a[i] /= L[i][i]; }
    for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) a[i] -= L[k][i] * a[k]; a[i] /= L[i][i]; }
    return a;
  });
}

export class Learner {
  constructor() {
    this.pen = Object.assign(document.createElement("canvas"), { width: PATCH, height: PATCH }).getContext("2d", { willReadFrequently: true });
    this.clear();
  }

  clear() {
    this.examples = {};   // {lesson: [numbers of one picture]}
    this.unclear = [];    // lessons that hardly looked different from the others
    this.model = null;    // {mean, spread, outputs: [{name, weights, bias, low, high, rest}]}
    this.offset = {};     // of every output, for the light of today
    this.resting = null;  // outputs of the last pictures while the user looks relaxed
  }

  // One picture in numbers: detector values, the mesh without the turn of the head, the shading of the skin, the mouth.
  describe(video, points, m, b) {
    const names = this.names ??= Object.keys(b).filter(n => n !== "_neutral");
    const x = new Float32Array(names.length + (MESH + 10) * 3 + (MESH + MOUTH) * PARTS);
    let n = 0;
    for (const name of names) x[n++] = b[name];
    n = unturned(points, m, x, n);

    const [A, B] = [points[33], points[263]], half = [0, 1].map(k => (A[k] + B[k]) / 2);
    const eyes = Math.hypot(B[0] - A[0], B[1] - A[1]), k = 54 / eyes, cos = k * (B[0] - A[0]) / eyes, sin = -k * (B[1] - A[1]) / eyes;
    const place = [cos, sin, -sin, cos, PATCH / 2 - cos * half[0] + sin * half[1], 44 - sin * half[0] - cos * half[1]];
    this.pen.setTransform(1, 0, 0, 1, 0, 0);
    this.pen.clearRect(0, 0, PATCH, PATCH);
    this.pen.setTransform(...place);
    this.pen.drawImage(video, 0, 0);
    const pixels = this.pen.getImageData(0, 0, PATCH, PATCH).data;
    const color = (px, py) => {  // average of 3 x 3 pixels
      const c = Math.min(Math.max(Math.round(px), 1), PATCH - 2), r = Math.min(Math.max(Math.round(py), 1), PATCH - 2), sum = [8, 8, 8];
      for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++) for (let q = 0; q < 3; q++) sum[q] += pixels[((r + j) * PATCH + c + i) * 4 + q] / 9;
      return sum;
    };
    const spot = i => [place[0] * points[i][0] + place[2] * points[i][1] + place[4], place[1] * points[i][0] + place[3] * points[i][1] + place[5]];
    const cheeks = [205, 425, 50, 280].map(i => color(...spot(i))), skin = [0, 1, 2].map(q => average(cheeks.map(c => c[q])));
    const add = (px, py) => {
      const [r, g, v] = color(px, py).map((value, q) => Math.log(value / skin[q]));
      x[n++] = (r + g + v) / 3; x[n++] = r - g; x[n++] = v - g;
    };
    for (let i = 0; i < MESH; i++) add(...spot(i));
    const [left, right, top, bottom] = [78, 308, 13, 17].map(spot);
    for (let row = 0; row < 7; row++) for (const side of [-.22, 0, .22])
      add(top[0] + (bottom[0] - top[0]) * row / 5 + (right[0] - left[0]) * side, top[1] + (bottom[1] - top[1]) * row / 5 + (right[1] - left[1]) * side);
    return x;
  }

  // Take in what was seen during a lesson. Returns false when no face was.
  keep(id, seen, most = KEEP[id] ?? 12) {
    if (!seen.length) return false;
    const { side, points, other } = LESSONS[id], first = this.names.length;
    if (side && this.examples.relax) {
      const across = list => average(list.map(x => average(points.map(p => x[first + p * 3]))));
      if ((across(seen) - across(this.examples.relax)) * side < 0) id = other;
    }
    this.examples[id] = seen.length <= most ? seen : Array.from({ length: most }, (_, i) => seen[Math.floor((i + .5) * seen.length / most)]);
    return true;
  }

  learn() {
    this.model = null; this.unclear = []; this.offset = {};
    const all = Object.entries(this.examples).flatMap(([id, list]) => list.map((x, i) => ({ id, x, part: Math.floor(i / list.length * 3) })));
    const names = Object.keys(this.examples).flatMap(id => LESSONS[id].names);
    if (!this.examples.relax || !names.length) return;
    const size = all[0].x.length, first = this.names.length, shades = first + (MESH + 10) * 3, mouth = shades + MESH * PARTS;
    const mean = new Float64Array(size), spread = new Float64Array(size), weight = new Float64Array(size), half = new Int8Array(size);
    for (const { x } of all) for (let d = 0; d < size; d++) mean[d] += x[d] / all.length;
    for (const { x } of all) for (let d = 0; d < size; d++) spread[d] += (x[d] - mean[d]) ** 2 / all.length;
    const across = d => { const v = mean[first + d * 3]; return Math.abs(v) < .08 ? 0 : Math.sign(v); };  // half of the face
    for (let d = 0; d < size; d++) {  // the floor under the spread keeps noise small, every kind of number weighs the same
      const kind = d < first ? 0 : d < shades ? 1 : d < mouth ? 2 : 3, gray = (d - shades) % PARTS === 0;
      spread[d] = Math.sqrt(spread[d]) + [.05, .01, .04, .04][kind];
      weight[d] = [1 / first, 1 / (shades - first), gray ? 1 / MESH : .25 / MESH, gray ? 1 / MOUTH : .5 / MOUTH][kind];
      half[d] = [() => sideOf(this.names[d]), () => across(Math.floor((d - first) / 3)), () => across(Math.floor((d - shades) / PARTS)), () => 0][kind]();
    }
    const root = weight.map(Math.sqrt), scaled = all.map(({ x }) => Float32Array.from(x, (v, d) => (v - mean[d]) / spread[d] * root[d]));
    // How alike two pictures are: in the middle, on the left and on the right half of the face
    const alike = all.map(() => []);
    for (let i = 0; i < all.length; i++) for (let j = 0; j <= i; j++) {
      const a = scaled[i], c = scaled[j], sum = [0, 0, 0];
      for (let d = 0; d < size; d++) sum[half[d] + 1] += a[d] * c[d];
      alike[i][j] = alike[j][i] = sum;
    }
    const outputs = [];
    for (const side of [0, 1, -1]) for (const talked of [false, true]) {
      const list = names.filter(n => sideOf(n) === side && TALKED.test(n) === talked);
      if (!list.length) continue;
      const K = alike.map(row => row.map(([right, middle, left]) => 1 + middle + (side >= 0 ? left : 0) + (side <= 0 ? right : 0)));
      const pick = all.map((_, i) => i).filter(i => !talked || all[i].id !== "talk");
      const shows = (i, name) => LESSONS[all[i].id].names.includes(name), targets = list.map(name => i => +shows(i, name));
      // An honest test: learn from two thirds of every lesson, look at the rest
      const on = list.map(() => []), off = list.map(() => []);
      for (let part = 0; part < 3; part++) {
        const known = pick.filter(i => all[i].part !== part), rest = pick.filter(i => all[i].part === part);
        solve(K, known, targets).forEach((a, q) => {
          for (const i of rest) (shows(i, list[q]) ? on : off)[q].push(known.reduce((sum, j, k) => sum + a[k] * K[i][j], 0));
        });
      }
      solve(K, pick, targets).forEach((a, q) => {
        const low = Math.max(at(off[q], .9), 0), high = at(on[q], .5), name = list[q];
        if (!(high - low > .1)) this.unclear.push(Object.values(LESSONS).find(l => l.names.includes(name)).id);
        if (!(high - low > .04)) return;  // nothing learned, the detector's value stays
        const weights = new Float32Array(size);
        pick.forEach((i, k) => { for (let d = 0; d < size; d++) if (!side || !half[d] || half[d] === side) weights[d] += a[k] * scaled[i][d] * root[d] / spread[d]; });
        const bias = a.reduce((s, v) => s + v, 0) - weights.reduce((s, v, d) => s + v * mean[d], 0);
        outputs.push({ name, weights, bias, low, high });
      });
    }
    this.model = { outputs };
    for (const out of outputs) out.rest = average(this.examples.relax.map(x => this.raw(out, x)));
  }

  raw({ weights, bias }, x) {
    let sum = bias;
    for (let d = 0; d < x.length; d++) sum += weights[d] * x[d];
    return sum;
  }

  // Replace the values of the detector by the learned ones.
  apply(x, b) {
    const raw = {};
    for (const out of this.model.outputs) {
      raw[out.name] = this.raw(out, x);
      const value = (raw[out.name] - (this.offset[out.name] ?? 0) - out.low) / (out.high - out.low);
      b[out.name] = +Math.min(Math.max(value, 0), 1).toFixed(4);
    }
    this.resting?.push(raw);
  }

  // The user looks relaxed now: fit what was learned to the light of today.
  async settle() {
    if (!this.model) return;
    this.resting = [];
    await new Promise(r => setTimeout(r, 500));
    const seen = this.resting;
    this.resting = null;
    if (seen.length) for (const { name, rest } of this.model.outputs) this.offset[name] = average(seen.map(raw => raw[name])) - rest;
  }

  async save() {
    const cache = await caches.open("face-live-1"), ids = Object.keys(this.examples);
    if (!ids.length) return cache.delete(STORE);
    const head = JSON.stringify({ names: this.names, lessons: ids.map(id => [id, this.examples[id].length]) });
    await cache.put(STORE, new Response(new Blob([head + "\n", ...ids.flatMap(id => this.examples[id])])));
  }

  async load() {
    const found = await (await caches.open("face-live-1")).match(STORE);
    if (!found) return;
    const data = await found.arrayBuffer(), end = new Uint8Array(data).indexOf(10);
    const { names, lessons } = JSON.parse(new TextDecoder().decode(data.slice(0, end))), size = names.length + (MESH + 10) * 3 + (MESH + MOUTH) * PARTS;
    const numbers = new Float32Array(data.slice(end + 1));
    if (numbers.length !== size * lessons.reduce((sum, [id, count]) => sum + (id in LESSONS ? count : NaN), 0)) return;  // of another version
    this.names = names;
    let from = 0;
    for (const [id, count] of lessons) this.examples[id] = Array.from({ length: count }, () => numbers.slice(from, from += size));
    this.learn();
  }
}

// --- the sheet with all lessons, for the page and the app -------------------------------------------------------------------

const STYLE = `
.lessons { display: grid; gap: 10px; grid-template-rows: auto auto minmax(0, 1fr) auto; }
.lessons p { margin: 0; opacity: .75; font-size: 14px; }
.lessons .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 8px; overflow-y: auto; grid-auto-rows: max-content; }
.lessons .cards button { display: block; padding: 6px; text-align: center; font-size: 12px; line-height: 1.25; min-height: 0; position: relative; flex: none; }
.lessons .cards button.known::after, .lessons .cards button.vague::after { position: absolute; right: 8px; top: 8px; width: 20px; height: 20px; border-radius: 50%; line-height: 20px; font-weight: 700; color: #000; content: "\\2713"; background: #3dd68c; }
.lessons .cards button.vague::after { content: "!"; background: #ffb300; }
.lessons i { display: block; aspect-ratio: 1; border-radius: 8px; margin-bottom: 4px; background: url(lessons.webp) 0 0 / 600% 500%; }
.lessons .now { display: grid; grid-template-columns: 96px 1fr; gap: 4px 14px; align-items: center; }
.lessons .now i { grid-row: span 2; margin: 0; }
.lessons .now b { font-size: 22px; line-height: 1.2; }
.lessons .now u { display: block; height: 8px; border-radius: 4px; background: #fff3; overflow: hidden; }
.lessons .now u::before { content: ""; display: block; height: 100%; background: #3dd68c; width: 100%; transform: scaleX(var(--part, 0)); transform-origin: left; transition: transform var(--time, 0s) linear; }
.lessons .foot { display: flex; gap: 8px; } .lessons .foot button { flex: 1; }
.lessons [hidden] { display: none; }`;

// Fills an empty box. done() hides it again.
export function lessonSheet(box, tracker, done) {
  const make = (tag, parent, text = "", name = "") => { const e = document.createElement(tag); e.textContent = text; e.className = name; parent.append(e); return e; };
  make("style", document.head, STYLE);
  box.classList.add("lessons");
  const title = make("strong", box, "Teach your face"), hint = make("p", box), cards = make("div", box, "", "cards"), now = make("div", box, "", "now"), foot = make("div", box, "", "foot");
  const face = make("i", now), order = make("b", now), bar = make("u", now);
  const start = make("button", foot, "", "main"), forget = make("button", foot, "Start over"), close = make("button", foot, "Done");
  const look = (e, { at }) => { e.style.backgroundPosition = `${at % 6 * 20}% ${Math.floor(at / 6) * 25}%`; };
  const pause = seconds => new Promise(r => setTimeout(r, seconds * 1000));
  const fill = (part, seconds) => { bar.style.setProperty("--time", seconds + "s"); bar.style.setProperty("--part", part); };
  const buttons = Object.values(LESSONS).map(lesson => {
    const button = make("button", cards), text = lesson.text.split(",")[0];
    look(make("i", button), lesson);
    button.append(text);
    button.onclick = () => run([lesson.id]);
    return [lesson.id, button];
  });
  let running = false, stopped = false, sound;

  function show(message = "") {
    const { examples, unclear } = tracker.learner, file = tracker.video.paused;
    for (const [id, button] of buttons) {
      button.classList.toggle("vague", id in examples && unclear.includes(id));
      button.classList.toggle("known", id in examples && !unclear.includes(id));
    }
    now.hidden = !running;
    title.hidden = hint.hidden = cards.hidden = forget.hidden = close.hidden = running;
    start.hidden = file && !running;
    const left = Object.keys(LESSONS).filter(id => !(id in examples)).length;
    start.textContent = running ? "Stop" : !left ? "Do all again" : left < 29 ? `Do the other ${left}` : "Start (90 seconds)";
    hint.textContent = message || (file ? "Move to a picture with the expression, then press it here. Begin with the relaxed face. More pictures of the same expression make it better."
      : unclear.length ? "The ones marked ! looked too much like your other faces. Press them and do them stronger."
      : "Copy each picture as strongly as you can, in the light you record in. Press one to do only that. In other light, press Neutral again.");
  }

  function beep() {  // the eyes may be somewhere else
    const tone = new OscillatorNode(sound, { frequency: 880 }), quiet = new GainNode(sound, { gain: .08 });
    tone.connect(quiet).connect(sound.destination); tone.start(); tone.stop(sound.currentTime + .09);
  }

  async function run(ids) {
    const file = tracker.video.paused, { learner, body } = tracker;
    if (file && ids[0] !== "relax" && !learner.examples.relax) return show("Begin with a picture of the relaxed face.");
    if (!file) ids = [...["relax", "talk"].filter(id => !learner.examples[id] && !ids.includes(id)), ...ids];
    running = true; stopped = false; sound ??= new AudioContext();
    tracker.body = false; tracker.limbs = null;  // more pictures of the face
    show();
    let message = "";
    for (const id of ids) {
      const lesson = LESSONS[id];
      look(face, lesson); order.textContent = lesson.text; fill(0, 0);
      if (!file) await pause(id === "relax" ? 1.5 : 1.1);
      if (stopped) break;
      fill(1, lesson.seconds);
      if (!await tracker.teach(id, () => !stopped)) message = "Your face was not seen all the time. Do the lessons without a mark again.";
      if (!file) beep();
    }
    order.textContent = "Learning..."; fill(0, 0);
    await pause(.05);
    learner.learn();
    tracker.body = body; running = false;
    if (learner === tracker.mine) await learner.save().catch(() => {});
    show(message);
  }
  start.onclick = () => {
    if (running) { stopped = true; return; }
    const left = Object.keys(LESSONS).filter(id => !(id in tracker.learner.examples));
    run(left.length ? left : Object.keys(LESSONS));
  };
  forget.onclick = () => { tracker.learner.clear(); if (tracker.learner === tracker.mine) tracker.mine.save().catch(() => {}); show(); };
  close.onclick = done;
  show();
  return { show: () => running || show(), stop: () => { stopped = true; } };
}

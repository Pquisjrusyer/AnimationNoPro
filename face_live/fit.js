// SPDX-License-Identifier: GPL-3.0-or-later
// The detector expects a usual face and reads an unusual one wrong. So the user puts a form with the parts of a usual face on
// their own face, and the picture is bent until every part is where the detector expects it. What it finds is bent back.
import { solve } from "./lessons.js";

// The face the detector was made for (the canonical face of MediaPipe, Apache License 2.0): points of its mesh in cm.
const SHAPE = {
  263: [4.45, 2.66, 3.17], 386: [3.18, 2.96, 3.88], 362: [1.86, 2.59, 3.76], 374: [3.18, 2.29, 3.78],
  33: [-4.45, 2.66, 3.17], 159: [-3.18, 2.96, 3.88], 133: [-1.86, 2.59, 3.76], 145: [-3.18, 2.29, 3.78],
  336: [1.4, 5.01, 5.32], 334: [3.99, 5.11, 4.47], 300: [5.72, 4.25, 2.83],
  107: [-1.4, 5.01, 5.32], 105: [-3.99, 5.11, 4.47], 70: [-5.72, 4.25, 2.83],
  168: [0, 3.27, 5.24], 358: [1.79, -.98, 4.85], 2: [0, -2.09, 6.06], 129: [-1.79, -.98, 4.85],
  61: [-2.46, -4.34, 4.28], 0: [0, -3.41, 5.98], 291: [2.46, -4.34, 4.28], 17: [0, -5.37, 5.54],
  172: [-5.94, -6.22, -.63], 152: [0, -9.4, 4.26], 397: [5.94, -6.22, -.63],
  454: [7.66, .67, -2.44], 234: [-7.66, .67, -2.44], 10: [0, 8.26, 4.48],
};
const PARTS = [  // closed: the line around it ends where it began
  { name: "left eye", points: [263, 386, 362, 374], closed: true }, { name: "right eye", points: [33, 159, 133, 145], closed: true },
  { name: "left brow", points: [336, 334, 300] }, { name: "right brow", points: [107, 105, 70] },
  { name: "nose", points: [168, 358, 2, 129], closed: true }, { name: "mouth", points: [61, 0, 291, 17], closed: true },
  { name: "jaw", points: [172, 152, 397] }, { name: "left ear", points: [454] }, { name: "right ear", points: [234] },
  { name: "forehead", points: [10] },
];
const IDS = Object.keys(SHAPE).map(Number);
const other = i => IDS.find(j => SHAPE[j][0] === -SHAPE[i][0] && SHAPE[j][1] === SHAPE[i][1]);  // the same point on the other side
// The points on the other side that do not move by themselves already
export const twins = ids => ids.map(other).filter(i => !ids.includes(i));
const limit = v => +Math.min(Math.max(v, -FAR), FAR).toFixed(3);
const STORE = "faceLiveFit", PEOPLE = "faceLivePeople";  // the fit of the camera without a name, and those with one
const LENS = Math.tan(31.5 * Math.PI / 180);  // of the camera MediaPipe computes the head matrix for
const REACH = 2, FAR = 6;                     // cm: how wide a move spreads, and the longest one
const CELLS = 24;                             // the picture is bent on a grid

const near = (x, y) => { const a = Math.hypot(x, y) / REACH; return (1 + a) * Math.exp(-a); };
const depth = (x, y) => Math.max(5.2 - .12 * x * x - .01 * y * y, -3);  // of the usual face, roughly

// Move the twins as far as these points went from the moves they had before, seen in a mirror. So a crooked face stays crooked.
export function mirror(ids, before, moves) {
  for (const i of twins(ids)) {
    const from = other(i), [a, b] = before[from] ?? [0, 0], [x, y] = before[i] ?? [0, 0];
    moves[i] = [limit(x - moves[from][0] + a), limit(y + moves[from][1] - b)];
  }
}

const usable = moves => Object.values(moves).every(v => v.length === 2 && v.every(Number.isFinite));

// {list: Map of name -> moves, camera, video: who was chosen there last}
function people() {
  try {
    const { list, camera, video } = JSON.parse(localStorage[PEOPLE]);
    return { list: new Map(list.filter(([name, moves]) => typeof name === "string" && usable(moves))), camera, video };
  } catch { return { list: new Map(), camera: "", video: "" }; }  // nobody saved yet, or damaged
}
const remember = all => { localStorage[PEOPLE] = JSON.stringify({ ...all, list: [...all.list] }); };

export class Fit {
  // use: "camera" or "video". The camera shows the user, a video may show anyone.
  constructor(use = "camera") { Object.assign(this, { use, who: "", pose: null }); this.set({}); }

  // moves: {point: [right, up]} in cm of the usual face
  set(moves) {
    this.moves = moves;
    const ids = this.ids = IDS.filter(i => moves[i]);
    if (!ids.length) { this.pull = null; return; }
    const alike = IDS.map(i => IDS.map(j => near(SHAPE[i][0] - SHAPE[j][0], SHAPE[i][1] - SHAPE[j][1])));
    this.pull = solve(alike, IDS.map((_, i) => i), [0, 1].map(k => i => moves[IDS[i]]?.[k] ?? 0));
  }

  load() { this.choose(people()[this.use]); }

  // Take the fit of a person. Without a name: what the camera had before, nothing for a video.
  choose(who) {
    const all = people();
    this.who = all.list.has(who) ? who : "";
    let moves = all.list.get(who) ?? {};
    if (!this.who && this.use === "camera") try {
      const found = JSON.parse(localStorage[STORE] ?? "{}");
      if (usable(found)) moves = found;
    } catch { /* damaged: no fit */ }
    this.set(moves);
    if (all[this.use] !== this.who) remember({ ...all, [this.use]: this.who });
  }

  // Under a name, or for this camera when there is none
  save(who = "") {
    if (!who) { if (this.use === "camera") localStorage[STORE] = JSON.stringify(this.moves); return; }
    const all = people();
    all.list.set(who, this.moves);
    remember({ ...all, [this.use]: this.who = who });
  }

  // Differs from what is kept for this person
  get unsaved() {
    const kept = people().list.get(this.who);
    return !!kept && JSON.stringify(kept) !== JSON.stringify(this.moves);
  }

  forget() {
    const all = people();
    all.list.delete(this.who);
    remember(all);
    this.choose("");
  }

  // Where a place of the usual face is in the picture
  place([x, y, z], { m, middle, focal } = this.pose) {
    const [a, b, c] = [0, 1, 2].map(k => m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k]);
    return [middle[0] - focal * a / c, middle[1] + focal * b / c];
  }

  // The other way around, for a place with a known depth
  find([px, py], z, { m, middle, focal } = this.pose) {
    const u = (px - middle[0]) / focal, v = (middle[1] - py) / focal;
    const row = (k, w) => [0, 4, 8, 12].map(c => m[c + k] + w * m[c + 2]), [a, b, c, d] = row(0, u), [e, f, g, h] = row(1, v);
    const size = a * f - b * e, p = -(c * z + d), q = -(g * z + h);
    return [(p * f - b * q) / size, (a * q - p * e) / size];
  }

  // Bent picture -> real picture
  back(spot) {
    let z = 5, x, y;
    for (let i = 0; i < 3; i++) { [x, y] = this.find(spot, z); z = depth(x, y); }
    let dx = 0, dy = 0;
    IDS.forEach((id, i) => {
      const w = near(x - SHAPE[id][0], y - SHAPE[id][1]);
      dx += w * this.pull[0][i]; dy += w * this.pull[1][i];
    });
    const turned = Math.min(Math.max((Math.abs(this.pose.m[10]) - .35) / .25, 0), 1);  // nothing sure from the side
    return this.place([x + dx * turned, y + dy * turned, z]);
  }

  // The picture for the detector. area: the part of the video it shows
  bend(patch, area) {
    if (!this.pull || !this.pose) return patch;
    const spots = new Float32Array((CELLS + 1) ** 2 * 4);
    let n = 0;
    for (let j = 0; j <= CELLS; j++) for (let i = 0; i <= CELLS; i++) {
      const [u, v] = [i / CELLS, j / CELLS], [x, y] = this.back([area.x + u * area.w, area.y + v * area.h]);
      spots.set([u * 2 - 1, 1 - v * 2, (x - area.x) / area.w, (y - area.y) / area.h], n); n += 4;
    }
    return drawBent(patch, spots) ?? patch;
  }

  // Remember where the head is. Returns whether the picture was bent for a head in another place, so it needs another look.
  follow(m, area) {
    const before = this.pose, pose = { m, middle: [area.x + area.w / 2, area.y + area.h / 2], focal: area.h / 2 / LENS };
    this.pose = pose;
    if (!this.pull) return false;
    if (!before) return true;
    const spot = p => [SHAPE[234], SHAPE[454], SHAPE[152]].map(at => this.place(at, p)), [was, is] = [spot(before), spot(pose)];
    const wide = Math.hypot(is[0][0] - is[1][0], is[0][1] - is[1][1]);
    return is.some((at, i) => Math.hypot(at[0] - was[i][0], at[1] - was[i][1]) > .1 * wide);
  }

  // Moves that put the points of the form on these places of the picture
  toward(places) {
    const limit = v => Math.min(Math.max(v, -FAR), FAR);
    this.set(Object.fromEntries(IDS.map(i => {
      const [x, y] = this.find(places[i], SHAPE[i][2]);
      return [i, [limit(x - SHAPE[i][0]), limit(y - SHAPE[i][1])].map(v => +v.toFixed(3))];
    })));
  }

  form() {
    return Object.fromEntries(IDS.map(i => {
      const [x, y, z] = SHAPE[i], [dx, dy] = this.moves[i] ?? [0, 0];
      return [i, this.place([x + dx, y + dy, z])];
    }));
  }
}

let gl = null;
// The WebGL context that bends pictures, or null where there is none
function bender() {
  if (gl && !gl.isContextLost()) return gl;
  gl = document.createElement("canvas").getContext("webgl");
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [kind, text] of [
    [gl.VERTEX_SHADER, "attribute vec4 spot; varying vec2 at; void main() { at = spot.zw; gl_Position = vec4(spot.xy, 0., 1.); }"],
    [gl.FRAGMENT_SHADER, "precision highp float; uniform sampler2D picture; varying vec2 at; void main() { gl_FragColor = texture2D(picture, at); }"],
  ]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, text); gl.compileShader(shader); gl.attachShader(program, shader);
  }
  gl.linkProgram(program); gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  const corners = [];
  for (let j = 0; j < CELLS; j++) for (let i = 0; i < CELLS; i++) {
    const a = j * (CELLS + 1) + i, c = a + CELLS + 1;
    corners.push(a, c, a + 1, a + 1, c, c + 1);
  }
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(corners), gl.STATIC_DRAW);
  const spot = gl.getAttribLocation(program, "spot");
  gl.enableVertexAttribArray(spot); gl.vertexAttribPointer(spot, 4, gl.FLOAT, false, 0, 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  for (const [what, how] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, what, how);
  return gl;
}

function drawBent(patch, spots) {
  if (!bender()) return null;
  const { canvas } = gl;
  if (canvas.width !== patch.width || canvas.height !== patch.height) { canvas.width = patch.width; canvas.height = patch.height; }
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, patch);
  gl.bufferData(gl.ARRAY_BUFFER, spots, gl.DYNAMIC_DRAW);
  gl.drawElements(gl.TRIANGLES, CELLS * CELLS * 6, gl.UNSIGNED_SHORT, 0);
  return canvas;
}

// --- the sheet to put the form on the face, for the page and the app ---------------------------------------------------------

const STYLE = `
.fit { display: grid; gap: 10px; grid-template-rows: auto auto minmax(0, 1fr) auto; }
.fit .who { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.fit .who strong { flex: 1 1 200px; } .fit .who button { flex: none; padding: 0 14px; }
.fit .who select, .fit .who input { flex: 1 1 110px; min-width: 0; min-height: 44px; padding: 0 10px; border: 0; border-radius: 10px; background: #3a404b; color: #fff; font: inherit; user-select: text; }
.fit p { margin: 0; opacity: .75; font-size: 14px; min-height: 60px; }
.fit canvas { position: static; display: block; width: 100%; height: 100%; min-height: 0; border-radius: 10px; background: #000; touch-action: none; cursor: move; }
.fit .foot { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; }
.fit .foot [aria-pressed=true] { outline: 2px solid #ffb300; }`;

// Fills an empty box, which show() opens and stop() closes. closed(text) is called afterwards.
export function fitSheet(box, tracker, closed) {
  const make = (tag, parent, text = "", name = "") => { const e = document.createElement(tag); e.textContent = text; e.className = name; parent.append(e); return e; };
  make("style", document.head, STYLE);
  box.classList.add("fit"); box.hidden = true;
  const top = make("div", box, "", "who");
  make("strong", top, "Fit the tracking to the face");
  const list = make("select", top), name = make("input", top), save = make("button", top, "Save"), remove = make("button", top);
  list.setAttribute("aria-label", "Person"); name.setAttribute("aria-label", "Name of the new person");
  name.placeholder = "Name"; name.maxLength = 40;
  const hint = make("p", box), canvas = make("canvas", box), foot = make("div", box, "", "foot"), pen = canvas.getContext("2d");
  const auto = make("button", foot, "Automatic", "main"), dots = make("button", foot, "Move single dots"), both = make("button", foot, "Both sides");
  const again = make("button", foot, "New picture"), clear = make("button", foot, "Start over"), close = make("button", foot, "Done");
  hint.setAttribute("role", "status");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "Your face with the form. Enter goes to the next part, the arrow keys move it.");
  let still = null, back = null, area = null, looks = 0, chosen = null, grip = null, changed = false;
  const HELP = "The blue points are what is tracked. Press Automatic, then drag every orange part that is still off to its place on the face.";

  // --- people. The values in the list: "" nobody, "+" a new one, "=" and a name.
  function showPeople(adding = false) {
    const { who, use } = tracker.fit;
    list.replaceChildren(...[["", use === "camera" ? "This device" : "Nobody"], ...[...people().list.keys()].sort().map(n => ["=" + n, n]), ["+", "Save for a new person..."]]
      .map(([value, text]) => new Option(text, value)));
    list.value = adding ? "+" : who && "=" + who;
    name.hidden = !adding; name.value = "";
    save.hidden = !adding && !who; save.classList.toggle("main", adding || tracker.fit.unsaved);
    remove.hidden = adding || !who; remove.textContent = "Delete";
    if (adding) name.focus();
  }
  function edited() { looks = 4; changed = true; save.classList.add("main"); }  // a name being typed stays
  list.onchange = () => {
    if (list.value === "+") return showPeople(true);
    tracker.fit.choose(list.value.slice(1));
    looks = 6; changed = true; chosen = null; showPeople();
    hint.textContent = tracker.fit.who ? `The fit of ${tracker.fit.who} is used now, also the next time.` : HELP;
  };
  save.onclick = () => {
    const { fit } = tracker, adding = !name.hidden, who = adding ? name.value.trim() : fit.who;
    if (!who) { hint.textContent = "Type a name first."; return name.focus(); }
    if (adding && people().list.has(who)) { hint.textContent = `${who} is already saved. Choose ${who} in the list to change that fit.`; return; }
    if (!fit.pull) { hint.textContent = "There is no fit yet. Press Automatic or drag a part first."; return; }
    fit.save(who); showPeople();
    hint.textContent = `Saved for ${who}. It is used again for the ${fit.use === "camera" ? "camera" : "next videos"} until you choose someone else.`;
  };
  name.onkeydown = e => { if (e.key === "Enter") save.onclick(); };
  remove.onclick = () => {
    if (remove.textContent === "Delete") { remove.textContent = "Really delete?"; return; }
    const { who } = tracker.fit;
    tracker.fit.forget(); looks = 6; changed = true; chosen = null; showPeople();
    hint.textContent = `The fit of ${who} is deleted.`;
  };

  // Work on one picture that does not move, in place of the video
  function take() {
    const { video } = back, { videoWidth, videoHeight } = video;
    if (!videoWidth) { hint.textContent = "Open the camera or a video first."; return; }
    still = Object.assign(document.createElement("canvas"), { width: videoWidth, height: videoHeight });
    still.getContext("2d").drawImage(video, 0, 0);
    tracker.video = Object.assign(still, { videoWidth, videoHeight, paused: true });
    tracker.fit.pose = null; area = null; chosen = null;
    for (let i = 0; i < 80 && !tracker.detect(33)?.m; i++);  // sweep the picture for the face
    const { fit } = tracker;
    if (!fit.pose) { hint.textContent = "No face found. Look into the camera, then press New picture."; return; }
    const places = Object.values(fit.form()), xs = places.map(p => p[0]), ys = places.map(p => p[1]);
    const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    area = { x: (left + right) / 2, y: (top + bottom) / 2, w: (right - left) * 1.3, h: (bottom - top) * 1.15, pose: fit.pose, crop: tracker.crop };
    looks = 4;
    hint.textContent = !bender() ? "This device cannot bend pictures, so a fit has no effect here." : Math.abs(fit.pose.m[10]) < .94 ? "Look straight into the camera with a relaxed face, then press New picture." : HELP;
  }

  function look() {
    requestAnimationFrame(() => back && look());
    if (!area) return;
    const { clientWidth: w, clientHeight: h } = canvas, dense = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dense) || canvas.height !== Math.round(h * dense)) { canvas.width = Math.round(w * dense); canvas.height = Math.round(h * dense); }
    if (looks) {
      looks--;
      const seen = tracker.detect(33);
      if (seen?.m) Object.assign(area, { pose: tracker.fit.pose, crop: tracker.crop, points: tracker.points, lost: false });
      else { tracker.fit.pose = area.pose; tracker.crop = area.crop; area.lost = true; }
      if (area.lost && !looks) hint.textContent = "The face is not recognized like this. Move the last part back, or press Start over.";
    }
    const k = area.k = Math.min(w / area.w, h / area.h), spot = ([x, y]) => [(x - area.x) * k + w / 2, (y - area.y) * k + h / 2];
    pen.setTransform(dense, 0, 0, dense, 0, 0);
    pen.clearRect(0, 0, w, h);
    pen.drawImage(still, ...spot([0, 0]), still.width * k, still.height * k);
    pen.fillStyle = area.lost ? "#e5484d" : "#4fc3f7";
    for (const p of area.points ?? []) { const [x, y] = spot(p); pen.fillRect(x - 1, y - 1, 2, 2); }
    const form = tracker.fit.form(), moving = chosen ? [...held(), ...followers()] : [];
    for (const part of PARTS) {
      const on = part.points.some(i => moving.includes(i)), line = part.points.map(i => spot(form[i]));
      pen.strokeStyle = pen.fillStyle = on ? "#fff" : "#ffb300"; pen.lineWidth = on ? 3 : 2;
      pen.beginPath(); line.forEach(p => pen.lineTo(...p)); if (part.closed) pen.closePath(); pen.stroke();
      line.forEach(([x, y], i) => { pen.beginPath(); pen.arc(x, y, line.length === 1 ? 8 : chosen?.dot && moving.includes(part.points[i]) ? 7 : 4, 0, 7); pen.fill(); });
    }
  }

  const pressed = button => button.getAttribute("aria-pressed") === "true", single = () => pressed(dots);
  const held = () => chosen.dot ? [chosen.dot] : chosen.part.points, followers = () => pressed(both) ? twins(held()) : [];
  // Move what is chosen by pixels of the picture, counted from the moves it had
  function move(from, dx, dy) {
    const { fit } = tracker, moves = { ...fit.moves };
    for (const i of held()) {
      const [x, y, z] = SHAPE[i], [a, b] = from.moves[i] ?? [0, 0], [px, py] = fit.place([x + a, y + b, z], from.pose);
      const now = fit.find([px + dx, py + dy], z, from.pose);
      moves[i] = [limit(now[0] - x), limit(now[1] - y)];
    }
    if (pressed(both)) mirror(held(), from.moves, moves);
    fit.set(moves); edited();
  }
  const keep = () => { if (!tracker.fit.who) tracker.fit.save(); };  // the one of a person only changes with Save
  const start = () => ({ moves: tracker.fit.moves, pose: area.pose });
  const tell = () => { hint.textContent = `${chosen.part.name[0].toUpperCase()}${chosen.part.name.slice(1)}. ${single() ? "Only this dot moves" : "Moves as a whole"}${followers().length ? ", and the other side with it. To move one side alone, switch Both sides off." : "."}${single() ? "" : " For another form press Move single dots."}`; };

  canvas.onpointerdown = e => {
    if (!area) return;
    const form = tracker.fit.form(), x = (e.offsetX - canvas.clientWidth / 2) / area.k + area.x, y = (e.offsetY - canvas.clientHeight / 2) / area.k + area.y;
    const far = p => Math.hypot(p[0] - x, p[1] - y) * area.k;
    const near = PARTS.flatMap(part => part.points.map(dot => ({ part, dot, far: far(form[dot]) }))).sort((a, b) => a.far - b.far)[0];
    chosen = near.far < 60 ? { part: near.part, dot: single() ? near.dot : null } : null;
    if (!chosen) return;
    canvas.setPointerCapture(e.pointerId);
    grip = { ...start(), x: e.offsetX, y: e.offsetY }; tell();
  };
  canvas.onpointermove = e => { if (grip) move(grip, (e.offsetX - grip.x) / area.k, (e.offsetY - grip.y) / area.k); };
  canvas.onpointerup = canvas.onpointercancel = () => { if (grip) keep(); grip = null; };
  canvas.onkeydown = e => {
    const step = { ArrowLeft: [-2, 0], ArrowRight: [2, 0], ArrowUp: [0, -2], ArrowDown: [0, 2] }[e.key];
    if (!area || !step && e.key !== "Enter") return;
    e.preventDefault();
    if (step) { if (chosen) { move(start(), ...step.map(v => v / area.k)); keep(); } return; }
    const list = PARTS.flatMap(part => single() ? part.points.map(dot => ({ part, dot })) : [{ part, dot: null }]);
    chosen = list[(list.findIndex(c => c.part === chosen?.part && c.dot === chosen?.dot) + 1) % list.length]; tell();
  };
  dots.onclick = () => { dots.setAttribute("aria-pressed", !single()); chosen = null; hint.textContent = HELP; };
  dots.setAttribute("aria-pressed", false);
  both.onclick = () => { both.setAttribute("aria-pressed", !pressed(both)); if (chosen) tell(); };
  both.setAttribute("aria-pressed", true);
  auto.onclick = () => {
    if (!area) return;
    tracker.fit.set({});  // what the detector sees by itself; more rounds only copy its mistakes
    for (let i = 0; i < 6; i++) tracker.detect(33);
    if (!tracker.fit.pose) { tracker.fit.pose = area.pose; tracker.crop = area.crop; hint.textContent = "The face was not recognized. Drag the parts to their places."; return; }
    tracker.fit.toward(tracker.points);
    edited(); chosen = null; hint.textContent = "Fitted. Drag what is still off, or press Done."; keep();
  };
  clear.onclick = () => { tracker.fit.set({}); edited(); chosen = null; hint.textContent = HELP; keep(); };
  again.onclick = take;

  function stop() {
    if (!back) return;
    Object.assign(tracker, { video: back.video, body: back.body, crop: tracker.box, retries: 0, frozen: false });
    tracker.fit.pose = null;
    back = still = area = grip = null; box.hidden = true;
    const { who, unsaved } = tracker.fit;
    if (changed) tracker.reader.clear();  // the points are in other places now
    closed([changed && "Relax your face and press Neutral.", unsaved && `The new fit is not saved for ${who}. Open it again and press Save to keep it.`,
      changed && tracker.learner.model && "The face was taught before this fit. Teach it again."].filter(Boolean).join(" "));
  }
  close.onclick = stop;
  function show() {
    if (back) return;
    back = { video: tracker.video, body: tracker.body };
    Object.assign(tracker, { body: false, limbs: null, frozen: true });
    box.hidden = false; changed = false; showPeople();
    take(); look();
  }
  return { show, stop };
}

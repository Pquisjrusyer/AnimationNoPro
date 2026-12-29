// The form that is put on an unusual face. Run: node test_fit.mjs
import assert from "node:assert";
import { Fit, mirror, twins } from "./face_live/fit.js";

const [a, b] = [.25, -.15], [c, s, d, e] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)];  // a head turned and nodding, 50 cm away
const m = [c, s * e, -s * d, 0, 0, d, e, 0, s, -c * e, c * d, 0, 2, -1, -50, 1];
const fit = new Fit(), patch = {}, area = { x: 40, y: 10, w: 512, h: 512 }, far = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
fit.follow(m, area);
assert.equal(fit.bend(patch, area), patch, "without a fit the picture stays as it is");

const usual = fit.form(), spot = [1.5, -3, 4];
const [x, y] = fit.find(fit.place(spot), spot[2]);
assert(Math.hypot(x - spot[0], y - spot[1]) < 1e-6, "find undoes place");

const mouth = [61, 0, 291, 17], places = structuredClone(usual);
for (const i of mouth) { places[i][0] += 6; places[i][1] += 15; }  // a mouth that sits lower and to one side
fit.toward(places);
for (const i of mouth) assert(far(fit.back(usual[i]), places[i]) < 3, `point ${i} of the mouth: ${fit.back(usual[i])} is not ${places[i]}`);
for (const i of [33, 263, 105, 334, 10]) assert(far(fit.back(usual[i]), usual[i]) < 1.5, `point ${i} must stay`);
assert(far(fit.back([45, 15]), [45, 15]) < 1, "the background stays");

const still = m.slice(), moved = m.slice(); moved[12] += 6;
assert.equal(fit.follow(still, area), false);
assert.equal(fit.follow(moved, area), true, "the head is somewhere else: look again");

const store = globalThis.localStorage = {};
fit.save();
const copy = new Fit(); copy.load();
assert.deepEqual(copy.moves, fit.moves);
for (const bad of ["{", "[1]", '{"61":[1]}', '{"61":[null,1]}', "null"]) {
  store.faceLiveFit = bad;
  const other = new Fit(); other.load();
  assert.equal(other.pull, null, bad);
}

// Both sides: the other side goes the same way, seen in a mirror, and keeps what it had
const before = { 61: [.5, 1], 263: [5.5, 0] };
let moves = { ...before, 61: [-.5, 3], 0: [1, 1] };
mirror([61, 0], before, moves);
assert.deepEqual(moves, { ...before, 61: [-.5, 3], 0: [1, 1], 291: [1, 2] });  // 0 is in the middle: no twin
moves = { 33: [-2, 1] };
mirror([33], {}, moves);
assert.deepEqual(moves[263], [2, 1]);
mirror([33], { 263: [5.5, 0] }, moves);
assert.deepEqual(moves[263], [6, 1], "not farther than a move may be");
assert.deepEqual(twins([61, 0, 291, 17]), [], "the mouth as a whole has no other side");
assert.deepEqual([[454], [172], [336, 334, 300]].map(twins), [[234], [397], [107, 105, 70]]);

// Fits of people: kept by name, the camera and the videos remember who was chosen
for (const key of Object.keys(store)) delete store[key];
fit.save();                                          // the camera, without a name
const film = new Fit("video"); film.load();
assert.equal(film.pull, null, "a video begins without a fit");
film.set({ 61: [1, 2] }); film.save();
assert.deepEqual(JSON.parse(store.faceLiveFit), fit.moves, "a fit of a video without a name is not kept");
film.save("Ann"); film.set({ 61: [3, 4] }); film.save("__proto__");
const next = new Fit("video"); next.load();
assert.equal(next.who, "__proto__"); assert.deepEqual(next.moves, { 61: [3, 4] });
next.choose("Ann"); assert(!next.unsaved);
next.set({ 61: [9, 9] }); assert(next.unsaved);      // changed, not saved
const later = new Fit("video"); later.load();
assert.equal(later.who, "Ann"); assert.deepEqual(later.moves, { 61: [1, 2] });
const lens = new Fit(); lens.load();
assert.equal(lens.who, ""); assert.deepEqual(lens.moves, fit.moves, "the camera has its own choice");
lens.choose("Ann"); lens.choose("");
assert.deepEqual(lens.moves, fit.moves, "the fit without a name comes back");
later.forget();
assert.equal(later.pull, null); next.load(); assert.equal(next.who, ""); lens.choose("Ann"); assert.equal(lens.who, "");
for (const bad of ["{", "null", '{"list":[["Ben",{"61":[1]}]],"video":"Ben"}', '{"list":3}']) {
  store.faceLivePeople = bad;
  const other = new Fit("video"); other.load();
  assert(other.pull === null && !other.who, bad);
}
console.log("FIT_OK");

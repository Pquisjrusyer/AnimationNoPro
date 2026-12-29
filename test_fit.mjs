// The form that is put on an unusual face. Run: node test_fit.mjs
import assert from "node:assert";
import { Fit } from "./face_live/fit.js";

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
console.log("FIT_OK");

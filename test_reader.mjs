// The expressions read from the points of the face. Run: node test_reader.mjs
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { Reader } from "./face_live/reader.js";

const file = readFileSync("face_live/reader.bin"), { outputs, inputs } = JSON.parse(file.subarray(0, file.indexOf(10)));
Reader.use(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
const people = JSON.parse(readFileSync("samples/reader/example.json", "utf-8"));  // what the detector saw of one person

// The same numbers as a picture: points in pixels, seen by a camera to which the head is turned
function see(reader, numbers, yaw = 0) {
  const [c, s] = [Math.cos(yaw), Math.sin(yaw)], b = Object.fromEntries(inputs.map((name, i) => [name, numbers[i]]));
  const points = Array.from({ length: 478 }, (_, i) => {
    const [x, y, z] = numbers.slice(inputs.length + i * 3, inputs.length + i * 3 + 3);
    return [300 + 200 * (c * x + s * z), 250 - 200 * y, -200 * (c * z - s * x)];
  });
  reader.read(points, [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, -50, 1], b);
  return b;
}
const strongest = b => outputs.reduce((a, n) => b[n] > b[a] ? n : a);

const reader = new Reader();
assert.equal(new Set([...outputs, ...inputs]).size, inputs.length + outputs.filter(n => !inputs.includes(n)).length);
see(reader, people.relaxed);
await reader.settle();  // the picture stands still, so the last look counts
assert(outputs.every(n => see(reader, people.relaxed)[n] < .1), "a relaxed face shows nothing");
for (const name of ["mouthSmileLeft", "jawOpen", "browDownLeft"]) {
  const b = see(reader, people[name]), turned = see(reader, people[name], .4);
  assert(b[name] > .4 && [name, name.replace("Left", "Right")].includes(strongest(b)), `${name}: ${strongest(b)} ${b[strongest(b)]}, ${b[name]}`);
  for (const n of outputs) assert(Math.abs(b[n] - turned[n]) < .02, `${n} changes when the head turns`);
  assert.equal(b.eyeLookUpLeft, people[name][inputs.indexOf("eyeLookUpLeft")], "the eyes look where the detector says");
}

// Without Neutral the calmest picture is taken for the relaxed face
const alone = new Reader();
for (let i = 0; i < 90; i++) see(alone, people[i < 30 ? "mouthSmileLeft" : "relaxed"]);
assert(outputs.every(n => see(alone, people.relaxed)[n] < .25), "found the relaxed face by itself");
assert(see(alone, people.mouthSmileLeft).mouthSmileLeft > .5);
alone.clear();
assert.equal(alone.calm.length, 0);
console.log("READER_OK", outputs.length, "expressions");

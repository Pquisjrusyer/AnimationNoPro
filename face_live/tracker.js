// SPDX-License-Identifier: GPL-3.0-or-later
// Face tracking shared by the capture page (computer) and the Android app.
import { LESSONS, Learner } from "./lessons.js";
import { Fit } from "./fit.js";
import { Reader } from "./reader.js";

const LIB = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const BODY = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const HANDS = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const HASHES = {
  "vision_bundle.mjs": "e77f281f9619150d937023c355bae170e9120e3b9e43f1e23a2a7bee07197669",
  "vision_wasm_internal.js": "9440cf0cc0cea21800e31581ec32aeedcc5fbf9df4509796bbc7d3f99e52ab9c",
  "vision_wasm_internal.wasm": "f82a8e6c05e08a44cc9f9e7ec5f845935bcbb1b1500ebe8c2f4812fb4e2917dc",
  "vision_wasm_nosimd_internal.js": "abe9b6fbeaf86fcb53a5edce3926c82ccb0619e18fed4d9d9ce561ee7f55e054",
  "vision_wasm_nosimd_internal.wasm": "38b61feab2fd7934e05cbe9f68baa308978a5e3b7f85c1913bb8ae89b8ef8b97",
  "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
  "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
  "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
  "jsQR.js": "bc40c8a15196236b2314db0856f72ca0b49980cd5413b8c852a7349f5fee0859",
};

// Downloaded once, checked, then kept: later sessions work without internet.
export async function stored(url, say) {
  const cache = await caches.open("face-live-1");
  let found = await cache.match(url);
  if (!found) {
    say("Downloading, only the first time...");
    const response = await fetch(url);
    if (!response.ok) throw new Error("A needed file could not be downloaded. Check the internet connection.");
    const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", await response.clone().arrayBuffer()))]
      .map(b => b.toString(16).padStart(2, "0")).join("");
    if (hash !== HASHES[url.split("/").pop()]) throw new Error("A downloaded file is damaged. Try again.");
    await cache.put(url, response.clone());
    found = response;
  }
  return URL.createObjectURL(await found.blob());
}

// Focal length of the camera, as a part of the longer side of the picture. shortcut: a usual phone or webcam, another lens
// only makes steps towards the camera too long or too short.
const LENS = .8;
// Drawn over the picture: pairs of points, counted from the left shoulder. Arms, then hips and legs.
const BONES = [[0, 1], [0, 2], [2, 4], [1, 3], [3, 5], [12, 13], ...[12, 13].flatMap(i => [[i, i + 2], [i + 2, i + 4], [i + 4, i + 8]])];

export class Tracker {
  // inset: draw an enlarged face in the corner, for wide pictures with a small face
  constructor(video, view, { inset = true, mesh = true } = {}) {
    Object.assign(this, { video, view, inset, mesh, pen: view.getContext("2d"), box: null, clock: 0, search: 0 });
    this.patch = document.createElement("canvas");
    this.patchPen = this.patch.getContext("2d");
    this.mine = new Learner();  // the face of the user, remembered
    this.learner = this.mine;
    this.myFit = new Fit();     // the same for the form of the face
    this.myFit.load();
    this.fit = this.myFit;
    this.reader = new Reader();
    this.detailed = true;   // read the expressions from the points, not only the detector's own values
    this.lesson = null;     // name of the one the user shows now
    this.body = false;      // also look for shoulders, arms, hands and legs
    this.limbs = null;      // where arms and legs were last seen, to draw them and to tell the hands apart
    this.fingers = [];      // the same for the hands
    this.reset();
  }

  reset() {
    this.box = null;     // region the user drew, in video pixels: {x, y, size} around its center
    this.crop = null;    // region searched now; follows the face
    this.drag = null;    // region being drawn
    this.search = 0;     // position in the sweep over the picture while no face is followed
    this.retries = 0;    // looks left at the followed region before the face counts as lost
  }

  setBox(box) {
    this.box = this.crop = box;
    this.retries = 0;
  }

  async load(say) {
    if (this.landmarker) return;
    await this.mine.load().catch(() => {});
    await Reader.load();
    say("Loading the face detector...");
    const { FaceLandmarker, PoseLandmarker, HandLandmarker, FilesetResolver } = await import(await stored(LIB + "vision_bundle.mjs", say));
    const files = await FilesetResolver.forVisionTasks(LIB + "wasm");  // picks the build this device can run
    const engine = { wasmLoaderPath: await stored(files.wasmLoaderPath, say), wasmBinaryPath: await stored(files.wasmBinaryPath, say) };
    const create = delegate => FaceLandmarker.createFromOptions(engine, {
      baseOptions: { modelAssetPath: model, delegate },
      runningMode: "VIDEO", numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    });
    const model = await stored(MODEL, say);
    this.landmarker = await create("GPU").catch(() => create("CPU"));  // slower, for devices without a usable GPU
    this.makeBody = async (say, delegate = "GPU") => PoseLandmarker.createFromOptions(engine, {
      baseOptions: { modelAssetPath: await stored(BODY, say), delegate }, runningMode: "VIDEO", numPoses: 1,
    });
    this.makeHands = async (say, delegate = "GPU") => HandLandmarker.createFromOptions(engine, {
      baseOptions: { modelAssetPath: await stored(HANDS, say), delegate }, runningMode: "VIDEO", numHands: 2,
    });
  }

  // Arms and hands cost time, so they are only looked for when wanted.
  async setBody(on, say) {
    if (on && !this.handler) {
      say("Loading the body detector...");
      this.poser ??= await this.makeBody(say).catch(() => this.makeBody(say, "CPU"));
      this.handler = await this.makeHands(say).catch(() => this.makeHands(say, "CPU"));
    }
    this.body = on;
    this.limbs = null;
    this.fingers = [];
  }

  // p: points 11 to 24, shoulders, elbows, wrists, fingers and hips, in meters around the hips, each with how sure the
  // detector is. l: points 25 to 32, knees, ankles, heels and toes, missing when they are not in the picture. They are apart
  // because add-ons before 0.10 only accept 14 points.
  // r: where the hips are, in meters from the camera, then where both ankles are in the picture, right and down for each meter
  // away from the camera.
  pose() {
    const { video } = this, found = this.poser.detectForVideo(video, this.clock);
    const flat = found.landmarks[0], round = found.worldLandmarks[0];
    this.limbs = flat?.slice(11) ?? null;
    if (!flat) return {};
    // Legs outside of the picture are a guess. A leg that hides the other one is not.
    const legs = flat.slice(23, 29).every(p => p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1);
    const part = (from, to) => round.slice(from, to).flatMap(p => [p.x, p.y, p.z, p.visibility].map(v => +v.toFixed(3)));
    return { p: part(11, 25), ...(legs && { l: part(25, 33), r: this.place(flat, round)?.concat(this.ankles(flat)) }) };
  }

  ankles(flat) {
    const { videoWidth: W, videoHeight: H } = this.video, long = Math.max(W, H) * LENS;
    return [27, 28].flatMap(i => [(flat[i].x - .5) * W / long, (flat[i].y - .5) * H / long].map(v => +v.toFixed(4)));
  }

  // The move that makes the body in meters cover the body in the picture: u * (Z + z) = LENS * (X + x), the same for v and Y,
  // for every point, with the smallest error over all of them.
  place(flat, round) {
    const { videoWidth: W, videoHeight: H } = this.video, long = Math.max(W, H);
    const rows = [11, 12, 23, 24, 25, 26, 27, 28].filter(i => flat[i].visibility > .5).map(i => {
      const u = (flat[i].x - .5) * W / long, v = (flat[i].y - .5) * H / long, { x, y, z } = round[i];
      return [u, v, u * z - LENS * x, v * z - LENS * y];
    });
    if (rows.length < 4) return undefined;
    const mean = [0, 1, 2, 3].map(k => rows.reduce((sum, row) => sum + row[k], 0) / rows.length);
    let top = 0, bottom = 0;
    for (const row of rows) {
      const [u, v, a, b] = row.map((value, k) => value - mean[k]);
      top -= u * a + v * b; bottom += u * u + v * v;
    }
    const z = top / bottom;
    return [(mean[0] * z + mean[2]) / LENS, (mean[1] * z + mean[3]) / LENS, z].map(v => +v.toFixed(3));
  }

  // {side: 21 points of the hand in meters}. The detector mixes up left and right when it sees a hand from its edge, and
  // then palm and back as well. The wrists of the body know the side, and the depth is turned around to fit it.
  hands() {
    const { video, limbs } = this, found = this.handler.detectForVideo(video, this.clock), near = {}, out = {};
    this.fingers = [];
    const far = (a, b) => Math.hypot((a.x - b.x) * video.videoWidth, (a.y - b.y) * video.videoHeight);
    found.landmarks.forEach((points, i) => {
      for (const [side, elbow, wrist] of [["L", 2, 4], ["R", 3, 5]]) {
        if (!limbs || Math.min(limbs[elbow].visibility, limbs[wrist].visibility) < .5) continue;
        const gap = far(points[0], limbs[wrist]);
        if (gap < 2 * far(points[0], points[9]) + .05 * video.videoHeight) (near[side] ??= []).push([gap, i]);
      }
    });
    const pairs = Object.entries(near).flatMap(([side, list]) => list.map(([gap, i]) => [gap, i, side])).sort((a, b) => a[0] - b[0]);
    const used = new Set();
    for (const [, i, side] of pairs) {
      if (out[side] || used.has(i)) continue;
      used.add(i);
      this.fingers.push(found.landmarks[i]);
      const depth = found.handednesses[i][0].categoryName[0] === side ? 1 : -1;
      out[side] = found.worldLandmarks[i].flatMap(p => [p.x, p.y, depth * p.z].map(v => +v.toFixed(4)));
    }
    return used.size ? out : undefined;
  }

  // The camera shows the user. A video may show anyone, so it starts with nothing learned, and with the fit of a person only when one was chosen.
  open(isFile) {
    this.learner = isFile ? new Learner() : this.mine;
    this.fit = isFile ? new Fit("video") : this.myFit;
    this.fit.load();  // a person may have been changed or deleted in the other place
    this.reader.clear();
  }

  // The user looks relaxed now, or the picture shows a relaxed face.
  async settle() {
    const done = Promise.all([this.learner.settle(), this.reader.settle()]);
    if (this.video.paused) for (let i = 0; i < 5; i++) this.detect(33, true);
    await done;
  }

  // Watch one lesson: the next seconds of the camera, or the pictures around this moment of a video. Returns whether a face was seen.
  async teach(id, wanted = () => true) {
    const { video, learner } = this, seen = this.seen = [];
    if (video.paused) {
      const time = video.currentTime;
      for (let k = -4; k <= 4; k++) {
        await this.seek(time + k * .035);
        this.lesson = id; this.detect(35); this.lesson = null;
      }
      await this.seek(time);
      if (seen.length) seen.unshift(...learner.examples[id] ?? []);  // a video is taught picture by picture
    } else {
      this.lesson = id;
      for (const end = performance.now() + LESSONS[id].seconds * 1000; performance.now() < end && wanted();) await new Promise(r => setTimeout(r, 50));
      this.lesson = null;
    }
    return !wanted() || learner.keep(id, seen, video.paused ? 45 : undefined);
  }

  // The whole picture, then overlapping squares of two sizes. A region drawn by the user is the only place searched.
  nextRegion() {
    if (this.box) return this.box;
    const W = this.video.videoWidth, H = this.video.videoHeight, regions = [null];
    for (const part of [.5, .22]) {
      const size = Math.min(W, H) * part;
      const nx = Math.ceil((W - size) / (size / 2)) + 1, ny = Math.ceil((H - size) / (size / 2)) + 1;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++)
        regions.push({ x: size / 2 + (W - size) * i / Math.max(nx - 1, 1), y: size / 2 + (H - size) * j / Math.max(ny - 1, 1), size });
    }
    this.search = (this.search + 1) % regions.length;
    return regions[this.search];
  }

  // Small faces are missed in a full frame, so the detector only sees a square around the face.
  // again: another look for the face in the same picture. Without a face b is empty and m is missing.
  detect(step, again = false) {
    const { video, patch, crop } = this, W = video.videoWidth, H = video.videoHeight;
    const area = crop ? { x: crop.x - crop.size / 2, y: crop.y - crop.size / 2, w: crop.size, h: crop.size }
                      : { x: 0, y: 0, w: W, h: H };
    const scale = crop ? 512 / crop.size : Math.min(1, 960 / Math.max(W, H));
    const w = Math.round(area.w * scale), h = Math.round(area.h * scale);
    if (patch.width !== w || patch.height !== h) { patch.width = w; patch.height = h; }
    this.patchPen.fillRect(0, 0, w, h);
    this.patchPen.drawImage(video, -area.x * scale, -area.y * scale, W * scale, H * scale);
    this.clock += Math.max(step, 1);
    let result, points;
    for (let looks = 0; looks < 2; looks++) {
      const bent = this.fit.bend(patch, area);
      result = this.landmarker.detectForVideo(bent, this.clock += looks);
      points = result.faceLandmarks[0]?.map(p => {
        const spot = [area.x + p.x * area.w, area.y + p.y * area.h];
        return [...bent === patch ? spot : this.fit.back(spot), p.z * area.w];
      });
      if (!points) this.fit.pose = null;
      if (!points || !this.fit.follow(result.facialTransformationMatrixes[0].data, area)) break;
    }
    this.points = points;
    if (points) {
      const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
      const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      const face = { x: (left + right) / 2, y: (top + bottom) / 2, size: 2 * Math.max(right - left, bottom - top) };
      // Move the region only when needed: a region that shifts every frame adds jitter.
      if (!crop || Math.hypot(face.x - crop.x, face.y - crop.y) > crop.size * .12 || Math.abs(face.size / crop.size - 1) > .3) this.crop = face;
      this.search = 0; this.retries = 3;
    } else if (this.retries > 0) this.retries--;  // the tracker misses a beat whenever the region moves
    else this.crop = this.nextRegion();
    const b = {}, frame = { b };
    if (this.body && !again) {  // live, body and hands take turns, so the face keeps its frame rate
      this.turn = !this.turn;
      if (this.turn || video.paused) Object.assign(frame, this.pose());
      if (!this.turn || video.paused) frame.h = this.hands();
    }
    this.draw(points);
    if (!points) return frame.p || frame.h ? frame : null;  // someone who bows or turns around still moves
    for (const c of result.faceBlendshapes[0].categories) b[c.categoryName] = +c.score.toFixed(4);
    const matrix = result.facialTransformationMatrixes[0].data;
    const x = this.lesson || this.learner.model ? this.learner.describe(video, points, matrix, b) : null;
    if (this.detailed) this.reader.read(points, matrix, b);
    if (this.lesson) this.seen.push(x);
    if (this.learner.model) this.learner.apply(x, b);
    frame.m = Array.from(matrix, v => +v.toFixed(5));
    return frame;
  }

  draw(points) {
    const { video, view, pen } = this, W = video.videoWidth, H = video.videoHeight, s = Math.min(1, 1280 / Math.max(W, H));
    const w = Math.round(W * s), h = Math.round(H * s);
    if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
    pen.drawImage(video, 0, 0, w, h);
    if (points && this.mesh) {
      pen.fillStyle = "#4fc3f7";
      if (this.inset) {  // enlarged face, to judge the tracking by eye
        const side = Math.round(Math.min(w, h) * .4), left = w - side;
        const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
        const x0 = Math.min(...xs), y0 = Math.min(...ys), size = 1.2 * Math.max(Math.max(...xs) - x0, Math.max(...ys) - y0);
        const ox = (x0 + Math.max(...xs) - size) / 2, oy = (y0 + Math.max(...ys) - size) / 2, k = side / size;
        pen.drawImage(video, ox, oy, size, size, left, 0, side, side);
        for (const [x, y] of points) pen.fillRect(left + (x - ox) * k - .75, (y - oy) * k - .75, 1.5, 1.5);
      } else for (const [x, y] of points) pen.fillRect(x * s - 1, y * s - 1, 2, 2);
    }
    if (this.limbs && this.mesh) {
      pen.strokeStyle = "#3dd68c"; pen.lineWidth = Math.max(3, w / 160); pen.lineCap = "round";
      pen.beginPath();
      for (const [a, b] of BONES) {
        const [from, to] = [this.limbs[a], this.limbs[b]];
        if (Math.min(from.visibility, to.visibility) > .5) { pen.moveTo(from.x * w, from.y * h); pen.lineTo(to.x * w, to.y * h); }
      }
      pen.stroke();
      pen.lineWidth /= 2; pen.beginPath();
      for (const hand of this.fingers) for (let k = 1; k < 21; k += 4) {
        pen.moveTo(hand[0].x * w, hand[0].y * h);
        for (let j = k; j < k + 4; j++) pen.lineTo(hand[j].x * w, hand[j].y * h);
      }
      pen.stroke();
    }
    const shown = this.drag ?? (this.inset ? this.crop : null);
    if (shown) { pen.strokeStyle = "#ffb300"; pen.lineWidth = 2; pen.strokeRect((shown.x - shown.size / 2) * s, (shown.y - shown.size / 2) * s, shown.size * s, shown.size * s); }
  }

  seek(time) {
    const { video } = this;
    time = Math.min(Math.max(time, .001), video.duration - .001);
    return new Promise((resolve, reject) => {
      if (video.currentTime === time) return resolve();
      const limit = setTimeout(() => reject(new Error("The video stopped at second " + time.toFixed(1))), 15000);
      video.onseeked = () => { clearTimeout(limit); resolve(); };
      video.currentTime = time;
    });
  }

  // Every frame of the open video at Blender's rate. send() gets the pieces of the take.
  async process(rate, send, progress) {
    const total = Math.max(1, Math.floor(this.video.duration * rate));
    let batch = [], found = 0, seen = 0, first = true;
    this.cancelled = false;
    if (this.detailed && !this.reader.rest) for (let i = 0; i < 24; i++) {  // nobody showed the relaxed face: look for the calmest one
      await this.seek(this.video.duration * (i + .5) / 24);
      for (let looks = 0; looks < 3; looks++) { this.reader.seen = looks < 2 ? 0 : 3; this.detect(33, true); }
    }
    if (this.box) this.crop = this.box;  // otherwise keep following the face found in the preview
    for (let i = 0; i < total; i++) {
      if (this.cancelled) throw new Error("Stopped. Nothing was changed in Blender.");
      await this.seek((i + .5) / rate);
      let frame = this.detect(1000 / rate);
      // Lost the face: spend a few more looks on this picture, a full sweep on the first one.
      for (let extra = this.box ? 4 : i ? 8 : 200; !frame?.m && extra; extra--) {
        const face = this.detect(1, true);
        if (face) frame = { ...frame, ...face };
      }
      if (frame) { batch.push({ ...frame, t: i / rate }); seen++; }
      if (frame?.m) found++;
      if (batch.length === 15) { await send({ take: batch, first, done: false }); batch = []; first = false; }
      progress(i + 1, total, found);
    }
    if (!seen) throw new Error("No face found in the video.");
    await send({ take: batch, first, done: true });
    return { found, total };
  }
}

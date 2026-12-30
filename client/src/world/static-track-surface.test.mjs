import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";
import test from "node:test";

import { parseResourceManifest } from "../resources/manifest.ts";
import { decodeArchiveIndex } from "../resources/archive-index.ts";
import { RhoReader } from "../codecs/rho.ts";
import { StaticTrackSurface } from "./static-track-surface.ts";

globalThis.document = { createElement: () => ({ relList: { supports: () => true } }) };
const { Vm, y9, YW } = await import("../generated/formats.js");
const { Bg, Oo, di0, vv } = await import("../generated/driving.js");
const { t0 } = await import("../generated/math.js");

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const mirror = path.join(root, "mirror");
const source = await readFile(path.join(root, "recovered/formatted/index.js"), "utf8");
const snippet = (startText, nextText) => {
  const start = source.indexOf(startText);
  const end = source.indexOf(nextText, start);
  assert.ok(start >= 0 && end > start, `${startText} source boundary`);
  return source.slice(start, end);
};
const OriginalStaticTrackSurface = new Function("t0", "Bg", "Vm", "Oo", "di0", "vv",
  `${snippet("class mi0 {", "function Re(")}\n` +
  `${snippet("function Re(", "function Ai0(")}\n` +
  `${snippet("function Av(", "function nE(")}\n` +
  `${snippet("function Mv(", "function xt(")}\n` +
  `${snippet("function bv(", "function E5(")}\nreturn mi0;`,
)(t0, Bg, Vm, Oo, di0, vv);

const dependencies = { p3553ObbQuery: Oo, p3553ObbBounds: di0,
  roadDescriptorIssue: Vm };

function memorySource(name, bytes) {
  const arrayBuffer = part => Uint8Array.from(part).buffer;
  return {
    name, size: bytes.length,
    arrayBuffer: async () => arrayBuffer(bytes),
    slice: (start = 0, end = bytes.length) => ({
      arrayBuffer: async () => arrayBuffer(bytes.subarray(start, end)),
    }),
  };
}

let realTrianglesPromise;
async function realTriangles() {
  realTrianglesPromise ??= (async () => {
    const manifest = parseResourceManifest(JSON.parse(await readFile(
      path.join(mirror, "__p3553/resources"), "utf8")), "p3553");
    const bytes = await readFile(path.join(mirror, "__p3553/archive-index"));
    const indexes = await decodeArchiveIndex(Readable.toWeb(Readable.from([bytes])), manifest);
    const name = "track_village_R01.rho";
    const index = indexes.rho.find(entry => entry.name === name);
    assert.ok(index);
    const reader = new RhoReader(memorySource(name,
      await readFile(path.join(mirror, "p3553", name))), index);
    const track = reader.files.find(file => file.path.toLowerCase() === "track.1s");
    assert.ok(track);
    return YW(y9(await reader.readRecord(track)), "time-attack").collisionTriangles;
  })();
  return realTrianglesPromise;
}

async function compactRealTriangles() {
  return (await realTriangles()).filter(triangle => {
    const vertices = [triangle.a, triangle.b, triangle.c];
    return Math.max(...vertices.map(vertex => vertex.x)) -
      Math.min(...vertices.map(vertex => vertex.x)) <= 16 &&
      Math.max(...vertices.map(vertex => vertex.z)) -
      Math.min(...vertices.map(vertex => vertex.z)) <= 16;
  });
}

function capture(operation) {
  try { return { ok: true, value: operation() }; }
  catch (error) { return { ok: false, error: error.message }; }
}

test("real p3553 static road grid and ray hits match release", async () => {
  const triangles = (await compactRealTriangles()).slice(0, 20);
  assert.equal(triangles.length, 20);
  const current = new StaticTrackSurface(triangles, Oo, dependencies);
  const released = new OriginalStaticTrackSurface(triangles, Oo);
  assert.deepEqual(current.triangles.map(triangle =>
    [triangle.minX, triangle.maxX, triangle.minZ, triangle.maxZ]),
  released.triangles.map(triangle =>
    [triangle.minX, triangle.maxX, triangle.minZ, triangle.maxZ]));
  assert.deepEqual(current.cells, released.cells);
  for (const triangle of triangles) {
    const center = {
      x: (triangle.a.x + triangle.b.x + triangle.c.x) / 3,
      y: (triangle.a.y + triangle.b.y + triangle.c.y) / 3,
      z: (triangle.a.z + triangle.b.z + triangle.c.z) / 3,
    };
    for (const includeWalls of [false, true]) {
      for (const direction of [-1, 1]) {
        const origin = {
          x: center.x - triangle.normal.x * 5 * direction,
          y: center.y - triangle.normal.y * 5 * direction,
          z: center.z - triangle.normal.z * 5 * direction,
        };
        const movement = {
          x: triangle.normal.x * 10 * direction,
          y: triangle.normal.y * 10 * direction,
          z: triangle.normal.z * 10 * direction,
        };
        const now = current.queryBest(origin, movement, includeWalls);
        const before = released.queryBest(origin, movement, includeWalls);
        assert.equal(now, before);
        if (Number.isFinite(now)) {
          assert.deepEqual(capture(() => current.buildHit(origin, movement, now)),
            capture(() => released.buildHit(origin, movement, before)));
        }
      }
    }
  }
});

test("static road p3553 and legacy OBB queries match release", async () => {
  const triangles = (await compactRealTriangles()).slice(0, 20);
  const sample = triangles[2];
  const center = { x: sample.a.x, y: sample.a.y, z: sample.a.z };
  const box = { center,
    axes: [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }],
    halfExtents: [4, 4, 4],
  };
  const legacyQuery = () => true;
  for (const query of [Oo, legacyQuery]) {
    const current = new StaticTrackSurface(triangles, query, dependencies);
    const released = new OriginalStaticTrackSurface(triangles, query);
    assert.deepEqual(current.queryObb(box), released.queryObb(box));
    assert.deepEqual(current.obbCandidates, released.obbCandidates);
  }
});

test("empty geometry, descriptor errors and equal-depth ties match release", async () => {
  assert.deepEqual(capture(() => new StaticTrackSurface([], Oo, dependencies)),
    capture(() => new OriginalStaticTrackSurface([], Oo)));
  const triangle = (await compactRealTriangles())[0];
  const invalid = [{ ...triangle, roadDescriptor: { road: {
    text: "bad", children: [], attributes: [],
  } } }];
  assert.deepEqual(capture(() => new StaticTrackSurface(invalid, Oo, dependencies)),
    capture(() => new OriginalStaticTrackSurface(invalid, Oo)));
  const triangles = [triangle, { ...triangle }];
  const current = new StaticTrackSurface(triangles, Oo, dependencies);
  const released = new OriginalStaticTrackSurface(triangles, Oo);
  const center = { x: (triangle.a.x + triangle.b.x + triangle.c.x) / 3,
    y: (triangle.a.y + triangle.b.y + triangle.c.y) / 3,
    z: (triangle.a.z + triangle.b.z + triangle.c.z) / 3 };
  const origin = { x: center.x - triangle.normal.x * 5,
    y: center.y - triangle.normal.y * 5,
    z: center.z - triangle.normal.z * 5 };
  const movement = { x: triangle.normal.x * 10,
    y: triangle.normal.y * 10, z: triangle.normal.z * 10 };
  const now = current.queryBest(origin, movement, true);
  const before = released.queryBest(origin, movement, true);
  assert.equal(now, before);
  assert.equal(current.bestTriangle, current.triangles[1]);
  assert.deepEqual(current.buildHit(origin, movement, now),
    released.buildHit(origin, movement, before));
});

test("2D DDA queryBest matches original AABB scan across vertical, diagonal 80m, boundary, and negative rays", async () => {
  const triangles = await compactRealTriangles();
  assert.ok(triangles.length >= 100);
  const current = new StaticTrackSurface(triangles, Oo, dependencies);
  const released = new OriginalStaticTrackSurface(triangles, Oo);

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const t of triangles) {
    for (const v of [t.a, t.b, t.c]) {
      if (v.x < minX) minX = v.x; if (v.x > maxX) maxX = v.x;
      if (v.y < minY) minY = v.y; if (v.y > maxY) maxY = v.y;
      if (v.z < minZ) minZ = v.z; if (v.z > maxZ) maxZ = v.z;
    }
  }

  let seed = 0x5f3759df;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const checkRay = (origin, movement, includeWalls, label) => {
    const now = current.queryBest(origin, movement, includeWalls);
    const before = released.queryBest(origin, movement, includeWalls);
    assert.equal(now, before, `${label}: fraction mismatch`);
    if (Number.isFinite(now)) {
      const hitNow = current.buildHit(origin, movement, now);
      const hitBefore = released.buildHit(origin, movement, before);
      assert.deepEqual(hitNow.point, hitBefore.point, `${label}: point mismatch`);
      assert.deepEqual(hitNow.normal, hitBefore.normal, `${label}: normal mismatch`);
      assert.equal(hitNow.fraction, hitBefore.fraction, `${label}: hit fraction mismatch`);
    }
  };

  // 1. Randomized short vertical rays (wheel probes)
  for (let i = 0; i < 400; i += 1) {
    const t = triangles[i % triangles.length];
    const x = (t.a.x + t.b.x + t.c.x) / 3 + (rand() - 0.5) * 4;
    const y = (t.a.y + t.b.y + t.c.y) / 3 + 3;
    const z = (t.a.z + t.b.z + t.c.z) / 3 + (rand() - 0.5) * 4;
    checkRay({ x, y, z }, { x: 0, y: -10, z: 0 }, (i & 1) === 0, `vert-${i}`);
  }
  // 2. Randomized long diagonal 80m rays (LiDAR)
  for (let i = 0; i < 600; i += 1) {
    const ox = minX + rand() * (maxX - minX);
    const oy = minY + rand() * (maxY - minY);
    const oz = minZ + rand() * (maxZ - minZ);
    const angle = rand() * Math.PI * 2;
    const len = i % 3 === 0 ? 30 : 80;
    const dy = (rand() - 0.5) * 20;
    checkRay({ x: ox, y: oy, z: oz }, { x: Math.cos(angle) * len, y: dy, z: Math.sin(angle) * len },
      (i & 1) === 1, `diag-${i}`);
  }
  // 3. Axis-aligned, zero-delta, and boundary-grazing rays across 4m grid seams
  for (let k = -2; k <= 2; k += 1) {
    const seam = k * 4;
    checkRay({ x: seam, y: 20, z: seam }, { x: 0, y: -40, z: 0 }, true, `zero-${k}`);
    checkRay({ x: seam, y: 0, z: seam }, { x: 0, y: 0, z: 0 }, true, `null-${k}`);
    checkRay({ x: seam, y: 5, z: -20 }, { x: 0, y: -5, z: 40 }, true, `seam-z-${k}`);
    checkRay({ x: -20, y: 5, z: seam }, { x: 40, y: -5, z: 0 }, true, `seam-x-${k}`);
    checkRay({ x: seam - 20, y: 5, z: seam - 20 }, { x: 40, y: -5, z: 40 }, true, `corner-${k}`);
  }
  // 4. Negative-quadrant synthetic test covering Math.trunc vs Math.floor discrepancy
  const base = triangles[0];
  const shift = (p, dx, dy, dz) => ({ x: p.x + dx, y: p.y + dy, z: p.z + dz });
  const synth = [
    { ...base, a: { x: -2, y: 0, z: 1 }, b: { x: -1, y: 0, z: 1 }, c: { x: -1.5, y: 0, z: 2 }, normal: { x: 0, y: 1, z: 0 } },
    { ...base, a: { x: -4.5, y: 0, z: 0.5 }, b: { x: -0.5, y: 0, z: 0.5 }, c: { x: -2.5, y: 0, z: 3 }, normal: { x: 0, y: 1, z: 0 } },
    { ...base, a: shift(base.a, -base.a.x - 1.5, -base.a.y + 0.2, -base.a.z + 1.5),
      b: shift(base.a, -base.a.x + 1.0, -base.a.y + 0.2, -base.a.z + 1.5),
      c: shift(base.a, -base.a.x - 0.5, -base.a.y + 0.2, -base.a.z + 2.5),
      normal: { x: 0, y: 1, z: 0 } },
  ];
  const sCur = new StaticTrackSurface(synth, Oo, dependencies);
  const sRel = new OriginalStaticTrackSurface(synth, Oo);
  for (const [origin, movement] of [
    [{ x: -1, y: 1, z: 1.5 }, { x: -4, y: -2, z: 0 }],
    [{ x: -5, y: 1, z: 1.5 }, { x: 4.5, y: -2, z: 0 }],
    [{ x: 2, y: 1, z: 1.5 }, { x: -8, y: -2, z: 0 }],
    [{ x: -3.9, y: 1, z: 1.5 }, { x: 3.8, y: -2, z: 0 }],
    [{ x: Number.NaN, y: 0, z: 0 }, { x: 1, y: 0, z: 0 }],
  ]) {
    assert.equal(sCur.queryBest(origin, movement, true), sRel.queryBest(origin, movement, true));
  }
});

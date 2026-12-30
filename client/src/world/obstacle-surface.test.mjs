import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";
import test from "node:test";

import { parseResourceManifest } from "../resources/manifest.ts";
import { decodeArchiveIndex } from "../resources/archive-index.ts";
import { RhoReader } from "../codecs/rho.ts";
import { ObstacleSurface } from "./obstacle-surface.ts";

globalThis.document = { createElement: () => ({ relList: { supports: () => true } }) };
const { y9, YW } = await import("../generated/formats.js");
const { Bg, Oo, vv } = await import("../generated/driving.js");
const { dl, t0 } = await import("../generated/math.js");

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const mirror = path.join(root, "mirror");
const source = await readFile(path.join(root, "recovered/formatted/index.js"), "utf8");
const snippet = (startText, nextText) => {
  const start = source.indexOf(startText);
  const end = source.indexOf(nextText, start);
  assert.ok(start >= 0 && end > start, `${startText} source boundary`);
  return source.slice(start, end);
};
const OriginalObstacleSurface = new Function("t0", "Bg", "Oo", "vv", "dl",
  `${snippet("function Av(", "function nE(")}\n` +
  `${snippet("function Mv(", "function xt(")}\n` +
  `${snippet("function bv(", "function E5(")}\n` +
  `${snippet("class eE {", "class mi0 {")}\nreturn eE;`,
)(t0, Bg, Oo, vv, dl);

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

function capture(operation) {
  try { return { ok: true, value: structuredClone(operation()) }; }
  catch (error) { return { ok: false, error: error.message }; }
}

test("real p3553 obstacle triangle ray hits match release", async () => {
  const triangles = (await realTriangles()).slice(0, 40);
  assert.ok(triangles.length >= 20);
  const current = new ObstacleSurface(triangles, Oo, Oo);
  const released = new OriginalObstacleSurface(triangles, Oo);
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
  assert.deepEqual(capture(() => current.buildHit({ x: 0, y: 0, z: 0 },
    { x: 0, y: 0, z: 0 }, 0)),
  capture(() => released.buildHit({ x: 0, y: 0, z: 0 },
    { x: 0, y: 0, z: 0 }, 0)));
});

test("p3553 and legacy obstacle OBB projections match release", async () => {
  const triangles = (await realTriangles()).slice(0, 12).map((triangle, index) => ({
    ...triangle,
    ...(index === 0 ? { motion: { x: 1, y: 2, z: -3 }, velFactor: 0.5,
      pressMode: "test" } : {}),
    ...(index === 1 ? { motion: undefined, velFactor: undefined } : {}),
  }));
  const obb = {
    center: { x: 0, y: 0, z: 0 },
    axes: [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }],
    halfExtents: [1e6, 1e6, 1e6],
  };
  const selected = (triangle, box) => triangle === triangles[0] ||
    triangle === triangles[1] ||
    (box === obb && triangle === triangles[2]);
  for (const query of [Oo, selected]) {
    const current = new ObstacleSurface(triangles, query, Oo);
    const released = new OriginalObstacleSurface(triangles, query);
    assert.deepEqual(current.queryObb(obb), released.queryObb(obb));
  }
});

test("obstacle hit surface motion and tie order match release", async () => {
  const triangle = (await realTriangles())[0];
  const triangles = [{ ...triangle, motion: { x: 2, y: -4, z: 1 } },
    { ...triangle, motion: { x: 9, y: 9, z: 9 } }];
  const current = new ObstacleSurface(triangles, Oo, Oo);
  const released = new OriginalObstacleSurface(triangles, Oo);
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
  assert.equal(current.bestTriangle, triangles[0]);
  assert.deepEqual(current.buildHit(origin, movement, now),
    released.buildHit(origin, movement, before));
});

test("scalar rayTriangleFraction matches original float32 rounding and AABB prefilter skips misses", async () => {
  const { rayTriangleFraction } = await import("./obstacle-surface.ts");
  const f32 = Math.fround;
  const PARALLEL_EPSILON = f32(0.0001);
  const referenceRayTriangleFraction = (triangle, origin, movement) => {
    const edgeAB = {
      x: f32(triangle.b.x - triangle.a.x),
      y: f32(triangle.b.y - triangle.a.y),
      z: f32(triangle.b.z - triangle.a.z),
    };
    const edgeAC = {
      x: f32(triangle.c.x - triangle.a.x),
      y: f32(triangle.c.y - triangle.a.y),
      z: f32(triangle.c.z - triangle.a.z),
    };
    const perpendicular = {
      x: f32(f32(movement.y * edgeAC.z) - f32(movement.z * edgeAC.y)),
      y: f32(f32(movement.z * edgeAC.x) - f32(movement.x * edgeAC.z)),
      z: f32(f32(movement.x * edgeAC.y) - f32(movement.y * edgeAC.x)),
    };
    const determinant = f32(f32(f32(edgeAB.x * perpendicular.x) +
      f32(edgeAB.y * perpendicular.y)) + f32(edgeAB.z * perpendicular.z));
    if (determinant > -PARALLEL_EPSILON && determinant < PARALLEL_EPSILON) return undefined;
    const inverseDeterminant = f32(1 / determinant);
    const offset = {
      x: f32(origin.x - triangle.a.x),
      y: f32(origin.y - triangle.a.y),
      z: f32(origin.z - triangle.a.z),
    };
    const barycentricU = f32(f32(f32(f32(offset.x * perpendicular.x) +
      f32(offset.y * perpendicular.y)) + f32(offset.z * perpendicular.z)) * inverseDeterminant);
    if (barycentricU < 0 || barycentricU > 1) return undefined;
    const cross = {
      x: f32(f32(offset.y * edgeAB.z) - f32(offset.z * edgeAB.y)),
      y: f32(f32(offset.z * edgeAB.x) - f32(offset.x * edgeAB.z)),
      z: f32(f32(offset.x * edgeAB.y) - f32(offset.y * edgeAB.x)),
    };
    const barycentricV = f32(f32(f32(f32(movement.x * cross.x) +
      f32(movement.y * cross.y)) + f32(movement.z * cross.z)) * inverseDeterminant);
    if (barycentricV < 0 || f32(barycentricU + barycentricV) > 1) return undefined;
    const fraction = f32(f32(f32(f32(edgeAC.x * cross.x) +
      f32(edgeAC.y * cross.y)) + f32(edgeAC.z * cross.z)) * inverseDeterminant);
    return fraction >= 0 && fraction <= 1 ? fraction : undefined;
  };

  let seed = 0x12345678;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const triangles = (await realTriangles()).slice(0, 50);
  for (let i = 0; i < 2000; i += 1) {
    const tri = triangles[i % triangles.length];
    const origin = { x: (rand() - 0.5) * 400, y: (rand() - 0.5) * 100, z: (rand() - 0.5) * 400 };
    const movement = { x: (rand() - 0.5) * 160, y: (rand() - 0.5) * 80, z: (rand() - 0.5) * 160 };
    assert.equal(rayTriangleFraction(tri, origin, movement),
      referenceRayTriangleFraction(tri, origin, movement));
  }
  // Exact edge/boundary & parallel hits against a single triangle
  const t = triangles[0];
  const center = { x: (t.a.x + t.b.x + t.c.x) / 3, y: (t.a.y + t.b.y + t.c.y) / 3, z: (t.a.z + t.b.z + t.c.z) / 3 };
  for (const [origin, movement] of [
    [t.a, { x: 0, y: 0, z: 0 }],
    [{ x: t.a.x, y: t.a.y + 5, z: t.a.z }, { x: 0, y: -10, z: 0 }],
    [{ x: center.x, y: center.y + 5, z: center.z }, { x: 0, y: -5, z: 0 }],
    [t.a, { x: t.b.x - t.a.x, y: t.b.y - t.a.y, z: t.b.z - t.a.z }],
  ]) {
    assert.equal(rayTriangleFraction(t, origin, movement),
      referenceRayTriangleFraction(t, origin, movement));
  }

  // AABB prefilter: far-away ray and OBB must return miss without calling triangleObbQuery
  let obbCalls = 0;
  const countingQuery = (tri, box) => { obbCalls += 1; return Oo(tri, box); };
  const surface = new ObstacleSurface(triangles, Oo, true);
  assert.equal(surface.queryBest({ x: surface.bounds.maxX + 50, y: surface.bounds.minY, z: surface.bounds.minZ },
    { x: 10, y: 0, z: 0 }, true), Number.POSITIVE_INFINITY);
  assert.deepEqual(surface.queryObb({
    center: { x: surface.bounds.maxX + 50, y: surface.bounds.minY, z: surface.bounds.minZ },
    axes: [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }],
    halfExtents: [2, 2, 2],
  }), []);
  // In-place mutation followed by bestTriangle = undefined (obstacle-lifecycle pattern)
  const mutable = [];
  const dynamic = new ObstacleSurface(mutable, countingQuery, true);
  assert.equal(dynamic.queryBest(center, { x: 0, y: -10, z: 0 }, true), Number.POSITIVE_INFINITY);
  mutable.push(t);
  dynamic.bestTriangle = undefined;
  assert.equal(dynamic.queryBest({ x: center.x - t.normal.x * 5, y: center.y - t.normal.y * 5, z: center.z - t.normal.z * 5 },
    { x: t.normal.x * 10, y: t.normal.y * 10, z: t.normal.z * 10 }, true),
  new OriginalObstacleSurface(mutable, Oo).queryBest(
    { x: center.x - t.normal.x * 5, y: center.y - t.normal.y * 5, z: center.z - t.normal.z * 5 },
    { x: t.normal.x * 10, y: t.normal.y * 10, z: t.normal.z * 10 }, true));
  // Explicit updateTriangles refreshes bounds
  dynamic.updateTriangles([t]);
  assert.equal(dynamic.bounds.minX, Math.min(t.a.x, t.b.x, t.c.x));
  assert.equal(dynamic.queryObb({
    center: { x: dynamic.bounds.maxX + 100, y: dynamic.bounds.minY, z: dynamic.bounds.minZ },
    axes: [{ x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 0, y: 0, z: 1 }],
    halfExtents: [1, 1, 1],
  }).length, 0);
  assert.equal(obbCalls, 0);
});

import assert from "node:assert/strict";
import {
  applyVirtualWalls, normalizeWallDocument, virtualMapBase, virtualMapId,
  wallCollisionTriangles, wallFrame, wallFromPoints, wallLength, wallMeshTriangles,
} from "./virtual-walls.mjs";

function assertClosedOutwardBox(wall) {
  const triangles = wallMeshTriangles(wall);
  assert.equal(triangles.length, 12);
  const edges = new Map();
  const center = [0, 0, 0];
  let vertexCount = 0;
  for (const triangle of triangles) {
    for (const v of [triangle.a, triangle.b, triangle.c]) {
      center[0] += v[0]; center[1] += v[1]; center[2] += v[2];
      vertexCount += 1;
    }
    for (const [p, q] of [[triangle.a, triangle.b], [triangle.b, triangle.c], [triangle.c, triangle.a]]) {
      const key = [p.map(v => v.toFixed(5)).join(","), q.map(v => v.toFixed(5)).join(",")].sort().join("|");
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
    const ab = triangle.b.map((v, i) => v - triangle.a[i]);
    const ac = triangle.c.map((v, i) => v - triangle.a[i]);
    const normal = [
      ab[1] * ac[2] - ab[2] * ac[1],
      ab[2] * ac[0] - ab[0] * ac[2],
      ab[0] * ac[1] - ab[1] * ac[0],
    ];
    const length = Math.hypot(...normal);
    assert.ok(length > 1e-9);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(normal[i] / length - triangle.normal[i]) < 1e-12);
  }
  center[0] /= vertexCount; center[1] /= vertexCount; center[2] /= vertexCount;
  for (const triangle of triangles) {
    const faceCenter = [0, 1, 2].map(i => (triangle.a[i] + triangle.b[i] + triangle.c[i]) / 3);
    const dot = [0, 1, 2].reduce((sum, i) => sum + triangle.normal[i] * (faceCenter[i] - center[i]), 0);
    assert.ok(dot > 1e-9, `expected outward normal, got dot=${dot} for roll=${wall.roll}`);
  }
  // A closed box has exactly two triangles on every edge.
  assert.equal([...edges.values()].every(count => count === 2), true);
  return triangles;
}

const wall = wallFromPoints([10, 2, -4], [10, 2, 6], { height: 1.5, thickness: 0.2, id: "w1" });
assert.equal(wallLength(wall), 10);
assert.equal(wall.height, 1.5);
assert.equal(wall.thickness, 0.2);
assert.equal("roll" in wall, false);

assertClosedOutwardBox(wall);

const rows = wallCollisionTriangles(wall);
assert.equal(rows.length, 12);
assert.equal(rows[0].roadDescriptor.road.text, "");
assert.deepEqual(rows[0].roadDescriptor.road.attributes, []);
assert.deepEqual(rows[0].auxiliaryDirection, { x: 0, y: 1, z: 0 });

const document = normalizeWallDocument({ track: "village_I04", name: "shortcut", walls: [wall] });
assert.equal(document.version, 1);
assert.equal(document.track, "village_I04");
assert.equal(document.walls.length, 1);
assert.equal("roll" in document.walls[0], false);
const road = { collisionTriangles: [{ a: {}, b: {}, c: {} }] };
const applied = applyVirtualWalls(road, document);
assert.equal(applied.added, 12);
assert.equal(road.collisionTriangles.length, 13);

// Legacy roll=0 / omitted stays byte-identical even when a.y !== b.y.
const legacySloped = wallFromPoints([1, 2, 3], [7, 5, 11], { height: 1.8, thickness: 0.3, id: "s1" });
const zeroRollSloped = wallFromPoints([1, 2, 3], [7, 5, 11], { height: 1.8, thickness: 0.3, id: "s1", roll: 0 });
const tinyRollSloped = wallFromPoints([1, 2, 3], [7, 5, 11], { height: 1.8, thickness: 0.3, id: "s1", roll: 1e-7 });
assert.equal("roll" in zeroRollSloped, false);
assert.equal("roll" in tinyRollSloped, false);
const expectedLegacyTris = (() => {
  const dx = 6, dz = 8, len = 10;
  const along = [dx / len, 0, dz / len], side = [-along[2], 0, along[0]];
  const half = 0.15, height = 1.8;
  const off = (p, s, u) => [p[0] + side[0] * s, p[1] + u, p[2] + side[2] * s];
  const base = [off([1, 2, 3], half, 0), off([1, 2, 3], -half, 0), off([7, 5, 11], -half, 0), off([7, 5, 11], half, 0)];
  const top = base.map(p => [p[0], p[1] + height, p[2]]);
  const faces = [
    { points: [base[0], base[1], top[1], top[0]], outward: [-along[0], 0, -along[2]] },
    { points: [base[2], base[3], top[3], top[2]], outward: [along[0], 0, along[2]] },
    { points: [base[1], base[2], top[2], top[1]], outward: [-side[0], 0, -side[2]] },
    { points: [base[3], base[0], top[0], top[3]], outward: [side[0], 0, side[2]] },
    { points: [top[0], top[1], top[2], top[3]], outward: [0, 1, 0] },
    { points: [base[3], base[2], base[1], base[0]], outward: [0, -1, 0] },
  ];
  const out = [];
  for (const face of faces) {
    for (const [i, j, k] of [[0, 1, 2], [0, 2, 3]]) {
      let a = face.points[i], b = face.points[j], c = face.points[k];
      const ab = b.map((v, idx) => v - a[idx]), ac = c.map((v, idx) => v - a[idx]);
      const raw = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
      const nLen = Math.hypot(...raw);
      let n = raw.map(v => v / nLen);
      if (n[0] * face.outward[0] + n[1] * face.outward[1] + n[2] * face.outward[2] < 0) {
        [b, c] = [c, b];
        n = [-n[0], -n[1], -n[2]];
      }
      out.push({ a, b, c, normal: n });
    }
  }
  return out;
})();
assert.deepEqual(wallMeshTriangles(legacySloped), expectedLegacyTris);
assert.deepEqual(wallMeshTriangles(zeroRollSloped), expectedLegacyTris);
assert.deepEqual(wallMeshTriangles(tinyRollSloped), expectedLegacyTris);
assertClosedOutwardBox(legacySloped);

// Rolled platforms: roll=+90 and roll=-90 with flat endpoints produce top normal.y === +1.
for (const roll of [90, -90]) {
  const platform = wallFromPoints([0, 2, 0], [0, 2, 10], { height: 2.0, thickness: 0.2, roll });
  assert.equal(platform.roll, roll);
  const tris = assertClosedOutwardBox(platform);
  const topTris = tris.filter(t => t.normal[1] > 0.99);
  assert.equal(topTris.length, 2, `roll=${roll} should have 2 upward top triangles`);
  for (const t of topTris) assert.equal(t.normal[1], 1);
  const normDoc = normalizeWallDocument({ track: "village_I04", name: "plat", walls: [platform] });
  assert.equal(normDoc.walls[0].roll, roll);
}

// Angled walls: roll=45 and roll=-30 keep closed box and outward normals.
for (const roll of [45, -30, 180, -180]) {
  const angled = wallFromPoints([0, 1, 0], [8, 1, 6], { height: 1.6, thickness: 0.25, roll });
  assert.equal(angled.roll, roll);
  const frame = wallFrame(angled);
  assert.ok(Math.abs(Math.hypot(...frame.along) - 1) < 1e-12);
  assert.ok(Math.abs(Math.hypot(...frame.side) - 1) < 1e-12);
  assert.ok(Math.abs(Math.hypot(...frame.up) - 1) < 1e-12);
  assert.ok(Math.abs(frame.along[0] * frame.side[0] + frame.along[1] * frame.side[1] + frame.along[2] * frame.side[2]) < 1e-12);
  assert.ok(Math.abs(frame.along[0] * frame.up[0] + frame.along[1] * frame.up[1] + frame.along[2] * frame.up[2]) < 1e-12);
  assert.ok(Math.abs(frame.side[0] * frame.up[0] + frame.side[1] * frame.up[1] + frame.side[2] * frame.up[2]) < 1e-12);
  assertClosedOutwardBox(angled);
}

// Combined pitch (a.y != b.y) + roll=90 ramp with normal.y > 0.65.
const ramp = wallFromPoints([0, 0, 0], [0, 5, 10], { height: 3.0, thickness: 0.2, roll: 90 });
const rampTris = assertClosedOutwardBox(ramp);
assert.equal(rampTris.filter(t => t.normal[1] > 0.65).length, 2);

// Pure vertical wall allowed when roll !== 0 (3D length >= 0.05), rejected when roll === 0.
const verticalRolled = wallFromPoints([0, 0, 0], [0, 4, 0], { roll: 90 });
assert.equal(wallLength(verticalRolled), 4);
assertClosedOutwardBox(verticalRolled);
assert.throws(() => wallFromPoints([0, 0, 0], [0, 4, 0]), /太短/);
assert.throws(() => wallFromPoints([0, 0, 0], [0, 0.02, 0], { roll: 90 }), /太短/);

// Invalid roll values rejected.
for (const badRoll of [181, -181, Number.NaN, Number.POSITIVE_INFINITY, "90", null]) {
  assert.throws(() => wallFromPoints([0, 0, 0], [1, 0, 0], { roll: badRoll }), /侧倾角/);
  assert.throws(() => normalizeWallDocument({
    track: "village_I04", walls: [{ a: [0, 0, 0], b: [1, 0, 0], roll: badRoll }],
  }), /侧倾角/);
}

assert.equal(virtualMapId("village_I04", "short cut"), "village_I04-vw-short-cut");
assert.match(virtualMapId("village_I04", "近道"), /^village_I04-vw-w[0-9a-z]+$/);
assert.deepEqual(virtualMapBase("village_I04-vw-short-cut"), { track: "village_I04", slug: "short-cut" });
assert.equal(virtualMapBase("village_I04"), null);
assert.throws(() => wallFromPoints([0, 0, 0], [0, 0, 0]), /太短/);
assert.throws(() => normalizeWallDocument({ track: "village_I04", walls: [{ a: [0, 0, 0], b: [1, 0, 0], height: 99 }] }), /墙高/);
assert.throws(() => normalizeWallDocument({ track: "village_I04", walls: [] }, { track: "mine_R01" }), /不是/);

console.log("PASS virtual walls: closed 12-triangle boxes, roll frames, ids and document merge");

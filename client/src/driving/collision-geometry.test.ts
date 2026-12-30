import assert from "node:assert/strict";
import test from "node:test";
import { projectedTriangleIntersectsBox, triangleIntersectsOrientedBox } from "./collision-geometry";

const f32 = Math.fround;

function projectVertexRef(x: number, z: number, y: number,
  axis: { x: number; y: number; z: number }, flipSecondAxis: boolean): number {
  const ax = f32(flipSecondAxis ? -axis.x : axis.x);
  const az = f32(flipSecondAxis ? axis.z : -axis.z);
  const ay = f32(flipSecondAxis ? -axis.y : axis.y);
  return f32(f32(f32(ax * x) + f32(az * z)) + f32(ay * y));
}

function triangleIntersectsOrientedBoxRef(
  triangle: { a: { x: number; y: number; z: number }; b: { x: number; y: number; z: number }; c: { x: number; y: number; z: number } },
  box: { center: { x: number; y: number; z: number }; axes: [{ x: number; y: number; z: number }, { x: number; y: number; z: number }, { x: number; y: number; z: number }]; halfExtents: [number, number, number] },
): boolean {
  const [firstAxis, secondAxis, thirdAxis] = box.axes;
  const vertices = [triangle.a, triangle.b, triangle.c];
  const projected = vertices.flatMap(vertex => {
    const x = f32(f32(vertex.x) - f32(box.center.x));
    const z = f32(f32(-vertex.z) - f32(-box.center.z));
    const y = f32(f32(vertex.y) - f32(box.center.y));
    return [
      projectVertexRef(x, z, y, firstAxis, false),
      projectVertexRef(x, z, y, secondAxis, true),
      projectVertexRef(x, z, y, thirdAxis, false),
    ];
  });
  return projectedTriangleIntersectsBox(
    projected[0]!, projected[1]!, projected[2]!,
    projected[3]!, projected[4]!, projected[5]!,
    projected[6]!, projected[7]!, projected[8]!,
    f32(box.halfExtents[0]), f32(box.halfExtents[1]),
    f32(box.halfExtents[2]),
  );
}

test("scalar triangleIntersectsOrientedBox matches reference bit-for-bit", () => {
  let seed = 0x9e3779b9;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  let hits = 0;
  let misses = 0;
  for (let i = 0; i < 5000; i += 1) {
    const yaw = rand() * Math.PI * 2;
    const pitch = (rand() - 0.5) * 1.2;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const u = { x: cy, y: 0, z: -sy };
    const v = { x: sy * cp, y: sp, z: cy * cp };
    const w = { x: -sy * sp, y: cp, z: -cy * sp };
    const center = { x: (rand() - 0.5) * 20, y: (rand() - 0.5) * 10, z: (rand() - 0.5) * 20 };
    const spread = i % 2 === 0 ? 4 : 18;
    const pt = () => ({
      x: center.x + (rand() - 0.5) * spread,
      y: center.y + (rand() - 0.5) * spread,
      z: center.z + (rand() - 0.5) * spread,
    });
    const tri = { a: pt(), b: pt(), c: pt() };
    const box = {
      center,
      axes: [u, v, w] as [typeof u, typeof v, typeof w],
      halfExtents: [0.5 + rand() * 2, 0.5 + rand() * 2, 0.5 + rand() * 2] as [number, number, number],
    };
    const actual = triangleIntersectsOrientedBox(tri, box);
    const expected = triangleIntersectsOrientedBoxRef(tri, box);
    assert.equal(actual, expected, `case ${i}`);
    if (actual) hits += 1; else misses += 1;
  }
  assert.ok(hits > 0 && misses > 0, `expected both hits (${hits}) and misses (${misses})`);
});

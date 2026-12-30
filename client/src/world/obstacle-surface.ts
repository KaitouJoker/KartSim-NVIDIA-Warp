import type { Vec3 } from "./route";

export interface ObstacleTriangle {
  a: Vec3;
  b: Vec3;
  c: Vec3;
  normal: Vec3;
  motion?: Vec3;
  velFactor?: number;
  pressMode?: unknown;
}

export interface ObstacleHit {
  point: Vec3;
  normal: Vec3;
  fraction: number;
  auxiliaryDirection: Vec3;
  surfaceVelocity: Vec3;
  obstacleSource: true;
}

export interface ObstacleOverlap {
  point: Vec3;
  normal: Vec3;
  motion: Partial<Vec3>;
  velFactor: number | undefined;
  pressMode: unknown;
}

export type TriangleObbQuery = (triangle: ObstacleTriangle, box: unknown) => boolean;
const f32 = Math.fround;
const PARALLEL_EPSILON = f32(0.0001);
const LEGACY_CENTROID_SCALE = f32(0.3333300054);

/** Released triangle ray test, including the float32 rounding at each stage. */
export function rayTriangleFraction(triangle: ObstacleTriangle,
  origin: Vec3, movement: Vec3): number | undefined {
  const ax = triangle.a.x;
  const ay = triangle.a.y;
  const az = triangle.a.z;
  const abx = f32(triangle.b.x - ax);
  const aby = f32(triangle.b.y - ay);
  const abz = f32(triangle.b.z - az);
  const acx = f32(triangle.c.x - ax);
  const acy = f32(triangle.c.y - ay);
  const acz = f32(triangle.c.z - az);
  const mx = movement.x;
  const my = movement.y;
  const mz = movement.z;
  const px = f32(f32(my * acz) - f32(mz * acy));
  const py = f32(f32(mz * acx) - f32(mx * acz));
  const pz = f32(f32(mx * acy) - f32(my * acx));
  const determinant = f32(f32(f32(abx * px) + f32(aby * py)) + f32(abz * pz));
  if (determinant > -PARALLEL_EPSILON && determinant < PARALLEL_EPSILON) return undefined;
  const inverseDeterminant = f32(1 / determinant);
  const ox = f32(origin.x - ax);
  const oy = f32(origin.y - ay);
  const oz = f32(origin.z - az);
  const barycentricU = f32(f32(f32(f32(ox * px) + f32(oy * py)) + f32(oz * pz)) * inverseDeterminant);
  if (barycentricU < 0 || barycentricU > 1) return undefined;
  const qx = f32(f32(oy * abz) - f32(oz * aby));
  const qy = f32(f32(oz * abx) - f32(ox * abz));
  const qz = f32(f32(ox * aby) - f32(oy * abx));
  const barycentricV = f32(f32(f32(f32(mx * qx) + f32(my * qy)) + f32(mz * qz)) * inverseDeterminant);
  if (barycentricV < 0 || f32(barycentricU + barycentricV) > 1) return undefined;
  const fraction = f32(f32(f32(f32(acx * qx) + f32(acy * qy)) + f32(acz * qz)) * inverseDeterminant);
  return fraction >= 0 && fraction <= 1 ? fraction : undefined;
}

export interface SurfaceBounds {
  hasBounds: boolean;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

interface BoundsBox {
  center: Vec3;
  axes: readonly Vec3[];
  halfExtents: readonly number[];
}

export function computeSurfaceBounds(
  triangles: readonly ObstacleTriangle[], out: SurfaceBounds,
): void {
  if (triangles.length === 0) {
    out.hasBounds = true;
    out.minX = Number.POSITIVE_INFINITY;
    out.maxX = Number.NEGATIVE_INFINITY;
    out.minY = Number.POSITIVE_INFINITY;
    out.maxY = Number.NEGATIVE_INFINITY;
    out.minZ = Number.POSITIVE_INFINITY;
    out.maxZ = Number.NEGATIVE_INFINITY;
    return;
  }
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < triangles.length; i += 1) {
    const tri = triangles[i]!;
    const a = tri.a;
    const b = tri.b;
    const c = tri.c;
    if (a.x < minX) minX = a.x; if (a.x > maxX) maxX = a.x;
    if (b.x < minX) minX = b.x; if (b.x > maxX) maxX = b.x;
    if (c.x < minX) minX = c.x; if (c.x > maxX) maxX = c.x;
    if (a.y < minY) minY = a.y; if (a.y > maxY) maxY = a.y;
    if (b.y < minY) minY = b.y; if (b.y > maxY) maxY = b.y;
    if (c.y < minY) minY = c.y; if (c.y > maxY) maxY = c.y;
    if (a.z < minZ) minZ = a.z; if (a.z > maxZ) maxZ = a.z;
    if (b.z < minZ) minZ = b.z; if (b.z > maxZ) maxZ = b.z;
    if (c.z < minZ) minZ = c.z; if (c.z > maxZ) maxZ = c.z;
  }
  out.hasBounds = Number.isFinite(minX) && Number.isFinite(maxX) &&
    Number.isFinite(minY) && Number.isFinite(maxY) &&
    Number.isFinite(minZ) && Number.isFinite(maxZ);
  out.minX = minX;
  out.maxX = maxX;
  out.minY = minY;
  out.maxY = maxY;
  out.minZ = minZ;
  out.maxZ = maxZ;
}

/** Conservative ray-segment vs AABB reject accounting for float32 rounding. */
export function rayMissesAabb(
  origin: Vec3, movement: Vec3, bounds: SurfaceBounds,
): boolean {
  if (!bounds.hasBounds) return false;
  if (bounds.minX > bounds.maxX) return true;
  const ox = origin.x;
  const oy = origin.y;
  const oz = origin.z;
  const dx = movement.x;
  const dy = movement.y;
  const dz = movement.z;
  const ex = ox + dx;
  const ey = oy + dy;
  const ez = oz + dz;
  const scale = Math.max(
    Math.abs(ox), Math.abs(oy), Math.abs(oz),
    Math.abs(dx), Math.abs(dy), Math.abs(dz),
    Math.abs(bounds.minX), Math.abs(bounds.maxX),
    Math.abs(bounds.minY), Math.abs(bounds.maxY),
    Math.abs(bounds.minZ), Math.abs(bounds.maxZ),
  );
  const pad = 1e-3 + 1e-5 * scale;
  const bMinX = bounds.minX - pad;
  const bMaxX = bounds.maxX + pad;
  const bMinY = bounds.minY - pad;
  const bMaxY = bounds.maxY + pad;
  const bMinZ = bounds.minZ - pad;
  const bMaxZ = bounds.maxZ + pad;

  const rMinX = ox < ex ? ox : ex;
  const rMaxX = ox > ex ? ox : ex;
  if (rMaxX < bMinX || rMinX > bMaxX) return true;
  const rMinY = oy < ey ? oy : ey;
  const rMaxY = oy > ey ? oy : ey;
  if (rMaxY < bMinY || rMinY > bMaxY) return true;
  const rMinZ = oz < ez ? oz : ez;
  const rMaxZ = oz > ez ? oz : ez;
  if (rMaxZ < bMinZ || rMinZ > bMaxZ) return true;

  let tMin = 0;
  let tMax = 1;
  if (dx !== 0) {
    const inv = 1 / dx;
    let t0 = (bMinX - ox) * inv;
    let t1 = (bMaxX - ox) * inv;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return true;
  } else if (ox < bMinX || ox > bMaxX) {
    return true;
  }
  if (dy !== 0) {
    const inv = 1 / dy;
    let t0 = (bMinY - oy) * inv;
    let t1 = (bMaxY - oy) * inv;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return true;
  } else if (oy < bMinY || oy > bMaxY) {
    return true;
  }
  if (dz !== 0) {
    const inv = 1 / dz;
    let t0 = (bMinZ - oz) * inv;
    let t1 = (bMaxZ - oz) * inv;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return true;
  } else if (oz < bMinZ || oz > bMaxZ) {
    return true;
  }
  return false;
}

/** Conservative client-coordinate OBB vs AABB reject accounting for float32 rounding. */
export function obbMissesAabb(box: unknown, bounds: SurfaceBounds): boolean {
  if (!bounds.hasBounds) return false;
  if (bounds.minX > bounds.maxX) return true;
  const candidate = box as Partial<BoundsBox> | null | undefined;
  if (!candidate || !candidate.center || !candidate.axes || !candidate.halfExtents ||
      candidate.axes.length < 3 || candidate.halfExtents.length < 3) {
    return false;
  }
  const u = candidate.axes[0]!;
  const v = candidate.axes[1]!;
  const w = candidate.axes[2]!;
  const hx = candidate.halfExtents[0]!;
  const hy = candidate.halfExtents[1]!;
  const hz = candidate.halfExtents[2]!;
  const cx = candidate.center.x;
  const cy = candidate.center.y;
  const cz = candidate.center.z;
  const ex = Math.abs(hx * u.x) + Math.abs(hy * v.x) + Math.abs(hz * w.x);
  const ey = Math.abs(hx * u.y) + Math.abs(hy * v.y) + Math.abs(hz * w.y);
  const ez = Math.abs(hx * u.z) + Math.abs(hy * v.z) + Math.abs(hz * w.z);
  const scale = Math.max(
    Math.abs(cx) + ex, Math.abs(cy) + ey, Math.abs(cz) + ez,
    Math.abs(bounds.minX), Math.abs(bounds.maxX),
    Math.abs(bounds.minY), Math.abs(bounds.maxY),
    Math.abs(bounds.minZ), Math.abs(bounds.maxZ),
  );
  const pad = 1e-3 + 1e-5 * scale;
  return cx + ex + pad < bounds.minX || cx - ex - pad > bounds.maxX ||
    cy + ey + pad < bounds.minY || cy - ey - pad > bounds.maxY ||
    cz + ez + pad < bounds.minZ || cz - ez - pad > bounds.maxZ;
}

export function p3553TriangleCentroid(triangle: ObstacleTriangle): Vec3 {
  const scale = f32(0.3333300054073334);
  return {
    x: f32(f32(f32(f32(triangle.a.x) + f32(triangle.b.x)) + f32(triangle.c.x)) * scale),
    y: f32(f32(f32(f32(triangle.a.y) + f32(triangle.b.y)) + f32(triangle.c.y)) * scale),
    z: f32(-f32(f32(f32(f32(-triangle.a.z) + f32(-triangle.b.z)) +
      f32(-triangle.c.z)) * scale)),
  };
}

function legacyCentroid(triangle: ObstacleTriangle): Vec3 {
  return {
    x: (triangle.a.x + triangle.b.x + triangle.c.x) * LEGACY_CENTROID_SCALE,
    y: (triangle.a.y + triangle.b.y + triangle.c.y) * LEGACY_CENTROID_SCALE,
    z: (triangle.a.z + triangle.b.z + triangle.c.z) * LEGACY_CENTROID_SCALE,
  };
}

/** Collision surface created from animated and static obstacle triangles. */
export class ObstacleSurface {
  triangles: readonly ObstacleTriangle[];
  readonly triangleObbQuery: TriangleObbQuery;
  private readonly isP3553Query: boolean;
  private _bestTriangle: ObstacleTriangle | undefined;
  private boundsDirty = true;
  private boundsLength = -1;
  readonly bounds: SurfaceBounds = {
    hasBounds: true,
    minX: Number.POSITIVE_INFINITY,
    maxX: Number.NEGATIVE_INFINITY,
    minY: Number.POSITIVE_INFINITY,
    maxY: Number.NEGATIVE_INFINITY,
    minZ: Number.POSITIVE_INFINITY,
    maxZ: Number.NEGATIVE_INFINITY,
  };
  readonly hit: ObstacleHit = {
    point: { x: 0, y: 0, z: 0 },
    normal: { x: 0, y: 0, z: 0 },
    fraction: 0,
    auxiliaryDirection: { x: 0, y: 1, z: 0 },
    surfaceVelocity: { x: 0, y: 0, z: 0 },
    obstacleSource: true,
  };

  constructor(triangles: readonly ObstacleTriangle[], triangleObbQuery: TriangleObbQuery,
    p3553Query: TriangleObbQuery | boolean) {
    this.triangles = triangles;
    this.triangleObbQuery = triangleObbQuery;
    this.isP3553Query = typeof p3553Query === "boolean" ?
      p3553Query : triangleObbQuery === p3553Query;
    this.rebuildBounds();
  }

  get bestTriangle(): ObstacleTriangle | undefined {
    return this._bestTriangle;
  }

  set bestTriangle(value: ObstacleTriangle | undefined) {
    this._bestTriangle = value;
    // External snapshot commits (e.g. obstacle-lifecycle.ts) mutate triangles
    // in place and then clear bestTriangle; mark bounds dirty so they refresh.
    this.boundsDirty = true;
  }

  updateTriangles(triangles: readonly ObstacleTriangle[]): void {
    this.triangles = triangles;
    this._bestTriangle = undefined;
    this.rebuildBounds();
  }

  private rebuildBounds(): void {
    computeSurfaceBounds(this.triangles, this.bounds);
    this.boundsLength = this.triangles.length;
    this.boundsDirty = false;
  }

  private ensureBounds(): SurfaceBounds {
    if (this.boundsDirty || this.triangles.length !== this.boundsLength) {
      this.rebuildBounds();
    }
    return this.bounds;
  }

  queryBest(origin: Vec3, movement: Vec3, includeWalls: boolean): number {
    this._bestTriangle = undefined;
    const triangles = this.triangles;
    if (triangles.length === 0) return Number.POSITIVE_INFINITY;
    if (rayMissesAabb(origin, movement, this.ensureBounds())) {
      return Number.POSITIVE_INFINITY;
    }
    let bestFraction = Number.POSITIVE_INFINITY;
    for (let i = 0; i < triangles.length; i += 1) {
      const triangle = triangles[i]!;
      if (!includeWalls && Math.abs(triangle.normal.y) < 0.6499999761581421) continue;
      const fraction = rayTriangleFraction(triangle, origin, movement);
      if (fraction === undefined || fraction >= bestFraction) continue;
      this._bestTriangle = triangle;
      bestFraction = fraction;
    }
    return bestFraction;
  }

  buildHit(origin: Vec3, movement: Vec3, fraction: number): ObstacleHit {
    const triangle = this._bestTriangle;
    if (!triangle) throw new Error("ObstacleSurface.buildHit 缺少 best triangle。");
    const hit = this.hit;
    hit.point.x = f32(origin.x + f32(movement.x * fraction));
    hit.point.y = f32(origin.y + f32(movement.y * fraction));
    hit.point.z = f32(origin.z + f32(movement.z * fraction));
    hit.normal.x = triangle.normal.x;
    hit.normal.y = triangle.normal.y;
    hit.normal.z = triangle.normal.z;
    hit.fraction = fraction;
    hit.auxiliaryDirection.x = 0;
    hit.auxiliaryDirection.y = 1;
    hit.auxiliaryDirection.z = 0;
    hit.surfaceVelocity.x = triangle.motion?.x ?? 0;
    hit.surfaceVelocity.y = triangle.motion?.y ?? 0;
    hit.surfaceVelocity.z = triangle.motion?.z ?? 0;
    return hit;
  }

  queryObb(box: unknown): ObstacleOverlap[] {
    const triangles = this.triangles;
    if (triangles.length === 0) return [];
    if (this.isP3553Query && obbMissesAabb(box, this.ensureBounds())) return [];
    const matches: ObstacleOverlap[] = [];
    for (let i = 0; i < triangles.length; i += 1) {
      const triangle = triangles[i]!;
      if (!this.triangleObbQuery(triangle, box)) continue;
      matches.push({
        point: this.isP3553Query ?
          p3553TriangleCentroid(triangle) : legacyCentroid(triangle),
        normal: { ...triangle.normal },
        motion: "motion" in triangle ? { ...triangle.motion } : { x: 0, y: 0, z: 0 },
        velFactor: "velFactor" in triangle ? triangle.velFactor : 1,
        pressMode: triangle.pressMode,
      });
    }
    return matches;
  }
}

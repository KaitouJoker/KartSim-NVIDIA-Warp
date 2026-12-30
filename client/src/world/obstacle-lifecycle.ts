import { ObstacleSurface, type ObstacleTriangle } from "./obstacle-surface";
import type { Vec3 } from "./route";

const f32 = Math.fround;

export interface ObstacleAnimator {
  update(timeMs: number, worldElements: unknown, worldBounds: unknown,
    pairedPosition?: Vec3): void;
  registrationCenter(): Vec3;
  modelRadius(): number;
  updateSnapshot(): ObstacleTriangle[];
}

export interface WorldObstacleHost {
  data: { resourceVersion: string; obstacleAnimators?: readonly ObstacleAnimator[] };
  obstacleClientWorldElements?: unknown;
  obstacleClientWorldBounds?: unknown;
  obstacleKartPaired: boolean;
  obstacleKartPairs: WeakSet<ObstacleAnimator>;
  pendingObstacleTriangles?: ObstacleTriangle[];
  obstacleSurface?: ObstacleSurface;
  triangleObbQuery: (triangle: ObstacleTriangle, box: unknown) => boolean;
}

export function updateWorldObstacles(world: WorldObstacleHost,
  timeMs: number, pairedPosition: Vec3): void {
  const animators = world.data.obstacleAnimators;
  if (!animators?.length) return;
  world.pendingObstacleTriangles = undefined;
  for (const animator of animators) {
    const paired = world.data.resourceVersion === "p3553" ?
      world.obstacleKartPairs.has(animator) : world.obstacleKartPaired;
    animator.update(timeMs, world.obstacleClientWorldElements,
      world.obstacleClientWorldBounds, paired ? pairedPosition : undefined);
  }
}

const pendingScratch = new WeakMap<WorldObstacleHost, ObstacleTriangle[]>();
const cachedSurfaces = new WeakMap<WorldObstacleHost, {
  surface: ObstacleSurface;
  triangles: ObstacleTriangle[];
  p3553: boolean;
}>();

function getScratch(map: WeakMap<WorldObstacleHost, ObstacleTriangle[]>,
  world: WorldObstacleHost): ObstacleTriangle[] {
  let buffer = map.get(world);
  if (!buffer) {
    buffer = [];
    map.set(world, buffer);
  }
  return buffer;
}

/** Captures at most eight nearby animator triangle sets for the next frame. */
export function registerWorldObstaclePair(world: WorldObstacleHost,
  position: Vec3): void {
  const animators = world.data.obstacleAnimators;
  if (!animators?.length) return;
  world.obstacleKartPaired = true;
  const pending = getScratch(pendingScratch, world);
  pending.length = 0;
  let registered = 0;
  for (const animator of animators) {
    if (world.data.resourceVersion === "p3553") {
      world.obstacleKartPairs.add(animator);
    } else if (registered >= 8) break;
    const center = animator.registrationCenter();
    const radius = f32(animator.modelRadius() * 4);
    const dx = f32(center.x - position.x);
    const dy = f32(center.y - position.y);
    const dz = f32(center.z - position.z);
    const distanceSquared = f32(f32(f32(dx * dx) + f32(dz * dz)) + f32(dy * dy));
    if (distanceSquared < f32(radius * radius) && registered < 8) {
      const triangles = animator.updateSnapshot();
      for (let i = 0; i < triangles.length; i += 1) pending.push(triangles[i]!);
      registered += 1;
    }
  }
  world.pendingObstacleTriangles = pending;
}

export function commitWorldObstacleSnapshot(world: WorldObstacleHost): void {
  if (!world.data.obstacleAnimators?.length) return;
  const pending = world.pendingObstacleTriangles;
  if (!pending?.length) {
    const cached = cachedSurfaces.get(world);
    if (cached) {
      cached.triangles.length = 0;
      cached.surface.bestTriangle = undefined;
    }
    world.obstacleSurface = undefined;
    world.pendingObstacleTriangles = undefined;
    return;
  }
  const isP3553 = world.data.resourceVersion === "p3553";
  let cached = cachedSurfaces.get(world);
  if (!cached || cached.surface.triangleObbQuery !== world.triangleObbQuery ||
      cached.p3553 !== isP3553) {
    const triangles: ObstacleTriangle[] = [];
    cached = {
      surface: new ObstacleSurface(triangles, world.triangleObbQuery, isP3553),
      triangles,
      p3553: isP3553,
    };
    cachedSurfaces.set(world, cached);
  }
  const target = cached.triangles;
  target.length = 0;
  for (let i = 0; i < pending.length; i += 1) target.push(pending[i]!);
  cached.surface.bestTriangle = undefined;
  world.obstacleSurface = cached.surface;
  world.pendingObstacleTriangles = undefined;
}

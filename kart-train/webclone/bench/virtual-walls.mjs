// Shared virtual-wall geometry for the section editor and the headless harness.
// A wall is a thin, closed box standing on the road surface.  The editor only
// exports the two base points and the box dimensions; every consumer rebuilds
// the same triangles, so preview and collision cannot quietly differ.

export const VIRTUAL_WALL_VERSION = 1;
export const DEFAULT_WALL_HEIGHT = 1.6;
export const DEFAULT_WALL_THICKNESS = 0.2;
export const DEFAULT_WALL_ROLL = 0;
export const MAX_WALLS = 500;
const MAX_COORDINATE = 100000;
const ROLL_EPSILON = 1e-6;

const finite = value => typeof value === "number" && Number.isFinite(value);
const point = value => Array.isArray(value) && value.length === 3 && value.every(finite);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export function wallSlug(value) {
  const text = String(value ?? "").trim();
  const slug = text.replace(/[^A-Za-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "").slice(0, 32);
  if (slug) return slug;
  // Chinese names are common; keep a stable ASCII ID instead of rejecting them.
  let hash = 2166136261 >>> 0;
  for (const byte of new TextEncoder().encode(text)) {
    hash ^= byte;
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  let encoded = "";
  do { encoded = "0123456789abcdefghijklmnopqrstuvwxyz"[hash % 36] + encoded; hash = Math.floor(hash / 36); }
  while (hash > 0);
  return `w${encoded}`.slice(0, 32);
}

export function virtualMapId(track, slug) {
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/.test(track ?? ""))
    throw new Error("赛道编号无效。");
  return `${track}-vw-${wallSlug(slug)}`;
}

export function virtualMapBase(mapId) {
  const match = /^(.+)-vw-([A-Za-z0-9_-]{1,32})$/.exec(String(mapId ?? ""));
  return match ? { track: match[1], slug: match[2] } : null;
}

function wallNumber(value, name, low, high, fallback) {
  if (value === undefined) value = fallback;
  if (!finite(value) || value < low || value > high)
    throw new Error(`${name} 需要在 ${low} 到 ${high} 之间。`);
  return value;
}

/** Build one wall from two road-surface points.  Heights are metres above each base point. */
export function wallFromPoints(a, b, options = {}) {
  if (!point(a) || !point(b)) throw new Error("虚拟墙两端需要有效的三维坐标。");
  if (Math.abs(a[0]) > MAX_COORDINATE || Math.abs(a[1]) > MAX_COORDINATE ||
      Math.abs(a[2]) > MAX_COORDINATE || Math.abs(b[0]) > MAX_COORDINATE ||
      Math.abs(b[1]) > MAX_COORDINATE || Math.abs(b[2]) > MAX_COORDINATE)
    throw new Error("虚拟墙坐标超出有效范围。");
  const roll = wallNumber(options.roll, "侧倾角", -180, 180, DEFAULT_WALL_ROLL);
  const hasRoll = Math.abs(roll) >= ROLL_EPSILON;
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
  const length = hasRoll ? Math.hypot(dx, dy, dz) : Math.hypot(dx, dz);
  if (length < 0.05) throw new Error("虚拟墙太短了，请拉开两端再放。");
  const wall = {
    id: String(options.id ?? "").slice(0, 64),
    a: [a[0], a[1], a[2]],
    b: [b[0], b[1], b[2]],
    height: wallNumber(options.height, "墙高", 0.1, 20, DEFAULT_WALL_HEIGHT),
    thickness: wallNumber(options.thickness, "墙厚", 0.02, 2, DEFAULT_WALL_THICKNESS),
  };
  if (hasRoll) wall.roll = roll;
  return wall;
}

export function wallLength(wall) {
  const dx = wall.b[0] - wall.a[0], dy = wall.b[1] - wall.a[1], dz = wall.b[2] - wall.a[2];
  return Math.abs(wall.roll ?? 0) >= ROLL_EPSILON ? Math.hypot(dx, dy, dz) : Math.hypot(dx, dz);
}

/** Validate and clone an exported document.  Unknown fields are deliberately dropped. */
export function normalizeWallDocument(input, { track, name } = {}) {
  const source = Array.isArray(input) ? { walls: input } : input;
  if (!source || typeof source !== "object" || !Array.isArray(source.walls))
    throw new Error("虚拟墙文件缺少 walls 数组。");
  if (source.walls.length > MAX_WALLS) throw new Error(`虚拟墙最多 ${MAX_WALLS} 段。`);
  const resolvedTrack = track ?? source.track;
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/.test(resolvedTrack ?? ""))
    throw new Error("虚拟墙文件缺少有效的赛道编号。");
  if (source.track && source.track !== resolvedTrack)
    throw new Error(`虚拟墙文件属于 ${source.track}，不是 ${resolvedTrack}。`);
  const walls = source.walls.map((wall, index) => {
    if (!wall || typeof wall !== "object") throw new Error(`第 ${index + 1} 段虚拟墙无效。`);
    const built = wallFromPoints(wall.a, wall.b, {
      id: wall.id || `w${index + 1}`,
      height: wall.height,
      thickness: wall.thickness,
      roll: wall.roll,
    });
    return built;
  });
  return {
    version: VIRTUAL_WALL_VERSION,
    track: resolvedTrack,
    name: String(name ?? source.name ?? "").slice(0, 80),
    walls,
  };
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function normalize(v) {
  const length = Math.hypot(v[0], v[1], v[2]);
  return length > 0 ? [v[0] / length, v[1] / length, v[2] / length] : [0, 0, 0];
}

/** Local frame vectors for a wall.  When roll is omitted/zero, returns the legacy sheared-vertical frame. */
export function wallFrame(wall) {
  const dx = wall.b[0] - wall.a[0], dy = wall.b[1] - wall.a[1], dz = wall.b[2] - wall.a[2];
  const roll = finite(wall.roll) ? wall.roll : 0;
  if (Math.abs(roll) < ROLL_EPSILON) {
    const length = Math.hypot(dx, dz);
    const along = length > 0 ? [dx / length, 0, dz / length] : [0, 0, 0];
    const side = [-along[2], 0, along[0]];
    return { along, side, up: [0, 1, 0], roll: 0 };
  }
  const along = normalize([dx, dy, dz]);
  const rawSide = cross(along, [0, 1, 0]);
  const vertical = Math.hypot(rawSide[0], rawSide[1], rawSide[2]) < 1e-6;
  const side0 = vertical ? [1, 0, 0] : normalize(rawSide);
  const up0 = normalize(cross(side0, along));
  const sideBase = vertical ? normalize(cross(along, up0)) : side0;
  const r = roll * Math.PI / 180;
  const c = Math.cos(r), s = Math.sin(r);
  const up = [
    up0[0] * c + sideBase[0] * s,
    up0[1] * c + sideBase[1] * s,
    up0[2] * c + sideBase[2] * s,
  ];
  const side = [
    sideBase[0] * c - up0[0] * s,
    sideBase[1] * c - up0[1] * s,
    sideBase[2] * c - up0[2] * s,
  ];
  return { along, side, up, roll };
}

/** Twelve triangles of the closed box, as plain arrays. */
export function wallMeshTriangles(wall) {
  const frame = wallFrame(wall);
  const { along, side, up, roll } = frame;
  const half = wall.thickness / 2, height = wall.height;
  const a0 = wall.a, b0 = wall.b;
  let base, top, faces;
  if (roll === 0) {
    // Preserve exact legacy sheared-vertical arithmetic so existing JSONs stay byte-identical.
    const offset = (p, alongAmount, sideAmount, upAmount) => [
      p[0] + along[0] * alongAmount + side[0] * sideAmount,
      p[1] + upAmount,
      p[2] + along[2] * alongAmount + side[2] * sideAmount,
    ];
    base = [
      offset(a0, 0, half, 0), offset(a0, 0, -half, 0),
      offset(b0, 0, -half, 0), offset(b0, 0, half, 0),
    ];
    top = base.map(p => [p[0], p[1] + height, p[2]]);
    faces = [
      { points: [base[0], base[1], top[1], top[0]], outward: [-along[0], 0, -along[2]] },
      { points: [base[2], base[3], top[3], top[2]], outward: [along[0], 0, along[2]] },
      { points: [base[1], base[2], top[2], top[1]], outward: [-side[0], 0, -side[2]] },
      { points: [base[3], base[0], top[0], top[3]], outward: [side[0], 0, side[2]] },
      { points: [top[0], top[1], top[2], top[3]], outward: [0, 1, 0] },
      { points: [base[3], base[2], base[1], base[0]], outward: [0, -1, 0] },
    ];
  } else {
    const offset = (p, sideAmount, upAmount) => [
      p[0] + side[0] * sideAmount + up[0] * upAmount,
      p[1] + side[1] * sideAmount + up[1] * upAmount,
      p[2] + side[2] * sideAmount + up[2] * upAmount,
    ];
    base = [
      offset(a0, half, 0), offset(a0, -half, 0),
      offset(b0, -half, 0), offset(b0, half, 0),
    ];
    top = [
      offset(a0, half, height), offset(a0, -half, height),
      offset(b0, -half, height), offset(b0, half, height),
    ];
    faces = [
      { points: [base[0], base[1], top[1], top[0]], outward: [-along[0], -along[1], -along[2]] },
      { points: [base[2], base[3], top[3], top[2]], outward: [along[0], along[1], along[2]] },
      { points: [base[1], base[2], top[2], top[1]], outward: [-side[0], -side[1], -side[2]] },
      { points: [base[3], base[0], top[0], top[3]], outward: [side[0], side[1], side[2]] },
      { points: [top[0], top[1], top[2], top[3]], outward: [up[0], up[1], up[2]] },
      { points: [base[3], base[2], base[1], base[0]], outward: [-up[0], -up[1], -up[2]] },
    ];
  }
  const triangles = [];
  for (const face of faces) {
    for (const [i, j, k] of [[0, 1, 2], [0, 2, 3]]) {
      let a = face.points[i], b = face.points[j], c = face.points[k];
      let normal = normalize(cross(sub(b, a), sub(c, a)));
      if (normal[0] * face.outward[0] + normal[1] * face.outward[1] + normal[2] * face.outward[2] < 0) {
        [b, c] = [c, b];
        normal = [-normal[0], -normal[1], -normal[2]];
      }
      triangles.push({ a, b, c, normal });
    }
  }
  return triangles;
}

const WALL_DESCRIPTOR = Object.freeze({ road: Object.freeze({
  text: "", children: Object.freeze([]), attributes: Object.freeze([]),
}) });

/** Collision rows in the shape create-track-world and dump_scene expect. */
export function wallCollisionTriangles(wall) {
  return wallMeshTriangles(wall).map(triangle => ({
    a: { x: triangle.a[0], y: triangle.a[1], z: triangle.a[2] },
    b: { x: triangle.b[0], y: triangle.b[1], z: triangle.b[2] },
    c: { x: triangle.c[0], y: triangle.c[1], z: triangle.c[2] },
    normal: { x: triangle.normal[0], y: triangle.normal[1], z: triangle.normal[2] },
    roadDescriptor: WALL_DESCRIPTOR,
    auxiliaryDirection: { x: 0, y: 1, z: 0 },
  }));
}

/** Append the document's boxes to a road draft before createTrackWorld builds cells. */
export function applyVirtualWalls(road, input, { track } = {}) {
  const document = normalizeWallDocument(input, { track });
  const extra = document.walls.flatMap(wallCollisionTriangles);
  if (!Array.isArray(road.collisionTriangles)) road.collisionTriangles = [];
  road.collisionTriangles = [...road.collisionTriangles, ...extra];
  return { document, added: extra.length };
}

/** Unique line segments for the editor preview. */
export function wallLineSegments(wall) {
  const triangles = wallMeshTriangles(wall);
  const edges = new Map();
  const key = p => p.map(value => value.toFixed(5)).join(",");
  for (const triangle of triangles) {
    for (const [p, q] of [[triangle.a, triangle.b], [triangle.b, triangle.c], [triangle.c, triangle.a]]) {
      const k = [key(p), key(q)].sort().join("|");
      if (!edges.has(k)) edges.set(k, [p, q]);
    }
  }
  return [...edges.values()];
}

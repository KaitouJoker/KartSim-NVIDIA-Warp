/**
 * Live virtual-wall test-driving hook for human TimeAttack (`?vw=<file.json>`).
 *
 * Geometry math is ported verbatim from `kart-train/webclone/bench/virtual-walls.mjs`
 * so rendered debug walls and injected collision boxes match Warp/Node training 1:1.
 * Keep this module self-contained inside `client/` (Docker build context is `./client`).
 */
import {
  BufferGeometry,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
} from "three";
import { Ao as markPostWorldRenderRecord } from "../generated/formats.js";

export const VIRTUAL_WALL_VERSION = 1;
export const DEFAULT_WALL_HEIGHT = 1.6;
export const DEFAULT_WALL_THICKNESS = 0.2;
export const DEFAULT_WALL_ROLL = 0;
export const MAX_WALLS = 500;
const MAX_COORDINATE = 100000;
const ROLL_EPSILON = 1e-6;
const VW_FILENAME_RE = /^[A-Za-z0-9._-]+\.json$/;

export type Vec3Tuple = [number, number, number];

export interface VirtualWall {
  id: string;
  a: Vec3Tuple;
  b: Vec3Tuple;
  height: number;
  thickness: number;
  roll?: number;
}

export interface VirtualWallDocument {
  version: number;
  track: string;
  name: string;
  walls: VirtualWall[];
}

export interface VirtualWallTriangle {
  a: Vec3Tuple;
  b: Vec3Tuple;
  c: Vec3Tuple;
  normal: Vec3Tuple;
}

export interface VirtualWallCollisionTriangle {
  a: { x: number; y: number; z: number };
  b: { x: number; y: number; z: number };
  c: { x: number; y: number; z: number };
  normal: { x: number; y: number; z: number };
  roadDescriptor: typeof WALL_DESCRIPTOR;
  auxiliaryDirection: { x: number; y: number; z: number };
}

export interface VirtualWallOverlayHandle {
  file: string;
  wallCount: number;
  addedTriangles: number;
  document: VirtualWallDocument;
  group: Group;
  dispose(): void;
}

const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

const isPoint = (value: unknown): value is Vec3Tuple =>
  Array.isArray(value) && value.length === 3 && value.every(finite);

export function virtualMapBase(mapId: unknown): { track: string; slug: string } | null {
  const match = /^(.+)-vw-([A-Za-z0-9_-]{1,32})$/.exec(String(mapId ?? ""));
  return match && match[1] && match[2] ? { track: match[1], slug: match[2] } : null;
}

function wallNumber(
  value: unknown,
  name: string,
  low: number,
  high: number,
  fallback: number,
): number {
  const resolved = value === undefined ? fallback : value;
  if (!finite(resolved) || resolved < low || resolved > high) {
    throw new Error(`${name} 需要在 ${low} 到 ${high} 之间。`);
  }
  return resolved;
}

/** Build one wall from two road-surface points. Heights are metres above each base point. */
export function wallFromPoints(
  a: unknown,
  b: unknown,
  options: { id?: unknown; height?: unknown; thickness?: unknown; roll?: unknown } = {},
): VirtualWall {
  if (!isPoint(a) || !isPoint(b)) {
    throw new Error("虚拟墙两端需要有效的三维坐标。");
  }
  if (
    Math.abs(a[0]) > MAX_COORDINATE || Math.abs(a[1]) > MAX_COORDINATE ||
    Math.abs(a[2]) > MAX_COORDINATE || Math.abs(b[0]) > MAX_COORDINATE ||
    Math.abs(b[1]) > MAX_COORDINATE || Math.abs(b[2]) > MAX_COORDINATE
  ) {
    throw new Error("虚拟墙坐标超出有效范围。");
  }
  const roll = wallNumber(options.roll, "侧倾角", -180, 180, DEFAULT_WALL_ROLL);
  const hasRoll = Math.abs(roll) >= ROLL_EPSILON;
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
  const length = hasRoll ? Math.hypot(dx, dy, dz) : Math.hypot(dx, dz);
  if (length < 0.05) {
    throw new Error("虚拟墙太短了，请拉开两端再放。");
  }
  const wall: VirtualWall = {
    id: String(options.id ?? "").slice(0, 64),
    a: [a[0], a[1], a[2]],
    b: [b[0], b[1], b[2]],
    height: wallNumber(options.height, "墙高", 0.1, 20, DEFAULT_WALL_HEIGHT),
    thickness: wallNumber(options.thickness, "墙厚", 0.02, 2, DEFAULT_WALL_THICKNESS),
  };
  if (hasRoll) wall.roll = roll;
  return wall;
}

export function wallLength(wall: VirtualWall): number {
  const dx = wall.b[0] - wall.a[0], dy = wall.b[1] - wall.a[1], dz = wall.b[2] - wall.a[2];
  return Math.abs(wall.roll ?? 0) >= ROLL_EPSILON ? Math.hypot(dx, dy, dz) : Math.hypot(dx, dz);
}

/** Validate and clone an exported document. Unknown fields are deliberately dropped. */
export function normalizeWallDocument(
  input: unknown,
  options: { track?: string; name?: string } = {},
): VirtualWallDocument {
  const source = Array.isArray(input) ? { walls: input } : input;
  if (!source || typeof source !== "object" || !Array.isArray((source as { walls?: unknown }).walls)) {
    throw new Error("虚拟墙文件缺少 walls 数组。");
  }
  const doc = source as { track?: unknown; name?: unknown; walls: unknown[] };
  if (doc.walls.length > MAX_WALLS) {
    throw new Error(`虚拟墙最多 ${MAX_WALLS} 段。`);
  }
  const sourceTrack = typeof doc.track === "string" ? doc.track : undefined;
  const resolvedTrack = options.track ?? sourceTrack;
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/.test(resolvedTrack ?? "")) {
    throw new Error("虚拟墙文件缺少有效的赛道编号。");
  }
  if (sourceTrack && sourceTrack !== resolvedTrack) {
    throw new Error(`虚拟墙文件属于 ${sourceTrack}，不是 ${resolvedTrack}。`);
  }
  const walls = doc.walls.map((entry, index) => {
    if (!entry || typeof entry !== "object") {
      throw new Error(`第 ${index + 1} 段虚拟墙无效。`);
    }
    const wall = entry as { id?: unknown; a?: unknown; b?: unknown; height?: unknown; thickness?: unknown; roll?: unknown };
    return wallFromPoints(wall.a, wall.b, {
      id: wall.id || `w${index + 1}`,
      height: wall.height,
      thickness: wall.thickness,
      roll: wall.roll,
    });
  });
  return {
    version: VIRTUAL_WALL_VERSION,
    track: resolvedTrack!,
    name: String(options.name ?? doc.name ?? "").slice(0, 80),
    walls,
  };
}

function sub(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize(v: Vec3Tuple): Vec3Tuple {
  const length = Math.hypot(v[0], v[1], v[2]);
  return length > 0 ? [v[0] / length, v[1] / length, v[2] / length] : [0, 0, 0];
}

/** Local frame vectors for a wall. When roll is omitted/zero, returns the legacy sheared-vertical frame. */
export function wallFrame(wall: VirtualWall): { along: Vec3Tuple; side: Vec3Tuple; up: Vec3Tuple; roll: number } {
  const dx = wall.b[0] - wall.a[0], dy = wall.b[1] - wall.a[1], dz = wall.b[2] - wall.a[2];
  const roll = finite(wall.roll) ? wall.roll : 0;
  if (Math.abs(roll) < ROLL_EPSILON) {
    const length = Math.hypot(dx, dz);
    const along: Vec3Tuple = length > 0 ? [dx / length, 0, dz / length] : [0, 0, 0];
    const side: Vec3Tuple = [-along[2], 0, along[0]];
    return { along, side, up: [0, 1, 0], roll: 0 };
  }
  const along = normalize([dx, dy, dz]);
  const rawSide = cross(along, [0, 1, 0]);
  const vertical = Math.hypot(rawSide[0], rawSide[1], rawSide[2]) < 1e-6;
  const side0: Vec3Tuple = vertical ? [1, 0, 0] : normalize(rawSide);
  const up0 = normalize(cross(side0, along));
  const sideBase = vertical ? normalize(cross(along, up0)) : side0;
  const r = roll * Math.PI / 180;
  const c = Math.cos(r), s = Math.sin(r);
  const up: Vec3Tuple = [
    up0[0] * c + sideBase[0] * s,
    up0[1] * c + sideBase[1] * s,
    up0[2] * c + sideBase[2] * s,
  ];
  const side: Vec3Tuple = [
    sideBase[0] * c - up0[0] * s,
    sideBase[1] * c - up0[1] * s,
    sideBase[2] * c - up0[2] * s,
  ];
  return { along, side, up, roll };
}

/** Twelve triangles of the closed box, as plain arrays. */
export function wallMeshTriangles(wall: VirtualWall): VirtualWallTriangle[] {
  const { along, side, up, roll } = wallFrame(wall);
  const half = wall.thickness / 2, height = wall.height;
  const a0 = wall.a, b0 = wall.b;
  let base: [Vec3Tuple, Vec3Tuple, Vec3Tuple, Vec3Tuple];
  let top: [Vec3Tuple, Vec3Tuple, Vec3Tuple, Vec3Tuple];
  let faces: Array<{ points: [Vec3Tuple, Vec3Tuple, Vec3Tuple, Vec3Tuple]; outward: Vec3Tuple }>;
  if (roll === 0) {
    // Preserve exact legacy sheared-vertical arithmetic so existing JSONs stay byte-identical.
    const offset = (p: Vec3Tuple, alongAmount: number, sideAmount: number, upAmount: number): Vec3Tuple => [
      p[0] + along[0] * alongAmount + side[0] * sideAmount,
      p[1] + upAmount,
      p[2] + along[2] * alongAmount + side[2] * sideAmount,
    ];
    base = [
      offset(a0, 0, half, 0), offset(a0, 0, -half, 0),
      offset(b0, 0, -half, 0), offset(b0, 0, half, 0),
    ];
    top = [
      [base[0][0], base[0][1] + height, base[0][2]],
      [base[1][0], base[1][1] + height, base[1][2]],
      [base[2][0], base[2][1] + height, base[2][2]],
      [base[3][0], base[3][1] + height, base[3][2]],
    ];
    faces = [
      { points: [base[0], base[1], top[1], top[0]], outward: [-along[0], 0, -along[2]] },
      { points: [base[2], base[3], top[3], top[2]], outward: [along[0], 0, along[2]] },
      { points: [base[1], base[2], top[2], top[1]], outward: [-side[0], 0, -side[2]] },
      { points: [base[3], base[0], top[0], top[3]], outward: [side[0], 0, side[2]] },
      { points: [top[0], top[1], top[2], top[3]], outward: [0, 1, 0] },
      { points: [base[3], base[2], base[1], base[0]], outward: [0, -1, 0] },
    ];
  } else {
    const offset = (p: Vec3Tuple, sideAmount: number, upAmount: number): Vec3Tuple => [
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
  const triangles: VirtualWallTriangle[] = [];
  for (const face of faces) {
    for (const [i, j, k] of [[0, 1, 2], [0, 2, 3]] as const) {
      const a = face.points[i];
      let b = face.points[j];
      let c = face.points[k];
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

const WALL_DESCRIPTOR = Object.freeze({
  road: Object.freeze({
    text: "",
    children: Object.freeze([]),
    attributes: Object.freeze([]),
  }),
});

/** Collision rows in the shape create-track-world and dump_scene expect. */
export function wallCollisionTriangles(wall: VirtualWall): VirtualWallCollisionTriangle[] {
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
export function applyVirtualWalls(
  road: { collisionTriangles?: unknown[] },
  input: unknown,
  options: { track?: string } = {},
): { document: VirtualWallDocument; added: number } {
  const document = normalizeWallDocument(input, options);
  const extra = document.walls.flatMap(wallCollisionTriangles);
  if (!Array.isArray(road.collisionTriangles)) road.collisionTriangles = [];
  road.collisionTriangles = [...road.collisionTriangles, ...extra];
  return { document, added: extra.length };
}

/** Unique line segments for the wireframe preview. */
export function wallLineSegments(wall: VirtualWall): Array<[Vec3Tuple, Vec3Tuple]> {
  const triangles = wallMeshTriangles(wall);
  const edges = new Map<string, [Vec3Tuple, Vec3Tuple]>();
  const key = (p: Vec3Tuple) => p.map(value => value.toFixed(5)).join(",");
  for (const triangle of triangles) {
    for (const [p, q] of [
      [triangle.a, triangle.b],
      [triangle.b, triangle.c],
      [triangle.c, triangle.a],
    ] as const) {
      const k = [key(p), key(q)].sort().join("|");
      if (!edges.has(k)) edges.set(k, [p, q]);
    }
  }
  return [...edges.values()];
}

let activeOverlayCount = 0;

/** Strictly parse `?vw=<basename.json>`. Returns null when absent; throws on invalid values. */
export function parseVirtualWallParam(search?: string): string | null {
  const query = search ?? (typeof globalThis.location?.search === "string"
    ? globalThis.location.search
    : "");
  if (!query || !query.includes("vw=")) return null;
  const raw = new URLSearchParams(query).get("vw");
  if (raw === null || raw.trim() === "") return null;
  const file = raw.trim();
  if (
    !VW_FILENAME_RE.test(file) ||
    file.includes("..") ||
    file.includes("/") ||
    file.includes("\\") ||
    file.includes(":") ||
    file.includes("\0")
  ) {
    throw new Error(`유효하지 않은 ?vw 파일명입니다 (Invalid ?vw filename): ${file}`);
  }
  return file;
}

/** True when a virtual-wall test overlay is mounted or `?vw=` is present in the URL. */
export function isVirtualWallTestActive(search?: string): boolean {
  if (activeOverlayCount > 0) return true;
  const query = search ?? (typeof globalThis.location?.search === "string"
    ? globalThis.location.search
    : "");
  if (!query || !query.includes("vw=")) return false;
  const raw = new URLSearchParams(query).get("vw");
  return raw !== null && raw.trim() !== "";
}

function stripVwSuffix(value: string): string {
  return virtualMapBase(value)?.track ?? value;
}

function normalizeTrackMatchKey(value: string): string {
  // Match regional canonical prefixes used by kart-train (serve.py: tw_, cn_, kr_).
  return stripVwSuffix(value).toLowerCase().replace(/^(?:tw|cn|kr)_/, "");
}

/** Validate that both filename and document `track` match the selected trackId (ignoring -vw- and tw_/cn_/kr_). */
export function resolveVirtualWallTrack(
  file: string,
  rawDoc: unknown,
  selectedTrackId: string,
): string {
  const stem = file.replace(/\.json$/i, "");
  const fileBaseTrack = stripVwSuffix(stem);
  const selectedKey = normalizeTrackMatchKey(selectedTrackId);
  if (normalizeTrackMatchKey(fileBaseTrack) !== selectedKey) {
    throw new Error(
      `가상 벽 트랙 불일치 (Track mismatch): 파일 "${file}" (${fileBaseTrack}) ≠ 선택된 트랙 "${selectedTrackId}".`,
    );
  }
  const sourceTrack =
    rawDoc && typeof rawDoc === "object" && !Array.isArray(rawDoc) &&
    typeof (rawDoc as { track?: unknown }).track === "string"
      ? (rawDoc as { track: string }).track.trim()
      : undefined;
  if (sourceTrack) {
    const docBaseTrack = stripVwSuffix(sourceTrack);
    if (normalizeTrackMatchKey(docBaseTrack) !== selectedKey) {
      throw new Error(
        `가상 벽 트랙 불일치 (Track mismatch): 문서 track="${sourceTrack}" (${docBaseTrack}) ≠ 선택된 트랙 "${selectedTrackId}".`,
      );
    }
    return sourceTrack;
  }
  return fileBaseTrack;
}

/** Build translucent orange debug wall fill + wireframe outline matching `wallMeshTriangles`. */
export function buildVirtualWallDebugGroup(
  walls: readonly VirtualWall[],
  name = "vw-debug-walls",
): Group {
  const group = new Group();
  group.name = name;

  const fillPositions: number[] = [];
  const edgePositions: number[] = [];
  for (const wall of walls) {
    for (const tri of wallMeshTriangles(wall)) {
      fillPositions.push(
        tri.a[0], tri.a[1], tri.a[2],
        tri.b[0], tri.b[1], tri.b[2],
        tri.c[0], tri.c[1], tri.c[2],
      );
    }
    for (const [p, q] of wallLineSegments(wall)) {
      edgePositions.push(p[0], p[1], p[2], q[0], q[1], q[2]);
    }
  }

  const fillGeometry = new BufferGeometry();
  fillGeometry.setAttribute("position", new Float32BufferAttribute(fillPositions, 3));
  const fillMaterial = new MeshBasicMaterial({
    color: 0xf97316,
    opacity: 0.32,
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
    fog: false,
  });
  const fillMesh = new Mesh(fillGeometry, fillMaterial);
  fillMesh.name = `${name}:fill`;
  fillMesh.renderOrder = 2;
  markPostWorldRenderRecord(fillMesh);
  group.add(fillMesh);

  const edgeGeometry = new BufferGeometry();
  edgeGeometry.setAttribute("position", new Float32BufferAttribute(edgePositions, 3));
  const edgeMaterial = new LineBasicMaterial({
    color: 0xfb923c,
    opacity: 0.85,
    transparent: true,
    depthWrite: false,
    fog: false,
  });
  const edgeLines = new LineSegments(edgeGeometry, edgeMaterial);
  edgeLines.name = `${name}:edges`;
  edgeLines.renderOrder = 3;
  markPostWorldRenderRecord(edgeLines);
  group.add(edgeLines);

  return group;
}

function disposeDebugGroup(group: Group): void {
  group.removeFromParent();
  group.traverse(child => {
    const disposable = child as {
      geometry?: { dispose(): void };
      material?: { dispose(): void } | Array<{ dispose(): void }>;
    };
    disposable.geometry?.dispose();
    if (Array.isArray(disposable.material)) {
      for (const mat of disposable.material) mat.dispose();
    } else {
      disposable.material?.dispose();
    }
  });
}

function createVirtualWallBadge(file: string, wallCount: number): HTMLElement | undefined {
  if (typeof document === "undefined" || !document.body) return undefined;
  const el = document.createElement("div");
  el.textContent = `VW TEST: ${file} (${wallCount}개)`;
  el.setAttribute("data-vw-test-badge", "true");
  el.style.cssText = [
    "position:fixed",
    "left:10px",
    "bottom:10px",
    "z-index:99999",
    "pointer-events:none",
    "padding:4px 9px",
    "border-radius:999px",
    "background:rgba(15,10,6,0.78)",
    "border:1px solid rgba(249,115,22,0.85)",
    "color:#fdba74",
    "font:600 11px/1.2 system-ui,-apple-system,sans-serif",
    "letter-spacing:0.02em",
    "white-space:nowrap",
    "box-shadow:0 2px 8px rgba(0,0,0,0.35)",
  ].join(";");
  document.body.appendChild(el);
  return el;
}

/**
 * Fetch `/virtual-walls/<file>`, validate track match, inject collision triangles
 * into `road`, mount the translucent orange debug mesh into `scene`, show a subtle
 * badge, and hook `renderScene.dispose` for idempotent cleanup on race exit/restart.
 */
export async function applyAndAttachVirtualWalls(
  file: string,
  road: { collisionTriangles?: unknown[] },
  selectedTrackId: string,
  scene: { add(object: unknown): void },
  renderScene?: { dispose?: () => void },
): Promise<VirtualWallOverlayHandle> {
  const response = await fetch(`/virtual-walls/${encodeURIComponent(file)}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(
      `가상 벽 파일을 불러올 수 없습니다 (HTTP ${response.status}): /virtual-walls/${file}`,
    );
  }
  let rawDoc: unknown;
  try {
    rawDoc = await response.json();
  } catch (error) {
    throw new Error(
      `가상 벽 JSON 파싱 실패 (${file}): ${error instanceof Error ? error.message : String(error)}`,
    );
  }

  const resolvedTrack = resolveVirtualWallTrack(file, rawDoc, selectedTrackId);
  const { document: wallDoc, added } = applyVirtualWalls(road, rawDoc, { track: resolvedTrack });
  const group = buildVirtualWallDebugGroup(wallDoc.walls, `vw-debug:${file}`);
  scene.add(group);
  const badge = createVirtualWallBadge(file, wallDoc.walls.length);
  activeOverlayCount += 1;

  let disposed = false;
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    activeOverlayCount = Math.max(0, activeOverlayCount - 1);
    disposeDebugGroup(group);
    badge?.remove();
  };

  if (renderScene && typeof renderScene.dispose === "function") {
    const originalDispose = renderScene.dispose.bind(renderScene);
    renderScene.dispose = () => {
      dispose();
      originalDispose();
    };
  }

  return {
    file,
    wallCount: wallDoc.walls.length,
    addedTriangles: added,
    document: wallDoc,
    group,
    dispose,
  };
}

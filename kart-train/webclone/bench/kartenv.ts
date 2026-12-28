// Headless race environment built only from upstream KartSim modules:
// original road extraction, original triangle/OBB test, original route graph,
// original key accumulator and command routing (see timeattack/driving-input-bridge.ts).
// Input is six digital keys per tick, exactly what a keyboard player has.
import { closeSync, existsSync, fstatSync, openSync, readFileSync, readSync } from "node:fs";
import path from "node:path";
import { inflateSync } from "node:zlib";
import { decodeBinaryXml } from "./src/codecs/binary-xml";
import { RhoReader } from "./src/codecs/rho";
import { Rho5Reader } from "./src/codecs/rho5";
import * as formats from "./src/generated/formats.js";
import * as driving from "./src/generated/driving.js";
import { extractTrackRoute, itemGameOnly } from "./src/resources/track-model-admission.ts";
import { isTaiwanTrackFolder, taiwanTrack } from "./src/resources/taiwan-tracks.ts";
import { admitMovingObstacle, isTrackModelNode, trackObjectType, transformObstaclePoint,
  type ObstacleTrackNode } from "./src/resources/moving-obstacle.ts";
import { buildObstacleManager, type ObstacleManager } from "./obstacle-scene";
import { copyEventPoint, type EventLocalPoint } from "./src/vehicle/event-geometry.ts";
import { MovingTrackEvent, type EventSceneNode, type EventTriangleBinding } from "./src/vehicle/moving-track-event.ts";
import { TrackEventOwner } from "./src/vehicle/track-event-owner.ts";
import { createTrackWorld } from "./src/world/create-track-world.ts";
import { installWorldOverrides } from "./src/world/install.ts";
import { StaticTrackSurface } from "./src/world/static-track-surface.ts";
import { MovingTrackSurface } from "./src/world/moving-track-surface.ts";
import { anyRoadIssue, isMovableRoad, movingRoadIssue } from "./src/resources/track-road-descriptor.ts";
import { createPrsRuntime, isTrackPrs, sampleTrackPrs,
  type ParsedTrackPrs, type PrsRuntime, type TrackTransform } from "./src/resources/track-prs-animation.ts";
import { NormalRaceCoordinator } from "./src/vehicle/normal-race-coordinator.ts";
import { WarpNextController, type WarpAction, type WarpConfig } from "./src/vehicle/warp-next-controller.ts";
import { DrivingInputAccumulator, DrivingAction } from "./src/input/driving-input.ts";
import { bundledVehicleSpecCatalog } from "./src/physics/bundled";
import { vehiclePhysicsParameters } from "./src/driving/physics-parameters";
import { defaultCnSpeedType, speedBaseline } from "./src/physics/speed-baseline";
import { speedLevelStartForces } from "./src/physics/body-param";
import { routeSurfaceKind } from "./src/world/route-tag.ts";
import { kartProfile, type KartProfile } from "./kart-profile";
import { applyKartBuild } from "./kart-build";
import { applyFlyingPetAndFinalize } from "./flying-pet";
import { shortestBranchForks } from "./route-shortcuts";
import type { RailRegistry } from "./rail-config";
import { admitStationaryRoads, type StationaryRoadAdmission } from "./stationary-roads";
import { placeAtStart, snapStartToGround } from "./src/timeattack/start-grid";
import { raceStartPosition } from "./src/vehicle/race-start-slots";
import { sampleRoute } from "./src/world/route.ts";
import { applyVirtualWalls } from "./virtual-walls.mjs";

const F: any = formats, D: any = driving;

/**
 * How the dual booster (双喷: a second, stronger stage of a burning booster) gets armed.
 *  "auto"    the player's 自动双重加速 setting, which the game has on by default: the kart arms it by itself.
 *            Training runs like this.
 *  "keys"    the rule of the game's AI 榜, which turns that setting off for every AI run
 *            (client/src/app/race-configuration.ts): only a tap on the booster key while the booster burns arms it.
 *            For replaying a 指法 file the way the AI 榜 drives it.
 *  "assist"  the AI 榜's rule, and the environment taps the booster key itself on the first tick a tap arms the
 *            dual booster. The kart drives as it does with "auto", and the taps are key events like the driver's
 *            own (KartEnv.lastTap): a recorder writes them into the 指法 file, which then drives the same on the AI 榜.
 */
export type DualBoost = "auto" | "keys" | "assist";
const BOOST_TAP = [{ action: DrivingAction.UseItemOrBooster, down: true }, { action: DrivingAction.UseItemOrBooster, down: false }] as const;
/** The same tap while the driver holds the key: let go and press again, so the key ends up held as the driver has it. */
const BOOST_RETAP = [{ action: DrivingAction.UseItemOrBooster, down: false }, { action: DrivingAction.UseItemOrBooster, down: true }] as const;

// The release applies the SpeedType delta in race assembly (`h6`), after the catalog
// builds the car on the CN standard row. The catalog keeps that step out on purpose,
// so the headless environment has to apply the same delta or every other tier drives
// with the standard numbers.
const SPEED_TYPE_FIELDS = [
  "mass", "airFriction", "dragFactor", "forwardAccel", "backwardAccel", "gripBrake", "slipBrake",
  "maxSteerDeg", "steerConstraint", "frontGripFactor", "rearGripFactor", "driftTrigFactor",
  "driftTrigTime", "driftSlipFactor", "driftEscapeForce", "cornerDrawFactor", "driftMaxGauge",
  "transAccelFactor", "boostAccelFactor", "steerLeanFactor", "normalBoosterTime", "teamBoosterTime",
] as const;

/** The `h6` speed delta: the requested tier's fields minus the CN standard row. */
export function speedTypeSpec<T extends Record<string, any>>(spec: T, version: string, speed: number): T {
  const fields: any = speedBaseline(version as any, speed);
  const result: Record<string, any> = { ...spec };
  for (const name of SPEED_TYPE_FIELDS) {
    if (name === "driftMaxGauge" && fields.driftMaxGauge === 1) {
      result[name] = 1;
      continue;
    }
    if ((name === "normalBoosterTime" || name === "teamBoosterTime") && fields[name] === 2_000_000) {
      result[name] = 2_000_000;
      continue;
    }
    const delta = fields[name] - (defaultCnSpeedType as any)[name];
    if (delta !== 0) result[name] = Math.fround(result[name] + delta);
  }
  return result as T;
}

// One physics tick at this game's top speed cannot lose this much route
// distance.  A bigger one-tick drop is the route graph reading a gate it was
// already past (overlapping sections on tracks such as mine_R01), not reversing.
const ROUTE_REWIND_M = 20;

/** True when a one-tick route loss is too large to be driving, and the kart moved forwards. */
export function isGlitchedRouteRewind(beforeDistance: number, afterDistance: number,
  moved: number, along: number): boolean {
  const lost = beforeDistance - afterDistance;
  return lost > ROUTE_REWIND_M && lost > moved + 5 && along > 0;
}

function shortcutBarrierTriangles(road: any): any[] {
  const sample = road.collisionTriangles.find((triangle: any) =>
    Math.abs(triangle.normal.y) > 0.65) ?? road.collisionTriangles[0];
  const point = (p: any) => ({ x: Number(p.x), y: Number(p.y), z: Number(p.z) });
  const barriers: any[] = [];
  for (const fork of shortestBranchForks(road.sections, road.firstSection)) {
    for (const edge of road.sections[fork.section].outgoing) {
      if (edge.section === fork.preferred) continue;
      const gate = edge.gate, normal = gate.normal;
      const length = Math.hypot(normal.x, normal.y, normal.z) || 1;
      const unit = { x: normal.x / length, y: normal.y / length, z: normal.z / length };
      for (const direction of [-1, 1]) {
        const offset = direction * 0.8;
        for (const triangle of gate.triangles ?? []) {
          if (!Array.isArray(triangle) || triangle.length < 3) continue;
          barriers.push({
            a: { ...point(triangle[0]), x: point(triangle[0]).x + unit.x * offset,
              y: point(triangle[0]).y + unit.y * offset, z: point(triangle[0]).z + unit.z * offset },
            b: { ...point(triangle[1]), x: point(triangle[1]).x + unit.x * offset,
              y: point(triangle[1]).y + unit.y * offset, z: point(triangle[1]).z + unit.z * offset },
            c: { ...point(triangle[2]), x: point(triangle[2]).x + unit.x * offset,
              y: point(triangle[2]).y + unit.y * offset, z: point(triangle[2]).z + unit.z * offset },
            normal: { x: unit.x * direction, y: unit.y * direction, z: unit.z * direction },
            roadDescriptor: sample?.roadDescriptor,
            auxiliaryDirection: { x: 0, y: 1, z: 0 },
          });
        }
      }
    }
  }
  return barriers;
}

/**
 * How many moving obstacles of a track the page runs in time attack. The harness simulates them through
 * obstacle-scene.ts, so this is only the reporting number used by track-survey; it no longer blocks a track.
 * pirate_R01 (see CLEAR_OBSTACLE_TRACKS) only counts obstacles close enough to the route: its five are scenery
 * 56-93 m away and never leave their mount, so they are not part of the drivable hazard set.
 */
export function pageMovingObstacles(parsed: any, trackId: string | undefined, sections?: readonly any[]): number {
  const scenery = trackId !== undefined && CLEAR_OBSTACLE_TRACKS.has(trackId) ? sections : undefined;
  let count = 0;
  for (const object of parsed.root?.trackObjects ?? []) {
    if (object.kind !== "ToMovableObject" || itemGameOnly(object)) continue;
    const admitted = admitMovingObstacle(object);
    // An admitted animator without triangles is decoration: the collision surface has nothing to test.
    if (admitted.status !== "admit" || admitted.collisionTriangleCount === 0) continue;
    if (scenery?.length) {
      // Model space is y-up: world x/z are (x, -y) of the node position (moving-obstacle.ts transformObstaclePoint).
      const position = object.object.position as number[];
      const x = position[0]!, z = -position[1]!;
      let nearest = Infinity;
      for (const section of scenery) for (const frame of section.frames) {
        const distance = Math.hypot(frame.position.x - x, frame.position.z - z);
        if (distance < nearest) nearest = distance;
      }
      if (nearest > OBSTACLE_CLEARANCE) continue;
    }
    count++;
  }
  return count;
}

/** Far enough that a kart on the route cannot touch it: half the widest road plus the object's own size and margin. */
const OBSTACLE_CLEARANCE = 40;

/**
 * Tracks whose animated obstacles are verified scenery, so track-survey counts only the ones near the route.
 * Only pirate_R01: measured 2026-11-23, its five obstacles sit 56-93 m from the route and never leave their mount
 * (two are fixed on a wall at normal.y≈0.03). Obstacle physics now loads the rest; this set is not an admission
 * exemption any more.
 */
const CLEAR_OBSTACLE_TRACKS = new Set(["pirate_R01"]);

/**
 * Runtime issues that still block.
 * - `ToMovableObject` with missing/empty/`dummy` type runs as `GoItemDummy` (visual-only no-op).
 * - `ToMovableObject` with `type=mine` / `type=banana` and `ToLucci` are verified TA physics no-ops (`#468`).
 * - `ToMovableObject` with `type=event` is wired via `EventManager` (`GoItemEventObject`, `#469`).
 * - `type=waterMine` and `type=forceZone` stay blocked until Stage 4b-2.
 */
export function blockingRuntimeIssues(parsed: any, issues: readonly string[]): string[] {
  const visualOnly = new Set<string>();
  const allowedMine = new Set<string>();
  const allowedBanana = new Set<string>();
  const allowedEvent = new Set<string>();
  const allowedLucci = new Set<string>();
  for (const object of parsed.root?.trackObjects ?? []) {
    const id = object.name || `#${object.instanceOrdinal}`;
    if (object.kind === "ToLucci") {
      allowedLucci.add(id);
      continue;
    }
    if (object.kind !== "ToMovableObject") continue;
    const raw = object.property?.children
      .find((child: any) => child.name === "object")
      ?.attributes.find((attribute: any) => attribute.name === "type")?.value;
    const terminator = raw?.indexOf("\0") ?? -1;
    const type = raw === undefined ? undefined : raw.slice(0, terminator < 0 ? raw.length : terminator);
    if (type === undefined || type === "" || type === "dummy") visualOnly.add(id);
    else if (type === "mine") allowedMine.add(id);
    else if (type === "banana") allowedBanana.add(id);
    else if (type === "event" && (itemGameOnly(object) || parseEventProjection(object).status === "parsed")) {
      allowedEvent.add(id);
    }
  }
  if (!visualOnly.size && !allowedMine.size && !allowedBanana.size && !allowedEvent.size && !allowedLucci.size) {
    return [...issues];
  }
  return issues.filter(issue => {
    const movable = /^ToMovableObject (.+?) 的 object type=(<missing>|<empty>|dummy|mine|banana|event)(?:\s|$)/.exec(issue);
    if (movable !== null) {
      const [, name, kind] = movable;
      if (kind === "mine") return !allowedMine.has(name!);
      if (kind === "banana") return !allowedBanana.has(name!);
      if (kind === "event") return !allowedEvent.has(name!);
      return !visualOnly.has(name!);
    }
    const lucci = /^ToLucci (.+?) 的 runtime consumer(?:\s|$)/.exec(issue);
    if (lucci !== null) return !allowedLucci.has(lucci[1]!);
    return true;
  });
}

/** exceed: the kart's instant-acceleration gauge (the client's GaugeState action; Space in the user's real-game setup). */
export interface Keys { up?: boolean; down?: boolean; left?: boolean; right?: boolean; drift?: boolean; boost?: boolean; exceed?: boolean }
export interface Obs {
  t: number; x: number; y: number; z: number; fx: number; fz: number; kmh: number;
  lap: number; section: number; gauge: number; nitro: number; boosting: boolean; drifting: boolean;
  exceedGauge: number; exceeding: boolean; transformed: boolean;
  wall: boolean; done: "" | "finished" | "fell" | "stuck"; raceMs: number;
}

export const KEY_ORDER: [keyof Keys, number][] = [
  ["up", DrivingAction.Forward], ["down", DrivingAction.Reverse],
  ["left", DrivingAction.SteerLeft], ["right", DrivingAction.SteerRight],
  ["drift", DrivingAction.Drift], ["boost", DrivingAction.UseItemOrBooster],
  ["exceed", DrivingAction.GaugeState],
];

class TrackWorld {}
installWorldOverrides(TrackWorld);

/**
 * In the client the kart model's animation decides when the kart counts as transformed and feeds that
 * back into physics every frame (timeattack/stage-update.ts: kartView.update -> setAnimationSlot);
 * a transformed kart boosts with TransAccelFactor instead of BoostAccelFactor. Headless there is no
 * model, so this replays the same state machine (generated/library.js, the kart animation's update)
 * with each kart's own clips from the game resources. Missing clips stay missing, as on older models.
 * The lengths matter: after a dual booster the kart stays transformed (state 6) until that clip is over.
 * `python live.py selftest <map>` checks the resource-derived values and the race tick for tick.
 */
const NEXT_STATE: Record<number, number> = { 1: 2, 6: 2, 3: 0, 4: 5 };
class KartAnimation {
  state = 0;
  private enteredAt = 0;
  private override = 0;
  constructor(private readonly clips: Record<number, number>) {}

  private enter(state: number, time: number, duration: number): void {
    if (!(state in this.clips)) return;
    this.state = state; this.enteredAt = time; this.override = duration > 0 ? duration : 0;
  }

  update(time: number, charging: boolean, transformTime: number, dualMode: number, physicsState: number): number {
    if (dualMode === 1 || dualMode === 2) {
      if (charging && this.state === 2) this.enter(4, time, transformTime);
    } else if (physicsState !== 10 && (this.state === 4 || this.state === 5)) this.enter(6, time, 0);
    if (charging && (this.state === 0 || this.state === 3)) this.enter(1, time, transformTime);
    else if (!charging && (this.state === 1 || this.state === 2)) this.enter(3, time, 0);
    if (this.enteredAt === 0) this.enteredAt = time;
    const next = NEXT_STATE[this.state];
    if (this.state in this.clips && next !== undefined && time - this.enteredAt >= (this.override > 0 ? this.override : this.clips[this.state]!))
      this.enter(next, time, 0);
    return this.state;
  }

  enterDualUse(): number {
    if (this.state < 4) this.enter(4, 0, 1);
    return this.state;
  }
}

/** Surface labels the page itself classifies as cosmetics or no-ops (src/world/route-tag.ts). */
const PASSIVE_SURFACES = new Set(["empty", "noop", "rain", "snow", "lensflare", "flash", "shake", "wave", "zoom"]);
/** Route surfaces whose native consumer is wired by this harness (rail config/capture, warpnext, and vehicle modes). */
const HANDLED_SURFACES = new Set([...PASSIVE_SURFACES, "rail", "rail-rain", "warpnext"]);

/** Only license points and unfinished labels still need a consumer this harness lacks. */
export function unsupportedRouteSurfaces(sections: readonly { surface?: string }[],
  allowed: ReadonlySet<string> = new Set()): string[] {
  return [...new Set(sections.map(({ surface }) => surface ? routeSurfaceKind(surface) : undefined)
    .filter((kind): kind is string => !!kind && !HANDLED_SURFACES.has(kind) && !allowed.has(kind)))];
}

export function hasUnsupportedRouteSurface(sections: readonly { surface?: string }[],
  allowed: ReadonlySet<string> = new Set()): boolean {
  return unsupportedRouteSurfaces(sections, allowed).length > 0;
}

function xmlAttr(node: any, name: string): string | undefined {
  if (!node) return undefined;
  const matches = (node.attributes ?? []).filter((item: any) => item.name === name);
  if (matches.length > 1) throw new Error(`${node.name} 含重复 ${name} 属性。`);
  return matches[0]?.value;
}

function xmlBoolAttr(node: any, name: string): boolean {
  const value = xmlAttr(node, name);
  if (value === undefined || value === "false") return false;
  if (value === "true") return true;
  throw new Error(`${node.name} 的 ${name}=${value} 不是 exact boolean。`);
}

/** Parse `<trackInfo><track filename="track"><warp .../></track></trackInfo>` matching vehicle.js:5306-5322,5347-5383. */
export function parseWarpConfig(root: any, filename = "track"): WarpConfig | undefined {
  if (root?.name !== "trackInfo")
    throw new Error(`track config 根节点应为 trackInfo，实际为 ${root?.name}。`);
  const tracks = (root.children ?? []).filter((node: any) => xmlAttr(node, "filename") === filename);
  if (tracks.length > 1) throw new Error(`track config filename=${filename} 匹配不唯一。`);
  const trackNode = tracks[0];
  if (trackNode && trackNode.name !== "track")
    throw new Error(`filename=${filename} 的匹配节点不是 track。`);
  const warps = (trackNode?.children ?? []).filter((node: any) => node.name === "warp");
  if (warps.length > 1) throw new Error(`track config filename=${filename} 含重复 warp。`);
  const warpNode = warps[0];
  if (!warpNode) return undefined;
  const outTime = Number(xmlAttr(warpNode, "outTime") ?? "0");
  const outFovBase = Number(xmlAttr(warpNode, "outFovBase") ?? "0");
  if (!Number.isInteger(outTime) || outTime < 0 || outTime > 4294967295)
    throw new Error(`warp 的 outTime=${outTime} 不是 u32。`);
  if (!Number.isFinite(outFovBase))
    throw new Error(`warp 的 outFovBase=${outFovBase} 不是 finite float。`);
  return {
    inType: xmlAttr(warpNode, "inType"),
    outType: xmlAttr(warpNode, "outType"),
    outTime: outTime >>> 0,
    outFovAdjust: xmlBoolAttr(warpNode, "outFovAdjust"),
    outFovBase: Math.fround(outFovBase),
  };
}

export function parseWarpConfigBytes(bytes: Uint8Array, extension: "bml" | "xml", filename = "track"): WarpConfig | undefined {
  const root = extension === "bml" ? decodeBinaryXml(bytes) : F.x1(bytes).root;
  return parseWarpConfig(root, filename);
}

function findMirrorSite(trackFile: string): string | undefined {
  const candidates: string[] = [];
  if (process.env.KART_RESOURCE_ROOT)
    candidates.push(path.join(process.env.KART_RESOURCE_ROOT, "webclone/site"));
  let folder = path.dirname(path.resolve(trackFile));
  for (let depth = 0; depth < 6; depth++) {
    candidates.push(path.join(folder, "site"), path.join(folder, "webclone/site"));
    const parent = path.dirname(folder);
    if (parent === folder) break;
    folder = parent;
  }
  return candidates.find(candidate => existsSync(path.join(candidate, "__p3553/archive-index")));
}

function archiveFileSource(filePath: string) {
  const readSlice = (start: number, end: number): ArrayBuffer => {
    const fd = openSync(filePath, "r");
    try {
      const bytes = new Uint8Array(end - start);
      readSync(fd, bytes, 0, bytes.length, start);
      return bytes.buffer;
    } finally {
      closeSync(fd);
    }
  };
  const fd = openSync(filePath, "r");
  const size = fstatSync(fd).size;
  closeSync(fd);
  return {
    name: path.basename(filePath),
    size,
    arrayBuffer: async () => readSlice(0, size),
    slice: (start = 0, end = size) => ({ arrayBuffer: async () => readSlice(start, end) }),
  };
}

/** Load sibling track.bml / UTF-16 track.xml warp config from the p3553 mirror; undefined when absent. */
export async function loadWarpConfig(trackFile: string, trackId?: string): Promise<WarpConfig | undefined> {
  const site = findMirrorSite(trackFile);
  if (!site) return undefined;
  const rawTrackId = (trackId || path.basename(trackFile).replace(/-track\.1s$/i, "")).split("-vw-", 1)[0]!;
  const sourceTrackId = rawTrackId.replace(/_rvs$/i, "");
  const index = JSON.parse(inflateSync(readFileSync(path.join(site, "__p3553/archive-index"))).toString("utf8"));

  const rhoEntry = (index.rho as any[]).find(
    (entry: any) => entry.name.toLowerCase() === `track_${sourceTrackId}.rho`.toLowerCase(),
  );
  if (rhoEntry) {
    const matches = (rhoEntry.files ?? []).filter((file: any) => {
      const lower = String(file.path ?? "").toLowerCase();
      return lower === "track.bml" || lower === "track.xml";
    });
    if (matches.length > 1)
      throw new Error(`${sourceTrackId} 的 track config 在容器内不唯一。`);
    const cfg = matches[0];
    if (!cfg) return undefined;
    const source = archiveFileSource(path.join(site, "p3553", rhoEntry.name));
    const bytes = new Uint8Array(await new RhoReader(source as any, rhoEntry).read(cfg.path));
    return parseWarpConfigBytes(bytes, cfg.path.toLowerCase().endsWith(".bml") ? "bml" : "xml", "track");
  }

  const prefix = `track_/${sourceTrackId}/`.toLowerCase();
  const rho5Entry = ((index.rho5 ?? []) as any[]).find((pack: any) =>
    (pack.files ?? []).some((file: any) => {
      const lower = String(file.path ?? "").toLowerCase();
      return lower === `${prefix}track.1s` || lower === `${prefix}track_rvs.1s`;
    }),
  );
  if (!rho5Entry) return undefined;
  const matches = (rho5Entry.files ?? []).filter((file: any) => {
    const lower = String(file.path ?? "").toLowerCase();
    return lower === `${prefix}track.bml` || lower === `${prefix}track.xml`;
  });
  if (matches.length > 1)
    throw new Error(`${sourceTrackId} 的 track config 在容器内不唯一。`);
  const cfg = matches[0];
  if (!cfg) return undefined;
  const parts = [...rho5Entry.parts].sort((a: any, b: any) => a.id - b.id)
    .map((part: any) => archiveFileSource(path.join(site, "p3553", part.name)));
  const bytes = new Uint8Array(await new Rho5Reader(rho5Entry, parts as any).read(cfg.path));
  return parseWarpConfigBytes(bytes, cfg.path.toLowerCase().endsWith(".bml") ? "bml" : "xml", "track");
}

function findNamedSceneNode(node: any, name: string): any | undefined {
  if (!node) return undefined;
  if (node.name === name) return node;
  for (const child of node.children ?? []) {
    const found = findNamedSceneNode(child, name);
    if (found) return found;
  }
  return undefined;
}

/** Matches client/src/vehicle/ready-camera.ts:217-225 & load-track-map.ts:366-370. */
export function hasWarpNextCamera(parsed: any): boolean {
  if (parsed?.root?.kind !== "track") return false;
  const node = findNamedSceneNode(parsed.root.scene, "warpnextcamera_cam");
  if (!node) return false;
  const source = node.camera;
  if (node.className !== "ReCamera" || !source || source.projectionMode !== 0) return false;
  if (source.fieldOfViewController || source.nearClipController || source.farClipController) return false;
  return true;
}

const MR_IDENTITY_BASIS = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

function mrBaseTransform(node: any): TrackTransform {
  const position = Array.from((node.position ?? [0, 0, 0]) as ArrayLike<number>);
  const scale = Array.from((node.scale ?? [1, 1, 1]) as ArrayLike<number>);
  const basis = (node.transform ?? MR_IDENTITY_BASIS) as number[][];
  return { position, scale, basis: basis.map(row => Array.from(row)) };
}

function mrComposeMatrix(transform: TrackTransform): number[] {
  const { position, basis, scale } = transform;
  const [sx, sy, sz] = scale;
  return [
    basis[0]![0]! * sx!, basis[1]![0]! * sx!, basis[2]![0]! * sx!, 0,
    basis[0]![1]! * sy!, basis[1]![1]! * sy!, basis[2]![1]! * sy!, 0,
    basis[0]![2]! * sz!, basis[1]![2]! * sz!, basis[2]![2]! * sz!, 0,
    position[0]!, position[1]!, position[2]!, 1,
  ];
}

function mrMultiplyMatrix(a: number[], b: number[]): number[] {
  const out = new Array<number>(16);
  for (let column = 0; column < 4; column++) {
    for (let row = 0; row < 4; row++) {
      out[column * 4 + row] = a[row]! * b[column * 4]!
        + a[4 + row]! * b[column * 4 + 1]!
        + a[8 + row]! * b[column * 4 + 2]!
        + a[12 + row]! * b[column * 4 + 3]!;
    }
  }
  return out;
}

export interface MovingRoadNodeState {
  readonly node: any;
  readonly base: TrackTransform;
  readonly prs?: ParsedTrackPrs;
  runtime?: PrsRuntime;
  readonly parentIndex: number;
  matrix: number[];
}

export interface MovingRoadManager {
  readonly count: number;
  readonly nodes: readonly MovingRoadNodeState[];
  readonly nodeIndex: ReadonlyMap<object, number>;
  clientWorldElements(node: object): number[] | undefined;
  render(timeMs: number): void;
  reset(world: any, timeMs: number): void;
  update(world: any, timeMs: number): void;
}

/** Matches client/src/vehicle/load-track-map.ts:271-278 moving-road filter. */
export function admitMovingRoads(road: any): {
  movingRoadTriangles: any[];
  staticDeferredRoadTriangles: any[];
  unresolvedRoadIssues: any[];
} {
  const movingRoadTriangles: any[] = [];
  const staticDeferredRoadTriangles: any[] = [];
  const accepted = new Map<any, Set<any>>();
  for (const triangle of road.deferredRoadTriangles ?? []) {
    const { roadDescriptor: descriptor, origin: { mesh } } = triangle;
    if (isMovableRoad(descriptor) && !movingRoadIssue(descriptor, mesh)) {
      movingRoadTriangles.push(triangle);
      let descriptors = accepted.get(mesh);
      if (!descriptors) accepted.set(mesh, descriptors = new Set());
      descriptors.add(descriptor);
    } else {
      staticDeferredRoadTriangles.push(triangle);
    }
  }
  const unresolvedRoadIssues = (road.roadIssues ?? []).filter(
    (issue: any) => !accepted.get(issue.mesh)?.has(issue.descriptor)
      && !!anyRoadIssue(issue.descriptor, issue.mesh),
  );
  return { movingRoadTriangles, staticDeferredRoadTriangles, unresolvedRoadIssues };
}

/** Minimal PRS matrix owner for MovingTrackSurface (only unique ancestor chains). */
export function buildMovingRoadManager(triangles: readonly any[]): MovingRoadManager {
  const nodes: MovingRoadNodeState[] = [];
  const nodeIndex = new Map<object, number>();
  const ensureNode = (meshRef: any): number => {
    const existing = nodeIndex.get(meshRef.node);
    if (existing !== undefined) return existing;
    const parentIndex = meshRef.parent ? ensureNode(meshRef.parent) : -1;
    const node = meshRef.node;
    const prsRaw = node.slotOccurrences?.[1]?.value;
    const prs = prsRaw && isTrackPrs(prsRaw) ? prsRaw : undefined;
    const idx = nodes.length;
    nodes.push({
      node,
      base: mrBaseTransform(node),
      prs,
      runtime: prs ? createPrsRuntime() : undefined,
      parentIndex,
      matrix: [],
    });
    nodeIndex.set(node, idx);
    return idx;
  };
  for (const triangle of triangles) ensureNode(triangle.origin.mesh);
  const render = (timeMs: number) => {
    for (let i = 0; i < nodes.length; i++) {
      const state = nodes[i]!;
      const local = mrComposeMatrix(
        state.prs && state.runtime
          ? sampleTrackPrs(state.prs, state.runtime, timeMs, state.base)
          : state.base,
      );
      state.matrix = state.parentIndex >= 0
        ? mrMultiplyMatrix(nodes[state.parentIndex]!.matrix, local)
        : local;
    }
  };
  return {
    count: triangles.length,
    nodes,
    nodeIndex,
    clientWorldElements(node: object) {
      const idx = nodeIndex.get(node);
      return idx !== undefined ? nodes[idx]!.matrix : undefined;
    },
    render,
    reset(world: any, timeMs: number) {
      for (const state of nodes) {
        if (state.prs) state.runtime = createPrsRuntime();
      }
      render(timeMs);
      world?.movingSurface?.rebase();
    },
    update(world: any, timeMs: number) {
      world?.movingSurface?.update(timeMs);
    },
  };
}

export type ParsedEventProjection =
  | { status: "block"; reason: string }
  | {
      status: "parsed";
      renderRoot: ObstacleTrackNode;
      scalePercent: number | undefined;
      gravity: number | undefined;
      prsNodes: number;
      triangleCount: number;
      triangleBindings: EventTriangleBinding[];
      armedInitial: 1;
      rearmAnchorInitial: "uninitialized-target-heap";
    };

function stripEventNul(value: string): string {
  const terminator = value.indexOf("\0");
  return value.slice(0, terminator < 0 ? value.length : terminator);
}

function isValidEventProperty(value: unknown): value is { name: string; text: string; attributes: { name: string; value: string }[]; children: any[] } {
  if (!value || typeof value !== "object") return false;
  const node = value as any;
  return typeof node.name === "string"
    && typeof node.text === "string"
    && Array.isArray(node.attributes)
    && node.attributes.every((a: any) => a && typeof a.name === "string" && typeof a.value === "string")
    && Array.isArray(node.children)
    && node.children.every(isValidEventProperty);
}

function isValidEventPoint(value: unknown): value is EventLocalPoint {
  return Array.isArray(value) && value.length === 3 && value.every((n: any) => Number.isFinite(n));
}

function eventNodeCull(node: any): number | string {
  const occ = node.slotOccurrences?.[4];
  if (!occ) return node.slots?.[4] === undefined ? 2 : `${node.name || node.className} BackFace property missing occurrence`;
  const val = occ.value;
  return val?.kind === "backface" && Number.isInteger(val.cull) && val.cull >= 0 && val.cull <= 4294967295
    ? val.cull
    : `${node.name || node.className} BackFace property malformed`;
}

function eventMarkerStr(marker: { attributes: Record<string, string> }, key: string): string | undefined {
  const value = marker.attributes[key];
  return value === undefined || value.length === 0 ? undefined : value;
}

function eventMarkerNum(marker: { attributes: Record<string, string> }, key: string): number | undefined {
  const value = eventMarkerStr(marker, key);
  if (value === undefined) return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function eventMarkerInt(marker: { attributes: Record<string, string> }, key: string): number | undefined {
  const value = eventMarkerStr(marker, key);
  if (value === undefined || !/^-?\d+$/.test(value)) return undefined;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) ? parsed : undefined;
}

/** Exact port of client/src/generated/vehicle.js ($k / parseEventProjection) for headless use. */
export function parseEventProjection(object: any): ParsedEventProjection {
  if (trackObjectType(object?.property) !== "event") return { status: "block", reason: "not-event" };
  if (!isTrackModelNode(object?.object)) return { status: "block", reason: "event nested object 不是 Relement" };
  const markers: { name: string; attributes: Record<string, string> }[] = [];
  const bindings: EventTriangleBinding[] = [];
  let prsNodes = 0;
  let error: string | undefined;
  const walk = (node: any, parentHasAdditional: boolean, pathToNode: number[]) => {
    if (error) return;
    if (node.slotOccurrences?.[1]) prsNodes += 1;
    const cull = eventNodeCull(node);
    if (typeof cull === "string") { error = cull; return; }
    if (parentHasAdditional && (node.className === "ReTriList" || node.className === "ReTriStrip")) {
      const vd = node.vertexData;
      if (
        !vd || !Array.isArray(vd.positions) || vd.vertexCount !== vd.positions.length
        || !vd.positions.every(isValidEventPoint)
        || !Array.isArray(vd.indices)
        || !vd.indices.every((i: any) => Number.isInteger(i) && i >= 0 && i <= 65535)
      ) {
        error = `${node.name || node.className} event geometry malformed vertex/index data`;
        return;
      }
      if (node.className === "ReTriList" && vd.indices.length % 3 !== 0) {
        error = `${node.name || node.className} event ReTriList index count malformed`;
        return;
      }
      const triCount = node.className === "ReTriList" ? vd.indices.length / 3 : Math.max(0, vd.indices.length - 2);
      for (let i = 0; i < triCount; i++) {
        const aIdx = vd.indices[node.className === "ReTriList" ? i * 3 : i + (i % 2)];
        let bIdx = vd.indices[node.className === "ReTriList" ? i * 3 + 1 : i + 1 - (i % 2)];
        let cIdx = vd.indices[node.className === "ReTriList" ? i * 3 + 2 : i + 2];
        if (cull === 3) [bIdx, cIdx] = [cIdx, bIdx];
        if (node.className === "ReTriStrip" && (aIdx === bIdx || aIdx === cIdx || bIdx === cIdx)) continue;
        if (vd.positions[aIdx] === undefined || vd.positions[bIdx] === undefined || vd.positions[cIdx] === undefined) {
          error = `${node.name || node.className} event index out of range`;
          return;
        }
        bindings.push({ nodePreorderPath: pathToNode, indices: [aIdx, bIdx, cIdx] });
      }
    }
    const extra = node.additionalProperty;
    if (extra !== undefined && !isValidEventProperty(extra)) {
      error = `${node.name || node.className} event additional property malformed`;
      return;
    }
    extra?.children.forEach((child: any) => {
      const attrs = Object.fromEntries(child.attributes.map((a: any) => [stripEventNul(a.name), stripEventNul(a.value)]));
      markers.push({ name: stripEventNul(child.name), attributes: attrs });
    });
    (node.children ?? []).forEach((child: any, idx: number) => walk(child, extra !== undefined, [...pathToNode, idx]));
  };
  walk(object.object, false, [0]);
  const lastMarker = (name: string) => [...markers].reverse().find(m => m.name === name);
  const effectMarker = lastMarker("effect");
  if (effectMarker) {
    if (
      eventMarkerStr(effectMarker, "model") === undefined
      || eventMarkerStr(effectMarker, "soundName") === undefined
      || eventMarkerInt(effectMarker, "soundType") === undefined
      || eventMarkerInt(effectMarker, "tick") === undefined
      || eventMarkerNum(effectMarker, "distance") === undefined
    ) error ??= "effect marker 字段无效";
  }
  const scaleMarker = lastMarker("scale");
  const scalePercent = scaleMarker ? eventMarkerNum(scaleMarker, "value") : undefined;
  if (scaleMarker && scalePercent === undefined) error ??= "scale marker value 无效";
  const gravityMarker = lastMarker("gravity");
  const gravity = gravityMarker ? eventMarkerNum(gravityMarker, "value") : undefined;
  if (gravityMarker && gravity === undefined) error ??= "gravity marker value 无效";
  const soundMarker = lastMarker("sound");
  if (soundMarker) {
    const parseOptNum = (k: string, def: number) => soundMarker.attributes[k] === undefined ? def : eventMarkerNum(soundMarker, k);
    const parseOptInt = (k: string, def: number) => soundMarker.attributes[k] === undefined ? def : eventMarkerInt(soundMarker, k);
    const panningRaw = soundMarker.attributes.panning;
    const panningOk = panningRaw === undefined || panningRaw === "true" || panningRaw === "false";
    const timeLinesOk = Object.entries(soundMarker.attributes)
      .filter(([k]) => k !== "timeLineOffset" && k.slice(0, 8) === "timeLine")
      .every(([, v]) => /^-?\d+$/.test(v) && Number.isSafeInteger(Number(v)));
    if (
      eventMarkerStr(soundMarker, "filename") === undefined
      || parseOptNum("maxVolume", 1) === undefined
      || parseOptNum("maxRadius", 0) === undefined
      || parseOptNum("minVolume", 0) === undefined
      || parseOptNum("minRadius", 1) === undefined
      || parseOptInt("spacing", 0) === undefined
      || parseOptInt("timeLineOffset", -1) === undefined
      || !panningOk
      || !timeLinesOk
    ) error ??= "sound marker 字段无效";
  }
  if (error) return { status: "block", reason: error };
  return {
    status: "parsed",
    renderRoot: object.object,
    scalePercent,
    gravity,
    prsNodes,
    triangleCount: bindings.length,
    triangleBindings: bindings,
    armedInitial: 1,
    rearmAnchorInitial: "uninitialized-target-heap",
  };
}

interface EventNodeState {
  node: any;
  base: TrackTransform;
  prs?: ParsedTrackPrs;
  runtime?: PrsRuntime;
  children: EventNodeState[];
  matrix: number[];
}

export interface EventManager {
  readonly count: number;
  reset(timeMs: number): void;
  run(world: any, timeMs: number, step: () => void): void;
}

const HEADLESS_EVENT_OPS = {
  transformPoint: (point: EventLocalPoint, matrix: number[]) => transformObstaclePoint(point, matrix),
};

const HEADLESS_EVENT_OWNER_OPS = {
  createAnimator: (root: unknown, projection: any) =>
    new MovingTrackEvent(root as EventSceneNode, projection, HEADLESS_EVENT_OPS),
  copyPosition: copyEventPoint,
};

function buildEventTree(node: any): EventNodeState {
  const prsRaw = node.slotOccurrences?.[1]?.value;
  const prs = prsRaw && isTrackPrs(prsRaw) ? prsRaw : undefined;
  return {
    node,
    base: mrBaseTransform(node),
    prs,
    runtime: prs ? createPrsRuntime() : undefined,
    children: (node.children ?? []).map(buildEventTree),
    matrix: [],
  };
}

function updateEventTree(state: EventNodeState, parent: number[] | undefined, timeMs: number,
  matrices: Map<object, number[]>): void {
  const local = mrComposeMatrix(
    state.prs && state.runtime
      ? sampleTrackPrs(state.prs, state.runtime, timeMs, state.base)
      : state.base,
  );
  state.matrix = parent ? mrMultiplyMatrix(parent, local) : local;
  matrices.set(state.node, state.matrix);
  for (const child of state.children) updateEventTree(child, state.matrix, timeMs, matrices);
}

/** Headless scene + latch manager for GoItemEventObject (effect/sound are no-ops). */
export function buildEventManager(trackObjects: readonly any[]): EventManager {
  const states: { owner: TrackEventOwner<any, (node: EventSceneNode) => number[] | undefined>; root: EventNodeState }[] = [];
  for (const object of trackObjects) {
    if (object.kind !== "ToMovableObject") continue;
    const parsed = parseEventProjection(object);
    if (parsed.status !== "parsed") continue;
    const owner = new TrackEventOwner<any, (node: EventSceneNode) => number[] | undefined>({
      renderRoot: parsed.renderRoot,
      rearmAnchorInitial: parsed.rearmAnchorInitial,
      scalePercent: parsed.scalePercent,
      gravity: parsed.gravity,
      triangleBindings: parsed.triangleBindings,
    } as any, HEADLESS_EVENT_OWNER_OPS);
    states.push({ owner, root: buildEventTree(parsed.renderRoot) });
  }
  const owners = states.map(s => s.owner);
  const nodeMatrices = new Map<object, number[]>();
  const matrixOf = (node: object) => nodeMatrices.get(node);
  let pending: any[] | undefined;
  let active: any[] = [];
  const render = (timeMs: number) => {
    for (const state of states) updateEventTree(state.root, undefined, timeMs, nodeMatrices);
  };
  const resetNode = (state: EventNodeState) => {
    if (state.prs) state.runtime = createPrsRuntime();
    for (const child of state.children) resetNode(child);
  };
  return {
    count: states.length,
    reset(timeMs: number) {
      pending = undefined;
      active = [];
      for (const state of states) {
        state.owner.reset();
        resetNode(state.root);
      }
      render(timeMs);
    },
    run(world: any, timeMs: number, step: () => void) {
      if (!states.length) { step(); return; }
      world.data = { ...world.data, eventRuntimes: owners };
      world.eventClientWorldElements = matrixOf;
      world.pendingEventRuntimes = pending;
      world.activeEventRuntimes = active;
      world.expiredEventEffects = [];
      step();
      pending = world.pendingEventRuntimes;
      active = world.activeEventRuntimes ?? [];
      world.expiredEventEffects = [];
      render(timeMs);
    },
  };
}

export class KartEnv {
  readonly world: any;
  readonly road: any;
  readonly trackId: string;
  readonly laps: number;
  readonly tickMs: number;
  readonly preStartTicks: number;
  booster = false; speedGrade = 7; speedVersion = "国服";
  readonly stationaryRoads: boolean;
  readonly stationaryRoadAdmission: StationaryRoadAdmission[];
  readonly movingRoadTriangles: readonly any[];
  readonly movingRoads?: MovingRoadManager;
  readonly allowedRouteSurfaces: ReadonlySet<string>;
  readonly obstacleObjects: readonly any[];
  readonly obstacles?: ObstacleManager;
  readonly eventObjects: readonly any[];
  readonly events?: EventManager;
  readonly warpConfig?: WarpConfig;
  readonly hasWarpNextCamera: boolean;
  warpNext = new WarpNextController();
  private readonly vehicleArgs: [unknown, unknown];
  readonly profile: KartProfile;
  v: any; coord: any; acc!: DrivingInputAccumulator;
  now = 0; startAt = 0; held: Keys = {}; done: Obs["done"] = ""; raceMs = 0;
  /** Lifetime count of forced resets (fall rescue, rail reset, stall rescue). */
  rescues = 0;
  /** Who arms the dual booster; see DualBoost. */
  readonly dualBoost: DualBoost;
  readonly kartItemId: number;
  readonly flyingPet: number;
  /** Minimum physics ticks (16 ms game time each) a released key must stay up before pressing again (0 = off). */
  readonly minRepressTicks: number;
  readonly repressCooldown = new Int32Array(KEY_ORDER.length);
  /** Key edges actually dispatched on the most recent physics tick, in dispatch order. */
  lastEvents: { action: number; down: boolean }[] = [];
  /** "assist": the key events the environment put in front of the driver's own in the last step(), if any. */
  lastTap?: readonly { action: number; down: boolean }[];
  /** "assist": how many times the environment has tapped the booster key since the race started. */
  taps = 0;
  private lowSpeedResetStartedAt = 0;
  lapTimes: number[] = []; private lastLap = 0; private lastLapAt = 0;
  private readonly visual: { autoChargeLowSpeed: number; driftGaugeReset: boolean; wheelPosition: number;
    transformTime: number; isTransformAutoCharge: boolean };
  private animation!: KartAnimation; private lastPhysicsState = 0;

  /** kartItemId selects an identity from the game's item table. Its localized parameters, model bounds,
   *  engine grade and animations are exported by kart-profiles.ts. engineGrade is a diagnostic override.
   *  kartBuild is the kart's garage build (改装) as a kart-build.ts code; absent or empty is the stock kart. */
  constructor(options: { track: string; trackId?: string; param: string; laps: number; tickMs?: number; speedGrade?: number;
    engineGrade?: number; kartItemId?: number; kartBuild?: string; flyingPet?: number; shortcutWalls?: boolean; booster?: boolean;
    version?: string; stationaryRoads?: boolean; allowRouteSurfaces?: readonly string[]; railConfig?: RailRegistry;
    warpConfig?: WarpConfig;
    virtualWalls?: string; share?: KartEnv; dualBoost?: DualBoost; minRepressTicks?: number }) {
    this.laps = options.laps;
    this.dualBoost = options.dualBoost ?? options.share?.dualBoost ?? "auto";
    this.kartItemId = options.kartItemId ?? options.share?.kartItemId ?? 0;
    this.flyingPet = Math.max(0, Math.trunc(options.flyingPet ?? options.share?.flyingPet ?? 0));
    this.minRepressTicks = Math.max(0, Math.trunc(options.minRepressTicks ?? options.share?.minRepressTicks ?? 0));
    this.trackId = options.trackId ?? "";
    // A race on a shared track runs at that track's tick length unless it names its own (16 ms, or the 8 ms of an 8 ms 指法).
    this.tickMs = options.tickMs ?? options.share?.tickMs ?? 16;
    this.booster = options.booster ?? false;
    this.speedGrade = options.speedGrade ?? 7;
    this.speedVersion = options.version ?? "国服";
    this.stationaryRoads = options.stationaryRoads ?? options.share?.stationaryRoads ?? true;
    this.allowedRouteSurfaces = new Set(options.allowRouteSurfaces ?? options.share?.allowedRouteSurfaces);
    if (options.share) {
      if (this.stationaryRoads !== options.share.stationaryRoads)
        throw new Error("shared environments must use the same stationary-road admission");
      if (this.allowedRouteSurfaces.size !== options.share.allowedRouteSurfaces.size
        || [...this.allowedRouteSurfaces].some(kind => !options.share.allowedRouteSurfaces.has(kind)))
        throw new Error("shared environments must use the same route-surface admission");
      this.stationaryRoadAdmission = options.share.stationaryRoadAdmission;
      this.movingRoadTriangles = options.share.movingRoadTriangles;
      this.movingRoads = options.share.movingRoads;
      // Many races can run on one loaded track: the world only keeps per-vehicle route state.
      this.world = options.share.world; this.road = options.share.road; this.vehicleArgs = options.share.vehicleArgs;
      this.visual = options.share.visual;
      this.profile = options.share.profile;
      this.obstacleObjects = options.share.obstacleObjects;
      this.obstacles = buildObstacleManager(this.obstacleObjects);
      this.eventObjects = options.share.eventObjects;
      this.events = this.eventObjects.length ? buildEventManager(this.eventObjects) : undefined;
      this.warpConfig = options.share.warpConfig;
      this.hasWarpNextCamera = options.share.hasWarpNextCamera;
      this.booster = options.share.booster; this.speedGrade = options.share.speedGrade;
      this.speedVersion = options.share.speedVersion;
      this.preStartTicks = options.share.preStartTicks;
      return;
    }
    const parsed: any = F.y9(new Uint8Array(readFileSync(options.track)));
    const rawTrackId = (this.trackId || options.track.replace(/^.*[\\/]/, "").replace(/-track\.1s$/i, "")).split("-vw-", 1)[0]!;
    const forceReverse = /_rvs$/i.test(rawTrackId);
    const sourceTrackId = forceReverse ? rawTrackId.replace(/_rvs$/i, "") : rawTrackId;
    const consistentUvTangents = taiwanTrack(rawTrackId) !== undefined
      || taiwanTrack(sourceTrackId) !== undefined
      || isTaiwanTrackFolder(rawTrackId)
      || isTaiwanTrackFolder(sourceTrackId);
    const rawRoad: any = extractTrackRoute(parsed, "time-attack", { forceReverse, consistentUvTangents });
    const admission = this.stationaryRoads ? admitStationaryRoads(rawRoad)
      : { road: rawRoad, admitted: [], rejected: [] };
    const road: any = admission.road;
    this.stationaryRoadAdmission = admission.admitted;
    if (options.virtualWalls) {
      const document = JSON.parse(readFileSync(options.virtualWalls, "utf8"));
      applyVirtualWalls(road, document, { track: this.trackId || document?.track });
    }
    if (options.shortcutWalls) road.collisionTriangles = [...road.collisionTriangles, ...shortcutBarrierTriangles(road)];
    const moving = admitMovingRoads(road);
    this.movingRoadTriangles = moving.movingRoadTriangles;
    const runtimeIssues = blockingRuntimeIssues(parsed, road.runtimeIssues);
    if (moving.staticDeferredRoadTriangles.length || moving.unresolvedRoadIssues.length || runtimeIssues.length)
      throw new Error(`track needs consumers this harness does not wire: deferred=${moving.staticDeferredRoadTriangles.length} roadIssues=${moving.unresolvedRoadIssues.length} runtimeIssues=${runtimeIssues.length}`
        + (admission.rejected.length ? `; ${admission.rejected[0]!.mesh}: ${admission.rejected[0]!.reason}` : ""));
    const unsupported = unsupportedRouteSurfaces(road.sections, this.allowedRouteSurfaces);
    if (unsupported.length)
      throw new Error(`track has special route surfaces (${unsupported.join(", ")}); not wired in this harness`);
    this.obstacleObjects = (parsed.root?.trackObjects ?? [])
      .filter((object: any) => object.kind === "ToMovableObject" && !itemGameOnly(object));
    this.obstacles = buildObstacleManager(this.obstacleObjects);
    this.eventObjects = this.obstacleObjects
      .filter((object: any) => trackObjectType(object.property) === "event");
    this.events = this.eventObjects.length ? buildEventManager(this.eventObjects) : undefined;
    this.warpConfig = options.warpConfig;
    this.hasWarpNextCamera = hasWarpNextCamera(parsed);
    this.road = road;
    let renderScene: { clientWorldElements: (node: object) => number[] | undefined } | undefined;
    if (this.movingRoadTriangles.length) {
      this.movingRoads = buildMovingRoadManager(this.movingRoadTriangles);
      this.movingRoads.render(0);
      renderScene = { clientWorldElements: (node: object) => this.movingRoads!.clientWorldElements(node) };
    }
    const group = () => ({ name: "", matrixAutoUpdate: false, matrixWorldNeedsUpdate: false, add() { return undefined; } });
    this.world = createTrackWorld(TrackWorld as any, {
      resourceVersion: "p3553", trackId: "headless", sections: road.sections,
      firstSection: road.firstSection, lastSection: road.lastSection,
      roadIssues: [], deferredRoadTriangles: [], runtimeIssues: [],
      collisionTriangles: road.collisionTriangles,
      movingRoadTriangles: this.movingRoadTriangles.length ? this.movingRoadTriangles : undefined,
      start: road.start, lapTarget: options.laps,
      railConfig: options.railConfig,
      railCaptureDistance: options.warpConfig?.inType === "fairy" ? Math.fround(10) : Math.fround(4),
    } as any, group(), renderScene, undefined, undefined, {
      makeGroup: group, p3553ObbQuery: D.Oo, legacyObbQuery: D.Oo,
      isRailDescriptor: (descriptor: unknown) => !!F.Ri(descriptor),
      movingDescriptorIssue: F.Fl,
      makeStaticSurface: (triangles: any, query: any) => new StaticTrackSurface(triangles, query, {
        p3553ObbQuery: D.Oo, p3553ObbBounds: D.di0, roadDescriptorIssue: F.Vm,
      }),
      makeMovingSurface: (triangles: any, clientWorldElements: any, query: any) =>
        new MovingTrackSurface(triangles, clientWorldElements, query, { p3553ObbQuery: D.Oo }),
      makeObstacleSurface: () => { throw new Error("obstacle not wired"); },
    } as any);

    const kartItemId = options.kartItemId ?? 0;
    const profile = this.profile = kartProfile(kartItemId);
    const identity = { itemId: kartItemId, systemKey: profile.systemKey };
    const spec = bundledVehicleSpecCatalog().createVehicleParameters(
      identity, this.speedGrade, profile.body, this.speedVersion as any);
    this.visual = { ...profile.visual };
    // The game tunes the catalog spec with the garage build (and optional flying pet via LI) before applying the speed tier.
    const finalizedSpec = this.flyingPet > 0
      ? applyFlyingPetAndFinalize(
          spec.spec as any, profile.engineGrade, options.kartBuild, this.speedGrade,
          profile.body, this.flyingPet,
          (value: any) => speedTypeSpec(value, this.speedVersion, this.speedGrade) as any,
          kartItemId,
        )
      : speedLevelStartForces(
          speedTypeSpec(
            applyKartBuild(spec.spec as any, profile.engineGrade, options.kartBuild, this.speedGrade, kartItemId) as any,
            this.speedVersion, this.speedGrade,
          ) as any,
          profile.body, this.speedVersion as any, this.speedGrade,
        );
    this.vehicleArgs = [
      vehiclePhysicsParameters(finalizedSpec as any, this.visual, options.engineGrade ?? profile.engineGrade),
      { ...profile.box },
    ];
  }

  private newVehicle(): any {
    const v: any = new D.AL(this.vehicleArgs[0], this.vehicleArgs[1], this.booster, this.speedGrade === 4);
    // The game's own switch, with the kart exceptions it makes (driving/vehicle-commands.ts). "auto" leaves the
    // vehicle as it is built, which is that switch turned on.
    if (this.dualBoost !== "auto") v.setDualBoostAuto(false, this.kartItemId);
    this.v = v; this.lastTap = undefined;
    return v;
  }

  reset(preStart?: (msToStart: number) => Keys, startSlot?: number): Obs {
    const v: any = this.newVehicle();
    // The page casts down to the road after placing the kart. Even a sub-millimetre difference
    // at the start can eventually change the policy's decisions, so use the same placement owner.
    const stage: any = {
      host: { getPhysics: () => v, getTrack: () => this.world, currentPlayerSlot: 0, session: { ghosts: [] } },
      traceGround: (origin: any, direction: any) => {
        const hit = this.world.rayQuery(origin, direction, false);
        return hit ? { ...hit.point } : undefined;
      },
      snapStartToGround: (point: any) => snapStartToGround(stage, point), seedGhostStart() {},
    };
    if (startSlot === undefined) placeAtStart(stage, { slotOffset: () => 0 });
    else {
      v.resetFromRouteFrame(this.world.getStart());
      v.body.position = raceStartPosition(v.body.position, v.body.right, startSlot, stage.traceGround);
      this.world.resetRouteState(v, v.body.position);
      v.state.trackProgress = this.world.getRouteState(v).distance;
    }
    v.runtime.automaticResetInteractionActive = true;
    v.runtime.interactionActive = true;
    v.runtime.pressProtected1C0 = false;
    v.runtime.fullPhysicsBypass = false;
    this.warpNext.reset();
    v.setRaceMotionLocked(true);
    this.coord = new NormalRaceCoordinator("solo", this.world, v, this.onSurfaceTag,
      { isSoloMode: () => true, isMultiplayerMode: () => false });
    this.acc = new DrivingInputAccumulator();
    this.held = {}; this.repressCooldown.fill(0); this.lastEvents = [];
    this.done = ""; this.raceMs = 0; this.lapTimes = []; this.taps = 0;
    this.lowSpeedResetStartedAt = 0;
    this.animation = new KartAnimation(this.profile.clipMs); this.lastPhysicsState = 0;
    this.now = 10_000;
    // Match the web client's 7000 ms countdown (1 clock-anchor tick + floor(7000 / tickMs)
    // fixed physics ticks: 438 calls = 1 + 437*16 ms = 6992 ms for 16 ms), then synchronizeClock
    // at GO without an extra coordinator step. This keeps sloped start grids settled identically.
    const COUNTDOWN_MS = 7000;
    this.preStartTicks = Math.floor(COUNTDOWN_MS / this.tickMs) + 1;
    this.startAt = this.now + this.preStartTicks * this.tickMs;
    this.obstacles?.reset(this.now + this.tickMs);
    this.events?.reset(this.now + this.tickMs);
    this.movingRoads?.reset(this.world, this.now + this.tickMs);
    // Countdown: motion is locked but keys are already live. preStart gets the ms left until START
    // (0 on the START tick itself), so a driver can press forward exactly on START.
    for (let i = 0; i < this.preStartTicks; i++) {
      this.now += this.tickMs;
      if (preStart) this.applyKeys(preStart(this.startAt - this.now));
      // Countdown locks driving controls, while the page still runs wheel/suspension physics.
      // Merely synchronizing the clock loses the settled ground state on some start grids.
      this.runCoordinator();
    }
    v.setRaceMotionLocked(false);
    v.synchronizeClock(this.now);
    this.lastLap = this.world.getRouteState(v).lap; this.lastLapAt = this.startAt;
    return this.obs(false);
  }

  /** Standing start at an arbitrary pose inside a route section: no countdown, no start boost. */
  resetAt(section: number, frame: { position: unknown; forward: unknown; up: unknown }): Obs {
    const v: any = this.newVehicle();
    v.resetFromRouteFrame({ ...this.world.getStart(), ...frame });
    this.world.resetRouteState(v, v.body.position);
    this.world.warpRouteToSection(v, section);
    this.world.routeStates.set(v, { ...this.world.getRouteState(v), lap: 1 });
    v.state.trackProgress = this.world.getRouteState(v).distance;
    v.runtime.automaticResetInteractionActive = true;
    v.runtime.interactionActive = true;
    v.runtime.pressProtected1C0 = false;
    v.runtime.fullPhysicsBypass = false;
    this.warpNext.reset();
    v.setRaceMotionLocked(true);
    this.coord = new NormalRaceCoordinator("solo", this.world, v, this.onSurfaceTag,
      { isSoloMode: () => true, isMultiplayerMode: () => false });
    this.acc = new DrivingInputAccumulator();
    this.held = {}; this.repressCooldown.fill(0); this.lastEvents = [];
    this.done = ""; this.raceMs = 0; this.lapTimes = []; this.lowSpeedResetStartedAt = 0; this.taps = 0;
    this.animation = new KartAnimation(this.profile.clipMs); this.lastPhysicsState = 0;
    this.now = 10_000;
    this.obstacles?.reset(this.now + this.tickMs);
    this.events?.reset(this.now + this.tickMs);
    this.movingRoads?.reset(this.world, this.now + this.tickMs);
    for (let i = 0; i < 5; i++) { this.now += this.tickMs; v.updateLockedIngameClock(this.now); }
    this.startAt = this.now - 60_000;
    v.setRaceMotionLocked(false);
    v.synchronizeClock(this.now);
    this.lastLap = 1; this.lastLapAt = this.now;
    return this.obs(false);
  }

  /** The time-attack low-height reset: re-enter at the current section's first clear frame. */
  resetFromCurrentSection(): void {
    const previous = this.world.getRouteState(this.v);
    const now = this.now, startAt = this.startAt, lastLap = this.lastLap, lastLapAt = this.lastLapAt;
    const lapTimes = this.lapTimes.slice(), section = previous.section, taps = this.taps;
    const wasHeld: Keys = { ...this.held };
    const savedCooldown = new Int32Array(this.repressCooldown);
    const savedEvents = this.lastEvents.slice();
    const frame = this.road.sections[section]?.frames?.[0];
    if (!frame) { this.done = "fell"; return; }
    this.resetAt(section, { position: frame.position, forward: frame.forward, up: frame.up });
    this.repressCooldown.set(savedCooldown);
    this.lastEvents = savedEvents;
    for (let k = 0; k < KEY_ORDER.length; k++) {
      const [name, action] = KEY_ORDER[k]!;
      if (wasHeld[name]) {
        this.lastEvents.push({ action, down: false });
        if (this.minRepressTicks > 0)
          this.repressCooldown[k] = Math.max(this.repressCooldown[k]!, Math.max(0, this.minRepressTicks - 1));
      }
    }
    const restored = { ...this.world.getRouteState(this.v), lap: previous.lap,
      completedDistance: previous.completedDistance, distance: previous.distance };
    this.world.routeStates.set(this.v, restored);
    this.v.state.trackProgress = restored.distance;
    this.now = now; this.startAt = startAt; this.lastLap = lastLap; this.lastLapAt = lastLapAt;
    this.lapTimes = lapTimes; this.done = ""; this.offRouteBottomTicks = 0; this.taps = taps;
    this.v.synchronizeClock(this.now);
    this.rescues++;
  }

  /**
   * The time the game gives a key event of this tick, which decides whether a press or release of 前进 is still
   * inside the 起步加速 window (START ± 100 ms; a release there starts the start booster over).
   *
   * A player's key is stamped with the frame it is read in, and so is a key of the offline page's AI driver: this
   * tick's time. The AI 榜 replays a 指法 one tick behind that: tick 0 runs in the first frame after START and is
   * stamped START itself (client/src/timeattack/driving-input-bridge.ts, `nowMs - ai.clock.tickMs`). Its window
   * therefore reaches one tick further into the file: at 16 ms, ticks 0 to 6 instead of 0 to 5.
   */
  private commandTime(): number {
    return this.dualBoost === "auto" || this.now <= this.startAt ? this.now : this.now - this.tickMs;
  }

  private route(effect: any): void {
    const v = this.v, snapshot = this.acc.snapshot();
    switch (effect.kind) {
      case "drift-start": case "drift-stop": case "reverse-down": case "reverse-up":
        v.handleDrivingCommand(effect, snapshot); return;
      case "forward-down": case "forward-up":
        v.handleDrivingCommand(effect, snapshot);
        if (Math.abs(this.commandTime() - this.startAt) <= 100) v.startRaceBooster();
        return;
      case "use-item-or-booster":
        v.handleDrivingCommand(effect, snapshot); return;
      case "instant-acceleration":
        if (!v.runtime.raceMotionLocked) v.handleDrivingCommand(effect, snapshot);
        return;
    }
  }

  step(keys: Keys): Obs {
    this.lastTap = undefined;
    this.lastEvents = [];
    if (this.done) return this.obs(false);
    const v = this.v;
    this.now += this.tickMs;
    if (this.dualBoost === "assist") this.lastTap = this.tapDualBooster(keys);
    this.applyKeys(keys);
    return this.advance();
  }

  /**
   * "assist": tap the booster key when the tap arms the dual booster. Dual-booster state 8 says the booster has
   * burnt long enough, the kart is fast enough and nothing has armed it yet (driving/booster-state.ts). A press of
   * the booster key then arms it and does nothing else: a burning booster cannot be started a second time.
   */
  private tapDualBooster(keys: Keys): typeof BOOST_TAP | typeof BOOST_RETAP | undefined {
    const runtime = this.v.runtime;
    if ((runtime.physicsState !== 3 && runtime.physicsState !== 4) || runtime.dualBoosterState !== 8) return undefined;
    if (keys.boost && !this.held.boost) return undefined;  // the driver presses the key on this very tick
    const tap = this.held.boost ? BOOST_RETAP : BOOST_TAP;
    this.acc.dispatch(tap, effect => this.route(effect));
    this.taps++;
    return tap;
  }

  private applyKeys(keys: Keys): void {
    const events: { action: number; down: boolean }[] = [];
    const gated = this.minRepressTicks > 0 && !this.v?.runtime?.raceMotionLocked;
    for (let k = 0; k < KEY_ORDER.length; k++) {
      const [name, action] = KEY_ORDER[k]!;
      const prevHeld = !!this.held[name];
      let want = !!keys[name];
      if (gated && !prevHeld && want && this.repressCooldown[k]! > 0) want = false;
      if (want !== prevHeld) {
        events.push({ action, down: want });
        this.held[name] = want;
        if (gated && !want) this.repressCooldown[k] = this.minRepressTicks;
      }
      if (gated && !this.held[name] && this.repressCooldown[k]! > 0) this.repressCooldown[k]!--;
    }
    this.lastEvents = events;
    if (events.length) this.acc.dispatch(events, effect => this.route(effect));
  }

  private advance(): Obs {
    const v = this.v;
    const routeBefore = this.world.getRouteState(v);
    const positionBefore = { x: v.body.position.x, y: v.body.position.y, z: v.body.position.z };
    const rescuesBefore = this.rescues;
    this.runCoordinator();
    v.updateModeInventory();
    const input = v.consumeKartAnimationInput();
    if (input) {
      // world/kart-presentation-view.ts updateAnimation
      const charging = (this.visual.isTransformAutoCharge && input.displaySpeedKmh > this.visual.autoChargeLowSpeed) ||
        (input.physicsState > 2 && input.physicsState < 12);
      v.setAnimationSlot(this.animation.update(this.now, charging, this.visual.transformTime,
        input.dualMode, input.physicsState));
    }
    // vehicle/kart-booster-effects.ts setState: changing into dual-booster use plays the dual transform.
    const physicsState = v.runtime.physicsState;
    if (physicsState !== this.lastPhysicsState) {
      this.lastPhysicsState = physicsState;
      if (physicsState === 10 && v.runtime.dualBoosterMode === 3) v.setAnimationSlot(this.animation.enterDualUse());
    }
    const wall = !!v.runtime.collisionMotionHit;
    const route = this.world.getRouteState(v);
    if (route.lap !== this.lastLap) {
      if (route.lap > this.lastLap && this.lastLap >= 1) {
        this.lapTimes.push(this.now - this.lastLapAt);
        this.lastLapAt = this.now;
      }
      this.lastLap = route.lap;
      if (route.lap > this.laps) { this.done = "finished"; this.raceMs = this.now - this.startAt; }
    }
    if (!this.done && v.body.position.y < -5) this.resetFromCurrentSection();
    // The game consumes reset-surface requests after each physics step. The
    // request is also used by off-course reset planes, not only rail tracks.
    if (!this.done && v.consumeRailResetRequest()) this.resetFromCurrentSection();
    if (!this.done && !Number.isFinite(v.body.position.x)) this.done = "fell";
    if (!this.done && v.consumeAutomaticResetRequest()) this.done = "stuck";
    if (!this.done) this.applyWarpNextActions(this.warpNext.tick(this.now));
    if (!this.done) {
      const velocity = v.body.linearVelocity;
      const lowSpeedWithThrottle = v.runtime.automaticResetInteractionActive
        && !v.runtime.fullPhysicsBypass
        && (this.held.up || this.held.down)
        && velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z <= 1;
      if (!lowSpeedWithThrottle) this.lowSpeedResetStartedAt = 0;
      else if (!this.lowSpeedResetStartedAt) this.lowSpeedResetStartedAt = this.now;
      else if (this.now - this.lowSpeedResetStartedAt > 2000) {
        this.lowSpeedResetStartedAt = 0;
        this.resetFromCurrentSection();
      }
    }
    this.repairBackwardRouteJump(routeBefore, positionBefore, rescuesBefore);
    return this.obs(wall);
  }

  /** Undo a backwards section transition that contradicts the kart's own movement along the road. */
  private repairBackwardRouteJump(before: any, positionBefore: { x: number; y: number; z: number },
    rescuesBefore: number): void {
    if (this.done || this.rescues !== rescuesBefore) return;
    const after = this.world.getRouteState(this.v);
    if (after.lap !== before.lap || before.distance - after.distance <= ROUTE_REWIND_M) return;
    const section = this.world.sections[before.section];
    if (!section) return;
    const sample = sampleRoute(this.world.sections, before, 0, 0);
    if (!sample.sampled) return;
    const dx = this.v.body.position.x - positionBefore.x;
    const dy = this.v.body.position.y - positionBefore.y;
    const dz = this.v.body.position.z - positionBefore.z;
    const moved = Math.hypot(dx, dy, dz);
    const along = dx * sample.direction.x + dy * sample.direction.y + dz * sample.direction.z;
    // A section-length backward jump while the kart moved forwards along the
    // route is the overlapping-gate false positive; real reversing moves the
    // kart backwards along that same direction.
    if (!isGlitchedRouteRewind(before.distance, after.distance, moved, along)) return;
    const localDistance = Math.min(section.length, before.localDistance + along);
    const restored = { ...before, localDistance,
      distance: Math.fround(before.completedDistance + localDistance) };
    this.world.routeStates.set(this.v, restored);
    this.v.state.trackProgress = restored.distance;
  }

  private onSurfaceTag = (tag: unknown, _frame: unknown): void => {
    if (tag === "warpnext:in:next" && !this.done) {
      this.applyWarpNextActions(this.warpNext.enter(
        tag, this.world.warpNextDestination(this.v), this.now, this.warpConfig,
      ));
    }
  };

  /** Mirrors client/src/timeattack/route-surface-listener.ts:57-84 (headless subset). */
  private applyWarpNextActions(actions: readonly WarpAction[]): void {
    const v = this.v;
    for (const action of actions) {
      if (action.kind === "start-warp-presentation") {
        v.setWarpPresentationActive(true);
        v.setWarpPressProtected(true);
      } else if (action.kind === "teleport") {
        v.completeCheckpointPose(action.frame, action.clearMotion);
        v.setWarpPressProtected(false);
        if (action.clearMotion) this.coord.completeWarpNextRailLanding();
        else this.coord.deferWarpNextRailLanding();
        this.coord.synchronizePositionAnchor();
      } else if (action.kind === "finish-warp-presentation") {
        v.setWarpPresentationActive(false);
        v.setFullPhysicsBypass(false);
        v.restoreResetInteraction();
      }
    }
  }

  private runCoordinator(): void {
    const baseStep = () => {
      this.movingRoads?.update(this.world, this.now);
      this.coord.run(this.now, this.acc.snapshot());
      this.movingRoads?.render(this.now);
    };
    const step = this.events?.count
      ? () => this.events!.run(this.world, this.now, baseStep)
      : baseStep;
    if (this.obstacles) this.obstacles.run(this.world, this.now, step);
    else step();
  }

  obs(wall: boolean): Obs {
    const v = this.v, p = v.body.position, f = v.body.forward, route = this.world.getRouteState(v);
    const max = Math.max(v.tuning.driftMaxGauge, 1);
    return {
      t: (this.now - this.startAt) / 1000, x: p.x, y: p.y, z: p.z, fx: f.x, fz: f.z,
      kmh: v.displaySpeedKmh(), lap: route.lap, section: route.section,
      gauge: (v.runtime.committedGauge + (v.runtime.pendingGauge ?? 0)) / max,
      nitro: v.state.nitro ?? 0, boosting: (v.state.boostTime ?? 0) > 0,
      drifting: !!(v.runtime.activeDrift ?? v.state.activeDrift),
      exceedGauge: v.runtime.instantGauge ?? 0, exceeding: !!v.runtime.instantAccelerationActive,
      transformed: [2, 4, 5, 6].includes(v.runtime.animationSlot),
      wall, done: this.done, raceMs: this.raceMs,
    };
  }
}

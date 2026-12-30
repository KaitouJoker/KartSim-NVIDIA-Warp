import type { AIRaceRequest } from "./ai-race";
import { createFloatingHudPanel, type FloatingHudPanel } from "./ai-hud-chrome";
import { sampleRoute, type Vec3 } from "../world/route";

/** Exact 11-ray layout from kart-train/webclone/warp_env/lidar.py (and kartrl.ts). */
const RAY_DEG = [-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90] as const;
const RAY_COS = RAY_DEG.map(d => Math.cos((d * Math.PI) / 180));
const RAY_SIN = RAY_DEG.map(d => Math.sin((d * Math.PI) / 180));
const RAY_RANGE = RAY_DEG.map(d => (Math.abs(d) >= 60 ? 30 : 80));
const FALL_PROBE_M = 30;
const WALL_ORIGIN_OFFSET_Y = 0.6;
const CLIFF_PROBE_DIST_M = 14;
const CLIFF_CHECK_INDICES = [1, 3, 5, 7, 9] as const; // -60, -25, 0, +25, +60 deg

/** 5 forward centerline/gate samples along the track ahead (metres). */
const GATE_LOOKAHEAD_M = [12, 24, 38, 55, 75] as const;
const GATE_HALF_WIDTH_M = 6.5;
const RANGE_RINGS_M = [10, 20, 40, 80] as const;
const SPOKE_DEG = [-90, -60, -30, 0, 30, 60, 90] as const;
const SPOKE_SIN = SPOKE_DEG.map(d => Math.sin((d * Math.PI) / 180));
const SPOKE_COS = SPOKE_DEG.map(d => Math.cos((d * Math.PI) / 180));
const SPOKE_LEN_M = SPOKE_DEG.map(d => (Math.abs(d) >= 60 ? 30 : 80));
const MAX_OBS_MARKERS = 6;
const MAX_OBS_DIST_M = 120;
const THROTTLE_MS = 33; // ~30 Hz
const BADGE_FONT = "700 9.5px Inter, 'Malgun Gothic', sans-serif";
const BADGE_WIDTH_CACHE_MAX = 512;
const HIT_GLOW_SPRITE_SIZE = 64;
const OBS_GLOW_SPRITE_SIZE = 64;

const LIDAR_STYLE_ID = "ai-lidar-hud-style";

const LIDAR_CSS = `
.ai-xhud[data-hud-id="ai-lidar"] .ai-xhud-body {
  padding: 4px 5px 5px;
}
.ai-lidar-canvas {
  display: block;
  width: 100%;
  height: 222px;
  border-radius: 6px;
  background: #060d12;
  border: 1px solid #ffffff1a;
}
.ai-lidar-legend {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 9px;
  margin-top: 4px;
  font-size: 9px;
  line-height: 1.1;
  color: #8fa6ab;
  white-space: nowrap;
}
.ai-lidar-legend span {
  display: inline-flex;
  align-items: center;
  gap: 3px;
}
.ai-lidar-legend i {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 99px;
}
.ai-lidar-legend i.is-bar {
  width: 10px;
  height: 3px;
  border-radius: 2px;
}
.ai-lidar-legend i.is-diamond {
  width: 6px;
  height: 6px;
  border-radius: 1px;
  transform: rotate(45deg);
}
.ai-lidar-nodata {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 3px;
  min-height: 112px;
  padding: 14px 10px;
  border: 1px dashed rgba(130, 170, 220, 0.28);
  border-radius: 6px;
  background: rgba(8, 14, 24, 0.55);
  text-align: center;
}
.ai-lidar-nodata strong {
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.3px;
  color: #cfe0e3;
}
.ai-lidar-nodata span {
  font-size: 9.5px;
  line-height: 1.35;
  color: #8fa6ab;
}
`;

function ensureLidarStyles(): void {
  if (typeof document === "undefined") return;
  const existing = document.getElementById(LIDAR_STYLE_ID);
  if (existing) {
    if (existing.textContent !== LIDAR_CSS) existing.textContent = LIDAR_CSS;
    return;
  }
  const style = document.createElement("style");
  style.id = LIDAR_STYLE_ID;
  style.textContent = LIDAR_CSS;
  document.head.appendChild(style);
}

/** Continuous proximity color: red (<6m) -> amber (14m) -> green (>=28m). */
function proximityRgb(dist: number): [number, number, number] {
  if (dist <= 6) {
    const t = Math.max(0, dist / 6);
    return [255, Math.round(77 + t * 50), Math.round(79 + t * 20)];
  }
  if (dist <= 18) {
    const t = (dist - 6) / 12;
    return [255, Math.round(127 + t * 82), Math.round(99 + t * 3)];
  }
  const t = Math.min(1, (dist - 18) / 22);
  return [Math.round(255 - t * 150), Math.round(209 + t * 10), Math.round(102 + t * 22)];
}

function rgba(rgb: [number, number, number], a: number): string {
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a.toFixed(3)})`;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

interface RadarGate {
  localRight: number;
  localFwd: number;
  dirRight: number;
  dirFwd: number;
  distM: number;
}

interface RadarObstacle {
  localRight: number;
  localFwd: number;
  velRight: number;
  velFwd: number;
  radius: number;
}

interface RadarObstacleCandidate extends RadarObstacle {
  d2: number;
}

function compareCandidateD2(a: RadarObstacleCandidate, b: RadarObstacleCandidate): number {
  return a.d2 - b.d2;
}

interface ObsTrack {
  x: number;
  z: number;
  ms: number;
  vx: number;
  vz: number;
}

interface LidarFrame {
  dists: Float32Array;
  drops: Uint8Array;
  gates: RadarGate[];
  obstacles: RadarObstacle[];
  forwardDist: number;
  minAllDist: number;
  cliffCount: number;
  speedKmh: number;
  nowMs: number;
  steer: number;
}

class AILidarHud {
  private readonly panel: FloatingHudPanel;
  private readonly noDataEl: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly legendEl: HTMLDivElement;
  private readonly dists = new Float32Array(RAY_DEG.length);
  private readonly drops = new Uint8Array(RAY_DEG.length);
  private readonly hitX = new Float32Array(RAY_DEG.length);
  private readonly hitY = new Float32Array(RAY_DEG.length);
  private readonly obsHistory = new WeakMap<object, ObsTrack>();
  private readonly rayOrigin: Vec3 = { x: 0, y: 0, z: 0 };
  private readonly rayDir: Vec3 = { x: 0, y: 0, z: 0 };
  private readonly gatePool: RadarGate[] = GATE_LOOKAHEAD_M.map(() => ({
    localRight: 0,
    localFwd: 0,
    dirRight: 0,
    dirFwd: 0,
    distM: 0,
  }));
  private readonly gates: RadarGate[] = [];
  private readonly obstaclePool: RadarObstacle[] = Array.from({ length: MAX_OBS_MARKERS }, () => ({
    localRight: 0,
    localFwd: 0,
    velRight: 0,
    velFwd: 0,
    radius: 0,
  }));
  private readonly obstacles: RadarObstacle[] = [];
  private readonly candidatePool: RadarObstacleCandidate[] = [];
  private readonly candidates: RadarObstacleCandidate[] = [];
  private readonly frame: LidarFrame = {
    dists: this.dists,
    drops: this.drops,
    gates: this.gates,
    obstacles: this.obstacles,
    forwardDist: 0,
    minAllDist: 30,
    cliffCount: 0,
    speedKmh: 0,
    nowMs: 0,
    steer: 0,
  };
  private readonly badgeWidthCache = new Map<string, number>();
  private readonly hitGlowSpriteCache = new Map<number, HTMLCanvasElement>();
  private readonly sectorGradients: Array<CanvasGradient | null> = new Array(RAY_DEG.length - 1).fill(null);
  private readonly sectorGradKeys = new Int32Array(RAY_DEG.length - 1).fill(-1);
  private sectorGradCssW = -1;
  private sectorGradCssH = -1;
  private sectorGradCx = -1;
  private sectorGradCy = -1;
  private ctx: CanvasRenderingContext2D | null = null;
  private obsGlowSprite: HTMLCanvasElement | null = null;
  private headlightSprite: HTMLCanvasElement | null = null;
  private headlightSpriteDpr = -1;
  private bgCanvas: HTMLCanvasElement | null = null;
  private bgCtx: CanvasRenderingContext2D | null = null;
  private bgCssW = -1;
  private bgCssH = -1;
  private bgEffDpr = -1;
  private resizeObserver: ResizeObserver | null = null;
  private canvasCssW = 0;
  private canvasCssH = 0;
  private lastSampleMs = -Infinity;
  private lastScale = -1;
  private lastEffDpr = -1;
  private showingNoData: boolean | null = null;
  private disposed = false;

  constructor() {
    ensureLidarStyles();
    this.panel = createFloatingHudPanel({
      id: "ai-lidar",
      title: "AI 라이다 · 전방 게이트",
      storageKey: "kart.aiLidarHud.v1",
      defaultCorner: "bottom-left",
      defaultOffsetX: 16,
      defaultOffsetY: 220,
      defaultWidth: 270,
      showButtonLabel: "라이다",
      showButtonIndex: 0,
      defaultHidden: true,
    });

    this.noDataEl = document.createElement("div");
    this.noDataEl.className = "ai-lidar-nodata";
    this.noDataEl.style.display = "none";
    const noDataTitle = document.createElement("strong");
    noDataTitle.textContent = "No Data";
    const noDataHint = document.createElement("span");
    noDataHint.textContent = "OBS 데이터 없음 (.zip 필요)";
    this.noDataEl.append(noDataTitle, noDataHint);

    this.canvas = document.createElement("canvas");
    this.canvas.className = "ai-lidar-canvas";

    this.legendEl = document.createElement("div");
    this.legendEl.className = "ai-lidar-legend";
    this.legendEl.innerHTML =
      `<span><i style="background:linear-gradient(90deg,#ff4d4f,#ffd166,#69db7c);width:16px;border-radius:3px"></i>벽 거리</span>` +
      `<span><i class="is-bar" style="background:#5ec8ff"></i>게이트</span>` +
      `<span><i style="background:#ff9f43"></i>장애물</span>` +
      `<span><i class="is-diamond" style="background:#e599f7"></i>낙하</span>`;

    this.panel.body.append(this.noDataEl, this.canvas, this.legendEl);

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(entries => {
        const entry = entries[0];
        if (!entry) return;
        const nextW = entry.contentRect.width;
        const nextH = entry.contentRect.height;
        if (nextW !== this.canvasCssW || nextH !== this.canvasCssH) {
          this.clearSectorGradients();
        }
        this.canvasCssW = nextW;
        this.canvasCssH = nextH;
      });
      this.resizeObserver.observe(this.canvas);
    }
  }

  private clearSectorGradients(): void {
    this.sectorGradients.fill(null);
    this.sectorGradKeys.fill(-1);
    this.sectorGradCssW = -1;
    this.sectorGradCssH = -1;
    this.sectorGradCx = -1;
    this.sectorGradCy = -1;
  }

  private computeEffDpr(): number {
    const baseDpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    const scale = this.panel.getScale();
    return Math.min(4, Math.max(1, baseDpr) * Math.max(1, scale));
  }

  private setNoDataMode(noData: boolean): void {
    if (this.showingNoData === noData) return;
    this.showingNoData = noData;
    this.noDataEl.style.display = noData ? "flex" : "none";
    this.canvas.style.display = noData ? "none" : "block";
    this.legendEl.style.display = noData ? "none" : "flex";
    if (!noData) {
      this.lastSampleMs = -Infinity;
    }
  }

  update(host: any, effectiveNowMs: number, hasData = true): void {
    if (this.disposed) return;
    this.setNoDataMode(!hasData);
    if (!hasData || this.panel.isHidden()) return;
    const scale = this.panel.getScale();
    const effDpr = this.computeEffDpr();
    const scaleChanged = scale !== this.lastScale || effDpr !== this.lastEffDpr;
    if (!scaleChanged && effectiveNowMs >= this.lastSampleMs && effectiveNowMs - this.lastSampleMs < THROTTLE_MS) {
      return;
    }
    this.lastScale = scale;
    this.lastEffDpr = effDpr;
    this.lastSampleMs = effectiveNowMs;

    const frame = this.sample(host, effectiveNowMs);
    if (!frame) {
      this.drawEmpty();
      return;
    }
    this.draw(frame);
  }

  private sample(host: any, effectiveNowMs: number): LidarFrame | undefined {
    const physics = host?.getPhysics?.();
    const track = host?.getTrack?.();
    const body = physics?.body;
    if (!body?.position || !body?.forward || !body?.right || typeof track?.rayQuery !== "function") {
      return undefined;
    }

    const p: Vec3 = body.position;
    const fwd: Vec3 = body.forward;
    const right: Vec3 = body.right;

    const fh = Math.hypot(fwd.x, fwd.z) || 1;
    const fx = fwd.x / fh;
    const fz = fwd.z / fh;
    const rh = Math.hypot(right.x, right.z) || 1;
    const rx = right.x / rh;
    const rz = right.z / rh;

    // 1. Ground probe matching lidar.py: (p.x, p.y + 1.0, p.z) downward 30m
    let groundY = p.y;
    const origin = this.rayOrigin;
    const dir = this.rayDir;
    try {
      origin.x = p.x;
      origin.y = p.y + 1.0;
      origin.z = p.z;
      dir.x = 0;
      dir.y = -FALL_PROBE_M;
      dir.z = 0;
      const groundHit = track.rayQuery(origin, dir, false);
      if (groundHit && typeof groundHit.fraction === "number" && groundHit.fraction <= 1) {
        groundY = p.y + 1.0 - FALL_PROBE_M * groundHit.fraction;
      }
    } catch { /* fallback to p.y */ }

    origin.x = p.x;
    origin.y = groundY + WALL_ORIGIN_OFFSET_Y;
    origin.z = p.z;
    this.drops.fill(0);

    let minAllDist = Number.POSITIVE_INFINITY;
    let forwardDist = RAY_RANGE[5]!;
    let cliffCount = 0;

    // 2. 11-ray wall LiDAR (static + moving + dynamic obstacle surfaces)
    dir.y = 0;
    for (let i = 0; i < RAY_DEG.length; i += 1) {
      const c = RAY_COS[i]!;
      const s = RAY_SIN[i]!;
      const dx = fx * c + rx * s;
      const dz = fz * c + rz * s;
      const maxRange = RAY_RANGE[i]!;
      let dist = maxRange;
      try {
        dir.x = dx * maxRange;
        dir.z = dz * maxRange;
        const hit = track.rayQuery(origin, dir, true);
        if (hit && typeof hit.fraction === "number" && hit.fraction >= 0 && hit.fraction <= 1) {
          dist = maxRange * hit.fraction;
        }
      } catch { /* keep maxRange */ }
      this.dists[i] = dist;
      if (dist < minAllDist) minAllDist = dist;
      if (i === 5) forwardDist = dist;
    }

    // 3. Cheap vertical cliff/drop probes along 5 forward/angled rays (1 grid cell each!)
    origin.y = groundY + 3.0;
    dir.x = 0;
    dir.y = -7.0;
    dir.z = 0;
    for (const idx of CLIFF_CHECK_INDICES) {
      const dist = this.dists[idx]!;
      const probeDist = Math.min(CLIFF_PROBE_DIST_M, dist * 0.85);
      if (probeDist < 2) continue;
      const c = RAY_COS[idx]!;
      const s = RAY_SIN[idx]!;
      origin.x = p.x + (fx * c + rx * s) * probeDist;
      origin.z = p.z + (fz * c + rz * s) * probeDist;
      try {
        const floorHit = track.rayQuery(origin, dir, false);
        if (!floorHit || !(floorHit.fraction <= 1)) {
          this.drops[idx] = 1;
          cliffCount += 1;
        }
      } catch { /* ignore */ }
    }

    // 4. 5 forward gate ribbons via sampleRoute()
    const gates = this.gates;
    gates.length = 0;
    const sections = track.sections;
    if (Array.isArray(sections) && sections.length > 0 && typeof track.getRouteState === "function") {
      try {
        const routeState = track.getRouteState(physics);
        if (
          routeState &&
          typeof routeState.section === "number" &&
          routeState.section >= 0 &&
          routeState.section < sections.length
        ) {
          for (let g = 0; g < GATE_LOOKAHEAD_M.length; g += 1) {
            const distM = GATE_LOOKAHEAD_M[g]!;
            const sample = sampleRoute(sections, routeState, distM);
            if (sample.sampled) {
              const relX = sample.point.x - p.x;
              const relZ = sample.point.z - p.z;
              const dh = Math.hypot(sample.direction.x, sample.direction.z) || 1;
              const dfx = sample.direction.x / dh;
              const dfz = sample.direction.z / dh;
              const gate = this.gatePool[g]!;
              gate.localRight = relX * rx + relZ * rz;
              gate.localFwd = relX * fx + relZ * fz;
              gate.dirRight = dfx * rx + dfz * rz;
              gate.dirFwd = dfx * fx + dfz * fz;
              gate.distM = distM;
              gates.push(gate);
            }
          }
        }
      } catch { /* track may lack outgoing edges near end */ }
    }

    // 5. Up to 6 nearest dynamic obstacles within 120m with tracked velocity vectors
    const obstacles = this.obstacles;
    obstacles.length = 0;
    const animators = track.data?.obstacleAnimators;
    if (Array.isArray(animators) && animators.length > 0) {
      const candidates = this.candidates;
      candidates.length = 0;
      const maxD2 = MAX_OBS_DIST_M * MAX_OBS_DIST_M;
      for (const anim of animators) {
        if (!anim || typeof anim !== "object" || typeof anim.registrationCenter !== "function") continue;
        try {
          const center: Vec3 = anim.registrationCenter();
          let vx = 0;
          let vz = 0;
          const prev = this.obsHistory.get(anim);
          if (prev) {
            const dt = (effectiveNowMs - prev.ms) / 1000;
            if (dt > 0.01 && dt < 0.5) {
              const rvx = (center.x - prev.x) / dt;
              const rvz = (center.z - prev.z) / dt;
              if (Math.hypot(rvx, rvz) < 80) {
                vx = prev.vx * 0.45 + rvx * 0.55;
                vz = prev.vz * 0.45 + rvz * 0.55;
              }
            }
            prev.x = center.x;
            prev.z = center.z;
            prev.ms = effectiveNowMs;
            prev.vx = vx;
            prev.vz = vz;
          } else {
            this.obsHistory.set(anim, { x: center.x, z: center.z, ms: effectiveNowMs, vx, vz });
          }

          const relX = center.x - p.x;
          const relZ = center.z - p.z;
          const d2 = relX * relX + relZ * relZ;
          if (d2 > maxD2) continue;
          const radius = typeof anim.modelRadius === "function" ? Math.max(1.2, Number(anim.modelRadius()) || 2) : 2;
          const candIdx = candidates.length;
          let cand = this.candidatePool[candIdx];
          if (!cand) {
            cand = { localRight: 0, localFwd: 0, velRight: 0, velFwd: 0, radius: 0, d2: 0 };
            this.candidatePool.push(cand);
          }
          cand.localRight = relX * rx + relZ * rz;
          cand.localFwd = relX * fx + relZ * fz;
          cand.velRight = vx * rx + vz * rz;
          cand.velFwd = vx * fx + vz * fz;
          cand.radius = radius;
          cand.d2 = d2;
          candidates.push(cand);
        } catch { /* ignore individual animator error */ }
      }
      candidates.sort(compareCandidateD2);
      const count = Math.min(MAX_OBS_MARKERS, candidates.length);
      for (let i = 0; i < count; i += 1) {
        const c = candidates[i]!;
        const dst = this.obstaclePool[i]!;
        dst.localRight = c.localRight;
        dst.localFwd = c.localFwd;
        dst.velRight = c.velRight;
        dst.velFwd = c.velFwd;
        dst.radius = c.radius;
        obstacles.push(dst);
      }
    }

    const speedKmh = Number(physics?.displaySpeedKmh?.() ?? 0);
    const steer = Number(physics?.state?.steering ?? 0);

    const frame = this.frame;
    frame.forwardDist = forwardDist;
    frame.minAllDist = Number.isFinite(minAllDist) ? minAllDist : 30;
    frame.cliffCount = cliffCount;
    frame.speedKmh = Number.isFinite(speedKmh) ? speedKmh : 0;
    frame.nowMs = effectiveNowMs;
    frame.steer = Number.isFinite(steer) ? Math.max(-1, Math.min(1, steer)) : 0;
    return frame;
  }

  private prepareCanvas(): { ctx: CanvasRenderingContext2D; cssW: number; cssH: number; effDpr: number } | undefined {
    const canvas = this.canvas;
    let cssW = this.canvasCssW;
    let cssH = this.canvasCssH;
    if (cssW <= 0 || cssH <= 0) {
      cssW = canvas.clientWidth;
      cssH = canvas.clientHeight;
      if (cssW <= 0 || cssH <= 0) return undefined;
      this.canvasCssW = cssW;
      this.canvasCssH = cssH;
    }

    const effDpr = this.computeEffDpr();
    const width = Math.round(cssW * effDpr);
    const height = Math.round(cssH * effDpr);
    if (canvas.width !== width || canvas.height !== height) {
      this.clearSectorGradients();
    }
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;

    let ctx = this.ctx;
    if (!ctx) {
      ctx = canvas.getContext("2d");
      if (!ctx) return undefined;
      this.ctx = ctx;
    }
    ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    return { ctx, cssW, cssH, effDpr };
  }

  private ensureBgCache(cssW: number, cssH: number, effDpr: number): HTMLCanvasElement | null {
    if (
      this.bgCanvas &&
      this.bgCssW === cssW &&
      this.bgCssH === cssH &&
      this.bgEffDpr === effDpr
    ) {
      return this.bgCanvas;
    }
    const bgCanvas = this.bgCanvas ?? document.createElement("canvas");
    const width = Math.round(cssW * effDpr);
    const height = Math.round(cssH * effDpr);
    bgCanvas.width = width;
    bgCanvas.height = height;
    let ctx = this.bgCtx;
    if (!ctx || bgCanvas !== this.bgCanvas) {
      ctx = bgCanvas.getContext("2d");
      if (!ctx) return null;
      this.bgCtx = ctx;
    }

    ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    const cx = cssW * 0.5;
    const cy = cssH * 0.87;
    const maxDisplayM = 80;
    const pxPerM = (cssH * 0.81) / maxDisplayM;

    // Deep radar backdrop gradient
    const bg = ctx.createRadialGradient(cx, cy, 8, cx, cy, cssH * 0.92);
    bg.addColorStop(0, "#112430");
    bg.addColorStop(0.55, "#08121a");
    bg.addColorStop(1, "#04090e");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    // Subtle concentric range rings (10/20/40/80m) + polar grid ticks
    ctx.textAlign = "left";
    ctx.font = "8.5px Inter, 'Malgun Gothic', sans-serif";
    for (const r of RANGE_RINGS_M) {
      const rp = r * pxPerM;
      ctx.strokeStyle = r === 20 || r === 40 ? "#7fc8ff22" : "#7fc8ff14";
      ctx.lineWidth = r === 80 ? 1.1 : 0.8;
      ctx.setLineDash(r === 10 ? [2, 3] : []);
      ctx.beginPath();
      ctx.arc(cx, cy, rp, Math.PI, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      if (r >= 20) {
        ctx.fillStyle = "#6c8c99aa";
        ctx.fillText(`${r}m`, cx + rp * 0.707 + 2, cy - rp * 0.707 + 2);
      } else {
        ctx.fillStyle = "#6c8c9988";
        ctx.fillText(`${r}`, cx + rp * 0.707 + 2, cy - rp * 0.707 + 2);
      }
    }

    // Subtle radial angle spokes for +/-90, +/-60, +/-30, 0 deg
    ctx.strokeStyle = "#ffffff0d";
    ctx.lineWidth = 0.8;
    for (let i = 0; i < SPOKE_DEG.length; i += 1) {
      const len = SPOKE_LEN_M[i]! * pxPerM;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + SPOKE_SIN[i]! * len, cy - SPOKE_COS[i]! * len);
      ctx.stroke();
    }

    // Heading cone behind forward rays (subtle cyan beam)
    const coneLen = 78 * pxPerM;
    const coneRad = (14 * Math.PI) / 180;
    const coneGrad = ctx.createRadialGradient(cx, cy, 4, cx, cy, coneLen);
    coneGrad.addColorStop(0, "rgba(127, 200, 255, 0.16)");
    coneGrad.addColorStop(0.5, "rgba(127, 200, 255, 0.05)");
    coneGrad.addColorStop(1, "rgba(127, 200, 255, 0)");
    ctx.fillStyle = coneGrad;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, coneLen, -Math.PI * 0.5 - coneRad, -Math.PI * 0.5 + coneRad);
    ctx.closePath();
    ctx.fill();

    this.bgCanvas = bgCanvas;
    this.bgCssW = cssW;
    this.bgCssH = cssH;
    this.bgEffDpr = effDpr;
    return bgCanvas;
  }

  private getHitGlowSprite(rgb: [number, number, number]): HTMLCanvasElement {
    const rq = rgb[0] >> 2;
    const gq = rgb[1] >> 2;
    const bq = rgb[2] >> 2;
    const key = (rq << 12) | (gq << 6) | bq;
    let sprite = this.hitGlowSpriteCache.get(key);
    if (sprite) return sprite;
    sprite = document.createElement("canvas");
    sprite.width = HIT_GLOW_SPRITE_SIZE;
    sprite.height = HIT_GLOW_SPRITE_SIZE;
    const sctx = sprite.getContext("2d");
    if (sctx) {
      const half = HIT_GLOW_SPRITE_SIZE * 0.5;
      const qRgb: [number, number, number] = [rq << 2, gq << 2, bq << 2];
      const g = sctx.createRadialGradient(half, half, 2, half, half, half);
      g.addColorStop(0, rgba(qRgb, 0.9));
      g.addColorStop(0.5, rgba(qRgb, 0.32));
      g.addColorStop(1, rgba(qRgb, 0));
      sctx.fillStyle = g;
      sctx.fillRect(0, 0, HIT_GLOW_SPRITE_SIZE, HIT_GLOW_SPRITE_SIZE);
    }
    this.hitGlowSpriteCache.set(key, sprite);
    return sprite;
  }

  private getObsGlowSprite(): HTMLCanvasElement {
    if (this.obsGlowSprite) return this.obsGlowSprite;
    const sprite = document.createElement("canvas");
    sprite.width = OBS_GLOW_SPRITE_SIZE;
    sprite.height = OBS_GLOW_SPRITE_SIZE;
    const sctx = sprite.getContext("2d");
    if (sctx) {
      const half = OBS_GLOW_SPRITE_SIZE * 0.5;
      const og = sctx.createRadialGradient(half, half, 1, half, half, half);
      og.addColorStop(0, "rgba(255, 169, 77, 0.65)");
      og.addColorStop(0.7, "rgba(255, 146, 43, 0.28)");
      og.addColorStop(1, "rgba(255, 146, 43, 0)");
      sctx.fillStyle = og;
      sctx.fillRect(0, 0, OBS_GLOW_SPRITE_SIZE, OBS_GLOW_SPRITE_SIZE);
    }
    this.obsGlowSprite = sprite;
    return sprite;
  }

  private getHeadlightSprite(effDpr: number): HTMLCanvasElement {
    if (this.headlightSprite && this.headlightSpriteDpr === effDpr) {
      return this.headlightSprite;
    }
    const sprite = this.headlightSprite ?? document.createElement("canvas");
    const cssW = 20;
    const cssH = 18;
    sprite.width = Math.max(1, Math.round(cssW * effDpr));
    sprite.height = Math.max(1, Math.round(cssH * effDpr));
    const sctx = sprite.getContext("2d");
    if (sctx) {
      sctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
      sctx.translate(10, 24);
      const hl = sctx.createLinearGradient(0, -5, 0, -24);
      hl.addColorStop(0, "rgba(220, 245, 255, 0.45)");
      hl.addColorStop(1, "rgba(220, 245, 255, 0)");
      sctx.fillStyle = hl;
      sctx.beginPath();
      sctx.moveTo(-4, -6);
      sctx.lineTo(-10, -24);
      sctx.lineTo(10, -24);
      sctx.lineTo(4, -6);
      sctx.closePath();
      sctx.fill();
    }
    this.headlightSprite = sprite;
    this.headlightSpriteDpr = effDpr;
    return sprite;
  }

  private drawEmpty(): void {
    const prep = this.prepareCanvas();
    if (!prep) return;
    const { ctx, cssW, cssH } = prep;
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#081219";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#6c868d";
    ctx.font = "11px 'Malgun Gothic', sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("레이스 데이터 대기 중", Math.round(cssW * 0.5), Math.round(cssH * 0.5));
    ctx.textBaseline = "alphabetic";
  }

  private draw(frame: LidarFrame): void {
    const prep = this.prepareCanvas();
    if (!prep) return;
    const { ctx, cssW, cssH, effDpr } = prep;

    // Origin placed near lower center, looking forward (+Y up)
    const cx = cssW * 0.5;
    const cy = cssH * 0.87;
    const maxDisplayM = 80;
    const pxPerM = (cssH * 0.81) / maxDisplayM;

    // Blit cached static backdrop + range rings + spokes + heading cone
    const bgCanvas = this.ensureBgCache(cssW, cssH, effDpr);
    if (bgCanvas) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(bgCanvas, 0, 0);
      ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    }

    // 1. Color-graded translucent LiDAR danger fan polygon (direct wedge fill, zero save/clip/restore)
    const hitX = this.hitX;
    const hitY = this.hitY;
    for (let i = 0; i < RAY_DEG.length; i += 1) {
      const d = Math.min(maxDisplayM, frame.dists[i]!);
      hitX[i] = cx + RAY_SIN[i]! * d * pxPerM;
      hitY[i] = cy - RAY_COS[i]! * d * pxPerM;
    }

    if (
      this.sectorGradCssW !== cssW ||
      this.sectorGradCssH !== cssH ||
      this.sectorGradCx !== cx ||
      this.sectorGradCy !== cy
    ) {
      this.clearSectorGradients();
      this.sectorGradCssW = cssW;
      this.sectorGradCssH = cssH;
      this.sectorGradCx = cx;
      this.sectorGradCy = cy;
    }

    for (let i = 0; i < RAY_DEG.length - 1; i += 1) {
      const d0 = frame.dists[i]!;
      const d1 = frame.dists[i + 1]!;
      const minD = Math.min(d0, d1);
      const maxD = Math.min(maxDisplayM, Math.max(d0, d1));
      const rgb = proximityRgb(minD);
      const sectorR = Math.max(12, maxD * pxPerM);
      const tier = minD < 6 ? 0 : minD < 18 ? 1 : 2;
      const rq = rgb[0] >> 3;
      const gq = rgb[1] >> 3;
      const bq = rgb[2] >> 3;
      const rBucket = Math.min(1023, Math.max(1, Math.round(sectorR / 8)));
      const key = (rq << 22) | (gq << 17) | (bq << 12) | (tier << 10) | rBucket;
      let grad = this.sectorGradKeys[i] === key ? this.sectorGradients[i] : null;
      if (!grad) {
        const qRgb: [number, number, number] = [rq << 3, gq << 3, bq << 3];
        const qR = Math.max(12, rBucket * 8);
        const alphaNear = tier === 0 ? 0.34 : tier === 1 ? 0.22 : 0.13;
        const alphaEdge = tier === 0 ? 0.44 : tier === 1 ? 0.28 : 0.16;
        grad = ctx.createRadialGradient(cx, cy, 1, cx, cy, qR);
        grad.addColorStop(0, rgba(qRgb, 0.03));
        grad.addColorStop(0.65, rgba(qRgb, alphaNear));
        grad.addColorStop(1, rgba(qRgb, alphaEdge));
        this.sectorGradients[i] = grad;
        this.sectorGradKeys[i] = key;
      }

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(hitX[i]!, hitY[i]!);
      ctx.lineTo(hitX[i + 1]!, hitY[i + 1]!);
      ctx.closePath();
      ctx.fill();
    }

    // Glowing wall contour polyline connecting adjacent hit points
    for (let i = 0; i < RAY_DEG.length - 1; i += 1) {
      const d0 = frame.dists[i]!;
      const d1 = frame.dists[i + 1]!;
      const hit0 = d0 < RAY_RANGE[i]! - 0.15;
      const hit1 = d1 < RAY_RANGE[i + 1]! - 0.15;
      if (!hit0 && !hit1) continue;
      const rgb = proximityRgb(Math.min(d0, d1));
      ctx.strokeStyle = rgba(rgb, hit0 && hit1 ? 0.85 : 0.35);
      ctx.lineWidth = Math.min(d0, d1) < 6 ? 2.2 : 1.4;
      ctx.beginPath();
      ctx.moveTo(hitX[i]!, hitY[i]!);
      ctx.lineTo(hitX[i + 1]!, hitY[i + 1]!);
      ctx.stroke();
    }

    // 2. Forward 5-gate corridor bars/ribbons + glowing centerline spline
    if (frame.gates.length > 0) {
      const pts: Array<{ x: number; y: number; dx: number; dy: number }> = [
        { x: cx, y: cy, dx: 0, dy: -1 },
      ];
      for (const g of frame.gates) {
        pts.push({
          x: cx + g.localRight * pxPerM,
          y: cy - g.localFwd * pxPerM,
          dx: g.dirRight,
          dy: -g.dirFwd,
        });
      }

      // Soft glow spline
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      const drawSpline = () => {
        ctx.beginPath();
        ctx.moveTo(pts[0]!.x, pts[0]!.y);
        for (let i = 1; i < pts.length - 1; i += 1) {
          const midX = (pts[i]!.x + pts[i + 1]!.x) * 0.5;
          const midY = (pts[i]!.y + pts[i + 1]!.y) * 0.5;
          ctx.quadraticCurveTo(pts[i]!.x, pts[i]!.y, midX, midY);
        }
        const last = pts[pts.length - 1]!;
        ctx.lineTo(last.x, last.y);
      };
      ctx.strokeStyle = "rgba(94, 200, 255, 0.25)";
      ctx.lineWidth = 6;
      drawSpline();
      ctx.stroke();

      ctx.strokeStyle = "rgba(155, 224, 255, 0.9)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      drawSpline();
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // Transverse gate ribbons (perpendicular to route direction)
      for (let i = 0; i < frame.gates.length; i += 1) {
        const g = frame.gates[i]!;
        const gx = cx + g.localRight * pxPerM;
        const gy = cy - g.localFwd * pxPerM;
        if (gx < -24 || gx > cssW + 24 || gy < -24 || gy > cssH + 24) continue;
        const fade = Math.max(0.35, 1 - i * 0.14);
        const len = Math.hypot(g.dirRight, g.dirFwd) || 1;
        // Perpendicular unit vector in screen coordinates (where +right=X, -fwd=Y)
        const perpX = g.dirFwd / len;
        const perpY = g.dirRight / len;
        const halfPx = Math.max(7, GATE_HALF_WIDTH_M * pxPerM);

        // Glow ribbon
        ctx.strokeStyle = `rgba(94, 200, 255, ${(0.28 * fade).toFixed(3)})`;
        ctx.lineWidth = 6;
        ctx.beginPath();
        ctx.moveTo(gx - perpX * halfPx, gy - perpY * halfPx);
        ctx.lineTo(gx + perpX * halfPx, gy + perpY * halfPx);
        ctx.stroke();

        // Crisp gate bar
        ctx.strokeStyle = `rgba(145, 222, 255, ${(0.95 * fade).toFixed(3)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(gx - perpX * halfPx, gy - perpY * halfPx);
        ctx.lineTo(gx + perpX * halfPx, gy + perpY * halfPx);
        ctx.stroke();

        // End cap posts
        ctx.fillStyle = `rgba(218, 244, 255, ${fade.toFixed(3)})`;
        for (const s of [-1, 1]) {
          ctx.beginPath();
          ctx.arc(gx + perpX * halfPx * s, gy + perpY * halfPx * s, 2.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 3. Individual LiDAR rays, perpendicular distance ticks, glowing hit dots & cliff markers
    for (let i = 0; i < RAY_DEG.length; i += 1) {
      const d = frame.dists[i]!;
      const maxRange = RAY_RANGE[i]!;
      const isHit = d < maxRange - 0.15;
      const sx = RAY_SIN[i]!;
      const sy = -RAY_COS[i]!;
      const ex = hitX[i]!;
      const ey = hitY[i]!;
      const rgb = proximityRgb(d);

      ctx.strokeStyle = rgba(rgb, isHit ? (i === 5 ? 0.95 : 0.65) : 0.25);
      ctx.lineWidth = i === 5 ? 1.8 : 1.05;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      // Tiny distance tick marks every 10m along the center forward ray
      if (i === 5) {
        ctx.strokeStyle = rgba(rgb, 0.55);
        ctx.lineWidth = 1;
        const cxAligned = Math.round(cx);
        for (let m = 10; m < Math.min(d, maxDisplayM); m += 10) {
          const ty = Math.round(cy - m * pxPerM) + 0.5;
          ctx.beginPath();
          ctx.moveTo(cxAligned - 2.5, ty);
          ctx.lineTo(cxAligned + 2.5, ty);
          ctx.stroke();
        }
      }

      if (isHit) {
        // Outer glow halo (cached radial sprite stamp)
        const glowR = d < 6 ? 8 : i === 5 ? 6.5 : 5;
        const glowSprite = this.getHitGlowSprite(rgb);
        ctx.drawImage(glowSprite, ex - glowR, ey - glowR, glowR * 2, glowR * 2);

        // Crisp dot core + perpendicular wall tick
        ctx.fillStyle = d < 6 ? "#ffe3e3" : "#ffffff";
        ctx.beginPath();
        ctx.arc(ex, ey, i === 5 ? 2.4 : 1.8, 0, Math.PI * 2);
        ctx.fill();
      } else if (d >= maxRange - 0.15) {
        // Faint end cap tick
        ctx.strokeStyle = rgba(rgb, 0.35);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(ex - sy * 2.5, ey + sx * 2.5);
        ctx.lineTo(ex + sy * 2.5, ey - sx * 2.5);
        ctx.stroke();
      }

      // Cliff/drop warning diamond + X
      if (frame.drops[i]) {
        const pd = Math.min(CLIFF_PROBE_DIST_M, d * 0.85);
        const px = cx + sx * pd * pxPerM;
        const py = cy + sy * pd * pxPerM;
        const pulse = 0.7 + 0.3 * Math.sin(frame.nowMs * 0.012 + i);
        ctx.strokeStyle = `rgba(229, 153, 247, ${pulse.toFixed(3)})`;
        ctx.fillStyle = `rgba(229, 153, 247, ${(0.25 * pulse).toFixed(3)})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(px, py - 5);
        ctx.lineTo(px + 5, py);
        ctx.lineTo(px, py + 5);
        ctx.lineTo(px - 5, py);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(px - 2.3, py - 2.3);
        ctx.lineTo(px + 2.3, py + 2.3);
        ctx.moveTo(px + 2.3, py - 2.3);
        ctx.lineTo(px - 2.3, py + 2.3);
        ctx.stroke();
      }
    }

    // 4. Dynamic obstacles: glowing circle + rotating dashed ring + velocity vector arrow
    const spinRad = (frame.nowMs * 0.002) % (Math.PI * 2);
    for (const obs of frame.obstacles) {
      const ox = cx + obs.localRight * pxPerM;
      const oy = cy - obs.localFwd * pxPerM;
      if (ox < -20 || ox > cssW + 20 || oy < -20 || oy > cssH + 20) continue;
      const rad = Math.max(4, Math.min(15, obs.radius * pxPerM));

      // Fill & core ring (cached radial glow sprite)
      const glowRad = rad * 1.4;
      ctx.drawImage(this.getObsGlowSprite(), ox - glowRad, oy - glowRad, glowRad * 2, glowRad * 2);

      ctx.strokeStyle = "#ff9f43";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(ox, oy, rad, 0, Math.PI * 2);
      ctx.stroke();

      // Animated rotating outer bracket ring
      ctx.save();
      ctx.translate(ox, oy);
      ctx.rotate(spinRad);
      ctx.strokeStyle = "rgba(255, 208, 128, 0.7)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(0, 0, rad + 3, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // Velocity vector arrow (~0.6s projection)
      const speed = Math.hypot(obs.velRight, obs.velFwd);
      if (speed > 0.8) {
        const vxPx = obs.velRight * 0.6 * pxPerM;
        const vyPx = -obs.velFwd * 0.6 * pxPerM;
        const vLen = Math.hypot(vxPx, vyPx);
        const cap = Math.min(28, vLen);
        const ax = ox + (vxPx / vLen) * cap;
        const ay = oy + (vyPx / vLen) * cap;
        const ux = vxPx / vLen;
        const uy = vyPx / vLen;

        ctx.strokeStyle = "#ffd8a8";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ax, ay);
        ctx.stroke();

        ctx.fillStyle = "#ffd8a8";
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - ux * 5 + uy * 3, ay - uy * 5 - ux * 3);
        ctx.lineTo(ax - ux * 5 - uy * 3, ay - uy * 5 + ux * 3);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 5. Stylized top-down kart silhouette with headlights & wheels
    ctx.save();
    ctx.translate(cx, cy);
    // Faint steering-tilted nose accent
    ctx.rotate(frame.steer * 0.14);

    // Subtle headlight beams (cached sprite)
    ctx.drawImage(this.getHeadlightSprite(effDpr), -10, -24, 20, 18);

    // 4 wheels
    ctx.fillStyle = "#1a2832";
    ctx.strokeStyle = "#9fb7c0";
    ctx.lineWidth = 0.7;
    for (const [wx, wy, ww, wh] of [
      [-6.5, -6, 3, 4.5],
      [3.5, -6, 3, 4.5],
      [-7, 2.5, 3.2, 5],
      [3.8, 2.5, 3.2, 5],
    ] as const) {
      ctx.fillRect(wx, wy, ww, wh);
      ctx.strokeRect(wx, wy, ww, wh);
    }

    // Chassis silhouette
    ctx.fillStyle = "#e8f6ff";
    ctx.strokeStyle = "#08121a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, -9);
    ctx.lineTo(4.5, -3);
    ctx.lineTo(5, 6);
    ctx.lineTo(2.5, 8);
    ctx.lineTo(-2.5, 8);
    ctx.lineTo(-5, 6);
    ctx.lineTo(-4.5, -3);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Cockpit visor
    ctx.fillStyle = "#3ba4e6";
    ctx.beginPath();
    ctx.arc(0, 0.5, 2.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 6. Ultra-compact corner overlay badges (minimal text!)
    this.drawBadge(ctx, 6, 6, `전방 ${frame.forwardDist.toFixed(0)}m`, proximityRgb(frame.forwardDist), "left");
    this.drawBadge(ctx, cssW - 6, 6, `최소 ${frame.minAllDist.toFixed(1)}m`, proximityRgb(frame.minAllDist), "right");
    if (frame.cliffCount > 0) {
      this.drawBadge(ctx, cssW - 6, 26, `낙하 ${frame.cliffCount}`, [229, 153, 247], "right");
    }
  }

  private drawBadge(
    ctx: CanvasRenderingContext2D,
    anchorX: number,
    y: number,
    text: string,
    rgb: [number, number, number],
    align: "left" | "right",
  ): void {
    ctx.font = BADGE_FONT;
    let tw = this.badgeWidthCache.get(text);
    if (tw === undefined) {
      tw = ctx.measureText(text).width;
      if (this.badgeWidthCache.size >= BADGE_WIDTH_CACHE_MAX) {
        this.badgeWidthCache.clear();
      }
      this.badgeWidthCache.set(text, tw);
    }
    const w = Math.ceil(tw + 11);
    const h = 16;
    const x = Math.round(align === "left" ? anchorX : anchorX - w);
    const ry = Math.round(y);

    drawRoundedRect(ctx, x + 0.5, ry + 0.5, w - 1, h - 1, 4);
    ctx.fillStyle = "rgba(6, 13, 18, 0.82)";
    ctx.fill();
    ctx.strokeStyle = rgba(rgb, 0.72);
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = rgba(rgb, 0.98);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, Math.round(x + w * 0.5), Math.round(ry + h * 0.5) + 0.5);
    ctx.textBaseline = "alphabetic";
  }

  setHidden(hidden: boolean): void {
    if (this.disposed) return;
    this.panel.setHidden(hidden);
  }

  hasSavedHidden(): boolean {
    return this.panel.hasSavedHidden();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.bgCanvas = null;
    this.bgCtx = null;
    this.ctx = null;
    this.obsGlowSprite = null;
    this.headlightSprite = null;
    this.hitGlowSpriteCache.clear();
    this.clearSectorGradients();
    this.badgeWidthCache.clear();
    this.panel.dispose();
  }
}

const hudByAI = new WeakMap<AIRaceRequest, AILidarHud>();
const hydratedByAI = new WeakSet<AIRaceRequest>();
let activeHud: AILidarHud | undefined;
let activeOwner: AIRaceRequest | undefined;

export function updateAILidarHud(
  ai: AIRaceRequest,
  host: any,
  _cameraState: any,
  effectiveNowMs: number,
): void {
  if (typeof document === "undefined") return;
  let hud = hudByAI.get(ai);
  if (!hud) {
    activeHud?.dispose();
    if (activeOwner) hudByAI.delete(activeOwner);
    hud = new AILidarHud();
    hudByAI.set(ai, hud);
    activeHud = hud;
    activeOwner = ai;

    const originalRestore = ai.restore.bind(ai);
    ai.restore = () => {
      disposeAILidarHud(ai);
      originalRestore();
    };
  }
  if (!hydratedByAI.has(ai)) {
    hydratedByAI.add(ai);
    if (!hud.hasSavedHidden()) hud.setHidden(false);
  }
  hud.update(host, effectiveNowMs, Boolean(ai.vizBundle));
}

export function disposeAILidarHud(ai?: AIRaceRequest): void {
  if (ai) {
    const hud = hudByAI.get(ai);
    if (hud) {
      hud.dispose();
      hudByAI.delete(ai);
      if (activeHud === hud) {
        activeHud = undefined;
        activeOwner = undefined;
      }
    }
    return;
  }
  activeHud?.dispose();
  if (activeOwner) {
    hudByAI.delete(activeOwner);
    activeOwner = undefined;
  }
  activeHud = undefined;
}

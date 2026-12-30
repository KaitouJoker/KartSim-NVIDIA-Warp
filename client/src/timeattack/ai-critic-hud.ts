import type { AIRaceRequest } from "./ai-race";
import {
  getCachedBundleValue,
  getOrParseCriticObsDoc,
  markBundlePartHydrated,
  setCachedBundleValue,
} from "./ai-bundle";
import { createFloatingHudPanel, type FloatingHudPanel } from "./ai-hud-chrome";

const STYLE_ID = "kartsim-ai-critic-hud-style";
const MIN_REDRAW_INTERVAL_MS = 32;

export interface CriticTraceMeta {
  track_id?: string;
  critic_loss: string;
  critic_bins: number;
  critic_vmin: number | null;
  critic_vmax: number | null;
  critic_sigma: number;
  bin_centers: number[] | null;
  twin_critic: boolean;
  critic_z_vmin: number | null;
  critic_z_vmax: number | null;
  critic_popart_mean: number[] | number | null;
  critic_popart_std: number[] | number | null;
  critic_popart_updates: number | null;
  critic_vmin_short: number | null;
  critic_vmax_short: number | null;
  critic_sigma_short: number | null;
  gamma?: number;
  gamma_short?: number;
}

export interface CriticTraceStep {
  step: number;
  time_ms: number;
  progress_m: number;
  speed_kmh: number;
  wall: number;
  reward: number;
  normalized_return: number | null;
  normalized_return_short: number | null;
  pred_value: number;
  pred_value_short: number | null;
  pred_value_long: number | null;
  pred_std: number;
  pred_std_short: number | null;
  pred_std_long: number | null;
  pred_entropy: number;
  ent_long?: number;
  ent_short?: number | null;
  probs: number[] | null;
  probs_short: number[] | null;
}

export interface CriticTraceData {
  format: string;
  meta: CriticTraceMeta;
  steps: CriticTraceStep[];
  hasProbsShort: boolean;
  zMinLong: number | null;
  zMaxLong: number | null;
}

export interface ZClipInfo {
  zLong: number | null;
  zShort: number | null;
  zLongReturn: number | null;
  zShortReturn: number | null;
  zLo: number | null;
  zHi: number | null;
  level: "ok" | "warn" | "clip" | "na";
  label: string;
}

type SparkMode = "long" | "short" | "both";

function toFiniteOrNull(v: unknown): number | null {
  if (typeof v !== "number") return null;
  return Number.isFinite(v) ? v : null;
}

function toFiniteOrZero(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
}

function toNumArrayOrNull(v: unknown): number[] | null {
  if (!Array.isArray(v) || v.length === 0) return null;
  const out = new Array<number>(v.length);
  for (let i = 0; i < v.length; i += 1) {
    const n = Number(v[i]);
    if (!Number.isFinite(n)) return null;
    out[i] = n;
  }
  return out;
}

function headPopart(meta: CriticTraceMeta, headIndex: number): [number, number] | null {
  const mu = meta.critic_popart_mean;
  const sd = meta.critic_popart_std;
  if (Array.isArray(mu) && Array.isArray(sd)) {
    const m = mu[headIndex];
    const s = sd[headIndex];
    if (typeof m === "number" && Number.isFinite(m) && typeof s === "number" && Number.isFinite(s) && s > 0) {
      return [m, s];
    }
    return null;
  }
  if (headIndex === 0 && typeof mu === "number" && Number.isFinite(mu) && typeof sd === "number" && Number.isFinite(sd) && sd > 0) {
    return [mu, sd];
  }
  return null;
}

export function getShortBounds(meta: CriticTraceMeta): [number, number] | null {
  if (meta.critic_vmin_short !== null && meta.critic_vmax_short !== null && meta.critic_vmax_short > meta.critic_vmin_short) {
    return [meta.critic_vmin_short, meta.critic_vmax_short];
  }
  const pop = headPopart(meta, 0);
  if (pop && meta.critic_z_vmin !== null && meta.critic_z_vmax !== null) {
    const lo = pop[0] + meta.critic_z_vmin * pop[1];
    const hi = pop[0] + meta.critic_z_vmax * pop[1];
    if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) return [lo, hi];
  }
  if (meta.critic_vmin !== null && meta.critic_vmax !== null && meta.critic_vmax > meta.critic_vmin) {
    return [meta.critic_vmin, meta.critic_vmax];
  }
  return null;
}

export function getLongBounds(meta: CriticTraceMeta): [number, number] | null {
  if (meta.bin_centers && meta.bin_centers.length >= 2) {
    const lo = meta.bin_centers[0]!;
    const hi = meta.bin_centers[meta.bin_centers.length - 1]!;
    if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) return [lo, hi];
  }
  if (meta.critic_vmin !== null && meta.critic_vmax !== null && meta.critic_vmax > meta.critic_vmin) {
    return [meta.critic_vmin, meta.critic_vmax];
  }
  return null;
}

export function parseCriticTrace(raw: unknown): CriticTraceData {
  if (!raw || typeof raw !== "object") {
    throw new Error("유효한 JSON 객체가 아닙니다.");
  }
  const doc = raw as Record<string, unknown>;
  if (doc.format !== undefined && doc.format !== "kart-critic-trace-v1") {
    throw new Error(`지원하지 않는 형식입니다: ${String(doc.format)}`);
  }
  if (!Array.isArray(doc.steps) || doc.steps.length === 0) {
    throw new Error("steps 배열이 비어 있거나 존재하지 않습니다.");
  }
  const rawMeta = (doc.meta && typeof doc.meta === "object") ? doc.meta as Record<string, unknown> : {};
  const popMeanRaw = rawMeta.critic_popart_mean;
  const popStdRaw = rawMeta.critic_popart_std;
  const critic_popart_mean = Array.isArray(popMeanRaw)
    ? toNumArrayOrNull(popMeanRaw)
    : toFiniteOrNull(popMeanRaw);
  const critic_popart_std = Array.isArray(popStdRaw)
    ? toNumArrayOrNull(popStdRaw)
    : toFiniteOrNull(popStdRaw);

  const meta: CriticTraceMeta = {
    track_id: typeof rawMeta.track_id === "string" ? rawMeta.track_id : undefined,
    critic_loss: typeof rawMeta.critic_loss === "string" ? rawMeta.critic_loss : "mse",
    critic_bins: typeof rawMeta.critic_bins === "number" && Number.isFinite(rawMeta.critic_bins) ? Math.max(1, Math.round(rawMeta.critic_bins)) : 1,
    critic_vmin: toFiniteOrNull(rawMeta.critic_vmin),
    critic_vmax: toFiniteOrNull(rawMeta.critic_vmax),
    critic_sigma: toFiniteOrZero(rawMeta.critic_sigma),
    bin_centers: toNumArrayOrNull(rawMeta.bin_centers),
    twin_critic: Boolean(rawMeta.twin_critic),
    critic_z_vmin: toFiniteOrNull(rawMeta.critic_z_vmin),
    critic_z_vmax: toFiniteOrNull(rawMeta.critic_z_vmax),
    critic_popart_mean,
    critic_popart_std,
    critic_popart_updates: toFiniteOrNull(rawMeta.critic_popart_updates),
    critic_vmin_short: toFiniteOrNull(rawMeta.critic_vmin_short),
    critic_vmax_short: toFiniteOrNull(rawMeta.critic_vmax_short),
    critic_sigma_short: toFiniteOrNull(rawMeta.critic_sigma_short),
    gamma: toFiniteOrNull(rawMeta.gamma) ?? undefined,
    gamma_short: toFiniteOrNull(rawMeta.gamma_short) ?? undefined,
  };

  let hasProbsShort = false;
  let zMinLong: number | null = null;
  let zMaxLong: number | null = null;
  const popLong = headPopart(meta, meta.twin_critic ? 1 : 0);

  const steps: CriticTraceStep[] = [];
  for (let i = 0; i < doc.steps.length; i += 1) {
    const s = doc.steps[i] as Record<string, unknown> | null;
    if (!s || typeof s !== "object") continue;
    const probs = toNumArrayOrNull(s.probs);
    const probs_short = toNumArrayOrNull(s.probs_short);
    if (probs_short && probs_short.length >= 2) hasProbsShort = true;
    const pred_value = toFiniteOrZero(s.pred_value_long ?? s.pred_value);
    const pred_value_short = toFiniteOrNull(s.pred_value_short);
    const pred_value_long = toFiniteOrNull(s.pred_value_long);
    const normalized_return = toFiniteOrNull(s.normalized_return);
    const normalized_return_short = toFiniteOrNull(s.normalized_return_short);
    if (popLong && normalized_return !== null) {
      const z = (normalized_return - popLong[0]) / popLong[1];
      if (zMinLong === null || z < zMinLong) zMinLong = z;
      if (zMaxLong === null || z > zMaxLong) zMaxLong = z;
    }
    const pred_entropy = toFiniteOrZero(s.pred_entropy);
    steps.push({
      step: typeof s.step === "number" && Number.isFinite(s.step) ? s.step : i + 1,
      time_ms: toFiniteOrZero(s.time_ms),
      progress_m: toFiniteOrZero(s.progress_m),
      speed_kmh: toFiniteOrZero(s.speed_kmh),
      wall: typeof s.wall === "number" && Number.isFinite(s.wall) ? Math.round(s.wall) : 0,
      reward: toFiniteOrZero(s.reward),
      normalized_return,
      normalized_return_short,
      pred_value,
      pred_value_short,
      pred_value_long,
      pred_std: toFiniteOrZero(s.pred_std_long ?? s.pred_std),
      pred_std_short: toFiniteOrNull(s.pred_std_short),
      pred_std_long: toFiniteOrNull(s.pred_std_long),
      pred_entropy,
      ent_long: probs ? computeEntropy(probs) : pred_entropy,
      ent_short: probs_short && probs_short.length >= 2 ? computeEntropy(probs_short) : null,
      probs,
      probs_short,
    });
  }

  if (steps.length === 0) {
    throw new Error("유효한 step 데이터가 없습니다.");
  }

  return {
    format: typeof doc.format === "string" ? doc.format : "kart-critic-trace-v1",
    meta,
    steps,
    hasProbsShort,
    zMinLong,
    zMaxLong,
  };
}

/** Binary search for nearest step index matching targetTimeMs. */
export function findNearestStepIndex(steps: ReadonlyArray<{ time_ms: number }>, targetTimeMs: number): number {
  const n = steps.length;
  if (n <= 1) return 0;
  if (targetTimeMs <= steps[0]!.time_ms) return 0;
  if (targetTimeMs >= steps[n - 1]!.time_ms) return n - 1;
  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (steps[mid]!.time_ms <= targetTimeMs) lo = mid;
    else hi = mid;
  }
  const dLo = Math.abs(steps[lo]!.time_ms - targetTimeMs);
  const dHi = Math.abs(steps[hi]!.time_ms - targetTimeMs);
  return dLo <= dHi ? lo : hi;
}

export function formatAxisVal(v: number): string {
  if (!Number.isFinite(v)) return "0";
  const r = Math.abs(v) < 0.05 ? 0 : Math.round(v);
  return r === 0 ? "0" : String(r);
}

export function computeAxisTicks(vmin: number, vmax: number): [number, number, number, number, number] {
  const span = vmax - vmin;
  return [
    vmin,
    vmin + 0.25 * span,
    0.5 * (vmin + vmax),
    vmin + 0.75 * span,
    vmax,
  ];
}

export function computeEntropy(probs: ReadonlyArray<number>): number {
  let h = 0;
  for (let i = 0; i < probs.length; i += 1) {
    const p = probs[i]!;
    if (p > 1e-12) h -= p * Math.log(p);
  }
  return h;
}

export function computeZClipState(step: CriticTraceStep, meta: CriticTraceMeta): ZClipInfo {
  const zLo = meta.critic_z_vmin;
  const zHi = meta.critic_z_vmax;
  const popLong = headPopart(meta, meta.twin_critic ? 1 : 0);
  const popShort = meta.twin_critic ? headPopart(meta, 0) : null;

  const vLong = step.pred_value_long ?? step.pred_value;
  const zLong = popLong ? (vLong - popLong[0]) / popLong[1] : null;
  const zLongReturn = popLong && step.normalized_return !== null ? (step.normalized_return - popLong[0]) / popLong[1] : null;
  const zShort = popShort && step.pred_value_short !== null ? (step.pred_value_short - popShort[0]) / popShort[1] : null;
  const zShortReturn = popShort && step.normalized_return_short !== null ? (step.normalized_return_short - popShort[0]) / popShort[1] : null;

  if (zLo === null || zHi === null || (zLong === null && zShort === null && zLongReturn === null && zShortReturn === null)) {
    return { zLong, zShort, zLongReturn, zShortReturn, zLo, zHi, level: "na", label: "σ 정보 없음" };
  }

  const candidates = [zLong, zShort, zLongReturn, zShortReturn].filter((v): v is number => v !== null && Number.isFinite(v));
  const warnMargin = Math.min(0.6, Math.max(0.25, (zHi - zLo) * 0.08));
  let level: ZClipInfo["level"] = "ok";
  for (const z of candidates) {
    if (z <= zLo || z >= zHi) {
      level = "clip";
      break;
    }
    if (z <= zLo + warnMargin || z >= zHi - warnMargin) {
      level = "warn";
    }
  }
  const label = level === "clip"
    ? "클리핑 초과"
    : level === "warn"
      ? "경계 접근"
      : "정상";
  return { zLong, zShort, zLongReturn, zShortReturn, zLo, zHi, level, label };
}

function currentRaceMs(host: any, effectiveNowMs: number): number {
  const lifecycle = host?.session?.lifecycle;
  const phase = Number(lifecycle?.phase ?? 0);
  const startAtMs = Number(lifecycle?.startAtMs ?? 0);
  if (phase >= 2 && startAtMs > 0) return Math.max(0, effectiveNowMs - startAtMs);
  if (typeof lifecycle?.elapsedMs === "number" && Number.isFinite(lifecycle.elapsedMs)) {
    return Math.max(0, lifecycle.elapsedMs);
  }
  return 0;
}

function ensureStyle(): void {
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
@keyframes ai-chud-pulse-opacity {
  0%, 100% { opacity: 0.15; }
  50% { opacity: 1; }
}
.ai-chud-wrap { display:flex; flex-direction:column; gap:5px; font-size:10.5px; color:#e6eef9; }
.ai-chud-row { display:flex; align-items:center; gap:4px; flex-wrap:wrap; }
.ai-chud-btn {
  appearance:none; border:1px solid rgba(130,170,220,.32); background:rgba(24,38,60,.85);
  color:#e6eef9; border-radius:6px; padding:2px 7px; font-size:10px; font-weight:600;
  cursor:pointer; line-height:1.35;
}
.ai-chud-btn:hover:not(:disabled) { background:rgba(46,74,114,.95); border-color:rgba(120,200,255,.6); }
.ai-chud-btn:disabled { opacity:.4; cursor:default; }
.ai-chud-btn.is-active { background:rgba(56,148,218,.38); border-color:#5bc8ff; color:#d8f3ff; }
.ai-chud-pills { display:flex; gap:3px; flex-wrap:wrap; align-items:center; }
.ai-chud-pill {
  font-size:9px; padding:1px 5px; border-radius:99px; font-variant-numeric:tabular-nums;
  background:rgba(255,255,255,.06); color:#a8bed8; border:1px solid rgba(140,175,220,.18);
}
.ai-chud-status { font-size:9.5px; color:#9eb2cc; line-height:1.3; word-break:break-all; }
.ai-chud-status.is-err { color:#ff8a80; }
.ai-chud-empty {
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:3px;
  border:1px dashed rgba(130,170,220,.28); border-radius:6px; padding:12px 10px;
  color:#a8bbd4; line-height:1.35; background:rgba(8,14,24,.55); font-size:10px; text-align:center;
}
.ai-chud-empty-title {
  font-size:13px; font-weight:700; letter-spacing:0.3px; color:#cfe0e3;
}
.ai-chud-empty-hint {
  font-size:9.5px; color:#8fa6ab; line-height:1.35;
}
.ai-chud-card {
  border:1px solid rgba(120,160,210,.2); border-radius:8px; padding:4px;
  background:rgba(6,11,20,.68); display:flex; flex-direction:column; gap:2px;
}
.ai-chud-head { display:flex; justify-content:space-between; align-items:center; padding:0 3px; font-size:10px; }
.ai-chud-title { font-weight:700; display:flex; align-items:center; gap:5px; }
.ai-chud-dot { width:6px; height:6px; border-radius:50%; display:inline-block; }
.ai-chud-sub { font-size:9px; color:#8ba1bd; font-variant-numeric:tabular-nums; }
.ai-chud-canvas { width:100%; display:block; border-radius:5px; }
.ai-chud-clip {
  position: relative;
  display:flex; align-items:center; gap:6px; border-radius:7px; padding:3px 6px;
  border:1px solid rgba(120,160,210,.22); background:rgba(16,26,42,.7); font-size:9.5px;
  height:22px; line-height:14px;
}
.ai-chud-clip::after {
  content: ""; position: absolute; inset: -1px; border-radius: inherit;
  pointer-events: none; opacity: 0;
}
.ai-chud-clip-label {
  white-space:nowrap; flex:0 0 auto; min-width:58px; line-height:14px;
}
.ai-chud-clip.is-ok { border-color:rgba(73,209,125,.38); background:rgba(16,52,32,.48); color:#9cf0b8; }
.ai-chud-clip.is-warn {
  border-color:rgba(255,193,7,.7); background:rgba(86,58,6,.55); color:#ffe082;
}
.ai-chud-clip.is-warn::after {
  box-shadow: 0 0 10px 1px rgba(255,193,7,.55);
  will-change: opacity;
  animation: ai-chud-pulse-opacity 1.8s ease-in-out infinite;
}
.ai-chud-clip.is-clip {
  border-color:rgba(255,82,82,.85); background:rgba(98,18,22,.68); color:#ffc2bd; font-weight:700;
}
.ai-chud-clip.is-clip::after {
  box-shadow: 0 0 12px 2px rgba(255,82,82,.72);
  will-change: opacity;
  animation: ai-chud-pulse-opacity 1.0s ease-in-out infinite;
}
.ai-chud-clip-canvas { flex:1; min-width:0; height:14px; display:block; }
.ai-chud-toggle { display:flex; gap:2px; }
.ai-chud-toggle .ai-chud-btn { padding:1px 5px; font-size:9px; border-radius:5px; }
`;
  document.head.appendChild(style);
}

function setCriticEmptyContent(el: HTMLElement, hint: string): void {
  el.textContent = "";
  const title = document.createElement("strong");
  title.className = "ai-chud-empty-title";
  title.textContent = "No Data";
  const sub = document.createElement("span");
  sub.className = "ai-chud-empty-hint";
  sub.textContent = hint;
  el.append(title, sub);
}

interface Palette {
  stroke: string;
  fillTop: string;
  fillBot: string;
  errFill: string;
  glow: string;
}

const PAL_LONG: Palette = {
  stroke: "#42d4ff",
  fillTop: "rgba(66,212,255,.46)",
  fillBot: "rgba(24,100,190,.06)",
  errFill: "rgba(255,209,102,.18)",
  glow: "rgba(66,212,255,.65)",
};

const PAL_SHORT: Palette = {
  stroke: "#ff9f43",
  fillTop: "rgba(255,159,67,.48)",
  fillBot: "rgba(255,95,60,.06)",
  errFill: "rgba(255,112,67,.22)",
  glow: "rgba(255,159,67,.65)",
};

interface DistBgCache {
  canvas: HTMLCanvasElement;
  w: number;
  h: number;
  effDpr: number;
  hasBounds: boolean;
  areaGrad: CanvasGradient | null;
}

interface SparkTrackMeta {
  top: number;
  height: number;
  minY: number;
  spanY: number;
  stride: number;
  getV: (s: CriticTraceStep) => number | null;
  getG: (s: CriticTraceStep) => number | null;
  vColor: string;
  gColor: string;
}

class AICriticHudController {
  private longPanel: FloatingHudPanel;
  private shortPanel: FloatingHudPanel;
  private summaryPanel: FloatingHudPanel;

  private fileInput: HTMLInputElement;
  private clearBtn: HTMLButtonElement;
  private pillsEl: HTMLDivElement;
  private statusEl: HTMLDivElement;

  private longEmptyEl: HTMLDivElement;
  private longCardEl: HTMLDivElement;
  private longSubEl: HTMLSpanElement;
  private longCanvas: HTMLCanvasElement;

  private shortEmptyEl: HTMLDivElement;
  private shortCardEl: HTMLDivElement;
  private shortSubEl: HTMLSpanElement;
  private shortCanvas: HTMLCanvasElement;

  private summaryEmptyEl: HTMLDivElement;
  private summaryContentEl: HTMLDivElement;
  private clipEl: HTMLDivElement;
  private clipLabelEl: HTMLSpanElement;
  private clipCanvas: HTMLCanvasElement;
  private sparkCanvas: HTMLCanvasElement;
  private sparkBtns: Map<SparkMode, HTMLButtonElement> = new Map();

  private trace: CriticTraceData | null = null;
  private sparkMode: SparkMode = "both";
  private lastSparkMode: SparkMode = "both";
  private lastLongStepIdx = -1;
  private lastShortStepIdx = -1;
  private lastSummaryStepIdx = -1;
  private lastLongDrawAtMs = 0;
  private lastShortDrawAtMs = 0;
  private lastSummaryDrawAtMs = 0;
  private lastLongScale = -1;
  private lastShortScale = -1;
  private lastSummaryScale = -1;
  private hydratedAI = new WeakSet<AIRaceRequest>();

  // Dirty-check DOM caches
  private prevClipClass = "";
  private prevClipLabel = "";
  private prevLongSub = "";
  private prevShortSub = "";

  // ResizeObserver-cached canvas CSS widths
  private resizeObserver: ResizeObserver | null = null;
  private longCssW = 0;
  private shortCssW = 0;
  private clipCssW = 0;
  private sparkCssW = 0;

  // Offscreen static layer caches
  private readonly ctxCache = new WeakMap<HTMLCanvasElement, CanvasRenderingContext2D>();
  private longBgCache: DistBgCache | null = null;
  private shortBgCache: DistBgCache | null = null;
  private sparkBgCanvas: HTMLCanvasElement | null = null;
  private sparkBgCtx: CanvasRenderingContext2D | null = null;
  private sparkBgTrace: CriticTraceData | null = null;
  private sparkBgMode: SparkMode | null = null;
  private sparkBgW = -1;
  private sparkBgH = -1;
  private sparkBgDpr = -1;
  private sparkTrackMetas: SparkTrackMeta[] = [];

  constructor() {
    ensureStyle();

    // 1. 장기 V_long 패널
    this.longPanel = createFloatingHudPanel({
      id: "ai-critic-long",
      title: "AI 크리틱 · 장기 (V_long)",
      storageKey: "kart.aiCriticLongHud.v1",
      defaultCorner: "top-left",
      defaultOffsetX: 16,
      defaultOffsetY: 160,
      defaultWidth: 310,
      showButtonLabel: "크리틱·장기",
      showButtonIndex: 1,
      defaultHidden: true,
    });
    const longWrap = document.createElement("div");
    longWrap.className = "ai-chud-wrap";
    this.longEmptyEl = document.createElement("div");
    this.longEmptyEl.className = "ai-chud-empty";
    setCriticEmptyContent(this.longEmptyEl, "크리틱 데이터 없음 (.zip 필요)");
    this.longCardEl = document.createElement("div");
    this.longCardEl.className = "ai-chud-card";
    this.longCardEl.style.display = "none";
    const longHead = document.createElement("div");
    longHead.className = "ai-chud-head";
    longHead.innerHTML = `<span class="ai-chud-title"><span class="ai-chud-dot" style="background:#42d4ff;box-shadow:0 0 6px #42d4ff"></span>장기 V_long</span>`;
    this.longSubEl = document.createElement("span");
    this.longSubEl.className = "ai-chud-sub";
    longHead.appendChild(this.longSubEl);
    this.longCanvas = document.createElement("canvas");
    this.longCanvas.className = "ai-chud-canvas";
    this.longCanvas.style.height = "96px";
    this.longCardEl.append(longHead, this.longCanvas);
    longWrap.append(this.longEmptyEl, this.longCardEl);
    this.longPanel.body.appendChild(longWrap);

    // 2. 단기 V_short 패널
    this.shortPanel = createFloatingHudPanel({
      id: "ai-critic-short",
      title: "AI 크리틱 · 단기 (V_short)",
      storageKey: "kart.aiCriticShortHud.v1",
      defaultCorner: "top-left",
      defaultOffsetX: 16,
      defaultOffsetY: 315,
      defaultWidth: 310,
      showButtonLabel: "크리틱·단기",
      showButtonIndex: 2,
      defaultHidden: true,
    });
    const shortWrap = document.createElement("div");
    shortWrap.className = "ai-chud-wrap";
    this.shortEmptyEl = document.createElement("div");
    this.shortEmptyEl.className = "ai-chud-empty";
    setCriticEmptyContent(this.shortEmptyEl, "크리틱 데이터 없음 (.zip 필요)");
    this.shortCardEl = document.createElement("div");
    this.shortCardEl.className = "ai-chud-card";
    this.shortCardEl.style.display = "none";
    const shortHead = document.createElement("div");
    shortHead.className = "ai-chud-head";
    shortHead.innerHTML = `<span class="ai-chud-title"><span class="ai-chud-dot" style="background:#ff9f43;box-shadow:0 0 6px #ff9f43"></span>단기 V_short</span>`;
    this.shortSubEl = document.createElement("span");
    this.shortSubEl.className = "ai-chud-sub";
    shortHead.appendChild(this.shortSubEl);
    this.shortCanvas = document.createElement("canvas");
    this.shortCanvas.className = "ai-chud-canvas";
    this.shortCanvas.style.height = "76px";
    this.shortCardEl.append(shortHead, this.shortCanvas);
    shortWrap.append(this.shortEmptyEl, this.shortCardEl);
    this.shortPanel.body.appendChild(shortWrap);

    // 3. 타임라인·요약 패널 (파일 컨트롤, 배지, z-클리핑 바, 스파크라인)
    this.summaryPanel = createFloatingHudPanel({
      id: "ai-critic-summary",
      title: "AI 크리틱 · 타임라인",
      storageKey: "kart.aiCriticSummaryHud.v1",
      defaultCorner: "top-left",
      defaultOffsetX: 16,
      defaultOffsetY: 460,
      defaultWidth: 310,
      showButtonLabel: "크리틱·요약",
      showButtonIndex: 3,
      defaultHidden: true,
    });
    const summaryWrap = document.createElement("div");
    summaryWrap.className = "ai-chud-wrap";

    const topRow = document.createElement("div");
    topRow.className = "ai-chud-row";
    const loadBtn = document.createElement("button");
    loadBtn.type = "button";
    loadBtn.className = "ai-chud-btn";
    loadBtn.textContent = "크리틱 JSON 불러오기";
    this.fileInput = document.createElement("input");
    this.fileInput.type = "file";
    this.fileInput.accept = ".json,application/json";
    this.fileInput.hidden = true;
    loadBtn.addEventListener("click", () => this.fileInput.click());
    this.fileInput.addEventListener("change", () => void this.handleFilePicked());

    this.clearBtn = document.createElement("button");
    this.clearBtn.type = "button";
    this.clearBtn.className = "ai-chud-btn";
    this.clearBtn.textContent = "해제";
    this.clearBtn.disabled = true;
    this.clearBtn.addEventListener("click", () => this.clearTrace());
    topRow.append(loadBtn, this.clearBtn, this.fileInput);

    this.pillsEl = document.createElement("div");
    this.pillsEl.className = "ai-chud-pills";

    this.statusEl = document.createElement("div");
    this.statusEl.className = "ai-chud-status";
    this.statusEl.textContent = "파일 미로드";

    this.summaryEmptyEl = document.createElement("div");
    this.summaryEmptyEl.className = "ai-chud-empty";
    setCriticEmptyContent(this.summaryEmptyEl, "크리틱 데이터 없음 (.zip 필요)");

    this.summaryContentEl = document.createElement("div");
    this.summaryContentEl.style.display = "none";
    this.summaryContentEl.style.flexDirection = "column";
    this.summaryContentEl.style.gap = "5px";

    // 클리핑 경보 배지 + 시각 z-바
    this.clipEl = document.createElement("div");
    this.clipEl.className = "ai-chud-clip";
    this.clipLabelEl = document.createElement("span");
    this.clipLabelEl.className = "ai-chud-clip-label";
    this.clipCanvas = document.createElement("canvas");
    this.clipCanvas.className = "ai-chud-clip-canvas";
    this.clipEl.append(this.clipLabelEl, this.clipCanvas);

    // 타임라인 스파크라인 카드
    const sparkCard = document.createElement("div");
    sparkCard.className = "ai-chud-card";
    const sparkHead = document.createElement("div");
    sparkHead.className = "ai-chud-head";
    const sparkTitle = document.createElement("span");
    sparkTitle.className = "ai-chud-title";
    sparkTitle.textContent = "타임라인 (V · G)";
    const toggle = document.createElement("div");
    toggle.className = "ai-chud-toggle";
    (["both", "long", "short"] as SparkMode[]).forEach(mode => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `ai-chud-btn${mode === this.sparkMode ? " is-active" : ""}`;
      btn.textContent = mode === "both" ? "함께" : mode === "long" ? "장기" : "단기";
      btn.addEventListener("click", () => {
        this.sparkMode = mode;
        this.sparkBtns.forEach((b, m) => b.classList.toggle("is-active", m === mode));
        this.lastSummaryStepIdx = -1;
      });
      this.sparkBtns.set(mode, btn);
      toggle.appendChild(btn);
    });
    sparkHead.append(sparkTitle, toggle);
    this.sparkCanvas = document.createElement("canvas");
    this.sparkCanvas.className = "ai-chud-canvas";
    this.sparkCanvas.style.height = "84px";
    sparkCard.append(sparkHead, this.sparkCanvas);

    this.summaryContentEl.append(this.clipEl, sparkCard);
    summaryWrap.append(topRow, this.pillsEl, this.statusEl, this.summaryEmptyEl, this.summaryContentEl);
    this.summaryPanel.body.appendChild(summaryWrap);

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(entries => {
        for (const entry of entries) {
          const w = entry.contentRect.width;
          if (entry.target === this.longCanvas && w !== this.longCssW) {
            this.longCssW = w;
            this.lastLongStepIdx = -1;
          } else if (entry.target === this.shortCanvas && w !== this.shortCssW) {
            this.shortCssW = w;
            this.lastShortStepIdx = -1;
          } else if (entry.target === this.clipCanvas && w !== this.clipCssW) {
            this.clipCssW = w;
            this.lastSummaryStepIdx = -1;
          } else if (entry.target === this.sparkCanvas && w !== this.sparkCssW) {
            this.sparkCssW = w;
            this.lastSummaryStepIdx = -1;
          }
        }
      });
      this.resizeObserver.observe(this.longCanvas);
      this.resizeObserver.observe(this.shortCanvas);
      this.resizeObserver.observe(this.clipCanvas);
      this.resizeObserver.observe(this.sparkCanvas);
    }
  }

  private resetDrawCache(): void {
    this.lastLongStepIdx = -1;
    this.lastShortStepIdx = -1;
    this.lastSummaryStepIdx = -1;
    this.sparkBgTrace = null;
  }

  private applyTrace(parsed: CriticTraceData, label: string): void {
    this.trace = parsed;
    this.resetDrawCache();
    this.clearBtn.disabled = false;

    this.longEmptyEl.style.display = "none";
    this.longCardEl.style.display = "flex";

    if (parsed.meta.twin_critic) {
      this.shortEmptyEl.style.display = "none";
      this.shortCardEl.style.display = "flex";
    } else {
      setCriticEmptyContent(this.shortEmptyEl, "단일 크리틱 모델");
      this.shortEmptyEl.style.display = "";
      this.shortCardEl.style.display = "none";
    }

    this.summaryEmptyEl.style.display = "none";
    this.summaryContentEl.style.display = "flex";

    const shortBtn = this.sparkBtns.get("short");
    const bothBtn = this.sparkBtns.get("both");
    if (shortBtn) shortBtn.disabled = !parsed.meta.twin_critic;
    if (bothBtn) bothBtn.disabled = !parsed.meta.twin_critic;
    this.sparkMode = parsed.meta.twin_critic ? "both" : "long";
    this.sparkBtns.forEach((b, m) => b.classList.toggle("is-active", m === this.sparkMode));

    const tags: string[] = [
      `${parsed.meta.critic_bins}b`,
      parsed.meta.twin_critic ? "Twin" : "Single",
    ];
    if (parsed.meta.critic_z_vmin !== null && parsed.meta.critic_z_vmax !== null) {
      tags.push(`±${Math.max(Math.abs(parsed.meta.critic_z_vmin), Math.abs(parsed.meta.critic_z_vmax)).toFixed(0)}σ`);
    }
    if (parsed.meta.critic_popart_updates !== null) tags.push(`pop ${parsed.meta.critic_popart_updates}`);
    this.pillsEl.innerHTML = tags.map(t => `<span class="ai-chud-pill">${t}</span>`).join("");

    this.statusEl.classList.remove("is-err");
    this.statusEl.textContent = `${label} · ${parsed.steps.length}스텝`;
  }

  public loadTraceText(text: string, label: string): boolean {
    try {
      const parsed = parseCriticTrace(JSON.parse(text));
      this.applyTrace(parsed, label);
      return true;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  private loadTraceDoc(doc: unknown, label: string): CriticTraceData | null {
    try {
      const parsed = parseCriticTrace(doc);
      this.applyTrace(parsed, label);
      return parsed;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return null;
    }
  }

  private async handleFilePicked(): Promise<void> {
    const file = this.fileInput.files?.[0];
    this.fileInput.value = "";
    if (!file) return;
    const text = await file.text();
    this.loadTraceText(text, file.name);
  }

  private clearTrace(): void {
    this.trace = null;
    this.resetDrawCache();
    this.clearBtn.disabled = true;
    this.pillsEl.innerHTML = "";

    this.longEmptyEl.style.display = "";
    this.longCardEl.style.display = "none";

    setCriticEmptyContent(this.shortEmptyEl, "크리틱 데이터 없음 (.zip 필요)");
    this.shortEmptyEl.style.display = "";
    this.shortCardEl.style.display = "none";

    this.summaryEmptyEl.style.display = "";
    this.summaryContentEl.style.display = "none";
    this.statusEl.classList.remove("is-err");
    this.statusEl.textContent = "파일 미로드";
  }

  private resizeCanvas(canvas: HTMLCanvasElement, cssH: number, panelScale: number): [CanvasRenderingContext2D | null, number, number, number] {
    let cachedW = canvas === this.longCanvas
      ? this.longCssW
      : canvas === this.shortCanvas
        ? this.shortCssW
        : canvas === this.clipCanvas
          ? this.clipCssW
          : this.sparkCssW;
    if (cachedW <= 0) {
      cachedW = canvas.clientWidth;
      if (cachedW > 0) {
        if (canvas === this.longCanvas) this.longCssW = cachedW;
        else if (canvas === this.shortCanvas) this.shortCssW = cachedW;
        else if (canvas === this.clipCanvas) this.clipCssW = cachedW;
        else this.sparkCssW = cachedW;
      }
    }
    const cssW = Math.max(100, Math.round(cachedW || 284));
    const baseDpr = Math.max(1, (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1);
    const effDpr = Math.min(4, baseDpr * Math.max(1, panelScale));
    const w = Math.round(cssW * effDpr);
    const h = Math.round(cssH * effDpr);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    let ctx = this.ctxCache.get(canvas) ?? null;
    if (!ctx) {
      ctx = canvas.getContext("2d");
      if (!ctx) return [null, cssW, cssH, effDpr];
      this.ctxCache.set(canvas, ctx);
    }
    ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    return [ctx, cssW, cssH, effDpr];
  }

  private ensureDistBgCache(
    isLong: boolean,
    w: number,
    h: number,
    effDpr: number,
    hasBounds: boolean,
    padL: number,
    padR: number,
    padT: number,
    padB: number,
    pal: Palette,
  ): DistBgCache | null {
    const existing = isLong ? this.longBgCache : this.shortBgCache;
    if (
      existing &&
      existing.w === w &&
      existing.h === h &&
      existing.effDpr === effDpr &&
      existing.hasBounds === hasBounds
    ) {
      return existing;
    }
    const bgCanvas = existing?.canvas ?? document.createElement("canvas");
    bgCanvas.width = Math.round(w * effDpr);
    bgCanvas.height = Math.round(h * effDpr);
    let bctx = this.ctxCache.get(bgCanvas) ?? null;
    if (!bctx) {
      bctx = bgCanvas.getContext("2d");
      if (!bctx) return null;
      this.ctxCache.set(bgCanvas, bctx);
    }

    bctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    const bg = bctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "rgba(8,14,24,.88)");
    bg.addColorStop(1, "rgba(4,8,14,.95)");
    bctx.fillStyle = bg;
    bctx.fillRect(0, 0, w, h);

    let areaGrad: CanvasGradient | null = null;
    if (hasBounds) {
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const baseY = Math.round(padT + plotH) + 0.5;
      const edgeW = plotW * 0.08;

      // 양끝 ±σ 클리핑 위험 구역 음영
      const leftDanger = bctx.createLinearGradient(padL, 0, padL + edgeW, 0);
      leftDanger.addColorStop(0, "rgba(255,82,82,.26)");
      leftDanger.addColorStop(1, "rgba(255,82,82,0)");
      bctx.fillStyle = leftDanger;
      bctx.fillRect(padL, padT, edgeW, plotH);

      const rightDanger = bctx.createLinearGradient(padL + plotW - edgeW, 0, padL + plotW, 0);
      rightDanger.addColorStop(0, "rgba(255,82,82,0)");
      rightDanger.addColorStop(1, "rgba(255,82,82,.26)");
      bctx.fillStyle = rightDanger;
      bctx.fillRect(padL + plotW - edgeW, padT, edgeW, plotH);

      // 미세 수평 그리드 (픽셀 정렬)
      bctx.strokeStyle = "rgba(140,175,220,.1)";
      bctx.lineWidth = 1;
      for (let k = 1; k <= 3; k += 1) {
        const gy = Math.round(padT + (plotH * k) / 4) + 0.5;
        bctx.beginPath();
        bctx.moveTo(padL, gy);
        bctx.lineTo(w - padR, gy);
        bctx.stroke();
      }

      // 5등분 수직 그리드 (25%, 50%, 75%)
      for (let k = 1; k <= 3; k += 1) {
        const gx = Math.round(padL + (plotW * k) / 4) + 0.5;
        bctx.strokeStyle = k === 2 ? "rgba(140,175,220,.18)" : "rgba(140,175,220,.09)";
        bctx.beginPath();
        bctx.moveTo(gx, padT);
        bctx.lineTo(gx, baseY);
        bctx.stroke();
      }

      areaGrad = bctx.createLinearGradient(0, padT, 0, padT + plotH);
      areaGrad.addColorStop(0, pal.fillTop);
      areaGrad.addColorStop(1, pal.fillBot);
    }

    const cache: DistBgCache = { canvas: bgCanvas, w, h, effDpr, hasBounds, areaGrad };
    if (isLong) this.longBgCache = cache;
    else this.shortBgCache = cache;
    return cache;
  }

  private drawDistribution(
    canvas: HTMLCanvasElement,
    cssH: number,
    panelScale: number,
    probs: number[] | null,
    bounds: [number, number] | null,
    v: number,
    g: number | null,
    std: number | null,
    pal: Palette,
    isGaugeFallback: boolean,
  ): void {
    const [ctx, w, h, effDpr] = this.resizeCanvas(canvas, cssH, panelScale);
    if (!ctx) return;

    const padL = 8;
    const padR = 8;
    const padT = 22;
    const padB = 16;
    const hasBounds = bounds !== null;
    const isLong = canvas === this.longCanvas;

    const bgCache = this.ensureDistBgCache(isLong, w, h, effDpr, hasBounds, padL, padR, padT, padB, pal);
    if (bgCache) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(bgCache.canvas, 0, 0);
      ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    }

    if (!bounds) {
      ctx.fillStyle = "#7e95b3";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText("범위 정보 없음", 10, h / 2 + 3);
      return;
    }

    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const [lo, hi] = bounds;
    const span = Math.max(1e-6, hi - lo);
    const toX = (val: number) => padL + Math.max(0, Math.min(1, (val - lo) / span)) * plotW;
    const baseY = Math.round(padT + plotH) + 0.5;
    const edgeW = plotW * 0.08;

    // V <-> G 오차 음영 스팬
    if (g !== null && Number.isFinite(g) && Number.isFinite(v)) {
      const x0 = Math.min(toX(v), toX(g));
      const x1 = Math.max(toX(v), toX(g));
      if (x1 - x0 >= 1) {
        ctx.fillStyle = pal.errFill;
        ctx.fillRect(x0, padT, x1 - x0, plotH);
      }
    }

    if (probs && probs.length >= 2) {
      let maxP = 0.005;
      for (let i = 0; i < probs.length; i += 1) {
        const pv = probs[i]!;
        if (pv > maxP) maxP = pv;
      }

      ctx.beginPath();
      ctx.moveTo(padL, padT + plotH);
      for (let i = 0; i < probs.length; i += 1) {
        const x = padL + (i / (probs.length - 1)) * plotW;
        const y = padT + plotH - (probs[i]! / maxP) * (plotH - 2);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(padL + plotW, padT + plotH);
      ctx.closePath();
      ctx.fillStyle = bgCache?.areaGrad ?? pal.fillTop;
      ctx.fill();

      // Subtle glow stroke + crisp core curve (no shadowBlur)
      ctx.beginPath();
      for (let i = 0; i < probs.length; i += 1) {
        const x = padL + (i / (probs.length - 1)) * plotW;
        const y = padT + plotH - (probs[i]! / maxP) * (plotH - 2);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.save();
      ctx.strokeStyle = pal.glow;
      ctx.globalAlpha = 0.25;
      ctx.lineWidth = 4.5;
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = pal.stroke;
      ctx.lineWidth = 1.7;
      ctx.stroke();
      ctx.restore();
    } else if (isGaugeFallback) {
      // probs_short 미포함 트레이스용 글로우 가로 게이지 바
      const barY = padT + Math.round(plotH * 0.42);
      const barH = 12;
      ctx.fillStyle = "rgba(120,160,210,.15)";
      ctx.beginPath();
      ctx.roundRect(padL, barY, plotW, barH, 6);
      ctx.fill();

      // 양끝 위험 존 표시
      ctx.fillStyle = "rgba(255,107,107,.35)";
      ctx.beginPath();
      ctx.roundRect(padL, barY, edgeW, barH, [6, 0, 0, 6]);
      ctx.roundRect(padL + plotW - edgeW, barY, edgeW, barH, [0, 6, 6, 0]);
      ctx.fill();

      // ±1σ 리본
      if (std !== null && std > 0) {
        const sx0 = toX(v - std);
        const sx1 = toX(v + std);
        const rg = ctx.createLinearGradient(sx0, 0, sx1, 0);
        rg.addColorStop(0, "rgba(255,159,67,.12)");
        rg.addColorStop(0.5, "rgba(255,159,67,.58)");
        rg.addColorStop(1, "rgba(255,159,67,.12)");
        ctx.fillStyle = rg;
        ctx.beginPath();
        ctx.roundRect(sx0, barY - 3, Math.max(4, sx1 - sx0), barH + 6, 4);
        ctx.fill();
      }
      ctx.strokeStyle = "rgba(255,255,255,.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(padL, barY, plotW, barH, 6);
      ctx.stroke();
    }

    // 기준 바닥선 (픽셀 정렬)
    ctx.strokeStyle = "rgba(160,195,240,.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, baseY);
    ctx.lineTo(w - padR, baseY);
    ctx.stroke();

    // G 니들 (점선 + 원형 헤드, flat halo)
    if (g !== null && Number.isFinite(g)) {
      const gx = toX(g);
      ctx.save();
      ctx.strokeStyle = "#ffd166";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(gx, padT - 1);
      ctx.lineTo(gx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(255,209,102,.32)";
      ctx.beginPath();
      ctx.arc(gx, padT - 4, 5.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffd166";
      ctx.beginPath();
      ctx.arc(gx, padT - 4, 3.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // V 니들 (실선 + 다이아몬드 헤드, flat halo)
    if (Number.isFinite(v)) {
      const vx = toX(v);
      ctx.save();
      ctx.strokeStyle = pal.glow;
      ctx.globalAlpha = 0.28;
      ctx.lineWidth = 4.6;
      ctx.beginPath();
      ctx.moveTo(vx, padT - 1);
      ctx.lineTo(vx, padT + plotH);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = pal.stroke;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(vx, padT - 1);
      ctx.lineTo(vx, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = pal.glow;
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      ctx.moveTo(vx, padT - 10);
      ctx.lineTo(vx + 5.8, padT - 4);
      ctx.lineTo(vx, padT + 2);
      ctx.lineTo(vx - 5.8, padT - 4);
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.moveTo(vx, padT - 8);
      ctx.lineTo(vx + 3.8, padT - 4);
      ctx.lineTo(vx, padT);
      ctx.lineTo(vx - 3.8, padT - 4);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // 5등분 x축 눈금 및 라벨 (0%, 25%, 50%, 75%, 100%)
    const ticks = computeAxisTicks(lo, hi);
    ctx.save();
    ctx.fillStyle = "#8ba1bd";
    ctx.font = "8.5px ui-monospace, Consolas, monospace";
    ctx.textBaseline = "bottom";
    ctx.strokeStyle = "rgba(160,195,240,.38)";
    ctx.lineWidth = 1;
    for (let i = 0; i < 5; i += 1) {
      const tx = padL + (plotW * i) / 4;
      const tickX = Math.round(tx) + 0.5;
      ctx.beginPath();
      ctx.moveTo(tickX, baseY);
      ctx.lineTo(tickX, baseY + 3);
      ctx.stroke();
      ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
      ctx.fillText(formatAxisVal(ticks[i]!), tx, h - 1.5);
    }
    ctx.restore();

    // 좌상단 초간결 인라인 범례 숫자 (다이아몬드/원형 마커 위쪽 분리)
    const rawDelta = g !== null ? v - g : 0;
    const normDelta = Math.abs(rawDelta) < 0.05 ? 0 : rawDelta;
    const midTxt = g !== null
      ? `V ${v.toFixed(1)} · G ${g.toFixed(1)} · Δ${normDelta >= 0 ? "+" : ""}${normDelta.toFixed(1)}`
      : `V ${v.toFixed(1)}`;
    ctx.fillStyle = "rgba(220,235,255,.88)";
    ctx.font = "bold 9px ui-monospace, Consolas, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(midTxt, padL + 2, 10);
  }

  private drawClipBar(clip: ZClipInfo, panelScale: number): void {
    const [ctx, w, h] = this.resizeCanvas(this.clipCanvas, 14, panelScale);
    if (!ctx) return;
    const midY = h / 2;
    const pad = 4;
    const barW = w - pad * 2;
    ctx.fillStyle = "rgba(255,255,255,.08)";
    ctx.beginPath();
    ctx.roundRect(pad, midY - 3, barW, 6, 3);
    ctx.fill();

    if (clip.zLo === null || clip.zHi === null) return;
    const zSpan = Math.max(1e-3, clip.zHi - clip.zLo);
    const toX = (z: number) => pad + Math.max(0, Math.min(1, (z - clip.zLo!) / zSpan)) * barW;

    // 중앙 0σ 눈금 (픽셀 정렬)
    const zx0 = Math.round(toX(0)) + 0.5;
    ctx.strokeStyle = "rgba(255,255,255,.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(zx0, 1);
    ctx.lineTo(zx0, h - 1);
    ctx.stroke();

    // 경계 위험 구역
    const edge = barW * 0.08;
    ctx.fillStyle = "rgba(255,107,107,.4)";
    ctx.fillRect(pad, midY - 3, edge, 6);
    ctx.fillRect(pad + barW - edge, midY - 3, edge, 6);

    const drawDot = (z: number | null, color: string, halo: string) => {
      if (z === null || !Number.isFinite(z)) return;
      const x = toX(z);
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(x, midY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, midY, 3.6, 0, Math.PI * 2);
      ctx.fill();
    };
    drawDot(clip.zLong, "#42d4ff", "rgba(66,212,255,.32)");
    drawDot(clip.zShort, "#ff9f43", "rgba(255,159,67,.32)");
  }

  private renderSparkTrackBg(
    ctx: CanvasRenderingContext2D,
    steps: CriticTraceStep[],
    stride: number,
    top: number,
    height: number,
    w: number,
    getV: (s: CriticTraceStep) => number | null,
    getG: (s: CriticTraceStep) => number | null,
    vColor: string,
    gColor: string,
    errColor: string,
    tag: string,
  ): SparkTrackMeta | null {
    const n = steps.length;
    const padL = 6;
    const padR = 6;
    const plotW = w - padL - padR;

    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i += stride) {
      const s = steps[i]!;
      const v = getV(s);
      const g = getG(s);
      if (v !== null && Number.isFinite(v)) { minY = Math.min(minY, v); maxY = Math.max(maxY, v); }
      if (g !== null && Number.isFinite(g)) { minY = Math.min(minY, g); maxY = Math.max(maxY, g); }
    }
    if (!Number.isFinite(minY) || !Number.isFinite(maxY)) return null;
    if (maxY - minY < 1e-3) { minY -= 0.5; maxY += 0.5; }
    const spanY = maxY - minY;
    const toX = (i: number) => padL + (i / (n - 1)) * plotW;
    const toY = (val: number) => top + 4 + (height - 8) * (1 - (val - minY) / spanY);

    // 반투명 오차 채우기 폴리곤 (V <-> G)
    const pts: Array<{ x: number; vy: number; gy: number }> = [];
    for (let i = 0; i < n; i += stride) {
      const s = steps[i]!;
      const v = getV(s);
      const g = getG(s);
      if (v !== null && g !== null && Number.isFinite(v) && Number.isFinite(g)) {
        pts.push({ x: toX(i), vy: toY(v), gy: toY(g) });
      }
    }
    if (pts.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(pts[0]!.x, pts[0]!.vy);
      for (let i = 1; i < pts.length; i += 1) ctx.lineTo(pts[i]!.x, pts[i]!.vy);
      for (let i = pts.length - 1; i >= 0; i -= 1) ctx.lineTo(pts[i]!.x, pts[i]!.gy);
      ctx.closePath();
      ctx.fillStyle = errColor;
      ctx.fill();
    }

    const strokeSeries = (getter: (s: CriticTraceStep) => number | null, color: string, lw: number, dash: number[]) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i += stride) {
        const val = getter(steps[i]!);
        if (val === null || !Number.isFinite(val)) continue;
        const x = toX(i);
        const y = toY(val);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    strokeSeries(getG, gColor, 1.0, [2, 2]);
    strokeSeries(getV, vColor, 1.4, []);

    // 좌상단 트랙 라벨
    ctx.fillStyle = vColor;
    ctx.font = "bold 8.5px ui-monospace, Consolas, monospace";
    ctx.fillText(tag, padL + 2, top + 10);

    return { top, height, minY, spanY, stride, getV, getG, vColor, gColor };
  }

  private ensureSparkBgCache(trace: CriticTraceData, w: number, h: number, effDpr: number): void {
    if (
      this.sparkBgCanvas &&
      this.sparkBgTrace === trace &&
      this.sparkBgMode === this.sparkMode &&
      this.sparkBgW === w &&
      this.sparkBgH === h &&
      this.sparkBgDpr === effDpr
    ) {
      return;
    }
    const bgCanvas = this.sparkBgCanvas ?? document.createElement("canvas");
    bgCanvas.width = Math.round(w * effDpr);
    bgCanvas.height = Math.round(h * effDpr);
    let bctx = this.sparkBgCtx;
    if (!bctx || bgCanvas !== this.sparkBgCanvas) {
      bctx = bgCanvas.getContext("2d");
      if (!bctx) return;
      this.sparkBgCtx = bctx;
    }

    bctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    bctx.fillStyle = "rgba(6,11,20,.9)";
    bctx.fillRect(0, 0, w, h);

    const steps = trace.steps;
    const stride = Math.max(1, Math.floor(steps.length / 240));
    const showDual = this.sparkMode === "both" && trace.meta.twin_critic;
    const metas: SparkTrackMeta[] = [];

    if (showDual) {
      const half = Math.floor(h / 2);
      const halfY = Math.round(half) + 0.5;
      bctx.strokeStyle = "rgba(130,170,220,.16)";
      bctx.lineWidth = 1;
      bctx.beginPath();
      bctx.moveTo(0, halfY);
      bctx.lineTo(w, halfY);
      bctx.stroke();

      const mL = this.renderSparkTrackBg(
        bctx, steps, stride, 0, half, w,
        s => s.pred_value_long ?? s.pred_value,
        s => s.normalized_return,
        "#42d4ff", "#ffd166", "rgba(66,212,255,.14)", "L",
      );
      if (mL) metas.push(mL);
      const mS = this.renderSparkTrackBg(
        bctx, steps, stride, half, h - half, w,
        s => s.pred_value_short,
        s => s.normalized_return_short,
        "#ff9f43", "#ffe4a8", "rgba(255,159,67,.16)", "S",
      );
      if (mS) metas.push(mS);
    } else if (this.sparkMode === "short" && trace.meta.twin_critic) {
      const mS = this.renderSparkTrackBg(
        bctx, steps, stride, 0, h, w,
        s => s.pred_value_short,
        s => s.normalized_return_short,
        "#ff9f43", "#ffe4a8", "rgba(255,159,67,.18)", "V_S",
      );
      if (mS) metas.push(mS);
    } else {
      const mL = this.renderSparkTrackBg(
        bctx, steps, stride, 0, h, w,
        s => s.pred_value_long ?? s.pred_value,
        s => s.normalized_return,
        "#42d4ff", "#ffd166", "rgba(66,212,255,.16)", "V_L",
      );
      if (mL) metas.push(mL);
    }

    this.sparkBgCanvas = bgCanvas;
    this.sparkBgTrace = trace;
    this.sparkBgMode = this.sparkMode;
    this.sparkBgW = w;
    this.sparkBgH = h;
    this.sparkBgDpr = effDpr;
    this.sparkTrackMetas = metas;
  }

  private drawSparkline(trace: CriticTraceData, currentIdx: number, panelScale: number): void {
    const [ctx, w, h, effDpr] = this.resizeCanvas(this.sparkCanvas, 84, panelScale);
    if (!ctx) return;
    const steps = trace.steps;
    const n = steps.length;
    if (n < 2) return;

    // Blit cached static sparkline curve layer (only redraw cursor line + dots!)
    this.ensureSparkBgCache(trace, w, h, effDpr);
    if (this.sparkBgCanvas) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(this.sparkBgCanvas, 0, 0);
      ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    }

    const padL = 6;
    const plotW = w - 12;
    const cx = padL + (currentIdx / (n - 1)) * plotW;

    // 전체 수직 재생 커서 (flat halo instead of shadowBlur)
    ctx.strokeStyle = "rgba(255,255,255,.22)";
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.stroke();
    ctx.strokeStyle = "rgba(255,255,255,.85)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.stroke();

    // 현재 시점 도트 마커
    const curStep = steps[currentIdx]!;
    for (const meta of this.sparkTrackMetas) {
      const toY = (val: number) => meta.top + 4 + (meta.height - 8) * (1 - (val - meta.minY) / meta.spanY);
      const curG = meta.getG(curStep);
      if (curG !== null && Number.isFinite(curG)) {
        ctx.fillStyle = meta.gColor;
        ctx.beginPath();
        ctx.arc(cx, toY(curG), 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      const curV = meta.getV(curStep);
      if (curV !== null && Number.isFinite(curV)) {
        const vy = toY(curV);
        ctx.save();
        ctx.fillStyle = meta.vColor;
        ctx.globalAlpha = 0.28;
        ctx.beginPath();
        ctx.arc(cx, vy, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = meta.vColor;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(cx, vy, 3.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  public update(ai: AIRaceRequest, host: any, _cameraState: any, effectiveNowMs: number): void {
    if (!this.hydratedAI.has(ai)) {
      this.hydratedAI.add(ai);
      const bundle = ai.vizBundle;
      if (bundle) {
        const cached = getCachedBundleValue(bundle, "criticTrace") as CriticTraceData | undefined;
        if (cached) {
          this.applyTrace(cached, bundle.criticObsName ?? "critic-obs.json");
          markBundlePartHydrated(bundle, "critic");
        } else {
          try {
            const doc = getOrParseCriticObsDoc(bundle);
            if (doc !== undefined) {
              const parsed = this.loadTraceDoc(doc, bundle.criticObsName ?? "critic-obs.json");
              if (parsed) setCachedBundleValue(bundle, "criticTrace", parsed);
            }
          } catch (err) {
            this.statusEl.classList.add("is-err");
            this.statusEl.textContent = `로드 실패: ${err instanceof Error ? err.message : String(err)}`;
          } finally {
            markBundlePartHydrated(bundle, "critic");
          }
        }
      }
      if (!this.longPanel.hasSavedHidden()) this.longPanel.setHidden(false);
      if ((this.trace?.meta.twin_critic ?? true) && !this.shortPanel.hasSavedHidden()) {
        this.shortPanel.setHidden(false);
      }
      if (!this.summaryPanel.hasSavedHidden()) this.summaryPanel.setHidden(false);
    }
    if (!this.trace) return;

    const longVisible = !this.longPanel.isHidden();
    const shortVisible = !this.shortPanel.isHidden();
    const summaryVisible = !this.summaryPanel.isHidden();
    if (!longVisible && !shortVisible && !summaryVisible) return;

    const raceMs = currentRaceMs(host, effectiveNowMs);
    const idx = findNearestStepIndex(this.trace.steps, raceMs);
    const step = this.trace.steps[idx]!;
    const meta = this.trace.meta;

    // 1. 장기 V_long 패널 독립 갱신
    if (longVisible) {
      const longScale = this.longPanel.getScale();
      const longScaleChanged = Math.abs(longScale - this.lastLongScale) > 1e-4;
      const shouldDrawLong = longScaleChanged
        || this.lastLongStepIdx < 0
        || (idx !== this.lastLongStepIdx && effectiveNowMs - this.lastLongDrawAtMs >= MIN_REDRAW_INTERVAL_MS);
      if (shouldDrawLong) {
        this.lastLongStepIdx = idx;
        this.lastLongScale = longScale;
        this.lastLongDrawAtMs = effectiveNowMs;

        const vLong = step.pred_value_long ?? step.pred_value;
        const entLong = step.ent_long ?? (step.probs ? computeEntropy(step.probs) : step.pred_entropy);
        const stdLong = step.pred_std_long ?? step.pred_std;
        const longSub = `σ ${stdLong.toFixed(1)} · H ${entLong.toFixed(2)}${step.wall > 0 ? " · 벽!" : ""}`;
        if (longSub !== this.prevLongSub) {
          this.prevLongSub = longSub;
          this.longSubEl.textContent = longSub;
        }
        this.drawDistribution(
          this.longCanvas,
          96,
          longScale,
          step.probs,
          getLongBounds(meta),
          vLong,
          step.normalized_return,
          stdLong,
          PAL_LONG,
          true,
        );
      }
    }

    // 2. 단기 V_short 패널 독립 갱신
    if (shortVisible && meta.twin_critic) {
      const shortScale = this.shortPanel.getScale();
      const shortScaleChanged = Math.abs(shortScale - this.lastShortScale) > 1e-4;
      const shouldDrawShort = shortScaleChanged
        || this.lastShortStepIdx < 0
        || (idx !== this.lastShortStepIdx && effectiveNowMs - this.lastShortDrawAtMs >= MIN_REDRAW_INTERVAL_MS);
      if (shouldDrawShort) {
        this.lastShortStepIdx = idx;
        this.lastShortScale = shortScale;
        this.lastShortDrawAtMs = effectiveNowMs;

        const hasShortProbs = Boolean(step.probs_short && step.probs_short.length >= 2);
        const entShort = hasShortProbs ? (step.ent_short ?? computeEntropy(step.probs_short!)) : null;
        const shortSub = hasShortProbs
          ? `σ ${(step.pred_std_short ?? 0).toFixed(1)} · H ${entShort!.toFixed(2)}`
          : `게이지 · σ ${(step.pred_std_short ?? 0).toFixed(1)}`;
        if (shortSub !== this.prevShortSub) {
          this.prevShortSub = shortSub;
          this.shortSubEl.textContent = shortSub;
        }
        this.drawDistribution(
          this.shortCanvas,
          76,
          shortScale,
          hasShortProbs ? step.probs_short : null,
          getShortBounds(meta),
          step.pred_value_short ?? 0,
          step.normalized_return_short,
          step.pred_std_short,
          PAL_SHORT,
          true,
        );
      }
    }

    // 3. 타임라인·요약 패널 독립 갱신 (z-클리핑 바 + 스파크라인)
    if (summaryVisible) {
      const summaryScale = this.summaryPanel.getScale();
      const summaryScaleChanged = Math.abs(summaryScale - this.lastSummaryScale) > 1e-4;
      const sparkModeChanged = this.lastSparkMode !== this.sparkMode;
      const shouldDrawSummary = summaryScaleChanged
        || sparkModeChanged
        || this.lastSummaryStepIdx < 0
        || (idx !== this.lastSummaryStepIdx && effectiveNowMs - this.lastSummaryDrawAtMs >= MIN_REDRAW_INTERVAL_MS);
      if (shouldDrawSummary) {
        this.lastSummaryStepIdx = idx;
        this.lastSparkMode = this.sparkMode;
        this.lastSummaryScale = summaryScale;
        this.lastSummaryDrawAtMs = effectiveNowMs;

        const clip = computeZClipState(step, meta);
        const clipClass = `ai-chud-clip${clip.level === "ok" ? " is-ok" : clip.level === "warn" ? " is-warn" : clip.level === "clip" ? " is-clip" : ""}`;
        if (clipClass !== this.prevClipClass) {
          this.prevClipClass = clipClass;
          this.clipEl.className = clipClass;
        }
        if (clip.label !== this.prevClipLabel) {
          this.prevClipLabel = clip.label;
          this.clipLabelEl.textContent = clip.label;
        }
        this.drawClipBar(clip, summaryScale);

        this.drawSparkline(this.trace, idx, summaryScale);
      }
    }
  }

  public dispose(): void {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.longBgCache = null;
    this.shortBgCache = null;
    this.sparkBgCanvas = null;
    this.sparkBgCtx = null;
    this.sparkBgTrace = null;
    this.longPanel.dispose();
    this.shortPanel.dispose();
    this.summaryPanel.dispose();
  }
}

let activeController: AICriticHudController | null = null;
let activeOwner: AIRaceRequest | null = null;
const restoreWrappedAI = new WeakSet<AIRaceRequest>();

export function updateAICriticHud(
  ai: AIRaceRequest,
  host: any,
  cameraState: any,
  effectiveNowMs: number,
): void {
  if (typeof document === "undefined") return;
  if (!activeController || activeOwner !== ai) {
    disposeAICriticHud();
    activeController = new AICriticHudController();
    activeOwner = ai;
  }
  if (!restoreWrappedAI.has(ai)) {
    restoreWrappedAI.add(ai);
    const controller = activeController;
    const originalRestore = ai.restore.bind(ai);
    ai.restore = () => {
      if (activeController === controller && activeOwner === ai) disposeAICriticHud();
      originalRestore();
    };
  }
  activeController.update(ai, host, cameraState, effectiveNowMs);
}

export function disposeAICriticHud(): void {
  if (activeController) {
    activeController.dispose();
    activeController = null;
    activeOwner = null;
  }
}

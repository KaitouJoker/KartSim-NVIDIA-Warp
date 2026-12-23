import type { AIRaceRequest } from "./ai-race";
import { createFloatingHudPanel, type FloatingHudPanel } from "./ai-hud-chrome";

const STYLE_ID = "kartsim-ai-network-hud-style";
const MIN_REDRAW_INTERVAL_MS = 32;
const LAYER_NORM_EPS = 1e-5;
const OBS_STD_EPS = 1e-6;

export interface VizTensorDesc {
  name: string;
  shape: number[];
  dtype: string;
  offsetBytes: number;
  byteLength: number;
}

export interface VizHeader {
  format: string;
  arch: string;
  obsDim: number;
  normDim: number;
  dynObsSlots: number;
  actorDim: number;
  criticDim: number;
  numBlocks: number;
  twinCritic: boolean;
  criticLoss: string;
  criticBins: number;
  criticZVmin: number | null;
  criticZVmax: number | null;
  criticSigma: number;
  heads: number[];
  popartMean: number[] | number | null;
  popartStd: number[] | number | null;
  popartUpdates: number | null;
  criticEdges: number[] | null;
  criticCenters: number[] | null;
  payloadOffset?: number;
  tensors: VizTensorDesc[];
}

export interface VizModel {
  header: VizHeader;
  tensors: Map<string, Float32Array>;
  totalParams: number;
  actorParams: number;
  criticParams: number;
  layerWeightNorms: Array<{ name: string; norm: number }>;
  criticCenters: Float32Array | null;
  popartMean: number[];
  popartStd: number[];
  scratch: {
    normObs: Float32Array;
    aCur: Float32Array;
    aLn: Float32Array;
    aH1: Float32Array;
    aDelta: Float32Array;
    aOut: Float32Array;
    aLogits: Float32Array;
    aProbs: Float32Array;
    cCur: Float32Array;
    cLn: Float32Array;
    cH1: Float32Array;
    cDelta: Float32Array;
    cOut: Float32Array;
    cMid: Float32Array;
  };
}

export interface BlockTrace {
  out: Float32Array;
  outNorm: number;
  deltaNorm: number;
}

export interface ResMlpForwardResult {
  actorLogits: Float32Array;
  actorProbs: Float32Array;
  actorBlocks: BlockTrace[];
  criticBlocks: BlockTrace[];
  vShort: number | null;
  vLong: number;
  criticProbsShort: Float32Array | null;
  criticProbsLong: Float32Array | null;
}

export interface ObsTraceStep {
  step: number;
  time_ms: number;
  obs: number[];
}

export interface ObsTraceData {
  steps: ObsTraceStep[];
  obsDim: number;
}

/** Exact IEEE-754 binary16 -> binary32 decoder. */
export function decodeFloat16(h: number): number {
  const s = (h & 0x8000) !== 0 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x03ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f === 0 ? s * Infinity : NaN;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

function l2Norm(arr: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i]!;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function parseVizbin(buffer: ArrayBuffer): VizModel {
  if (buffer.byteLength < 8) {
    throw new Error("파일 크기가 너무 작습니다.");
  }
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(bytes[0]!, bytes[1]!, bytes[2]!, bytes[3]!);
  if (magic !== "KVIZ") {
    throw new Error(`잘못된 매직 헤더입니다: "${magic}" (KVIZ 필요)`);
  }
  const view = new DataView(buffer);
  const headerLen = view.getUint32(4, true);
  if (headerLen === 0 || 8 + headerLen > buffer.byteLength) {
    throw new Error(`잘못된 헤더 길이입니다: ${headerLen}`);
  }
  const headerText = new TextDecoder("utf-8").decode(bytes.subarray(8, 8 + headerLen));
  const rawHeader = JSON.parse(headerText) as Record<string, unknown>;
  if (rawHeader.format !== "kart-resmlp-viz-v1") {
    throw new Error(`지원하지 않는 모델 포맷입니다: ${String(rawHeader.format)}`);
  }

  const rawPayloadOffset = typeof rawHeader.payloadOffset === "number" && Number.isFinite(rawHeader.payloadOffset)
    ? Math.floor(rawHeader.payloadOffset)
    : Math.ceil((8 + headerLen) / 4) * 4;
  if (rawPayloadOffset < 8 + headerLen || rawPayloadOffset > buffer.byteLength) {
    throw new Error(`잘못된 payloadOffset: ${rawPayloadOffset}`);
  }

  const header = rawHeader as unknown as VizHeader;
  const tensors = new Map<string, Float32Array>();
  let totalParams = 0;
  let actorParams = 0;
  let criticParams = 0;
  const layerWeightNorms: Array<{ name: string; norm: number }> = [];

  for (const desc of header.tensors) {
    const start = rawPayloadOffset + desc.offsetBytes;
    const end = start + desc.byteLength;
    if (start < rawPayloadOffset || end > buffer.byteLength) {
      throw new Error(`텐서 범위 초과: ${desc.name}`);
    }
    const count = desc.shape.reduce((acc, d) => acc * d, 1);
    const dtype = String(desc.dtype).toLowerCase();
    const out = new Float32Array(count);

    if (dtype === "f32" || dtype === "fp32" || dtype === "float32") {
      if (desc.byteLength < count * 4) throw new Error(`f32 바이트 길이 불일치: ${desc.name}`);
      if (start % 4 === 0) {
        out.set(new Float32Array(buffer, start, count));
      } else {
        for (let i = 0; i < count; i += 1) out[i] = view.getFloat32(start + i * 4, true);
      }
    } else if (dtype === "f16" || dtype === "fp16" || dtype === "float16") {
      if (desc.byteLength < count * 2) throw new Error(`f16 바이트 길이 불일치: ${desc.name}`);
      if (start % 2 === 0) {
        const u16 = new Uint16Array(buffer, start, count);
        for (let i = 0; i < count; i += 1) out[i] = decodeFloat16(u16[i]!);
      } else {
        for (let i = 0; i < count; i += 1) out[i] = decodeFloat16(view.getUint16(start + i * 2, true));
      }
    } else {
      throw new Error(`지원하지 않는 dtype(${dtype}): ${desc.name}`);
    }

    tensors.set(desc.name, out);
    if (desc.name.startsWith("actor")) {
      actorParams += count;
      totalParams += count;
    } else if (desc.name.startsWith("critic") && desc.name !== "critic_edges" && desc.name !== "critic_centers" && !desc.name.startsWith("critic_popart")) {
      criticParams += count;
      totalParams += count;
    }
    if (desc.name.endsWith(".weight") && desc.shape.length === 2) {
      layerWeightNorms.push({ name: desc.name.replace(/\.weight$/, ""), norm: l2Norm(out) });
    }
  }

  const criticCenters = Array.isArray(header.criticCenters) && header.criticCenters.length > 0
    ? Float32Array.from(header.criticCenters)
    : tensors.get("critic_centers") ?? null;

  const popartMean = Array.isArray(header.popartMean)
    ? header.popartMean.map(Number)
    : typeof header.popartMean === "number"
      ? [header.popartMean]
      : header.twinCritic ? [0, 0] : [0];
  const popartStd = Array.isArray(header.popartStd)
    ? header.popartStd.map(v => Math.max(1e-2, Number(v)))
    : typeof header.popartStd === "number"
      ? [Math.max(1e-2, header.popartStd)]
      : header.twinCritic ? [1, 1] : [1];

  const actorLogitsLen = header.heads.reduce((a, b) => a + b, 0);
  const aDim = header.actorDim;
  const cDim = header.criticDim;
  return {
    header,
    tensors,
    totalParams,
    actorParams,
    criticParams,
    layerWeightNorms,
    criticCenters,
    popartMean,
    popartStd,
    scratch: {
      normObs: new Float32Array(header.obsDim),
      aCur: new Float32Array(aDim),
      aLn: new Float32Array(aDim),
      aH1: new Float32Array(aDim),
      aDelta: new Float32Array(aDim),
      aOut: new Float32Array(aDim),
      aLogits: new Float32Array(actorLogitsLen),
      aProbs: new Float32Array(actorLogitsLen),
      cCur: new Float32Array(cDim),
      cLn: new Float32Array(cDim),
      cH1: new Float32Array(cDim),
      cDelta: new Float32Array(cDim),
      cOut: new Float32Array(cDim),
      cMid: new Float32Array(128),
    },
  };
}

function need(model: VizModel, name: string): Float32Array {
  const t = model.tensors.get(name);
  if (!t) throw new Error(`필수 텐서 누락: ${name}`);
  return t;
}

function linearInto(out: Float32Array, x: Float32Array, w: Float32Array, b: Float32Array): void {
  const outDim = b.length;
  const inDim = x.length;
  for (let o = 0; o < outDim; o += 1) {
    const row = o * inDim;
    let sum = b[o]!;
    for (let i = 0; i < inDim; i += 1) sum += w[row + i]! * x[i]!;
    out[o] = sum;
  }
}

function layerNormInto(out: Float32Array, x: Float32Array, w: Float32Array, b: Float32Array): void {
  const d = x.length;
  let mean = 0;
  for (let i = 0; i < d; i += 1) mean += x[i]!;
  mean /= d;
  let varSum = 0;
  for (let i = 0; i < d; i += 1) {
    const diff = x[i]! - mean;
    varSum += diff * diff;
  }
  const inv = 1 / Math.sqrt(varSum / d + LAYER_NORM_EPS);
  for (let i = 0; i < d; i += 1) out[i] = (x[i]! - mean) * inv * w[i]! + b[i]!;
}

function siluInPlace(x: Float32Array): void {
  for (let i = 0; i < x.length; i += 1) {
    const v = x[i]!;
    x[i] = v / (1 + Math.exp(-v));
  }
}

function softmaxSliceInto(dst: Float32Array, src: Float32Array, start: number, len: number): void {
  let maxV = -Infinity;
  for (let i = 0; i < len; i += 1) {
    const sv = src[start + i]!;
    if (sv > maxV) maxV = sv;
  }
  let sum = 0;
  for (let i = 0; i < len; i += 1) {
    const e = Math.exp(src[start + i]! - maxV);
    dst[start + i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / len;
  for (let i = 0; i < len; i += 1) dst[start + i] = dst[start + i]! * inv;
}

function normalizeObsInto(dst: Float32Array, rawObs: ArrayLike<number>, model: VizModel): void {
  const { normDim, dynObsSlots, obsDim } = model.header;
  const obsMean = need(model, "obs_mean");
  const obsVar = need(model, "obs_var");

  for (let i = 0; i < normDim; i += 1) {
    const raw = Number(rawObs[i] ?? 0);
    const std = Math.sqrt(Math.max(0, obsVar[i]!)) + OBS_STD_EPS;
    const v = (raw - obsMean[i]!) / std;
    if (Number.isNaN(v)) dst[i] = 0;
    else if (v === Infinity || v > 8) dst[i] = 8;
    else if (v === -Infinity || v < -8) dst[i] = -8;
    else dst[i] = v;
  }

  if (dynObsSlots > 0) {
    for (let s = 0; s < dynObsSlots; s += 1) {
      const base = normDim + s * 12;
      if (base + 12 > obsDim) break;
      for (let j = 0; j < 12; j += 1) {
        const rv = Number(rawObs[base + j] ?? 0);
        dst[base + j] = Number.isFinite(rv) ? rv : 0;
      }
      const valid = dst[base + 11]! > 0.5;
      if (!valid) {
        for (let j = 0; j < 12; j += 1) dst[base + j] = 0;
      } else if (dst[base + 10]! <= 0.5) {
        dst[base + 3] = 0;
        dst[base + 4] = 0;
        dst[base + 5] = 0;
      }
    }
  }
}

/** Pure-TS ResMlpPolicy forward pass matching kart-train/webclone/rl/resmlp_model.py verbatim. */
export function forwardResMlp(model: VizModel, rawObs: ArrayLike<number>): ResMlpForwardResult {
  const { header, scratch } = model;
  normalizeObsInto(scratch.normObs, rawObs, model);

  // Actor forward
  linearInto(scratch.aCur, scratch.normObs, need(model, "actor_stem.weight"), need(model, "actor_stem.bias"));
  const actorBlocks: BlockTrace[] = [];
  for (let b = 0; b < header.numBlocks; b += 1) {
    const p = `actor_blocks.${b}`;
    layerNormInto(scratch.aLn, scratch.aCur, need(model, `${p}.norm.weight`), need(model, `${p}.norm.bias`));
    linearInto(scratch.aH1, scratch.aLn, need(model, `${p}.fc1.weight`), need(model, `${p}.fc1.bias`));
    siluInPlace(scratch.aH1);
    linearInto(scratch.aDelta, scratch.aH1, need(model, `${p}.fc2.weight`), need(model, `${p}.fc2.bias`));
    for (let i = 0; i < scratch.aCur.length; i += 1) scratch.aCur[i] = scratch.aCur[i]! + scratch.aDelta[i]!;
    const snap = scratch.aCur.slice();
    actorBlocks.push({ out: snap, outNorm: l2Norm(snap), deltaNorm: l2Norm(scratch.aDelta) });
  }
  layerNormInto(scratch.aOut, scratch.aCur, need(model, "actor_norm.weight"), need(model, "actor_norm.bias"));
  linearInto(scratch.aLogits, scratch.aOut, need(model, "actor_head.weight"), need(model, "actor_head.bias"));
  let offset = 0;
  for (const hSize of header.heads) {
    softmaxSliceInto(scratch.aProbs, scratch.aLogits, offset, hSize);
    offset += hSize;
  }

  // Critic forward
  linearInto(scratch.cCur, scratch.normObs, need(model, "critic_stem.weight"), need(model, "critic_stem.bias"));
  const criticBlocks: BlockTrace[] = [];
  for (let b = 0; b < header.numBlocks; b += 1) {
    const p = `critic_blocks.${b}`;
    layerNormInto(scratch.cLn, scratch.cCur, need(model, `${p}.norm.weight`), need(model, `${p}.norm.bias`));
    linearInto(scratch.cH1, scratch.cLn, need(model, `${p}.fc1.weight`), need(model, `${p}.fc1.bias`));
    siluInPlace(scratch.cH1);
    linearInto(scratch.cDelta, scratch.cH1, need(model, `${p}.fc2.weight`), need(model, `${p}.fc2.bias`));
    for (let i = 0; i < scratch.cCur.length; i += 1) scratch.cCur[i] = scratch.cCur[i]! + scratch.cDelta[i]!;
    const snap = scratch.cCur.slice();
    criticBlocks.push({ out: snap, outNorm: l2Norm(snap), deltaNorm: l2Norm(scratch.cDelta) });
  }
  layerNormInto(scratch.cOut, scratch.cCur, need(model, "critic_norm.weight"), need(model, "critic_norm.bias"));

  const isHl = header.criticLoss === "hl_gauss" || header.criticLoss === "hl_gauss_popart";
  const isPopart = header.criticLoss === "hl_gauss_popart";
  const outDim = isHl ? Math.max(2, header.criticBins) : 1;

  const evalValue = (logits: Float32Array, headIdx: number): [number, Float32Array | null] => {
    if (!isHl || !model.criticCenters) return [logits[0] ?? 0, null];
    const probs = new Float32Array(outDim);
    softmaxSliceInto(probs, logits, 0, outDim);
    let zVal = 0;
    for (let i = 0; i < outDim; i += 1) zVal += probs[i]! * model.criticCenters[i]!;
    if (isPopart) {
      const mu = model.popartMean[headIdx] ?? model.popartMean[0] ?? 0;
      const sd = model.popartStd[headIdx] ?? model.popartStd[0] ?? 1;
      return [mu + sd * zVal, probs];
    }
    return [zVal, probs];
  };

  let vShort: number | null = null;
  let vLong = 0;
  let criticProbsShort: Float32Array | null = null;
  let criticProbsLong: Float32Array | null = null;

  if (header.twinCritic) {
    const sLogits = new Float32Array(outDim);
    linearInto(scratch.cMid, scratch.cOut, need(model, "critic_head_short.0.weight"), need(model, "critic_head_short.0.bias"));
    siluInPlace(scratch.cMid);
    linearInto(sLogits, scratch.cMid, need(model, "critic_head_short.2.weight"), need(model, "critic_head_short.2.bias"));
    [vShort, criticProbsShort] = evalValue(sLogits, 0);

    const lLogits = new Float32Array(outDim);
    linearInto(scratch.cMid, scratch.cOut, need(model, "critic_head_long.0.weight"), need(model, "critic_head_long.0.bias"));
    siluInPlace(scratch.cMid);
    linearInto(lLogits, scratch.cMid, need(model, "critic_head_long.2.weight"), need(model, "critic_head_long.2.bias"));
    [vLong, criticProbsLong] = evalValue(lLogits, 1);
  } else {
    const cLogits = new Float32Array(outDim);
    linearInto(cLogits, scratch.cOut, need(model, "critic_head.weight"), need(model, "critic_head.bias"));
    [vLong, criticProbsLong] = evalValue(cLogits, 0);
  }

  return {
    actorLogits: scratch.aLogits.slice(),
    actorProbs: scratch.aProbs.slice(),
    actorBlocks,
    criticBlocks,
    vShort,
    vLong,
    criticProbsShort,
    criticProbsLong,
  };
}

export function parseObsTrace(raw: unknown): ObsTraceData {
  if (!raw || typeof raw !== "object") throw new Error("유효한 JSON 객체가 아닙니다.");
  const doc = raw as Record<string, unknown>;
  if (!Array.isArray(doc.steps) || doc.steps.length === 0) {
    throw new Error("steps 배열이 비어 있습니다.");
  }
  const steps: ObsTraceStep[] = [];
  let obsDim = 0;
  for (let i = 0; i < doc.steps.length; i += 1) {
    const s = doc.steps[i] as Record<string, unknown> | null;
    if (!s || !Array.isArray(s.obs) || s.obs.length === 0) continue;
    const obs = s.obs.map(v => Number(v));
    if (obsDim === 0) obsDim = obs.length;
    steps.push({
      step: typeof s.step === "number" ? s.step : i + 1,
      time_ms: typeof s.time_ms === "number" && Number.isFinite(s.time_ms) ? s.time_ms : 0,
      obs,
    });
  }
  if (steps.length === 0) {
    throw new Error("obs 배열을 포함한 스텝이 없습니다.");
  }
  return { steps, obsDim };
}

function findNearestObsIdx(steps: ReadonlyArray<ObsTraceStep>, targetTimeMs: number): number {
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
  return Math.abs(steps[lo]!.time_ms - targetTimeMs) <= Math.abs(steps[hi]!.time_ms - targetTimeMs) ? lo : hi;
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

function divergingColor(v: number, clampAbs = 2.5): string {
  const t = Math.max(-1, Math.min(1, v / clampAbs));
  if (t >= 0) {
    const r = Math.round(14 + (255 - 14) * t);
    const g = Math.round(21 + (176 - 21) * t);
    const b = Math.round(32 + (32 - 32) * t);
    return `rgb(${r},${g},${b})`;
  }
  const u = -t;
  const r = Math.round(14 + (47 - 14) * u);
  const g = Math.round(21 + (136 - 21) * u);
  const b = Math.round(32 + (255 - 32) * u);
  return `rgb(${r},${g},${b})`;
}

function ensureStyle(): void {
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
.ai-nhud-wrap { display:flex; flex-direction:column; gap:5px; font-size:10.5px; color:#e6eef9; }
.ai-nhud-row { display:flex; align-items:center; gap:4px; flex-wrap:wrap; }
.ai-nhud-btn {
  appearance:none; border:1px solid rgba(130,170,220,.32); background:rgba(24,38,60,.85);
  color:#e6eef9; border-radius:6px; padding:2px 7px; font-size:10px; font-weight:600;
  cursor:pointer; line-height:1.35;
}
.ai-nhud-btn:hover:not(:disabled) { background:rgba(46,74,114,.95); border-color:rgba(120,200,255,.6); }
.ai-nhud-btn:disabled { opacity:.4; cursor:default; }
.ai-nhud-pills { display:flex; gap:3px; flex-wrap:wrap; align-items:center; }
.ai-nhud-pill {
  font-size:9px; padding:1px 5px; border-radius:99px; font-variant-numeric:tabular-nums;
  background:rgba(255,255,255,.06); color:#b2c7e0; border:1px solid rgba(140,175,220,.18);
}
.ai-nhud-pill.is-live-s { color:#ffb36b; border-color:rgba(255,159,67,.35); background:rgba(255,159,67,.12); }
.ai-nhud-pill.is-live-l { color:#6ce0ff; border-color:rgba(66,212,255,.35); background:rgba(66,212,255,.12); }
.ai-nhud-status { font-size:9.5px; color:#9eb2cc; line-height:1.3; word-break:break-all; }
.ai-nhud-status.is-err { color:#ff8a80; }
.ai-nhud-empty {
  border:1px dashed rgba(130,170,220,.3); border-radius:8px; padding:10px;
  color:#a8bbd4; line-height:1.45; background:rgba(8,14,24,.5); font-size:10.5px; text-align:center;
}
.ai-nhud-note {
  border:1px solid rgba(255,209,102,.32); border-radius:6px; padding:4px 7px;
  color:#ffe299; background:rgba(72,52,12,.38); font-size:9.5px; line-height:1.35;
}
.ai-nhud-card {
  border:1px solid rgba(120,160,210,.2); border-radius:8px; padding:4px;
  background:rgba(6,11,20,.68); display:flex; flex-direction:column; gap:2px;
}
.ai-nhud-head { display:flex; justify-content:space-between; align-items:center; padding:0 3px; font-size:10px; }
.ai-nhud-title { font-weight:700; color:#dce9fa; }
.ai-nhud-sub { color:#8fa6c4; font-size:9px; font-variant-numeric:tabular-nums; }
.ai-nhud-canvas { width:100%; display:block; border-radius:5px; }
`;
  document.head.appendChild(style);
}

class AINetworkHudController {
  private panel: FloatingHudPanel;
  private modelInput: HTMLInputElement;
  private obsInput: HTMLInputElement;
  private clearBtn: HTMLButtonElement;
  private pillsEl: HTMLDivElement;
  private statusEl: HTMLDivElement;
  private emptyEl: HTMLDivElement;
  private noteEl: HTMLDivElement;
  private weightSecEl: HTMLDivElement;
  private weightCanvas: HTMLCanvasElement;
  private liveSecEl: HTMLDivElement;
  private actionCanvas: HTMLCanvasElement;
  private flowCanvas: HTMLCanvasElement;
  private flowSubEl: HTMLSpanElement;

  private model: VizModel | null = null;
  private modelName = "";
  private obsTrace: ObsTraceData | null = null;
  private obsName = "";
  private lastStepIdx = -1;
  private lastDrawAtMs = 0;
  private staticDrawn = false;
  private hydratedAI = new WeakSet<AIRaceRequest>();

  constructor() {
    ensureStyle();
    this.panel = createFloatingHudPanel({
      id: "ai-network",
      title: "AI 신경망 · 은닉층",
      storageKey: "kart.aiNetworkHud.v1",
      defaultCorner: "top-right",
      defaultOffsetX: 16,
      defaultOffsetY: 360,
      defaultWidth: 330,
      showButtonLabel: "신경망",
      showButtonIndex: 2,
      defaultHidden: true,
    });

    const wrap = document.createElement("div");
    wrap.className = "ai-nhud-wrap";

    const row = document.createElement("div");
    row.className = "ai-nhud-row";
    const modelBtn = document.createElement("button");
    modelBtn.type = "button";
    modelBtn.className = "ai-nhud-btn";
    modelBtn.textContent = "모델(.vizbin)";
    this.modelInput = document.createElement("input");
    this.modelInput.type = "file";
    this.modelInput.accept = ".vizbin,.bin";
    this.modelInput.hidden = true;
    modelBtn.addEventListener("click", () => this.modelInput.click());
    this.modelInput.addEventListener("change", () => void this.handleModelFile());

    const obsBtn = document.createElement("button");
    obsBtn.type = "button";
    obsBtn.className = "ai-nhud-btn";
    obsBtn.textContent = "관측(obs) JSON";
    this.obsInput = document.createElement("input");
    this.obsInput.type = "file";
    this.obsInput.accept = ".json,application/json";
    this.obsInput.hidden = true;
    obsBtn.addEventListener("click", () => this.obsInput.click());
    this.obsInput.addEventListener("change", () => void this.handleObsFile());

    this.clearBtn = document.createElement("button");
    this.clearBtn.type = "button";
    this.clearBtn.className = "ai-nhud-btn";
    this.clearBtn.textContent = "해제";
    this.clearBtn.disabled = true;
    this.clearBtn.addEventListener("click", () => this.clearAll());

    row.append(modelBtn, obsBtn, this.clearBtn, this.modelInput, this.obsInput);

    this.pillsEl = document.createElement("div");
    this.pillsEl.className = "ai-nhud-pills";

    this.statusEl = document.createElement("div");
    this.statusEl.className = "ai-nhud-status";
    this.statusEl.textContent = "모델 미로드";

    this.emptyEl = document.createElement("div");
    this.emptyEl.className = "ai-nhud-empty";
    this.emptyEl.textContent = ".vizbin 모델을 불러오세요. obs 포함 트레이스 JSON을 추가하면 실시간 행동 이퀄라이저와 은닉층 플로우 히트맵이 작동합니다.";

    this.noteEl = document.createElement("div");
    this.noteEl.className = "ai-nhud-note";
    this.noteEl.style.display = "none";

    // 관측 미로드 시 실측 가중치 노름 바 그래프
    this.weightSecEl = document.createElement("div");
    this.weightSecEl.className = "ai-nhud-card";
    this.weightSecEl.style.display = "none";
    const wHead = document.createElement("div");
    wHead.className = "ai-nhud-head";
    wHead.innerHTML = `<span class="ai-nhud-title">레이어 가중치 노름</span><span class="ai-nhud-sub">실측 · obs 대기</span>`;
    this.weightCanvas = document.createElement("canvas");
    this.weightCanvas.className = "ai-nhud-canvas";
    this.weightCanvas.style.height = "150px";
    this.weightSecEl.append(wHead, this.weightCanvas);

    // 라이브 순전파 그래픽 카드 2개
    this.liveSecEl = document.createElement("div");
    this.liveSecEl.style.display = "none";
    this.liveSecEl.style.flexDirection = "column";
    this.liveSecEl.style.gap = "5px";

    const actCard = document.createElement("div");
    actCard.className = "ai-nhud-card";
    const actHead = document.createElement("div");
    actHead.className = "ai-nhud-head";
    actHead.innerHTML = `<span class="ai-nhud-title">행동 확률 (5헤드)</span><span class="ai-nhud-sub">조향 컴퍼스 · 페달 · 스킬</span>`;
    this.actionCanvas = document.createElement("canvas");
    this.actionCanvas.className = "ai-nhud-canvas";
    this.actionCanvas.style.height = "116px";
    actCard.append(actHead, this.actionCanvas);

    const flowCard = document.createElement("div");
    flowCard.className = "ai-nhud-card";
    const flowHead = document.createElement("div");
    flowHead.className = "ai-nhud-head";
    const flowTitle = document.createElement("span");
    flowTitle.className = "ai-nhud-title";
    flowTitle.textContent = "신경망 플로우 · 은닉층 활성";
    this.flowSubEl = document.createElement("span");
    this.flowSubEl.className = "ai-nhud-sub";
    flowHead.append(flowTitle, this.flowSubEl);
    this.flowCanvas = document.createElement("canvas");
    this.flowCanvas.className = "ai-nhud-canvas";
    this.flowCanvas.style.height = "146px";
    flowCard.append(flowHead, this.flowCanvas);

    this.liveSecEl.append(actCard, flowCard);
    wrap.append(row, this.pillsEl, this.statusEl, this.emptyEl, this.noteEl, this.weightSecEl, this.liveSecEl);
    this.panel.body.appendChild(wrap);
  }

  public loadModelBuffer(buf: ArrayBuffer, name: string): boolean {
    try {
      this.model = parseVizbin(buf);
      this.modelName = name;
      this.lastStepIdx = -1;
      this.staticDrawn = false;
      this.clearBtn.disabled = false;
      this.syncLayout();
      this.renderPills();
      return true;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `모델 로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  public loadObsText(text: string, name: string): boolean {
    try {
      this.obsTrace = parseObsTrace(JSON.parse(text));
      this.obsName = name;
      this.lastStepIdx = -1;
      this.staticDrawn = false;
      this.clearBtn.disabled = false;
      this.syncLayout();
      this.renderPills();
      return true;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `관측 JSON 로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  private async handleModelFile(): Promise<void> {
    const file = this.modelInput.files?.[0];
    this.modelInput.value = "";
    if (!file) return;
    const buf = await file.arrayBuffer();
    this.loadModelBuffer(buf, file.name);
  }

  private async handleObsFile(): Promise<void> {
    const file = this.obsInput.files?.[0];
    this.obsInput.value = "";
    if (!file) return;
    const text = await file.text();
    this.loadObsText(text, file.name);
  }

  private clearAll(): void {
    this.model = null;
    this.modelName = "";
    this.obsTrace = null;
    this.obsName = "";
    this.lastStepIdx = -1;
    this.staticDrawn = false;
    this.clearBtn.disabled = true;
    this.pillsEl.innerHTML = "";
    this.syncLayout();
    this.statusEl.classList.remove("is-err");
    this.statusEl.textContent = "모델 미로드";
  }

  private renderPills(vShort?: number | null, vLong?: number | null): void {
    if (!this.model) {
      this.pillsEl.innerHTML = "";
      if (this.obsTrace && this.obsName) {
        this.statusEl.classList.remove("is-err");
        this.statusEl.textContent = `${this.obsName} (${this.obsTrace.steps.length}) · 모델 대기`;
      }
      return;
    }
    const h = this.model.header;
    const pills: string[] = [
      `<span class="ai-nhud-pill">${h.arch}</span>`,
      `<span class="ai-nhud-pill">${(this.model.totalParams / 1e6).toFixed(2)}M</span>`,
      `<span class="ai-nhud-pill">${h.obsDim}d</span>`,
      `<span class="ai-nhud-pill">${h.criticBins}b</span>`,
    ];
    if (h.criticZVmin !== null && h.criticZVmax !== null) {
      pills.push(`<span class="ai-nhud-pill">±${Math.max(Math.abs(h.criticZVmin), Math.abs(h.criticZVmax)).toFixed(0)}σ</span>`);
    }
    if (vShort !== null && vShort !== undefined) {
      pills.push(`<span class="ai-nhud-pill is-live-s">Vs ${vShort.toFixed(1)}</span>`);
    }
    if (vLong !== null && vLong !== undefined) {
      pills.push(`<span class="ai-nhud-pill is-live-l">Vl ${vLong.toFixed(1)}</span>`);
    }
    this.pillsEl.innerHTML = pills.join("");
    this.statusEl.classList.remove("is-err");
    this.statusEl.textContent = [this.modelName, this.obsName ? `${this.obsName} (${this.obsTrace?.steps.length ?? 0})` : null]
      .filter(Boolean).join(" · ");
  }

  private syncLayout(): void {
    if (!this.model) {
      this.emptyEl.style.display = "";
      this.noteEl.style.display = "none";
      this.weightSecEl.style.display = "none";
      this.liveSecEl.style.display = "none";
      return;
    }
    this.emptyEl.style.display = "none";
    const h = this.model.header;
    if (!this.obsTrace) {
      this.noteEl.style.display = "";
      this.noteEl.textContent = "관측(obs) JSON을 불러오면 실시간 활성과 행동 확률이 작동합니다.";
      this.weightSecEl.style.display = "flex";
      this.liveSecEl.style.display = "none";
    } else if (this.obsTrace.obsDim !== h.obsDim) {
      this.noteEl.style.display = "";
      this.noteEl.textContent = `obs 차원 불일치: 모델 ${h.obsDim} vs 파일 ${this.obsTrace.obsDim}`;
      this.weightSecEl.style.display = "flex";
      this.liveSecEl.style.display = "none";
    } else {
      this.noteEl.style.display = "none";
      this.weightSecEl.style.display = "none";
      this.liveSecEl.style.display = "flex";
    }
  }

  private resizeCanvas(canvas: HTMLCanvasElement, cssH: number): [CanvasRenderingContext2D | null, number, number] {
    const cssW = Math.max(120, Math.round(canvas.clientWidth || 306));
    const dpr = Math.min(2, (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1);
    const w = Math.round(cssW * dpr);
    const h = Math.round(cssH * dpr);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return [null, cssW, cssH];
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    return [ctx, cssW, cssH];
  }

  private drawWeightNorms(model: VizModel): void {
    const items = model.layerWeightNorms;
    const rowH = 11;
    const cssH = Math.max(84, Math.min(210, items.length * rowH + 10));
    this.weightCanvas.style.height = `${cssH}px`;
    const [ctx, w, h] = this.resizeCanvas(this.weightCanvas, cssH);
    if (!ctx) return;
    ctx.fillStyle = "rgba(6,11,20,.9)";
    ctx.fillRect(0, 0, w, h);

    let maxNorm = 1e-4;
    for (const item of items) if (item.norm > maxNorm) maxNorm = item.norm;
    const labelW = 118;
    const barMaxW = Math.max(30, w - labelW - 42);
    ctx.font = "8.5px ui-monospace, Consolas, monospace";
    items.forEach((item, idx) => {
      const y = 5 + idx * rowH;
      if (y + rowH > h) return;
      ctx.fillStyle = "#96adc8";
      ctx.fillText(item.name.slice(0, 19), 5, y + 7.5);
      const bw = Math.max(2, (item.norm / maxNorm) * barMaxW);
      const isActor = item.name.startsWith("actor");
      const g = ctx.createLinearGradient(labelW, 0, labelW + bw, 0);
      g.addColorStop(0, isActor ? "rgba(42,130,220,.45)" : "rgba(255,120,40,.45)");
      g.addColorStop(1, isActor ? "#42d4ff" : "#ff9f43");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.roundRect(labelW, y + 2, bw, 6, 3);
      ctx.fill();
      ctx.fillStyle = "#d8e6f8";
      ctx.fillText(item.norm.toFixed(1), labelW + barMaxW + 5, y + 7.5);
    });
  }

  /** Graphical 5-head equalizer: mini steering compass + pedal split bar + glowing skill meters. */
  private drawActionEqualizer(model: VizModel, probs: Float32Array): void {
    const [ctx, w, h] = this.resizeCanvas(this.actionCanvas, 116);
    if (!ctx) return;
    ctx.fillStyle = "rgba(6,11,20,.92)";
    ctx.fillRect(0, 0, w, h);

    const heads = model.header.heads;
    const steerLen = heads[0] ?? 4;
    const pNone = probs[0] ?? 0;
    const pLeft = probs[1] ?? 0;
    const pRight = probs[2] ?? 0;
    const pBoth = steerLen >= 4 ? (probs[3] ?? 0) : 0;
    const steerBest = (() => {
      let bi = 0;
      for (let i = 1; i < steerLen; i += 1) if ((probs[i] ?? 0) > (probs[bi] ?? 0)) bi = i;
      return bi;
    })();

    // 좌측: 미니 조향 컴퍼스
    const cx = 56;
    const cy = 54;
    const rOuter = 38;
    ctx.strokeStyle = "rgba(130,170,220,.18)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter * 0.55, 0, Math.PI * 2);
    ctx.stroke();

    const drawArc = (startA: number, endA: number, prob: number, color: string, isBest: boolean) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.22 + prob * 0.78;
      ctx.lineWidth = isBest ? 9 : 6;
      ctx.lineCap = "round";
      if (isBest) {
        ctx.shadowColor = color;
        ctx.shadowBlur = 9;
      }
      ctx.beginPath();
      ctx.arc(cx, cy, rOuter - 5, startA, endA);
      ctx.stroke();
      ctx.restore();
    };
    // 좌 호, 우 호, 동시(상단), 무(하단 점)
    drawArc(Math.PI * 0.72, Math.PI * 1.28, pLeft, "#42d4ff", steerBest === 1);
    drawArc(-Math.PI * 0.28, Math.PI * 0.28, pRight, "#a9b8ff", steerBest === 2);
    if (steerLen >= 4) drawArc(-Math.PI * 0.72, -Math.PI * 0.28, pBoth, "#ff7eb6", steerBest === 3);

    // 중앙 조향 화살표 벡터
    const steerVec = pRight - pLeft;
    const arrowLen = Math.min(rOuter - 10, Math.abs(steerVec) * (rOuter - 8));
    if (arrowLen > 2) {
      ctx.save();
      ctx.strokeStyle = "#42d4ff";
      ctx.lineWidth = 2.6;
      ctx.shadowColor = "#42d4ff";
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.sign(steerVec) * arrowLen, cy);
      ctx.stroke();
      ctx.restore();
    }
    ctx.save();
    ctx.fillStyle = steerBest === 0 ? "#e8f2ff" : "#5a7290";
    ctx.beginPath();
    ctx.arc(cx, cy, 4 + pNone * 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    ctx.font = "bold 8.5px system-ui, sans-serif";
    ctx.fillStyle = steerBest === 1 ? "#7ce0ff" : "#7389a6";
    ctx.fillText(`좌 ${Math.round(pLeft * 100)}`, cx - rOuter - 10, cy + 3);
    ctx.fillStyle = steerBest === 2 ? "#c5d1ff" : "#7389a6";
    ctx.fillText(`우 ${Math.round(pRight * 100)}`, cx + rOuter - 16, cy + 3);
    ctx.fillStyle = "#9ab2cf";
    ctx.fillText("조향", cx - 10, cy + rOuter + 14);
    if (steerLen >= 4 && pBoth > 0.01) {
      ctx.fillStyle = steerBest === 3 ? "#ffa8cf" : "#889cb8";
      ctx.fillText(`동시 ${Math.round(pBoth * 100)}%`, cx - 18, cy - rOuter - 4);
    }

    // 우측: 가속/브레이크 양방향 게이지 + 드리프트/부스터/익시드 글로우 미터 바
    const rx = 118;
    const rw = w - rx - 10;

    // 가속 (head 1: none, up, down)
    const aOff = steerLen;
    const aLen = heads[1] ?? 3;
    const pUp = probs[aOff + 1] ?? 0;
    const pDown = probs[aOff + 2] ?? 0;
    const aBest = (() => {
      let bi = 0;
      for (let i = 1; i < aLen; i += 1) if ((probs[aOff + i] ?? 0) > (probs[aOff + bi] ?? 0)) bi = i;
      return bi;
    })();

    const midX = rx + rw / 2;
    ctx.fillStyle = "#9bb2ce";
    ctx.font = "bold 9px system-ui, sans-serif";
    ctx.fillText("가속 / 브레이크", rx, 16);
    ctx.fillStyle = "rgba(255,255,255,.07)";
    ctx.beginPath();
    ctx.roundRect(rx, 21, rw, 14, 5);
    ctx.fill();
    // 브레이크(좌 빨강)
    if (pDown > 0.005) {
      const dw = (rw / 2) * pDown;
      ctx.save();
      ctx.fillStyle = aBest === 2 ? "#ff6b6b" : "rgba(255,107,107,.5)";
      if (aBest === 2) { ctx.shadowColor = "#ff6b6b"; ctx.shadowBlur = 7; }
      ctx.beginPath();
      ctx.roundRect(midX - dw, 21, dw, 14, [5, 0, 0, 5]);
      ctx.fill();
      ctx.restore();
    }
    // 전진(우 초록)
    if (pUp > 0.005) {
      const uw = (rw / 2) * pUp;
      ctx.save();
      ctx.fillStyle = aBest === 1 ? "#49d17d" : "rgba(73,209,125,.5)";
      if (aBest === 1) { ctx.shadowColor = "#49d17d"; ctx.shadowBlur = 7; }
      ctx.beginPath();
      ctx.roundRect(midX, 21, uw, 14, [0, 5, 5, 0]);
      ctx.fill();
      ctx.restore();
    }
    ctx.strokeStyle = "rgba(255,255,255,.35)";
    ctx.beginPath();
    ctx.moveTo(midX, 19);
    ctx.lineTo(midX, 37);
    ctx.stroke();
    ctx.font = "8.5px ui-monospace, Consolas, monospace";
    ctx.fillStyle = "#ffadad";
    ctx.fillText(`↓${Math.round(pDown * 100)}%`, rx + 3, 31.5);
    const upTxt = `↑${Math.round(pUp * 100)}%`;
    ctx.fillStyle = "#b8f7cb";
    ctx.fillText(upTxt, rx + rw - ctx.measureText(upTxt).width - 3, 31.5);

    // 드리프트 / 부스터 / 익시드 글로우 미터 바
    const meterDefs = [
      { label: "드리프트", headIdx: 2, color: "#ffd166", dark: "rgba(255,209,102,.25)" },
      { label: "부스터", headIdx: 3, color: "#ff9f43", dark: "rgba(255,159,67,.25)" },
      { label: "익시드", headIdx: 4, color: "#c792ea", dark: "rgba(199,146,234,.25)" },
    ];
    let headOff = steerLen + aLen;
    meterDefs.forEach((m, mi) => {
      const hLen = heads[m.headIdx] ?? 2;
      const pOn = probs[headOff + 1] ?? 0;
      const isOn = pOn >= (probs[headOff] ?? 0);
      headOff += hLen;
      const y = 46 + mi * 22;

      ctx.fillStyle = isOn ? m.color : "#8ca3bf";
      ctx.font = `${isOn ? "bold " : ""}9px system-ui, sans-serif`;
      ctx.fillText(m.label, rx, y + 9);

      const bx = rx + 44;
      const bw = rw - 74;
      ctx.fillStyle = "rgba(255,255,255,.07)";
      ctx.beginPath();
      ctx.roundRect(bx, y + 1, bw, 11, 5);
      ctx.fill();

      const fillW = Math.max(0, bw * pOn);
      if (fillW > 1) {
        const g = ctx.createLinearGradient(bx, 0, bx + bw, 0);
        g.addColorStop(0, m.dark);
        g.addColorStop(1, m.color);
        ctx.save();
        ctx.fillStyle = g;
        if (isOn) { ctx.shadowColor = m.color; ctx.shadowBlur = 8; }
        ctx.beginPath();
        ctx.roundRect(bx, y + 1, fillW, 11, 5);
        ctx.fill();
        ctx.restore();
      }
      ctx.fillStyle = isOn ? "#ffffff" : "#96adc8";
      ctx.font = "bold 8.5px ui-monospace, Consolas, monospace";
      const pct = `${Math.round(pOn * 100)}%`;
      ctx.fillText(pct, rx + rw - ctx.measureText(pct).width, y + 9.5);
    });
  }

  /** Neural flow diagram: Input -> Stem -> B0..B3 heat-grid strips w/ L2 & Δh gauges -> Output! */
  private drawFlowDiagram(res: ResMlpForwardResult): void {
    const [ctx, w, h] = this.resizeCanvas(this.flowCanvas, 146);
    if (!ctx) return;
    ctx.fillStyle = "rgba(6,11,20,.92)";
    ctx.fillRect(0, 0, w, h);

    const nA = res.actorBlocks.length;
    const nC = res.criticBlocks.length;
    const maxBlocks = Math.max(1, nA, nC);

    const drawStream = (
      blocks: BlockTrace[],
      topY: number,
      rowH: number,
      accent: string,
      tag: string,
      outLabel: string,
      miniProbs: Float32Array | null,
    ) => {
      const leftX = 6;
      const inW = 24;
      const outW = 36;
      const gap = 7;
      const blocksX = leftX + inW + gap;
      const availW = w - blocksX - outW - gap - 6;
      const blkW = Math.max(26, (availW - gap * (maxBlocks - 1)) / maxBlocks);
      const heatH = 26;

      // 입력 노드
      ctx.fillStyle = "rgba(120,160,210,.14)";
      ctx.strokeStyle = "rgba(140,180,230,.3)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(leftX, topY + 6, inW, heatH, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = accent;
      ctx.font = "bold 8.5px ui-monospace, Consolas, monospace";
      ctx.fillText(tag, leftX + 4, topY + 22);

      let maxOutNorm = 1e-3;
      let maxDeltaNorm = 1e-3;
      for (const b of blocks) {
        if (b.outNorm > maxOutNorm) maxOutNorm = b.outNorm;
        if (b.deltaNorm > maxDeltaNorm) maxDeltaNorm = b.deltaNorm;
      }

      // 화살표 연결선 헬퍼
      const drawArrow = (x0: number, x1: number, ay: number) => {
        ctx.strokeStyle = accent;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(x0, ay);
        ctx.lineTo(x1, ay);
        ctx.stroke();
        ctx.globalAlpha = 1;
      };

      const midY = topY + 6 + heatH / 2;
      drawArrow(leftX + inW, blocksX, midY);

      blocks.forEach((blk, bi) => {
        const bx = blocksX + bi * (blkW + gap);
        const by = topY + 6;
        // 블록 히트맵 스트립 (2D grid: 4 rows × cols)
        const rows = 4;
        const cols = Math.max(8, Math.floor(blkW / 3));
        const cellW = blkW / cols;
        const cellH = heatH / rows;
        const totalCells = rows * cols;
        const d = blk.out;
        const chunk = d.length / totalCells;

        for (let rr = 0; rr < rows; rr += 1) {
          for (let cc = 0; cc < cols; cc += 1) {
            const idx = rr * cols + cc;
            const s0 = Math.floor(idx * chunk);
            const s1 = Math.max(s0 + 1, Math.floor((idx + 1) * chunk));
            let sum = 0;
            for (let k = s0; k < s1 && k < d.length; k += 1) sum += d[k]!;
            ctx.fillStyle = divergingColor(sum / (s1 - s0), 2.5);
            ctx.fillRect(bx + cc * cellW, by + rr * cellH, Math.ceil(cellW), Math.ceil(cellH));
          }
        }
        ctx.strokeStyle = "rgba(255,255,255,.18)";
        ctx.strokeRect(bx, by, blkW, heatH);

        // 블록 번호 라벨
        ctx.fillStyle = "rgba(235,244,255,.85)";
        ctx.font = "bold 7.5px ui-monospace, Consolas, monospace";
        ctx.fillText(`B${bi}`, bx + 2, by - 1.5);

        // L2 노름 바 게이지 (위) + 잔차 Δh 바 게이지 (아래)
        const gTop = by + heatH + 3;
        ctx.fillStyle = "rgba(255,255,255,.08)";
        ctx.fillRect(bx, gTop, blkW, 3.5);
        ctx.fillStyle = accent;
        ctx.fillRect(bx, gTop, blkW * (blk.outNorm / maxOutNorm), 3.5);

        ctx.fillStyle = "rgba(255,255,255,.08)";
        ctx.fillRect(bx, gTop + 5.5, blkW, 3.5);
        ctx.fillStyle = "#ffd166";
        ctx.fillRect(bx, gTop + 5.5, blkW * (blk.deltaNorm / maxDeltaNorm), 3.5);

        ctx.fillStyle = "#8aa2bf";
        ctx.font = "7.5px ui-monospace, Consolas, monospace";
        ctx.fillText(`${blk.outNorm.toFixed(0)}/${blk.deltaNorm.toFixed(1)}`, bx, gTop + 16);

        if (bi < blocks.length - 1) drawArrow(bx + blkW, bx + blkW + gap, midY);
      });

      const outX = blocksX + blocks.length * (blkW + gap);
      drawArrow(outX - gap, outX, midY);

      // 출력 노드 (Critic은 미니 분포 스파크 포함!)
      const oy = topY + 6;
      ctx.fillStyle = "rgba(255,255,255,.06)";
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(outX, oy, outW, heatH, 4);
      ctx.fill();
      ctx.stroke();

      if (miniProbs && miniProbs.length >= 2) {
        let mp = 0.01;
        for (let i = 0; i < miniProbs.length; i += 1) {
          const v = miniProbs[i]!;
          if (v > mp) mp = v;
        }
        ctx.beginPath();
        ctx.moveTo(outX + 2, oy + heatH - 2);
        for (let i = 0; i < miniProbs.length; i += 1) {
          const px = outX + 2 + (i / (miniProbs.length - 1)) * (outW - 4);
          const py = oy + heatH - 2 - (miniProbs[i]! / mp) * (heatH - 6);
          ctx.lineTo(px, py);
        }
        ctx.lineTo(outX + outW - 2, oy + heatH - 2);
        ctx.closePath();
        ctx.fillStyle = accent === "#42d4ff" ? "rgba(66,212,255,.45)" : "rgba(255,159,67,.48)";
        ctx.fill();
      } else {
        ctx.fillStyle = accent;
        ctx.font = "bold 8px ui-monospace, Consolas, monospace";
        ctx.fillText(outLabel, outX + 4, oy + 16);
      }

      // 다음 스트림과의 간격 유지용 주석 없음
      void rowH;
    };

    drawStream(res.actorBlocks, 6, 62, "#42d4ff", "A", "행동", null);
    drawStream(res.criticBlocks, 68, 62, "#ff9f43", "C", "V", res.criticProbsLong);

    // 하단 미니 컬러 스케일 & 바 범례
    const ly = h - 12;
    const scaleGrad = ctx.createLinearGradient(8, 0, 88, 0);
    scaleGrad.addColorStop(0, "#2f88ff");
    scaleGrad.addColorStop(0.5, "#0e1520");
    scaleGrad.addColorStop(1, "#ffb020");
    ctx.fillStyle = scaleGrad;
    ctx.fillRect(8, ly, 80, 6);
    ctx.fillStyle = "#8aa2bf";
    ctx.font = "7.5px ui-monospace, Consolas, monospace";
    ctx.fillText("-2.5  0  +2.5", 93, ly + 6);
    ctx.fillStyle = "#42d4ff";
    ctx.fillRect(w - 110, ly + 1, 7, 4);
    ctx.fillStyle = "#9ab2cf";
    ctx.fillText("‖h‖", w - 100, ly + 6);
    ctx.fillStyle = "#ffd166";
    ctx.fillRect(w - 64, ly + 1, 7, 4);
    ctx.fillStyle = "#9ab2cf";
    ctx.fillText("Δh", w - 54, ly + 6);

    this.flowSubEl.textContent = `A ${res.actorBlocks.length}×${res.actorBlocks[0]?.out.length ?? 0} · C ${res.criticBlocks.length}×${res.criticBlocks[0]?.out.length ?? 0}`;
  }

  public update(ai: AIRaceRequest, host: any, _cameraState: any, effectiveNowMs: number): void {
    if (!this.hydratedAI.has(ai)) {
      this.hydratedAI.add(ai);
      let loadedModel = false;
      if (ai.vizBundle?.vizbinBytes) {
        loadedModel = this.loadModelBuffer(ai.vizBundle.vizbinBytes, ai.vizBundle.vizbinName ?? "model.vizbin");
      }
      if (ai.vizBundle?.criticObsText) {
        this.loadObsText(ai.vizBundle.criticObsText, ai.vizBundle.criticObsName ?? "critic-obs.json");
      }
      if (loadedModel) {
        this.panel.setHidden(false);
      } else if (ai.vizBundle) {
        this.panel.setHidden(true);
      }
    }
    if (this.panel.isHidden() || !this.model) return;
    if (!this.obsTrace || this.obsTrace.obsDim !== this.model.header.obsDim) {
      if (!this.staticDrawn) {
        this.drawWeightNorms(this.model);
        this.staticDrawn = true;
      }
      return;
    }

    if (effectiveNowMs - this.lastDrawAtMs < MIN_REDRAW_INTERVAL_MS && this.lastStepIdx >= 0) {
      return;
    }
    const raceMs = currentRaceMs(host, effectiveNowMs);
    const idx = findNearestObsIdx(this.obsTrace.steps, raceMs);
    if (idx === this.lastStepIdx) return;
    this.lastStepIdx = idx;
    this.lastDrawAtMs = effectiveNowMs;

    const step = this.obsTrace.steps[idx]!;
    const res = forwardResMlp(this.model, step.obs);
    this.renderPills(res.vShort, res.vLong);
    this.drawActionEqualizer(this.model, res.actorProbs);
    this.drawFlowDiagram(res);
  }

  public dispose(): void {
    this.panel.dispose();
  }
}

let activeController: AINetworkHudController | null = null;
const restoreWrappedAI = new WeakSet<AIRaceRequest>();

export function updateAINetworkHud(
  ai: AIRaceRequest,
  host: any,
  cameraState: any,
  effectiveNowMs: number,
): void {
  if (typeof document === "undefined") return;
  if (!activeController) activeController = new AINetworkHudController();
  if (!restoreWrappedAI.has(ai)) {
    restoreWrappedAI.add(ai);
    const controller = activeController;
    const originalRestore = ai.restore.bind(ai);
    ai.restore = () => {
      if (activeController === controller) disposeAINetworkHud();
      originalRestore();
    };
  }
  activeController.update(ai, host, cameraState, effectiveNowMs);
}

export function disposeAINetworkHud(): void {
  if (activeController) {
    activeController.dispose();
    activeController = null;
  }
}

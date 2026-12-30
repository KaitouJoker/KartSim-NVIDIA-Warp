import type { AIRaceRequest } from "./ai-race";
import {
  getCachedBundleValue,
  getOrParseCriticObsDoc,
  markBundlePartHydrated,
  setCachedBundleValue,
} from "./ai-bundle";
import { createFloatingHudPanel, type FloatingHudPanel } from "./ai-hud-chrome";
import type { WorkerForwardResult, WorkerModelHeader, WorkerRequest, WorkerResponse } from "./ai-network-worker";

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

export interface ResolvedBlockWeights {
  normW: Float32Array;
  normB: Float32Array;
  fc1W: Float32Array;
  fc1B: Float32Array;
  fc2W: Float32Array;
  fc2B: Float32Array;
}

export interface ResolvedResMlpWeights {
  obsMean: Float32Array;
  obsVar: Float32Array;
  actorStemW: Float32Array;
  actorStemB: Float32Array;
  actorBlocks: ResolvedBlockWeights[];
  actorNormW: Float32Array;
  actorNormB: Float32Array;
  actorHeadW: Float32Array;
  actorHeadB: Float32Array;
  criticStemW: Float32Array;
  criticStemB: Float32Array;
  criticBlocks: ResolvedBlockWeights[];
  criticNormW: Float32Array;
  criticNormB: Float32Array;
  criticShort0W: Float32Array | null;
  criticShort0B: Float32Array | null;
  criticShort2W: Float32Array | null;
  criticShort2B: Float32Array | null;
  criticLong0W: Float32Array | null;
  criticLong0B: Float32Array | null;
  criticLong2W: Float32Array | null;
  criticLong2B: Float32Array | null;
  criticHeadW: Float32Array | null;
  criticHeadB: Float32Array | null;
}

export interface VizModel {
  header: VizHeader;
  tensors: Map<string, Float32Array>;
  resolved: ResolvedResMlpWeights;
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
    actorBlockTraces: BlockTrace[];
    cCur: Float32Array;
    cLn: Float32Array;
    cH1: Float32Array;
    cDelta: Float32Array;
    cOut: Float32Array;
    cMid: Float32Array;
    criticBlockTraces: BlockTrace[];
    cHeadLogits: Float32Array;
    cShortProbs: Float32Array;
    cLongProbs: Float32Array;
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
}

export interface ObsTraceData {
  steps: ObsTraceStep[];
  obsDim: number;
  stepCount: number;
  obsFlat: Float32Array;
}

const MAX_OBS_POOL = 4;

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
  const isHl = header.criticLoss === "hl_gauss" || header.criticLoss === "hl_gauss_popart";
  const criticOutDim = isHl ? Math.max(2, header.criticBins) : 1;

  const needTensor = (name: string): Float32Array => {
    const t = tensors.get(name);
    if (!t) throw new Error(`필수 텐서 누락: ${name}`);
    return t;
  };
  const resolveBlocks = (prefix: string): ResolvedBlockWeights[] => {
    const list: ResolvedBlockWeights[] = [];
    for (let b = 0; b < header.numBlocks; b += 1) {
      const p = `${prefix}.${b}`;
      list.push({
        normW: needTensor(`${p}.norm.weight`),
        normB: needTensor(`${p}.norm.bias`),
        fc1W: needTensor(`${p}.fc1.weight`),
        fc1B: needTensor(`${p}.fc1.bias`),
        fc2W: needTensor(`${p}.fc2.weight`),
        fc2B: needTensor(`${p}.fc2.bias`),
      });
    }
    return list;
  };
  const resolved: ResolvedResMlpWeights = {
    obsMean: needTensor("obs_mean"),
    obsVar: needTensor("obs_var"),
    actorStemW: needTensor("actor_stem.weight"),
    actorStemB: needTensor("actor_stem.bias"),
    actorBlocks: resolveBlocks("actor_blocks"),
    actorNormW: needTensor("actor_norm.weight"),
    actorNormB: needTensor("actor_norm.bias"),
    actorHeadW: needTensor("actor_head.weight"),
    actorHeadB: needTensor("actor_head.bias"),
    criticStemW: needTensor("critic_stem.weight"),
    criticStemB: needTensor("critic_stem.bias"),
    criticBlocks: resolveBlocks("critic_blocks"),
    criticNormW: needTensor("critic_norm.weight"),
    criticNormB: needTensor("critic_norm.bias"),
    criticShort0W: header.twinCritic ? needTensor("critic_head_short.0.weight") : null,
    criticShort0B: header.twinCritic ? needTensor("critic_head_short.0.bias") : null,
    criticShort2W: header.twinCritic ? needTensor("critic_head_short.2.weight") : null,
    criticShort2B: header.twinCritic ? needTensor("critic_head_short.2.bias") : null,
    criticLong0W: header.twinCritic ? needTensor("critic_head_long.0.weight") : null,
    criticLong0B: header.twinCritic ? needTensor("critic_head_long.0.bias") : null,
    criticLong2W: header.twinCritic ? needTensor("critic_head_long.2.weight") : null,
    criticLong2B: header.twinCritic ? needTensor("critic_head_long.2.bias") : null,
    criticHeadW: header.twinCritic ? null : needTensor("critic_head.weight"),
    criticHeadB: header.twinCritic ? null : needTensor("critic_head.bias"),
  };

  // Drop raw tensor map entries now that `resolved`, `criticCenters`, and `layerWeightNorms` hold direct refs.
  tensors.clear();

  const actorBlockTraces: BlockTrace[] = [];
  const criticBlockTraces: BlockTrace[] = [];
  for (let b = 0; b < header.numBlocks; b += 1) {
    actorBlockTraces.push({ out: new Float32Array(aDim), outNorm: 0, deltaNorm: 0 });
    criticBlockTraces.push({ out: new Float32Array(cDim), outNorm: 0, deltaNorm: 0 });
  }

  return {
    header,
    tensors,
    resolved,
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
      actorBlockTraces,
      cCur: new Float32Array(cDim),
      cLn: new Float32Array(cDim),
      cH1: new Float32Array(cDim),
      cDelta: new Float32Array(cDim),
      cOut: new Float32Array(cDim),
      cMid: new Float32Array(128),
      criticBlockTraces,
      cHeadLogits: new Float32Array(criticOutDim),
      cShortProbs: new Float32Array(criticOutDim),
      cLongProbs: new Float32Array(criticOutDim),
    },
  };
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
  const { obsMean, obsVar } = model.resolved;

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
  const { header, resolved, scratch } = model;
  normalizeObsInto(scratch.normObs, rawObs, model);

  // Actor forward (zero Map lookups, zero per-step allocations)
  linearInto(scratch.aCur, scratch.normObs, resolved.actorStemW, resolved.actorStemB);
  const actorBlocks = scratch.actorBlockTraces;
  for (let b = 0; b < header.numBlocks; b += 1) {
    const bw = resolved.actorBlocks[b]!;
    layerNormInto(scratch.aLn, scratch.aCur, bw.normW, bw.normB);
    linearInto(scratch.aH1, scratch.aLn, bw.fc1W, bw.fc1B);
    siluInPlace(scratch.aH1);
    linearInto(scratch.aDelta, scratch.aH1, bw.fc2W, bw.fc2B);
    for (let i = 0; i < scratch.aCur.length; i += 1) scratch.aCur[i] = scratch.aCur[i]! + scratch.aDelta[i]!;
    const tr = actorBlocks[b]!;
    tr.out.set(scratch.aCur);
    tr.outNorm = l2Norm(tr.out);
    tr.deltaNorm = l2Norm(scratch.aDelta);
  }
  layerNormInto(scratch.aOut, scratch.aCur, resolved.actorNormW, resolved.actorNormB);
  linearInto(scratch.aLogits, scratch.aOut, resolved.actorHeadW, resolved.actorHeadB);
  let offset = 0;
  for (const hSize of header.heads) {
    softmaxSliceInto(scratch.aProbs, scratch.aLogits, offset, hSize);
    offset += hSize;
  }

  // Critic forward (zero Map lookups, zero per-step allocations)
  linearInto(scratch.cCur, scratch.normObs, resolved.criticStemW, resolved.criticStemB);
  const criticBlocks = scratch.criticBlockTraces;
  for (let b = 0; b < header.numBlocks; b += 1) {
    const bw = resolved.criticBlocks[b]!;
    layerNormInto(scratch.cLn, scratch.cCur, bw.normW, bw.normB);
    linearInto(scratch.cH1, scratch.cLn, bw.fc1W, bw.fc1B);
    siluInPlace(scratch.cH1);
    linearInto(scratch.cDelta, scratch.cH1, bw.fc2W, bw.fc2B);
    for (let i = 0; i < scratch.cCur.length; i += 1) scratch.cCur[i] = scratch.cCur[i]! + scratch.cDelta[i]!;
    const tr = criticBlocks[b]!;
    tr.out.set(scratch.cCur);
    tr.outNorm = l2Norm(tr.out);
    tr.deltaNorm = l2Norm(scratch.cDelta);
  }
  layerNormInto(scratch.cOut, scratch.cCur, resolved.criticNormW, resolved.criticNormB);

  const isHl = header.criticLoss === "hl_gauss" || header.criticLoss === "hl_gauss_popart";
  const isPopart = header.criticLoss === "hl_gauss_popart";
  const outDim = scratch.cHeadLogits.length;

  const evalValue = (logits: Float32Array, probsBuf: Float32Array, headIdx: number): [number, Float32Array | null] => {
    if (!isHl || !model.criticCenters) return [logits[0] ?? 0, null];
    softmaxSliceInto(probsBuf, logits, 0, outDim);
    let zVal = 0;
    for (let i = 0; i < outDim; i += 1) zVal += probsBuf[i]! * model.criticCenters[i]!;
    if (isPopart) {
      const mu = model.popartMean[headIdx] ?? model.popartMean[0] ?? 0;
      const sd = model.popartStd[headIdx] ?? model.popartStd[0] ?? 1;
      return [mu + sd * zVal, probsBuf];
    }
    return [zVal, probsBuf];
  };

  let vShort: number | null = null;
  let vLong = 0;
  let criticProbsShort: Float32Array | null = null;
  let criticProbsLong: Float32Array | null = null;

  if (header.twinCritic) {
    linearInto(scratch.cMid, scratch.cOut, resolved.criticShort0W!, resolved.criticShort0B!);
    siluInPlace(scratch.cMid);
    linearInto(scratch.cHeadLogits, scratch.cMid, resolved.criticShort2W!, resolved.criticShort2B!);
    [vShort, criticProbsShort] = evalValue(scratch.cHeadLogits, scratch.cShortProbs, 0);

    linearInto(scratch.cMid, scratch.cOut, resolved.criticLong0W!, resolved.criticLong0B!);
    siluInPlace(scratch.cMid);
    linearInto(scratch.cHeadLogits, scratch.cMid, resolved.criticLong2W!, resolved.criticLong2B!);
    [vLong, criticProbsLong] = evalValue(scratch.cHeadLogits, scratch.cLongProbs, 1);
  } else {
    linearInto(scratch.cHeadLogits, scratch.cOut, resolved.criticHeadW!, resolved.criticHeadB!);
    [vLong, criticProbsLong] = evalValue(scratch.cHeadLogits, scratch.cLongProbs, 0);
  }

  return {
    actorLogits: scratch.aLogits,
    actorProbs: scratch.aProbs,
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
  let obsDim = 0;
  let validCount = 0;
  for (let i = 0; i < doc.steps.length; i += 1) {
    const s = doc.steps[i] as Record<string, unknown> | null;
    if (!s || !Array.isArray(s.obs) || s.obs.length === 0) continue;
    if (obsDim === 0) obsDim = s.obs.length;
    validCount += 1;
  }
  if (validCount === 0) {
    throw new Error("obs 배열을 포함한 스텝이 없습니다.");
  }
  const steps = new Array<ObsTraceStep>(validCount);
  const obsFlat = new Float32Array(validCount * obsDim);
  let outIdx = 0;
  for (let i = 0; i < doc.steps.length; i += 1) {
    const s = doc.steps[i] as Record<string, unknown> | null;
    if (!s || !Array.isArray(s.obs) || s.obs.length === 0) continue;
    const rawObs = s.obs;
    const base = outIdx * obsDim;
    const copyLen = Math.min(obsDim, rawObs.length);
    for (let j = 0; j < copyLen; j += 1) {
      obsFlat[base + j] = Number(rawObs[j]);
    }
    steps[outIdx] = {
      step: typeof s.step === "number" ? s.step : i + 1,
      time_ms: typeof s.time_ms === "number" && Number.isFinite(s.time_ms) ? s.time_ms : 0,
    };
    outIdx += 1;
  }
  return { steps, obsDim, stepCount: validCount, obsFlat };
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

// Precomputed 257-entry diverging color LUT (index 128 = exact neutral 0)
const DIVERGING_LUT_MAX = 256;
const DIVERGING_LUT_RGB = new Uint8Array((DIVERGING_LUT_MAX + 1) * 3);
(() => {
  for (let i = 0; i <= DIVERGING_LUT_MAX; i += 1) {
    const t = i / 128 - 1;
    const off = i * 3;
    if (t >= 0) {
      DIVERGING_LUT_RGB[off] = Math.round(14 + (255 - 14) * t);
      DIVERGING_LUT_RGB[off + 1] = Math.round(21 + (176 - 21) * t);
      DIVERGING_LUT_RGB[off + 2] = Math.round(32 + (32 - 32) * t);
    } else {
      const u = -t;
      DIVERGING_LUT_RGB[off] = Math.round(14 + (47 - 14) * u);
      DIVERGING_LUT_RGB[off + 1] = Math.round(21 + (136 - 21) * u);
      DIVERGING_LUT_RGB[off + 2] = Math.round(32 + (255 - 32) * u);
    }
  }
})();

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
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:3px;
  border:1px dashed rgba(130,170,220,.28); border-radius:6px; padding:12px 10px;
  color:#a8bbd4; line-height:1.35; background:rgba(8,14,24,.55); font-size:10px; text-align:center;
}
.ai-nhud-empty-title {
  font-size:13px; font-weight:700; letter-spacing:0.3px; color:#cfe0e3;
}
.ai-nhud-empty-hint {
  font-size:9.5px; color:#8fa6ab; line-height:1.35;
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

function setNetworkEmptyContent(el: HTMLElement, hint: string): void {
  el.textContent = "";
  const title = document.createElement("strong");
  title.className = "ai-nhud-empty-title";
  title.textContent = "No Data";
  const sub = document.createElement("span");
  sub.className = "ai-nhud-empty-hint";
  sub.textContent = hint;
  el.append(title, sub);
}

const FLOW_CANVAS_H = 190;
const ACTION_CANVAS_H = 116;

class AINetworkHudController {
  private actionPanel: FloatingHudPanel;
  private flowPanel: FloatingHudPanel;

  // AI 행동 확률 panel elements
  private actionStatusEl: HTMLDivElement;
  private actionEmptyEl: HTMLDivElement;
  private actionNoteEl: HTMLDivElement;
  private actionSecEl: HTMLDivElement;
  private actionCanvas: HTMLCanvasElement;

  // AI 신경망 플로우 panel elements
  private modelInput: HTMLInputElement;
  private obsInput: HTMLInputElement;
  private clearBtn: HTMLButtonElement;
  private pillsEl: HTMLDivElement;
  private statusEl: HTMLDivElement;
  private emptyEl: HTMLDivElement;
  private noteEl: HTMLDivElement;
  private weightSecEl: HTMLDivElement;
  private weightCanvas: HTMLCanvasElement;
  private flowSecEl: HTMLDivElement;
  private flowCanvas: HTMLCanvasElement;
  private flowSubEl: HTMLSpanElement;

  // Shared model + obs state (single forwardResMlp per frame, offloaded to Web Worker when available)
  private model: VizModel | null = null;
  private modelName = "";
  private modelId = 0;
  private obsTrace: ObsTraceData | null = null;
  private obsName = "";
  private lastStepIdx = -1;
  private lastRequestedStepIdx = -1;
  private lastRes: ResMlpForwardResult | null = null;
  private lastResFromWorker = false;
  private lastResModelId = -1;
  private lastDrawAtMs = 0;
  private redrawDirty = false;
  private disposed = false;

  // Web Worker inference pipeline (at most 1 in-flight request + latest-only pendingInput slot + buffer recycling)
  private worker: Worker | null = null;
  private workerFailed = false;
  private nextReqId = 1;
  private minValidReqId = 1;
  private inFlightReqId = -1;
  private pendingInput: { modelId: number; stepIdx: number } | null = null;
  private readonly obsPool: Float32Array[] = [];

  // Per-panel scale / redraw tracking
  private lastActionScale = -1;
  private lastActionEffDpr = -1;
  private lastActionStepIdx = -1;
  private lastFlowScale = -1;
  private lastFlowEffDpr = -1;
  private lastFlowStepIdx = -1;
  private staticDrawn = false;
  private hydratedAI = new WeakSet<AIRaceRequest>();

  // Persistent pill <span> nodes (update textContent only instead of innerHTML)
  private pillArchEl: HTMLSpanElement;
  private pillParamsEl: HTMLSpanElement;
  private pillObsEl: HTMLSpanElement;
  private pillBinsEl: HTMLSpanElement;
  private pillSigmaEl: HTMLSpanElement;
  private pillVsEl: HTMLSpanElement;
  private pillVlEl: HTMLSpanElement;
  private prevVsText = "";
  private prevVlText = "";
  private pillsInitialized = false;
  private prevStatusTxt = "";
  private prevActionStatusTxt = "";
  private prevFlowSubTxt = "";

  // ResizeObserver-cached canvas CSS widths (avoid layout reads per redraw)
  private resizeObserver: ResizeObserver | null = null;
  private actionCssW = 0;
  private flowCssW = 0;
  private weightCssW = 0;

  // Cached static layers / gradients, 2D contexts & reusable scratch buffers
  private readonly ctxCache = new WeakMap<HTMLCanvasElement, CanvasRenderingContext2D>();
  private flowBgCanvas: HTMLCanvasElement | null = null;
  private flowBgCtx: CanvasRenderingContext2D | null = null;
  private heatCanvas: HTMLCanvasElement | null = null;
  private heatCtx: CanvasRenderingContext2D | null = null;
  private heatImageData: ImageData | null = null;
  private heatCols = 0;
  private heatRows = 0;
  private flowBgW = -1;
  private flowBgH = -1;
  private flowBgDpr = -1;
  private flowBgMaxBlocks = -1;
  private actionMeterGrads: CanvasGradient[] = [];
  private actionMeterGradBx = -1;
  private actionMeterGradBw = -1;
  private criticDistVals = new Float32Array(20);

  constructor() {
    ensureStyle();
    this.actionPanel = createFloatingHudPanel({
      id: "ai-action-probs",
      title: "AI 행동 확률",
      storageKey: "kart.aiActionHud.v1",
      defaultCorner: "top-right",
      defaultOffsetX: 16,
      defaultOffsetY: 160,
      defaultWidth: 320,
      showButtonLabel: "행동 확률",
      showButtonIndex: 4,
      defaultHidden: true,
    });
    this.flowPanel = createFloatingHudPanel({
      id: "ai-network-flow",
      title: "AI 신경망 플로우",
      storageKey: "kart.aiNetworkFlowHud.v1",
      defaultCorner: "top-right",
      defaultOffsetX: 16,
      defaultOffsetY: 380,
      defaultWidth: 340,
      showButtonLabel: "신경망 플로우",
      showButtonIndex: 5,
      defaultHidden: true,
    });

    // 1) AI 행동 확률 패널
    const actionWrap = document.createElement("div");
    actionWrap.className = "ai-nhud-wrap";

    this.actionStatusEl = document.createElement("div");
    this.actionStatusEl.className = "ai-nhud-status";
    this.actionStatusEl.textContent = "모델 미로드";

    this.actionEmptyEl = document.createElement("div");
    this.actionEmptyEl.className = "ai-nhud-empty";
    setNetworkEmptyContent(this.actionEmptyEl, "신경망 데이터 없음 (.zip 필요)");

    this.actionNoteEl = document.createElement("div");
    this.actionNoteEl.className = "ai-nhud-note";
    this.actionNoteEl.style.display = "none";

    this.actionSecEl = document.createElement("div");
    this.actionSecEl.className = "ai-nhud-card";
    this.actionSecEl.style.display = "none";
    const actHead = document.createElement("div");
    actHead.className = "ai-nhud-head";
    actHead.innerHTML = `<span class="ai-nhud-title">5개 헤드 행동 확률 이퀄라이저</span><span class="ai-nhud-sub">조향 컴퍼스 · 페달 · 스킬</span>`;
    this.actionCanvas = document.createElement("canvas");
    this.actionCanvas.className = "ai-nhud-canvas";
    this.actionCanvas.style.height = `${ACTION_CANVAS_H}px`;
    this.actionSecEl.append(actHead, this.actionCanvas);

    actionWrap.append(this.actionStatusEl, this.actionEmptyEl, this.actionNoteEl, this.actionSecEl);
    this.actionPanel.body.appendChild(actionWrap);

    // 2) AI 신경망 플로우 패널
    const flowWrap = document.createElement("div");
    flowWrap.className = "ai-nhud-wrap";

    const row = document.createElement("div");
    row.className = "ai-nhud-row";
    const modelBtn = document.createElement("button");
    modelBtn.type = "button";
    modelBtn.className = "ai-nhud-btn";
    modelBtn.textContent = "모델(.vizbin) 불러오기";
    this.modelInput = document.createElement("input");
    this.modelInput.type = "file";
    this.modelInput.accept = ".vizbin,.bin";
    this.modelInput.hidden = true;
    modelBtn.addEventListener("click", () => this.modelInput.click());
    this.modelInput.addEventListener("change", () => void this.handleModelFile());

    const obsBtn = document.createElement("button");
    obsBtn.type = "button";
    obsBtn.className = "ai-nhud-btn";
    obsBtn.textContent = "관측(obs) JSON 불러오기";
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
    const mkPill = (extra?: string) => {
      const s = document.createElement("span");
      s.className = extra ? `ai-nhud-pill ${extra}` : "ai-nhud-pill";
      s.style.display = "none";
      this.pillsEl.appendChild(s);
      return s;
    };
    this.pillArchEl = mkPill();
    this.pillParamsEl = mkPill();
    this.pillObsEl = mkPill();
    this.pillBinsEl = mkPill();
    this.pillSigmaEl = mkPill();
    this.pillVsEl = mkPill("is-live-s");
    this.pillVlEl = mkPill("is-live-l");

    this.statusEl = document.createElement("div");
    this.statusEl.className = "ai-nhud-status";
    this.statusEl.textContent = "모델 미로드";

    this.emptyEl = document.createElement("div");
    this.emptyEl.className = "ai-nhud-empty";
    setNetworkEmptyContent(this.emptyEl, "신경망 데이터 없음 (.zip 필요)");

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

    // 라이브 신경망 플로우 다이어그램 카드
    this.flowSecEl = document.createElement("div");
    this.flowSecEl.className = "ai-nhud-card";
    this.flowSecEl.style.display = "none";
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
    this.flowCanvas.style.height = `${FLOW_CANVAS_H}px`;
    this.flowSecEl.append(flowHead, this.flowCanvas);

    flowWrap.append(row, this.pillsEl, this.statusEl, this.emptyEl, this.noteEl, this.weightSecEl, this.flowSecEl);
    this.flowPanel.body.appendChild(flowWrap);

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(entries => {
        for (const entry of entries) {
          const w = entry.contentRect.width;
          if (entry.target === this.actionCanvas && w !== this.actionCssW) {
            this.actionCssW = w;
            this.lastActionStepIdx = -1;
          } else if (entry.target === this.flowCanvas && w !== this.flowCssW) {
            this.flowCssW = w;
            this.lastFlowStepIdx = -1;
          } else if (entry.target === this.weightCanvas && w !== this.weightCssW) {
            this.weightCssW = w;
            this.staticDrawn = false;
          }
        }
      });
      this.resizeObserver.observe(this.actionCanvas);
      this.resizeObserver.observe(this.flowCanvas);
      this.resizeObserver.observe(this.weightCanvas);
    }
  }

  private takeObsBuffer(obsDim: number): Float32Array {
    while (this.obsPool.length > 0) {
      const buf = this.obsPool.pop()!;
      if (buf.byteLength > 0 && buf.length === obsDim) return buf;
    }
    return new Float32Array(obsDim);
  }

  private returnObsBuffer(obs: Float32Array): void {
    if (
      this.disposed ||
      !this.model ||
      obs.byteLength === 0 ||
      obs.length !== this.model.header.obsDim ||
      this.obsPool.length >= MAX_OBS_POOL
    ) {
      return;
    }
    this.obsPool.push(obs);
  }

  private recycleResultToWorker(modelId: number, res: ResMlpForwardResult): void {
    const worker = this.worker;
    if (!worker || this.workerFailed || this.disposed) return;
    if (
      res.actorLogits.byteLength === 0 ||
      res.actorProbs.byteLength === 0
    ) {
      return;
    }
    const transfer: Transferable[] = [res.actorLogits.buffer, res.actorProbs.buffer];
    for (let b = 0; b < res.actorBlocks.length; b += 1) {
      const buf = res.actorBlocks[b]!.out.buffer;
      if (buf.byteLength === 0) return;
      transfer.push(buf);
    }
    for (let b = 0; b < res.criticBlocks.length; b += 1) {
      const buf = res.criticBlocks[b]!.out.buffer;
      if (buf.byteLength === 0) return;
      transfer.push(buf);
    }
    if (res.criticProbsShort) {
      if (res.criticProbsShort.byteLength === 0) return;
      transfer.push(res.criticProbsShort.buffer);
    }
    if (res.criticProbsLong) {
      if (res.criticProbsLong.byteLength === 0) return;
      transfer.push(res.criticProbsLong.buffer);
    }
    const msg: WorkerRequest = {
      type: "recycle",
      modelId,
      result: res as WorkerForwardResult,
    };
    try {
      worker.postMessage(msg, transfer);
    } catch {
      this.teardownWorker(true);
    }
  }

  private readonly onWorkerMessage = (event: MessageEvent<WorkerResponse>): void => {
    if (this.disposed) return;
    const msg = event.data;
    if (!msg) return;
    if (msg.type === "error") {
      if (msg.reqId !== undefined && msg.reqId === this.inFlightReqId) {
        this.inFlightReqId = -1;
      }
      if (msg.obs) {
        this.returnObsBuffer(msg.obs);
      }
      if (msg.modelId === this.modelId && msg.reqId === undefined) {
        // Load failed inside worker; fall back cleanly to synchronous main-thread inference.
        this.teardownWorker(true);
      } else if (this.pendingInput) {
        this.flushPendingWorkerInput();
      }
      return;
    }
    if (msg.type === "result") {
      if (msg.reqId === this.inFlightReqId) {
        this.inFlightReqId = -1;
      }
      if (msg.obs) {
        this.returnObsBuffer(msg.obs);
      }
      if (msg.modelId === this.modelId && msg.reqId >= this.minValidReqId && this.model) {
        const prevRes = this.lastRes;
        const prevFromWorker = this.lastResFromWorker;
        const prevModelId = this.lastResModelId;
        this.lastRes = msg.result;
        this.lastResFromWorker = true;
        this.lastResModelId = msg.modelId;
        if (prevRes && prevFromWorker && prevModelId === this.modelId) {
          this.recycleResultToWorker(prevModelId, prevRes);
        }
        this.lastStepIdx = msg.stepIdx;
        this.lastActionStepIdx = -1;
        this.lastFlowStepIdx = -1;
        this.redrawDirty = true;
        this.renderPills(msg.result.vShort, msg.result.vLong);
        const step = this.obsTrace?.steps[msg.stepIdx];
        if (step) this.updateActionLiveStatus(step);
      } else if (msg.modelId === this.modelId) {
        this.recycleResultToWorker(msg.modelId, msg.result);
      }
      if (this.pendingInput) {
        this.flushPendingWorkerInput();
      }
    }
  };

  private readonly onWorkerError = (): void => {
    if (this.disposed) return;
    this.teardownWorker(true);
  };

  private ensureWorker(): Worker | null {
    if (this.disposed || this.workerFailed) return null;
    if (this.worker) return this.worker;
    if (typeof Worker === "undefined") {
      this.workerFailed = true;
      return null;
    }
    try {
      const worker = new Worker(new URL("./ai-network-worker.ts", import.meta.url), { type: "module" });
      worker.addEventListener("message", this.onWorkerMessage);
      worker.addEventListener("error", this.onWorkerError);
      this.worker = worker;
      return worker;
    } catch {
      this.workerFailed = true;
      return null;
    }
  }

  private teardownWorker(markFailed: boolean): void {
    const worker = this.worker;
    this.worker = null;
    if (worker) {
      worker.removeEventListener("message", this.onWorkerMessage);
      worker.removeEventListener("error", this.onWorkerError);
      try {
        worker.terminate();
      } catch {
        // Ignore termination errors during teardown.
      }
    }
    this.inFlightReqId = -1;
    this.pendingInput = null;
    this.obsPool.length = 0;
    this.lastRequestedStepIdx = this.lastStepIdx;
    if (markFailed) this.workerFailed = true;
  }

  private postModelToWorker(model: VizModel): void {
    const worker = this.ensureWorker();
    if (!worker) return;
    const h = model.header;
    const header: WorkerModelHeader = {
      obsDim: h.obsDim,
      normDim: h.normDim,
      dynObsSlots: h.dynObsSlots,
      actorDim: h.actorDim,
      criticDim: h.criticDim,
      numBlocks: h.numBlocks,
      twinCritic: h.twinCritic,
      criticLoss: h.criticLoss,
      criticBins: h.criticBins,
      heads: h.heads.slice(),
    };
    const msg: WorkerRequest = {
      type: "load",
      modelId: this.modelId,
      header,
      // Structured clone (no transfer) keeps main-thread model.resolved intact for fallback.
      resolved: model.resolved,
      criticCenters: model.criticCenters,
      popartMean: model.popartMean.slice(),
      popartStd: model.popartStd.slice(),
    };
    try {
      worker.postMessage(msg);
    } catch {
      this.teardownWorker(true);
    }
  }

  private dispatchWorkerInfer(modelId: number, stepIdx: number): void {
    const worker = this.worker;
    const obsTrace = this.obsTrace;
    if (!worker || !obsTrace || this.workerFailed || this.disposed) return;
    const obsDim = obsTrace.obsDim;
    const obsBuf = this.takeObsBuffer(obsDim);
    const start = stepIdx * obsDim;
    obsBuf.set(obsTrace.obsFlat.subarray(start, start + obsDim));
    const reqId = this.nextReqId++;
    this.inFlightReqId = reqId;
    const msg: WorkerRequest = {
      type: "infer",
      reqId,
      modelId,
      stepIdx,
      obs: obsBuf,
    };
    try {
      worker.postMessage(msg, [obsBuf.buffer]);
    } catch {
      this.teardownWorker(true);
    }
  }

  private flushPendingWorkerInput(): void {
    const next = this.pendingInput;
    if (!next) return;
    this.pendingInput = null;
    if (next.modelId !== this.modelId || !this.worker || this.workerFailed || this.disposed) return;
    this.dispatchWorkerInfer(next.modelId, next.stepIdx);
  }

  private resetCachedFrame(): void {
    this.lastStepIdx = -1;
    this.lastRequestedStepIdx = -1;
    this.lastRes = null;
    this.lastResFromWorker = false;
    this.lastResModelId = -1;
    this.redrawDirty = false;
    this.minValidReqId = this.nextReqId;
    this.pendingInput = null;
    this.obsPool.length = 0;
    this.lastActionStepIdx = -1;
    this.lastFlowStepIdx = -1;
    this.staticDrawn = false;
    this.pillsInitialized = false;
    this.prevVsText = "";
    this.prevVlText = "";
  }

  private applyModel(model: VizModel, name: string): void {
    this.model = model;
    this.modelName = name;
    this.modelId += 1;
    this.resetCachedFrame();
    this.postModelToWorker(this.model);
    this.clearBtn.disabled = false;
    this.syncLayout();
    this.renderPills();
  }

  private applyObs(obsTrace: ObsTraceData, name: string): void {
    this.obsTrace = obsTrace;
    this.obsName = name;
    this.resetCachedFrame();
    this.clearBtn.disabled = false;
    this.syncLayout();
    this.renderPills();
  }

  public loadModelBuffer(buf: ArrayBuffer, name: string): boolean {
    try {
      this.applyModel(parseVizbin(buf), name);
      return true;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `모델 로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  public loadObsText(text: string, name: string): boolean {
    try {
      this.applyObs(parseObsTrace(JSON.parse(text)), name);
      return true;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `관측 JSON 로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return false;
    }
  }

  private loadObsDoc(doc: unknown, name: string): ObsTraceData | null {
    try {
      const obsTrace = parseObsTrace(doc);
      this.applyObs(obsTrace, name);
      return obsTrace;
    } catch (err) {
      this.statusEl.classList.add("is-err");
      this.statusEl.textContent = `관측 JSON 로드 실패: ${err instanceof Error ? err.message : String(err)}`;
      return null;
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

  private hideAllPills(): void {
    this.pillArchEl.style.display = "none";
    this.pillParamsEl.style.display = "none";
    this.pillObsEl.style.display = "none";
    this.pillBinsEl.style.display = "none";
    this.pillSigmaEl.style.display = "none";
    this.pillVsEl.style.display = "none";
    this.pillVlEl.style.display = "none";
    this.pillsInitialized = false;
    this.prevVsText = "";
    this.prevVlText = "";
  }

  private clearAll(): void {
    this.model = null;
    this.modelName = "";
    this.modelId += 1;
    this.obsTrace = null;
    this.obsName = "";
    this.resetCachedFrame();
    if (this.worker && !this.workerFailed) {
      try {
        const msg: WorkerRequest = { type: "clear" };
        this.worker.postMessage(msg);
      } catch {
        this.teardownWorker(true);
      }
    }
    this.clearBtn.disabled = true;
    this.hideAllPills();
    this.syncLayout();
    this.statusEl.classList.remove("is-err");
    this.statusEl.textContent = "모델 미로드";
    this.prevStatusTxt = "모델 미로드";
    this.actionStatusEl.classList.remove("is-err");
    this.actionStatusEl.textContent = "모델 미로드";
    this.prevActionStatusTxt = "모델 미로드";
  }

  private renderPills(vShort?: number | null, vLong?: number | null): void {
    if (!this.model) {
      this.hideAllPills();
      if (this.obsTrace && this.obsName) {
        const txt = `${this.obsName} (${this.obsTrace.steps.length}) · 모델 대기`;
        this.statusEl.classList.remove("is-err");
        if (txt !== this.prevStatusTxt) { this.prevStatusTxt = txt; this.statusEl.textContent = txt; }
        this.actionStatusEl.classList.remove("is-err");
        if (txt !== this.prevActionStatusTxt) { this.prevActionStatusTxt = txt; this.actionStatusEl.textContent = txt; }
      } else {
        this.actionStatusEl.classList.remove("is-err");
        if (this.prevActionStatusTxt !== "모델 미로드") {
          this.prevActionStatusTxt = "모델 미로드";
          this.actionStatusEl.textContent = "모델 미로드";
        }
      }
      return;
    }

    if (!this.pillsInitialized) {
      const h = this.model.header;
      this.pillArchEl.textContent = h.arch;
      this.pillArchEl.style.display = "";
      this.pillParamsEl.textContent = `${(this.model.totalParams / 1e6).toFixed(2)}M`;
      this.pillParamsEl.style.display = "";
      this.pillObsEl.textContent = `${h.obsDim}d`;
      this.pillObsEl.style.display = "";
      this.pillBinsEl.textContent = `${h.criticBins}b`;
      this.pillBinsEl.style.display = "";
      if (h.criticZVmin !== null && h.criticZVmax !== null) {
        this.pillSigmaEl.textContent = `±${Math.max(Math.abs(h.criticZVmin), Math.abs(h.criticZVmax)).toFixed(0)}σ`;
        this.pillSigmaEl.style.display = "";
      } else {
        this.pillSigmaEl.style.display = "none";
      }
      this.pillsInitialized = true;
    }

    if (vShort !== null && vShort !== undefined) {
      const vsTxt = `Vs ${vShort.toFixed(1)}`;
      if (vsTxt !== this.prevVsText) {
        this.prevVsText = vsTxt;
        this.pillVsEl.textContent = vsTxt;
      }
      if (this.pillVsEl.style.display !== "") this.pillVsEl.style.display = "";
    } else if (this.pillVsEl.style.display !== "none") {
      this.pillVsEl.style.display = "none";
    }

    if (vLong !== null && vLong !== undefined) {
      const vlTxt = `Vl ${vLong.toFixed(1)}`;
      if (vlTxt !== this.prevVlText) {
        this.prevVlText = vlTxt;
        this.pillVlEl.textContent = vlTxt;
      }
      if (this.pillVlEl.style.display !== "") this.pillVlEl.style.display = "";
    } else if (this.pillVlEl.style.display !== "none") {
      this.pillVlEl.style.display = "none";
    }

    const statusTxt = [this.modelName, this.obsName ? `${this.obsName} (${this.obsTrace?.steps.length ?? 0})` : "obs 대기"]
      .filter(Boolean).join(" · ");
    this.statusEl.classList.remove("is-err");
    if (statusTxt !== this.prevStatusTxt) {
      this.prevStatusTxt = statusTxt;
      this.statusEl.textContent = statusTxt;
    }
    if (this.lastStepIdx < 0) {
      this.actionStatusEl.classList.remove("is-err");
      if (statusTxt !== this.prevActionStatusTxt) {
        this.prevActionStatusTxt = statusTxt;
        this.actionStatusEl.textContent = statusTxt;
      }
    }
  }

  private updateActionLiveStatus(step: ObsTraceStep): void {
    const total = this.obsTrace?.steps.length ?? 0;
    const txt = [
      this.modelName || null,
      `step ${step.step}/${total}`,
      `${(step.time_ms / 1000).toFixed(2)}s`,
    ].filter(Boolean).join(" · ");
    this.actionStatusEl.classList.remove("is-err");
    if (txt !== this.prevActionStatusTxt) {
      this.prevActionStatusTxt = txt;
      this.actionStatusEl.textContent = txt;
    }
  }

  private syncLayout(): void {
    if (!this.model) {
      // flowPanel
      setNetworkEmptyContent(this.emptyEl, "신경망 데이터 없음 (.zip 필요)");
      this.emptyEl.style.display = "";
      this.noteEl.style.display = "none";
      this.weightSecEl.style.display = "none";
      this.flowSecEl.style.display = "none";
      // actionPanel
      setNetworkEmptyContent(this.actionEmptyEl, "신경망 데이터 없음 (.zip 필요)");
      this.actionEmptyEl.style.display = "";
      this.actionNoteEl.style.display = "none";
      this.actionSecEl.style.display = "none";
      return;
    }
    this.emptyEl.style.display = "none";
    const h = this.model.header;
    if (!this.obsTrace) {
      // flowPanel
      this.noteEl.style.display = "";
      this.noteEl.textContent = "관측(obs) JSON을 불러오면 실시간 활성과 행동 확률이 작동합니다.";
      this.weightSecEl.style.display = "flex";
      this.flowSecEl.style.display = "none";
      // actionPanel
      setNetworkEmptyContent(this.actionEmptyEl, "관측(obs) 데이터 없음 (.zip 필요)");
      this.actionEmptyEl.style.display = "";
      this.actionNoteEl.style.display = "none";
      this.actionSecEl.style.display = "none";
    } else if (this.obsTrace.obsDim !== h.obsDim) {
      const mismatch = `obs 차원 불일치: 모델 ${h.obsDim} vs 파일 ${this.obsTrace.obsDim}`;
      // flowPanel
      this.noteEl.style.display = "";
      this.noteEl.textContent = mismatch;
      this.weightSecEl.style.display = "flex";
      this.flowSecEl.style.display = "none";
      // actionPanel
      this.actionEmptyEl.style.display = "none";
      this.actionNoteEl.style.display = "";
      this.actionNoteEl.textContent = mismatch;
      this.actionSecEl.style.display = "none";
    } else {
      // flowPanel
      this.noteEl.style.display = "none";
      this.weightSecEl.style.display = "none";
      this.flowSecEl.style.display = "flex";
      // actionPanel
      this.actionEmptyEl.style.display = "none";
      this.actionNoteEl.style.display = "none";
      this.actionSecEl.style.display = "flex";
    }
  }

  private computeEffDpr(panel: FloatingHudPanel): number {
    const baseDpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    const scale = panel.getScale();
    return Math.min(4, Math.max(1, baseDpr) * Math.max(1, scale));
  }

  private resizeCanvas(
    canvas: HTMLCanvasElement,
    cssH: number,
    effDpr: number,
  ): [CanvasRenderingContext2D | null, number, number] {
    let cachedW = canvas === this.actionCanvas
      ? this.actionCssW
      : canvas === this.flowCanvas
        ? this.flowCssW
        : this.weightCssW;
    if (cachedW <= 0) {
      cachedW = canvas.clientWidth;
      if (cachedW > 0) {
        if (canvas === this.actionCanvas) this.actionCssW = cachedW;
        else if (canvas === this.flowCanvas) this.flowCssW = cachedW;
        else this.weightCssW = cachedW;
      }
    }
    const cssW = Math.max(120, Math.round(cachedW || 306));
    const w = Math.round(cssW * effDpr);
    const h = Math.round(cssH * effDpr);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    let ctx = this.ctxCache.get(canvas) ?? null;
    if (!ctx) {
      ctx = canvas.getContext("2d");
      if (!ctx) return [null, cssW, cssH];
      this.ctxCache.set(canvas, ctx);
    }
    ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.clearRect(0, 0, cssW, cssH);
    return [ctx, cssW, cssH];
  }

  private drawWeightNorms(model: VizModel, effDpr: number): void {
    const items = model.layerWeightNorms;
    const rowH = 11;
    const cssH = Math.max(84, Math.min(210, items.length * rowH + 10));
    this.weightCanvas.style.height = `${cssH}px`;
    const [ctx, w, h] = this.resizeCanvas(this.weightCanvas, cssH, effDpr);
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
      ctx.fillText(item.name.slice(0, 19), 5, Math.round(y + 7.5));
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
      ctx.fillText(item.norm.toFixed(1), labelW + barMaxW + 5, Math.round(y + 7.5));
    });
  }

  /** Graphical 5-head equalizer: mini steering compass + pedal split bar + glowing skill meters. */
  private drawActionEqualizer(model: VizModel, probs: Float32Array, effDpr: number): void {
    const [ctx, w, h] = this.resizeCanvas(this.actionCanvas, ACTION_CANVAS_H, effDpr);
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
      ctx.lineCap = "round";
      if (isBest) {
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = 14;
        ctx.beginPath();
        ctx.arc(cx, cy, rOuter - 5, startA, endA);
        ctx.stroke();
      }
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.22 + prob * 0.78;
      ctx.lineWidth = isBest ? 9 : 6;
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
      const endX = cx + Math.sign(steerVec) * arrowLen;
      ctx.save();
      ctx.strokeStyle = "rgba(66,212,255,.28)";
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(endX, cy);
      ctx.stroke();
      ctx.strokeStyle = "#42d4ff";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(endX, cy);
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
      if (aBest === 2) {
        ctx.fillStyle = "rgba(255,107,107,.24)";
        ctx.beginPath();
        ctx.roundRect(midX - dw - 1.5, 19.5, dw + 3, 17, [6, 0, 0, 6]);
        ctx.fill();
      }
      ctx.fillStyle = aBest === 2 ? "#ff6b6b" : "rgba(255,107,107,.5)";
      ctx.beginPath();
      ctx.roundRect(midX - dw, 21, dw, 14, [5, 0, 0, 5]);
      ctx.fill();
    }
    // 전진(우 초록)
    if (pUp > 0.005) {
      const uw = (rw / 2) * pUp;
      if (aBest === 1) {
        ctx.fillStyle = "rgba(73,209,125,.24)";
        ctx.beginPath();
        ctx.roundRect(midX - 1.5, 19.5, uw + 3, 17, [0, 6, 6, 0]);
        ctx.fill();
      }
      ctx.fillStyle = aBest === 1 ? "#49d17d" : "rgba(73,209,125,.5)";
      ctx.beginPath();
      ctx.roundRect(midX, 21, uw, 14, [0, 5, 5, 0]);
      ctx.fill();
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
      { label: "드리프트", headIdx: 2, color: "#ffd166", dark: "rgba(255,209,102,.25)", glow: "rgba(255,209,102,.22)" },
      { label: "부스터", headIdx: 3, color: "#ff9f43", dark: "rgba(255,159,67,.25)", glow: "rgba(255,159,67,.22)" },
      { label: "익시드", headIdx: 4, color: "#c792ea", dark: "rgba(199,146,234,.25)", glow: "rgba(199,146,234,.22)" },
    ];
    const meterBx = rx + 44;
    const meterBw = rw - 74;
    if (
      this.actionMeterGrads.length !== meterDefs.length ||
      this.actionMeterGradBx !== meterBx ||
      this.actionMeterGradBw !== meterBw
    ) {
      this.actionMeterGrads = meterDefs.map(m => {
        const g = ctx.createLinearGradient(meterBx, 0, meterBx + meterBw, 0);
        g.addColorStop(0, m.dark);
        g.addColorStop(1, m.color);
        return g;
      });
      this.actionMeterGradBx = meterBx;
      this.actionMeterGradBw = meterBw;
    }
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

      ctx.fillStyle = "rgba(255,255,255,.07)";
      ctx.beginPath();
      ctx.roundRect(meterBx, y + 1, meterBw, 11, 5);
      ctx.fill();

      const fillW = Math.max(0, meterBw * pOn);
      if (fillW > 1) {
        if (isOn) {
          ctx.fillStyle = m.glow;
          ctx.beginPath();
          ctx.roundRect(meterBx - 1.5, y - 0.5, fillW + 3, 14, 6);
          ctx.fill();
        }
        ctx.fillStyle = this.actionMeterGrads[mi]!;
        ctx.beginPath();
        ctx.roundRect(meterBx, y + 1, fillW, 11, 5);
        ctx.fill();
      }
      ctx.fillStyle = isOn ? "#ffffff" : "#96adc8";
      ctx.font = "bold 8.5px ui-monospace, Consolas, monospace";
      const pct = `${Math.round(pOn * 100)}%`;
      ctx.fillText(pct, rx + rw - ctx.measureText(pct).width, y + 9.5);
    });
  }

  private ensureFlowBgCache(
    w: number,
    h: number,
    effDpr: number,
    maxBlocks: number,
    leftX: number,
    inW: number,
    blocksX: number,
    availW: number,
    outX: number,
    outW: number,
  ): HTMLCanvasElement | null {
    if (
      this.flowBgCanvas &&
      this.flowBgW === w &&
      this.flowBgH === h &&
      this.flowBgDpr === effDpr &&
      this.flowBgMaxBlocks === maxBlocks
    ) {
      return this.flowBgCanvas;
    }
    const bgCanvas = this.flowBgCanvas ?? document.createElement("canvas");
    bgCanvas.width = Math.round(w * effDpr);
    bgCanvas.height = Math.round(h * effDpr);
    let bctx = this.flowBgCtx;
    if (!bctx || bgCanvas !== this.flowBgCanvas) {
      bctx = bgCanvas.getContext("2d");
      if (!bctx) return null;
      this.flowBgCtx = bctx;
    }

    const krFont = "'Pretendard', 'Malgun Gothic', system-ui, sans-serif";
    const snapLine = (v: number) => Math.round(v) + 0.5;

    bctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    bctx.fillStyle = "rgba(6,11,20,.92)";
    bctx.fillRect(0, 0, w, h);

    // 상단 컬럼 헤더 (각 단계 의미 표시)
    bctx.fillStyle = "rgba(130,170,220,.08)";
    bctx.fillRect(0, 0, w, 16);
    bctx.strokeStyle = "rgba(130,170,220,.18)";
    bctx.lineWidth = 1;
    bctx.beginPath();
    bctx.moveTo(0, snapLine(16));
    bctx.lineTo(w, snapLine(16));
    bctx.stroke();

    bctx.textAlign = "center";
    bctx.textBaseline = "middle";
    bctx.font = `bold 7.5px ${krFont}`;
    bctx.fillStyle = "#9ab2cf";
    bctx.fillText("관측 입력", Math.round(leftX + inW * 0.5), 8.5);
    bctx.fillStyle = "#b8cee8";
    const blockRangeLabel = maxBlocks > 1 ? `ResBlock 은닉층 (B0~B${maxBlocks - 1})` : "ResBlock 은닉층 (B0)";
    bctx.fillText(blockRangeLabel, Math.round(blocksX + availW * 0.5), 8.5);
    bctx.fillStyle = "#9ab2cf";
    bctx.fillText("최종 출력", Math.round(outX + outW * 0.5), 8.5);

    // 액터 / 크리틱 구분선
    bctx.strokeStyle = "rgba(130,170,220,.12)";
    bctx.lineWidth = 1;
    bctx.beginPath();
    bctx.moveTo(6, snapLine(86));
    bctx.lineTo(w - 6, snapLine(86));
    bctx.stroke();

    // 하단 범례 영역 (2줄 구성으로 100% / 150% 어디서도 겹침 없음!)
    bctx.strokeStyle = "rgba(130,170,220,.18)";
    bctx.lineWidth = 1;
    bctx.beginPath();
    bctx.moveTo(0, snapLine(156));
    bctx.lineTo(w, snapLine(156));
    bctx.stroke();

    // Row 1: 활성값 컬러 스케일
    const ly1 = 162;
    const gradW = Math.min(112, Math.max(76, w * 0.36));
    const scaleGrad = bctx.createLinearGradient(8, 0, 8 + gradW, 0);
    scaleGrad.addColorStop(0, "#2f88ff");
    scaleGrad.addColorStop(0.5, "#0e1520");
    scaleGrad.addColorStop(1, "#ffb020");
    bctx.fillStyle = scaleGrad;
    bctx.fillRect(8, ly1, gradW, 6);
    bctx.strokeStyle = "rgba(255,255,255,.18)";
    bctx.lineWidth = 1;
    bctx.strokeRect(8.5, ly1 + 0.5, Math.round(gradW) - 1, 5);

    bctx.textAlign = "left";
    bctx.textBaseline = "middle";
    bctx.font = `600 7.5px ${krFont}`;
    bctx.fillStyle = "#9ab2cf";
    bctx.fillText("활성값 -2.5 ~ +2.5", Math.round(14 + gradW), ly1 + 3.5);

    // Row 2: 게이지 바 범례 (‖h‖ 활성 크기, Δh 잔차 변화)
    const ly2 = 179;
    bctx.fillStyle = "#42d4ff";
    bctx.fillRect(8, ly2 - 2.5, 5, 4);
    bctx.fillStyle = "#ff9f43";
    bctx.fillRect(14, ly2 - 2.5, 5, 4);
    bctx.fillStyle = "#b8cee8";
    bctx.font = `600 7.5px ${krFont}`;
    bctx.fillText("‖h‖ 활성 크기", 23, ly2);

    const deltaLegendX = 94;
    bctx.fillStyle = "#ffd166";
    bctx.fillRect(deltaLegendX, ly2 - 2.5, 10, 4);
    bctx.fillStyle = "#b8cee8";
    bctx.fillText("Δh 잔차 변화", deltaLegendX + 14, ly2);

    bctx.textAlign = "right";
    bctx.fillStyle = "#7e97b5";
    bctx.font = `7px ${krFont}`;
    bctx.fillText("하단 숫자: ‖h‖ / Δh", w - 8, ly2);

    this.flowBgCanvas = bgCanvas;
    this.flowBgW = w;
    this.flowBgH = h;
    this.flowBgDpr = effDpr;
    this.flowBgMaxBlocks = maxBlocks;
    return bgCanvas;
  }

  /** Neural flow diagram: 관측 입력 -> ResBlock 은닉층 (B0~B3) -> 최종 출력 (행동 / 가치 S·L). */
  private drawFlowDiagram(model: VizModel, res: ResMlpForwardResult, effDpr: number): void {
    const [ctx, w, h] = this.resizeCanvas(this.flowCanvas, FLOW_CANVAS_H, effDpr);
    if (!ctx) return;

    const krFont = "'Pretendard', 'Malgun Gothic', system-ui, sans-serif";
    const monoFont = "ui-monospace, Consolas, monospace";
    const snap = (v: number) => Math.round(v * effDpr) / effDpr;
    const snapLine = (v: number) => Math.round(v) + 0.5;

    const nA = res.actorBlocks.length;
    const nC = res.criticBlocks.length;
    const maxBlocks = Math.max(1, nA, nC);

    const padX = 6;
    const inW = 42;
    const outW = 44;
    const colGap = 6;
    const blkGap = 6;
    const leftX = padX;
    const blocksX = leftX + inW + colGap;
    const availW = Math.max(80, w - blocksX - outW - colGap - padX);
    const blkW = Math.max(24, (availW - blkGap * (maxBlocks - 1)) / maxBlocks);
    const outX = blocksX + availW + colGap;
    const heatH = 28;

    // Blit cached static chrome (header, dividers, legend, color scale gradient)
    const bgCanvas = this.ensureFlowBgCache(w, h, effDpr, maxBlocks, leftX, inW, blocksX, availW, outX, outW);
    if (bgCanvas) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(bgCanvas, 0, 0);
      ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
    }

    const drawArrow = (x0: number, x1: number, ay: number, accent: string) => {
      const y = snapLine(ay);
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.fillStyle = accent;
      ctx.globalAlpha = 0.7;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1 - 2.5, y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x1, y);
      ctx.lineTo(x1 - 3.5, y - 2.2);
      ctx.lineTo(x1 - 3.5, y + 2.2);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };

    const drawActorOutput = (oy: number) => {
      const heads = model.header.heads;
      const probs = res.actorProbs;
      const numBars = Math.min(5, heads.length);
      if (numBars <= 0) return;
      const innerX = outX + 4;
      const innerW = outW - 8;
      const innerY = oy + 4;
      const innerH = heatH - 8;
      const barGap = 2;
      const barW = (innerW - barGap * (numBars - 1)) / numBars;
      const barColors = ["#42d4ff", "#49d17d", "#ffd166", "#ff9f43", "#c792ea"];

      let off = 0;
      for (let i = 0; i < numBars; i += 1) {
        const hLen = heads[i] ?? 2;
        let val = 0;
        let color = barColors[i] ?? "#42d4ff";
        if (i === 0) {
          // 조향: 비-중립(좌/우/동시) 확률 합
          val = Math.max(0, Math.min(1, 1 - (probs[off] ?? 0)));
        } else if (i === 1) {
          // 가속/브레이크
          const pUp = probs[off + 1] ?? 0;
          const pDown = probs[off + 2] ?? 0;
          val = Math.max(pUp, pDown);
          if (pDown > pUp) color = "#ff6b6b";
        } else {
          val = probs[off + 1] ?? 0;
        }
        off += hLen;

        const bx = innerX + i * (barW + barGap);
        ctx.fillStyle = "rgba(255,255,255,.09)";
        ctx.beginPath();
        ctx.roundRect(bx, innerY, barW, innerH, 1.5);
        ctx.fill();

        const fh = Math.max(val > 0.02 ? 2 : 0, val * innerH);
        if (fh > 0) {
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.roundRect(bx, innerY + innerH - fh, barW, fh, 1.5);
          ctx.fill();
        }
      }
    };

    const drawCriticDist = (
      oy: number,
      probs: Float32Array,
      color: string,
      fillRgba: string,
    ) => {
      const n = probs.length;
      if (n < 2) return;
      const innerX = outX + 3;
      const innerW = outW - 6;
      const innerTop = oy + 4;
      const innerBottom = oy + heatH - 3;
      const innerH = innerBottom - innerTop;

      // Max-pool into 20 visual buckets so narrow HL-Gauss peaks never vanish to a 1px sliver.
      const buckets = Math.min(20, n);
      const vals = this.criticDistVals;
      for (let b = 0; b < buckets; b += 1) vals[b] = 0;
      let maxV = 1e-4;
      let expSum = 0;
      let probSum = 0;
      for (let i = 0; i < n; i += 1) {
        const p = probs[i]!;
        probSum += p;
        expSum += p * (i / (n - 1));
        const b = Math.min(buckets - 1, Math.floor((i / n) * buckets));
        if (p > vals[b]!) vals[b] = p;
      }
      for (let b = 0; b < buckets; b += 1) if (vals[b]! > maxV) maxV = vals[b]!;
      const meanFrac = probSum > 0 ? Math.max(0, Math.min(1, expSum / probSum)) : 0.5;

      // Soft peak curve
      ctx.beginPath();
      ctx.moveTo(innerX, innerBottom);
      for (let b = 0; b < buckets; b += 1) {
        const px = innerX + (b / (buckets - 1)) * innerW;
        const py = innerBottom - (vals[b]! / maxV) * (innerH - 2);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(innerX + innerW, innerBottom);
      ctx.closePath();
      ctx.fillStyle = fillRgba;
      ctx.fill();

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let b = 0; b < buckets; b += 1) {
        const px = innerX + (b / (buckets - 1)) * innerW;
        const py = innerBottom - (vals[b]! / maxV) * (innerH - 2);
        if (b === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Glowing expectation marker (flat halo instead of shadowBlur)
      const mx = innerX + meanFrac * innerW;
      ctx.strokeStyle = fillRgba;
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(mx, innerTop + 1);
      ctx.lineTo(mx, innerBottom);
      ctx.stroke();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(mx, innerTop + 1);
      ctx.lineTo(mx, innerBottom);
      ctx.stroke();
      ctx.fillStyle = fillRgba;
      ctx.beginPath();
      ctx.arc(mx, innerTop + 2.5, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(mx, innerTop + 2.5, 2, 0, Math.PI * 2);
      ctx.fill();
    };

    const drawCriticOutput = (oy: number) => {
      // Subtle grid guides inside box
      ctx.strokeStyle = "rgba(255,255,255,.1)";
      ctx.lineWidth = 0.8;
      for (const f of [0.25, 0.5, 0.75]) {
        const gx = snapLine(outX + 3 + (outW - 6) * f);
        ctx.beginPath();
        ctx.moveTo(gx, oy + 4);
        ctx.lineTo(gx, oy + heatH - 3);
        ctx.stroke();
      }
      if (res.criticProbsShort && res.criticProbsShort.length >= 2) {
        drawCriticDist(oy, res.criticProbsShort, "#ff9f43", "rgba(255,159,67,.28)");
      }
      if (res.criticProbsLong && res.criticProbsLong.length >= 2) {
        drawCriticDist(oy, res.criticProbsLong, "#42d4ff", "rgba(66,212,255,.26)");
      }
      if ((!res.criticProbsShort || res.criticProbsShort.length < 2) && (!res.criticProbsLong || res.criticProbsLong.length < 2)) {
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = `bold 8px ${monoFont}`;
        ctx.fillStyle = "#ff9f43";
        ctx.fillText(res.vLong.toFixed(1), Math.round(outX + outW * 0.5), Math.round(oy + heatH * 0.5));
      }
    };

    const drawStream = (
      blocks: BlockTrace[],
      topY: number,
      accent: string,
      inputLine1: string,
      inputLine2: string,
      outCaption: string,
      isActor: boolean,
    ) => {
      const boxY = topY + 13;
      const midY = boxY + heatH * 0.5;

      // 입력 노드 (두 줄 라벨: 입력 / 액터(A) 또는 입력 / 크리틱(C))
      ctx.fillStyle = "rgba(120,160,210,.12)";
      ctx.strokeStyle = isActor ? "rgba(66,212,255,.45)" : "rgba(255,159,67,.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(snap(leftX) + 0.5 / effDpr, snap(boxY) + 0.5 / effDpr, inW, heatH, 4);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = `600 7px ${krFont}`;
      ctx.fillStyle = "#9ab2cf";
      ctx.fillText(inputLine1, Math.round(leftX + inW * 0.5), Math.round(boxY + 9));
      ctx.font = `bold 8px ${krFont}`;
      ctx.fillStyle = accent;
      ctx.fillText(inputLine2, Math.round(leftX + inW * 0.5), Math.round(boxY + 20));

      // 입력 하단 차원 표기
      ctx.textBaseline = "alphabetic";
      ctx.font = `7px ${krFont}`;
      ctx.fillStyle = "#7e97b5";
      ctx.fillText(`${model.header.obsDim}차원`, Math.round(leftX + inW * 0.5), boxY + heatH + 19.5);

      let maxOutNorm = 1e-3;
      let maxDeltaNorm = 1e-3;
      for (const b of blocks) {
        if (b.outNorm > maxOutNorm) maxOutNorm = b.outNorm;
        if (b.deltaNorm > maxDeltaNorm) maxDeltaNorm = b.deltaNorm;
      }

      drawArrow(leftX + inW + 1, blocksX - 1, midY, accent);

      blocks.forEach((blk, bi) => {
        const bx = blocksX + bi * (blkW + blkGap);
        const by = boxY;

        // 블록 번호 라벨 (첫 블록은 "은닉 B0")
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = "rgba(225,238,255,.9)";
        ctx.font = `bold 7.5px ${krFont}`;
        ctx.fillText(bi === 0 ? `은닉 B${bi}` : `B${bi}`, Math.round(bx + blkW * 0.5), by - 3.5);

        // 2D 히트맵 스트립 (reusable offscreen ImageData blit, smoothing disabled)
        const rows = 4;
        const cols = Math.max(8, Math.floor(blkW / 3));
        const totalCells = rows * cols;
        const d = blk.out;
        const chunk = d.length / totalCells;

        if (!this.heatCanvas) {
          this.heatCanvas = document.createElement("canvas");
          this.heatCtx = this.heatCanvas.getContext("2d");
        }
        const heatCanvas = this.heatCanvas;
        const heatCtx = this.heatCtx;
        if (heatCanvas && heatCtx) {
          if (this.heatCols !== cols || this.heatRows !== rows || !this.heatImageData) {
            this.heatCols = cols;
            this.heatRows = rows;
            heatCanvas.width = cols;
            heatCanvas.height = rows;
            this.heatImageData = heatCtx.createImageData(cols, rows);
          }
          const pixels = this.heatImageData.data;
          const invClamp = 1 / 2.5;
          for (let rr = 0; rr < rows; rr += 1) {
            const rowBase = rr * cols;
            for (let cc = 0; cc < cols; cc += 1) {
              const idx = rowBase + cc;
              const s0 = Math.floor(idx * chunk);
              const s1 = Math.max(s0 + 1, Math.floor((idx + 1) * chunk));
              let sum = 0;
              for (let k = s0; k < s1 && k < d.length; k += 1) sum += d[k]!;
              const val = sum / (s1 - s0);
              const lutIdx = Math.max(0, Math.min(DIVERGING_LUT_MAX, Math.round((val * invClamp + 1) * 128)));
              const p = idx * 4;
              const lutOff = lutIdx * 3;
              pixels[p] = DIVERGING_LUT_RGB[lutOff]!;
              pixels[p + 1] = DIVERGING_LUT_RGB[lutOff + 1]!;
              pixels[p + 2] = DIVERGING_LUT_RGB[lutOff + 2]!;
              pixels[p + 3] = 255;
            }
          }
          heatCtx.putImageData(this.heatImageData, 0, 0);
          ctx.imageSmoothingEnabled = false;
          const hx0 = snap(bx);
          const hy0 = snap(by);
          const hx1 = snap(bx + blkW);
          const hy1 = snap(by + heatH);
          ctx.drawImage(
            heatCanvas,
            hx0,
            hy0,
            Math.max(1 / effDpr, hx1 - hx0),
            Math.max(1 / effDpr, hy1 - hy0),
          );
        }
        ctx.strokeStyle = "rgba(255,255,255,.22)";
        ctx.lineWidth = 1;
        ctx.strokeRect(Math.round(bx) + 0.5, Math.round(by) + 0.5, Math.round(blkW) - 1, Math.round(heatH) - 1);

        // L2 노름 바 게이지 (위: 활성 크기 ‖h‖) + 잔차 Δh 바 게이지 (아래)
        const gTop = by + heatH + 3;
        ctx.fillStyle = "rgba(255,255,255,.08)";
        ctx.fillRect(Math.round(bx), Math.round(gTop), Math.round(blkW), 3.5);
        ctx.fillStyle = accent;
        ctx.fillRect(Math.round(bx), Math.round(gTop), Math.round(blkW * (blk.outNorm / maxOutNorm)), 3.5);

        ctx.fillStyle = "rgba(255,255,255,.08)";
        ctx.fillRect(Math.round(bx), Math.round(gTop + 5.5), Math.round(blkW), 3.5);
        ctx.fillStyle = "#ffd166";
        ctx.fillRect(Math.round(bx), Math.round(gTop + 5.5), Math.round(blkW * (blk.deltaNorm / maxDeltaNorm)), 3.5);

        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = "#8aa2bf";
        ctx.font = `7.5px ${monoFont}`;
        ctx.fillText(`${blk.outNorm.toFixed(0)}/${blk.deltaNorm.toFixed(1)}`, Math.round(bx + blkW * 0.5), gTop + 16.5);

        if (bi < blocks.length - 1) drawArrow(bx + blkW + 1, bx + blkW + blkGap - 1, midY, accent);
      });

      const lastBlockEnd = blocksX + Math.max(0, blocks.length - 1) * (blkW + blkGap) + (blocks.length > 0 ? blkW : 0);
      drawArrow(lastBlockEnd + 1, outX - 1, midY, accent);

      // 출력 박스 상단 라벨 (겹침 방지: 박스 바깥 상단에 단일 라인으로 배치!)
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.font = `bold 7.5px ${krFont}`;
      ctx.fillStyle = accent;
      ctx.fillText(outCaption, Math.round(outX + outW * 0.5), boxY - 3.5);

      // 출력 박스 본체 (내부에는 텍스트 없이 그래픽만!)
      ctx.fillStyle = "rgba(255,255,255,.05)";
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(snap(outX) + 0.5 / effDpr, snap(boxY) + 0.5 / effDpr, outW, heatH, 4);
      ctx.fill();
      ctx.stroke();

      if (isActor) {
        drawActorOutput(boxY);
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.font = `7px ${krFont}`;
        ctx.fillStyle = "#7e97b5";
        ctx.fillText(`${model.header.heads.length}헤드`, Math.round(outX + outW * 0.5), boxY + heatH + 19.5);
      } else {
        drawCriticOutput(boxY);
        const outSubY = boxY + heatH + 19.5;
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.font = `bold 7px ${monoFont}`;
        if (res.criticProbsShort) {
          ctx.fillStyle = "#ff9f43";
          ctx.fillText("S", Math.round(outX + outW * 0.34), outSubY);
          ctx.fillStyle = "#5c738f";
          ctx.fillText("·", Math.round(outX + outW * 0.5), outSubY);
          ctx.fillStyle = "#42d4ff";
          ctx.fillText("L", Math.round(outX + outW * 0.66), outSubY);
        } else {
          ctx.fillStyle = "#42d4ff";
          ctx.fillText("V", Math.round(outX + outW * 0.5), outSubY);
        }
      }
    };

    drawStream(res.actorBlocks, 21, "#42d4ff", "입력", "액터(A)", "행동 출력", true);
    drawStream(res.criticBlocks, 91, "#ff9f43", "입력", "크리틱(C)", "가치(S/L)", false);

    const flowSubTxt = `A ${res.actorBlocks.length}×${res.actorBlocks[0]?.out.length ?? 0} · C ${res.criticBlocks.length}×${res.criticBlocks[0]?.out.length ?? 0}`;
    if (flowSubTxt !== this.prevFlowSubTxt) {
      this.prevFlowSubTxt = flowSubTxt;
      this.flowSubEl.textContent = flowSubTxt;
    }
  }

  public update(ai: AIRaceRequest, host: any, _cameraState: any, effectiveNowMs: number): void {
    if (this.disposed) return;
    if (!this.hydratedAI.has(ai)) {
      this.hydratedAI.add(ai);
      const bundle = ai.vizBundle;
      if (bundle) {
        const cachedModel = getCachedBundleValue(bundle, "vizModel") as VizModel | undefined;
        if (cachedModel) {
          this.applyModel(cachedModel, bundle.vizbinName ?? "model.vizbin");
          markBundlePartHydrated(bundle, "networkModel");
        } else if (bundle.vizbinBytes) {
          try {
            if (this.loadModelBuffer(bundle.vizbinBytes, bundle.vizbinName ?? "model.vizbin") && this.model) {
              setCachedBundleValue(bundle, "vizModel", this.model);
            }
          } finally {
            markBundlePartHydrated(bundle, "networkModel");
          }
        } else {
          markBundlePartHydrated(bundle, "networkModel");
        }

        const cachedObs = getCachedBundleValue(bundle, "obsTrace") as ObsTraceData | undefined;
        if (cachedObs) {
          this.applyObs(cachedObs, bundle.criticObsName ?? "critic-obs.json");
          markBundlePartHydrated(bundle, "networkObs");
        } else {
          try {
            const doc = getOrParseCriticObsDoc(bundle);
            if (doc !== undefined) {
              const obsTrace = this.loadObsDoc(doc, bundle.criticObsName ?? "critic-obs.json");
              if (obsTrace) setCachedBundleValue(bundle, "obsTrace", obsTrace);
            }
          } catch (err) {
            this.statusEl.classList.add("is-err");
            this.statusEl.textContent = `관측 JSON 로드 실패: ${err instanceof Error ? err.message : String(err)}`;
          } finally {
            markBundlePartHydrated(bundle, "networkObs");
          }
        }
      }
      if (!this.actionPanel.hasSavedHidden()) this.actionPanel.setHidden(false);
      if (!this.flowPanel.hasSavedHidden()) this.flowPanel.setHidden(false);
    }

    const actionVisible = !this.actionPanel.isHidden();
    const flowVisible = !this.flowPanel.isHidden();
    if ((!actionVisible && !flowVisible) || !this.model) return;

    const flowScale = this.flowPanel.getScale();
    const flowEffDpr = this.computeEffDpr(this.flowPanel);
    const flowScaleChanged = flowScale !== this.lastFlowScale || flowEffDpr !== this.lastFlowEffDpr;

    if (!this.obsTrace || this.obsTrace.obsDim !== this.model.header.obsDim) {
      if (flowVisible && (!this.staticDrawn || flowScaleChanged)) {
        this.lastFlowScale = flowScale;
        this.lastFlowEffDpr = flowEffDpr;
        this.drawWeightNorms(this.model, flowEffDpr);
        this.staticDrawn = true;
      }
      return;
    }

    const actionScale = this.actionPanel.getScale();
    const actionEffDpr = this.computeEffDpr(this.actionPanel);
    const actionScaleChanged = actionScale !== this.lastActionScale || actionEffDpr !== this.lastActionEffDpr;

    const raceMs = currentRaceMs(host, effectiveNowMs);
    const idx = findNearestObsIdx(this.obsTrace.steps, raceMs);
    const needNewStep =
      this.lastRequestedStepIdx < 0 ||
      (idx !== this.lastRequestedStepIdx && effectiveNowMs - this.lastDrawAtMs >= MIN_REDRAW_INTERVAL_MS);

    if (needNewStep && idx !== this.lastRequestedStepIdx) {
      const step = this.obsTrace.steps[idx]!;
      this.lastRequestedStepIdx = idx;
      this.lastDrawAtMs = effectiveNowMs;
      const worker = this.ensureWorker();
      if (worker) {
        if (this.inFlightReqId >= 0) {
          // Latest-only slot: drop stale intermediate frames while worker is busy.
          this.pendingInput = { modelId: this.modelId, stepIdx: idx };
        } else {
          this.dispatchWorkerInfer(this.modelId, idx);
        }
      } else {
        const obsDim = this.obsTrace.obsDim;
        const start = idx * obsDim;
        this.lastRes = forwardResMlp(this.model, this.obsTrace.obsFlat.subarray(start, start + obsDim));
        this.lastResFromWorker = false;
        this.lastResModelId = this.modelId;
        this.lastStepIdx = idx;
        this.redrawDirty = true;
        this.renderPills(this.lastRes.vShort, this.lastRes.vLong);
        this.updateActionLiveStatus(step);
      }
    }

    const res = this.lastRes;
    const activeIdx = this.lastStepIdx;
    if (!res || activeIdx < 0) return;

    if (actionVisible && (actionScaleChanged || this.redrawDirty || this.lastActionStepIdx !== activeIdx)) {
      this.lastActionScale = actionScale;
      this.lastActionEffDpr = actionEffDpr;
      this.lastActionStepIdx = activeIdx;
      this.drawActionEqualizer(this.model, res.actorProbs, actionEffDpr);
    }
    if (flowVisible && (flowScaleChanged || this.redrawDirty || this.lastFlowStepIdx !== activeIdx)) {
      this.lastFlowScale = flowScale;
      this.lastFlowEffDpr = flowEffDpr;
      this.lastFlowStepIdx = activeIdx;
      this.drawFlowDiagram(this.model, res, flowEffDpr);
    }
    this.redrawDirty = false;
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.teardownWorker(false);
    this.lastRes = null;
    this.lastResFromWorker = false;
    this.lastResModelId = -1;
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.flowBgCanvas = null;
    this.flowBgCtx = null;
    this.heatCanvas = null;
    this.heatCtx = null;
    this.heatImageData = null;
    this.heatCols = 0;
    this.heatRows = 0;
    this.actionMeterGrads = [];
    this.actionPanel.dispose();
    this.flowPanel.dispose();
  }
}

let activeController: AINetworkHudController | null = null;
let activeOwner: AIRaceRequest | null = null;
const restoreWrappedAI = new WeakSet<AIRaceRequest>();

export function updateAINetworkHud(
  ai: AIRaceRequest,
  host: any,
  cameraState: any,
  effectiveNowMs: number,
): void {
  if (typeof document === "undefined") return;
  if (!activeController || activeOwner !== ai) {
    disposeAINetworkHud();
    activeController = new AINetworkHudController();
    activeOwner = ai;
  }
  if (!restoreWrappedAI.has(ai)) {
    restoreWrappedAI.add(ai);
    const controller = activeController;
    const originalRestore = ai.restore.bind(ai);
    ai.restore = () => {
      if (activeController === controller && activeOwner === ai) disposeAINetworkHud();
      originalRestore();
    };
  }
  activeController.update(ai, host, cameraState, effectiveNowMs);
}

export function disposeAINetworkHud(): void {
  if (activeController) {
    activeController.dispose();
    activeController = null;
    activeOwner = null;
  }
}

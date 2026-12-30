const LAYER_NORM_EPS = 1e-5;
const OBS_STD_EPS = 1e-6;

export interface WorkerBlockWeights {
  normW: Float32Array;
  normB: Float32Array;
  fc1W: Float32Array;
  fc1B: Float32Array;
  fc2W: Float32Array;
  fc2B: Float32Array;
}

export interface WorkerResolvedWeights {
  obsMean: Float32Array;
  obsVar: Float32Array;
  actorStemW: Float32Array;
  actorStemB: Float32Array;
  actorBlocks: WorkerBlockWeights[];
  actorNormW: Float32Array;
  actorNormB: Float32Array;
  actorHeadW: Float32Array;
  actorHeadB: Float32Array;
  criticStemW: Float32Array;
  criticStemB: Float32Array;
  criticBlocks: WorkerBlockWeights[];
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

export interface WorkerModelHeader {
  obsDim: number;
  normDim: number;
  dynObsSlots: number;
  actorDim: number;
  criticDim: number;
  numBlocks: number;
  twinCritic: boolean;
  criticLoss: string;
  criticBins: number;
  heads: number[];
}

export interface WorkerBlockTrace {
  out: Float32Array;
  outNorm: number;
  deltaNorm: number;
}

export interface WorkerForwardResult {
  actorLogits: Float32Array;
  actorProbs: Float32Array;
  actorBlocks: WorkerBlockTrace[];
  criticBlocks: WorkerBlockTrace[];
  vShort: number | null;
  vLong: number;
  criticProbsShort: Float32Array | null;
  criticProbsLong: Float32Array | null;
}

export type WorkerRequest =
  | {
      type: "load";
      modelId: number;
      header: WorkerModelHeader;
      resolved: WorkerResolvedWeights;
      criticCenters: Float32Array | null;
      popartMean: number[];
      popartStd: number[];
    }
  | {
      type: "infer";
      reqId: number;
      modelId: number;
      stepIdx: number;
      obs: Float32Array;
    }
  | {
      type: "recycle";
      modelId: number;
      result: WorkerForwardResult;
    }
  | {
      type: "clear";
    };

export type WorkerResponse =
  | {
      type: "result";
      reqId: number;
      modelId: number;
      stepIdx: number;
      result: WorkerForwardResult;
      obs: Float32Array;
    }
  | {
      type: "error";
      modelId: number;
      reqId?: number;
      message: string;
      obs?: Float32Array;
    };

interface WorkerScratch {
  normObs: Float32Array;
  aCur: Float32Array;
  aLn: Float32Array;
  aH1: Float32Array;
  aDelta: Float32Array;
  aOut: Float32Array;
  aLogits: Float32Array;
  aProbs: Float32Array;
  actorBlockTraces: WorkerBlockTrace[];
  cCur: Float32Array;
  cLn: Float32Array;
  cH1: Float32Array;
  cDelta: Float32Array;
  cOut: Float32Array;
  cMid: Float32Array;
  criticBlockTraces: WorkerBlockTrace[];
  cHeadLogits: Float32Array;
  cShortProbs: Float32Array;
  cLongProbs: Float32Array;
}

const MAX_RESULT_POOL = 4;

interface WorkerModel {
  modelId: number;
  header: WorkerModelHeader;
  resolved: WorkerResolvedWeights;
  criticCenters: Float32Array | null;
  popartMean: number[];
  popartStd: number[];
  scratch: WorkerScratch;
  resultPool: WorkerForwardResult[];
}

function l2Norm(arr: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i]!;
    sum += v * v;
  }
  return Math.sqrt(sum);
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

function normalizeObsInto(dst: Float32Array, rawObs: ArrayLike<number>, model: WorkerModel): void {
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

function createWorkerModel(msg: Extract<WorkerRequest, { type: "load" }>): WorkerModel {
  const { header } = msg;
  const actorLogitsLen = header.heads.reduce((a, b) => a + b, 0);
  const aDim = header.actorDim;
  const cDim = header.criticDim;
  const isHl = header.criticLoss === "hl_gauss" || header.criticLoss === "hl_gauss_popart";
  const criticOutDim = isHl ? Math.max(2, header.criticBins) : 1;

  const actorBlockTraces: WorkerBlockTrace[] = [];
  const criticBlockTraces: WorkerBlockTrace[] = [];
  for (let b = 0; b < header.numBlocks; b += 1) {
    actorBlockTraces.push({ out: new Float32Array(aDim), outNorm: 0, deltaNorm: 0 });
    criticBlockTraces.push({ out: new Float32Array(cDim), outNorm: 0, deltaNorm: 0 });
  }

  return {
    modelId: msg.modelId,
    header,
    resolved: msg.resolved,
    criticCenters: msg.criticCenters,
    popartMean: msg.popartMean,
    popartStd: msg.popartStd,
    resultPool: [],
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

function forwardResMlpWorker(model: WorkerModel, rawObs: ArrayLike<number>): WorkerForwardResult {
  const { header, resolved, scratch } = model;
  normalizeObsInto(scratch.normObs, rawObs, model);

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

function matchesModelResultShape(model: WorkerModel, res: WorkerForwardResult): boolean {
  const { scratch } = model;
  if (
    !res.actorLogits ||
    res.actorLogits.byteLength === 0 ||
    res.actorLogits.length !== scratch.aLogits.length ||
    !res.actorProbs ||
    res.actorProbs.byteLength === 0 ||
    res.actorProbs.length !== scratch.aProbs.length
  ) {
    return false;
  }
  if (res.actorBlocks.length !== scratch.actorBlockTraces.length) return false;
  for (let b = 0; b < res.actorBlocks.length; b += 1) {
    const out = res.actorBlocks[b]?.out;
    if (!out || out.byteLength === 0 || out.length !== scratch.actorBlockTraces[b]!.out.length) return false;
  }
  if (res.criticBlocks.length !== scratch.criticBlockTraces.length) return false;
  for (let b = 0; b < res.criticBlocks.length; b += 1) {
    const out = res.criticBlocks[b]?.out;
    if (!out || out.byteLength === 0 || out.length !== scratch.criticBlockTraces[b]!.out.length) return false;
  }
  if (res.criticProbsShort !== null) {
    if (res.criticProbsShort.byteLength === 0 || res.criticProbsShort.length !== scratch.cShortProbs.length) {
      return false;
    }
  }
  if (res.criticProbsLong !== null) {
    if (res.criticProbsLong.byteLength === 0 || res.criticProbsLong.length !== scratch.cLongProbs.length) {
      return false;
    }
  }
  return true;
}

function packResultForTransfer(
  model: WorkerModel,
  res: WorkerForwardResult,
): {
  result: WorkerForwardResult;
  transfer: Transferable[];
} {
  while (model.resultPool.length > 0) {
    const pooled = model.resultPool.pop()!;
    const needShort = res.criticProbsShort !== null;
    const needLong = res.criticProbsLong !== null;
    if (
      !matchesModelResultShape(model, pooled) ||
      (pooled.criticProbsShort !== null) !== needShort ||
      (pooled.criticProbsLong !== null) !== needLong
    ) {
      continue;
    }
    pooled.actorLogits.set(res.actorLogits);
    pooled.actorProbs.set(res.actorProbs);
    const transfer: Transferable[] = [pooled.actorLogits.buffer, pooled.actorProbs.buffer];

    for (let b = 0; b < res.actorBlocks.length; b += 1) {
      const src = res.actorBlocks[b]!;
      const dst = pooled.actorBlocks[b]!;
      dst.out.set(src.out);
      dst.outNorm = src.outNorm;
      dst.deltaNorm = src.deltaNorm;
      transfer.push(dst.out.buffer);
    }
    for (let b = 0; b < res.criticBlocks.length; b += 1) {
      const src = res.criticBlocks[b]!;
      const dst = pooled.criticBlocks[b]!;
      dst.out.set(src.out);
      dst.outNorm = src.outNorm;
      dst.deltaNorm = src.deltaNorm;
      transfer.push(dst.out.buffer);
    }
    if (res.criticProbsShort && pooled.criticProbsShort) {
      pooled.criticProbsShort.set(res.criticProbsShort);
      transfer.push(pooled.criticProbsShort.buffer);
    }
    if (res.criticProbsLong && pooled.criticProbsLong) {
      pooled.criticProbsLong.set(res.criticProbsLong);
      transfer.push(pooled.criticProbsLong.buffer);
    }
    pooled.vShort = res.vShort;
    pooled.vLong = res.vLong;
    return { result: pooled, transfer };
  }

  return cloneResultForTransfer(res);
}

function cloneResultForTransfer(res: WorkerForwardResult): {
  result: WorkerForwardResult;
  transfer: Transferable[];
} {
  const actorLogits = res.actorLogits.slice();
  const actorProbs = res.actorProbs.slice();
  const transfer: Transferable[] = [actorLogits.buffer, actorProbs.buffer];

  const actorBlocks: WorkerBlockTrace[] = res.actorBlocks.map(tr => {
    const out = tr.out.slice();
    transfer.push(out.buffer);
    return { out, outNorm: tr.outNorm, deltaNorm: tr.deltaNorm };
  });
  const criticBlocks: WorkerBlockTrace[] = res.criticBlocks.map(tr => {
    const out = tr.out.slice();
    transfer.push(out.buffer);
    return { out, outNorm: tr.outNorm, deltaNorm: tr.deltaNorm };
  });

  const criticProbsShort = res.criticProbsShort ? res.criticProbsShort.slice() : null;
  if (criticProbsShort) transfer.push(criticProbsShort.buffer);
  const criticProbsLong = res.criticProbsLong ? res.criticProbsLong.slice() : null;
  if (criticProbsLong) transfer.push(criticProbsLong.buffer);

  return {
    result: {
      actorLogits,
      actorProbs,
      actorBlocks,
      criticBlocks,
      vShort: res.vShort,
      vLong: res.vLong,
      criticProbsShort,
      criticProbsLong,
    },
    transfer,
  };
}

export interface WorkerProcessor {
  handleMessage(msg: WorkerRequest): { response: WorkerResponse; transfer: Transferable[] } | null;
}

/** Pure message handler exported for Node parity tests and wired into self.onmessage in browsers. */
export function createWorkerProcessor(): WorkerProcessor {
  let activeModel: WorkerModel | null = null;

  return {
    handleMessage(msg: WorkerRequest) {
      if (msg.type === "clear") {
        activeModel = null;
        return null;
      }
      if (msg.type === "load") {
        try {
          activeModel = createWorkerModel(msg);
          return null;
        } catch (err) {
          activeModel = null;
          return {
            response: {
              type: "error",
              modelId: msg.modelId,
              message: err instanceof Error ? err.message : String(err),
            },
            transfer: [],
          };
        }
      }
      if (msg.type === "recycle") {
        if (
          activeModel &&
          activeModel.modelId === msg.modelId &&
          activeModel.resultPool.length < MAX_RESULT_POOL &&
          matchesModelResultShape(activeModel, msg.result)
        ) {
          activeModel.resultPool.push(msg.result);
        }
        return null;
      }
      if (msg.type === "infer") {
        if (!activeModel || activeModel.modelId !== msg.modelId) {
          const transfer: Transferable[] = msg.obs.byteLength > 0 ? [msg.obs.buffer] : [];
          return {
            response: {
              type: "error",
              modelId: msg.modelId,
              reqId: msg.reqId,
              message: "model not loaded",
              obs: msg.obs,
            },
            transfer,
          };
        }
        try {
          const rawRes = forwardResMlpWorker(activeModel, msg.obs);
          const { result, transfer } = packResultForTransfer(activeModel, rawRes);
          if (msg.obs.byteLength > 0) {
            transfer.push(msg.obs.buffer);
          }
          return {
            response: {
              type: "result",
              reqId: msg.reqId,
              modelId: msg.modelId,
              stepIdx: msg.stepIdx,
              result,
              obs: msg.obs,
            },
            transfer,
          };
        } catch (err) {
          const transfer: Transferable[] = msg.obs.byteLength > 0 ? [msg.obs.buffer] : [];
          return {
            response: {
              type: "error",
              modelId: msg.modelId,
              reqId: msg.reqId,
              message: err instanceof Error ? err.message : String(err),
              obs: msg.obs,
            },
            transfer,
          };
        }
      }
      return null;
    },
  };
}

if (typeof WorkerGlobalScope !== "undefined" && typeof self !== "undefined" && self instanceof WorkerGlobalScope) {
  const processor = createWorkerProcessor();
  const workerSelf = self as unknown as DedicatedWorkerGlobalScope;
  workerSelf.onmessage = (event: MessageEvent<WorkerRequest>) => {
    const out = processor.handleMessage(event.data);
    if (out) {
      workerSelf.postMessage(out.response, out.transfer);
    }
  };
}

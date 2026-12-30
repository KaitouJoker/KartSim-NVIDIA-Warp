import assert from "node:assert/strict";
import test from "node:test";

import {
  disposeAICriticHud,
  updateAICriticHud,
} from "./ai-critic-hud";
import {
  disposeAINetworkHud,
  forwardResMlp,
  parseObsTrace,
  parseVizbin,
  updateAINetworkHud,
  type VizHeader,
} from "./ai-network-hud";
import { createWorkerProcessor, type WorkerForwardResult } from "./ai-network-worker";
import { disposeAILidarHud, updateAILidarHud } from "./ai-lidar-hud";
import type { AIBundleAssets } from "./ai-bundle";

function seededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
}

function buildSyntheticVizbin(opts: { twinCritic: boolean; criticLoss: string; criticBins: number }): ArrayBuffer {
  const obsDim = 16;
  const normDim = 4;
  const dynObsSlots = 1;
  const actorDim = 8;
  const criticDim = 8;
  const numBlocks = 2;
  const heads = [4, 3, 2, 2, 2];
  const actorOut = heads.reduce((a, b) => a + b, 0);
  const isHl = opts.criticLoss === "hl_gauss" || opts.criticLoss === "hl_gauss_popart";
  const criticOutDim = isHl ? opts.criticBins : 1;
  const rng = seededRandom(opts.twinCritic ? 42 : 99);

  const rawTensors: Array<{ name: string; shape: number[]; data: Float32Array }> = [];
  const add = (name: string, shape: number[], scale = 0.25, offset = 0) => {
    const count = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(count);
    for (let i = 0; i < count; i += 1) data[i] = (rng() * 2 - 1) * scale + offset;
    rawTensors.push({ name, shape, data });
  };

  add("obs_mean", [obsDim], 0.5, 0);
  add("obs_var", [obsDim], 0.5, 1.2);

  add("actor_stem.weight", [actorDim, obsDim]);
  add("actor_stem.bias", [actorDim], 0.1);
  for (let b = 0; b < numBlocks; b += 1) {
    add(`actor_blocks.${b}.norm.weight`, [actorDim], 0.1, 1);
    add(`actor_blocks.${b}.norm.bias`, [actorDim], 0.05);
    add(`actor_blocks.${b}.fc1.weight`, [actorDim, actorDim]);
    add(`actor_blocks.${b}.fc1.bias`, [actorDim], 0.1);
    add(`actor_blocks.${b}.fc2.weight`, [actorDim, actorDim]);
    add(`actor_blocks.${b}.fc2.bias`, [actorDim], 0.1);
  }
  add("actor_norm.weight", [actorDim], 0.1, 1);
  add("actor_norm.bias", [actorDim], 0.05);
  add("actor_head.weight", [actorOut, actorDim]);
  add("actor_head.bias", [actorOut], 0.1);

  add("critic_stem.weight", [criticDim, obsDim]);
  add("critic_stem.bias", [criticDim], 0.1);
  for (let b = 0; b < numBlocks; b += 1) {
    add(`critic_blocks.${b}.norm.weight`, [criticDim], 0.1, 1);
    add(`critic_blocks.${b}.norm.bias`, [criticDim], 0.05);
    add(`critic_blocks.${b}.fc1.weight`, [criticDim, criticDim]);
    add(`critic_blocks.${b}.fc1.bias`, [criticDim], 0.1);
    add(`critic_blocks.${b}.fc2.weight`, [criticDim, criticDim]);
    add(`critic_blocks.${b}.fc2.bias`, [criticDim], 0.1);
  }
  add("critic_norm.weight", [criticDim], 0.1, 1);
  add("critic_norm.bias", [criticDim], 0.05);

  if (opts.twinCritic) {
    add("critic_head_short.0.weight", [128, criticDim]);
    add("critic_head_short.0.bias", [128], 0.1);
    add("critic_head_short.2.weight", [criticOutDim, 128]);
    add("critic_head_short.2.bias", [criticOutDim], 0.1);
    add("critic_head_long.0.weight", [128, criticDim]);
    add("critic_head_long.0.bias", [128], 0.1);
    add("critic_head_long.2.weight", [criticOutDim, 128]);
    add("critic_head_long.2.bias", [criticOutDim], 0.1);
  } else {
    add("critic_head.weight", [criticOutDim, criticDim]);
    add("critic_head.bias", [criticOutDim], 0.1);
  }

  let offsetBytes = 0;
  const descs = rawTensors.map(t => {
    const byteLength = t.data.byteLength;
    const desc = { name: t.name, shape: t.shape, dtype: "f32", offsetBytes, byteLength };
    offsetBytes += byteLength;
    return desc;
  });

  const criticCenters = isHl
    ? Array.from({ length: opts.criticBins }, (_, i) => -3 + (6 * i) / (opts.criticBins - 1))
    : null;

  const header: VizHeader = {
    format: "kart-resmlp-viz-v1",
    arch: "resmlp",
    obsDim,
    normDim,
    dynObsSlots,
    actorDim,
    criticDim,
    numBlocks,
    twinCritic: opts.twinCritic,
    criticLoss: opts.criticLoss,
    criticBins: opts.criticBins,
    criticZVmin: isHl ? -3 : null,
    criticZVmax: isHl ? 3 : null,
    criticSigma: 0.75,
    heads,
    popartMean: opts.twinCritic ? [1.5, -2.25] : 0.4,
    popartStd: opts.twinCritic ? [3.0, 5.5] : 2.0,
    popartUpdates: 100,
    criticEdges: null,
    criticCenters,
    tensors: descs,
  };

  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const payloadOffset = Math.ceil((8 + headerBytes.length) / 4) * 4;
  const buf = new ArrayBuffer(payloadOffset + offsetBytes);
  const u8 = new Uint8Array(buf);
  u8[0] = "K".charCodeAt(0);
  u8[1] = "V".charCodeAt(0);
  u8[2] = "I".charCodeAt(0);
  u8[3] = "Z".charCodeAt(0);
  new DataView(buf).setUint32(4, headerBytes.length, true);
  u8.set(headerBytes, 8);

  for (let i = 0; i < rawTensors.length; i += 1) {
    new Uint8Array(buf, payloadOffset + descs[i]!.offsetBytes, descs[i]!.byteLength).set(
      new Uint8Array(rawTensors[i]!.data.buffer),
    );
  }
  return buf;
}

function maxArrayDiff(a: Float32Array | null, b: Float32Array | null): number {
  assert.equal(a === null, b === null, "nullability mismatch");
  if (!a || !b) return 0;
  assert.equal(a.length, b.length, "length mismatch");
  let max = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i]! - b[i]!);
    if (d > max) max = d;
  }
  return max;
}

function assertParity(
  mainRes: ReturnType<typeof forwardResMlp>,
  workerRes: WorkerForwardResult,
): void {
  let maxDiff = 0;
  maxDiff = Math.max(maxDiff, maxArrayDiff(mainRes.actorLogits, workerRes.actorLogits));
  maxDiff = Math.max(maxDiff, maxArrayDiff(mainRes.actorProbs, workerRes.actorProbs));
  maxDiff = Math.max(maxDiff, maxArrayDiff(mainRes.criticProbsShort, workerRes.criticProbsShort));
  maxDiff = Math.max(maxDiff, maxArrayDiff(mainRes.criticProbsLong, workerRes.criticProbsLong));

  assert.equal(mainRes.actorBlocks.length, workerRes.actorBlocks.length);
  for (let b = 0; b < mainRes.actorBlocks.length; b += 1) {
    maxDiff = Math.max(maxDiff, maxArrayDiff(mainRes.actorBlocks[b]!.out, workerRes.actorBlocks[b]!.out));
    maxDiff = Math.max(maxDiff, Math.abs(mainRes.actorBlocks[b]!.outNorm - workerRes.actorBlocks[b]!.outNorm));
    maxDiff = Math.max(maxDiff, Math.abs(mainRes.actorBlocks[b]!.deltaNorm - workerRes.actorBlocks[b]!.deltaNorm));
  }
  assert.equal(mainRes.criticBlocks.length, workerRes.criticBlocks.length);
  for (let b = 0; b < mainRes.criticBlocks.length; b += 1) {
    maxDiff = Math.max(maxDiff, maxArrayDiff(mainRes.criticBlocks[b]!.out, workerRes.criticBlocks[b]!.out));
    maxDiff = Math.max(maxDiff, Math.abs(mainRes.criticBlocks[b]!.outNorm - workerRes.criticBlocks[b]!.outNorm));
    maxDiff = Math.max(maxDiff, Math.abs(mainRes.criticBlocks[b]!.deltaNorm - workerRes.criticBlocks[b]!.deltaNorm));
  }
  assert.equal(mainRes.vShort === null, workerRes.vShort === null);
  if (mainRes.vShort !== null && workerRes.vShort !== null) {
    maxDiff = Math.max(maxDiff, Math.abs(mainRes.vShort - workerRes.vShort));
  }
  maxDiff = Math.max(maxDiff, Math.abs(mainRes.vLong - workerRes.vLong));
  assert.equal(maxDiff, 0, `expected exact parity (maxDiff === 0), got ${maxDiff}`);
}

test("ai-network-worker matches main-thread forwardResMlp exactly for twin hl_gauss_popart and scalar models", () => {
  const cases = [
    { twinCritic: true, criticLoss: "hl_gauss_popart", criticBins: 11 },
    { twinCritic: false, criticLoss: "mse", criticBins: 1 },
  ];
  const proc = createWorkerProcessor();

  for (let c = 0; c < cases.length; c += 1) {
    const cfg = cases[c]!;
    const modelId = c + 1;
    const model = parseVizbin(buildSyntheticVizbin(cfg));
    const loadOut = proc.handleMessage({
      type: "load",
      modelId,
      header: {
        obsDim: model.header.obsDim,
        normDim: model.header.normDim,
        dynObsSlots: model.header.dynObsSlots,
        actorDim: model.header.actorDim,
        criticDim: model.header.criticDim,
        numBlocks: model.header.numBlocks,
        twinCritic: model.header.twinCritic,
        criticLoss: model.header.criticLoss,
        criticBins: model.header.criticBins,
        heads: model.header.heads.slice(),
      },
      resolved: model.resolved,
      criticCenters: model.criticCenters,
      popartMean: model.popartMean.slice(),
      popartStd: model.popartStd.slice(),
    });
    assert.equal(loadOut, null);

    // Run 3 steps including valid/invalid dynamic obs slot flags.
    const samples = [
      Array.from({ length: 16 }, (_, i) => (i === 15 ? 1 : i === 14 ? 0 : Math.sin(i + c) * 2.5)),
      Array.from({ length: 16 }, (_, i) => (i === 15 ? 0 : Math.cos(i * 1.3) * 3.1)),
      Array.from({ length: 16 }, (_, i) => (i === 15 ? 1 : i === 14 ? 1 : (i - 7) * 0.4)),
    ];
    for (let s = 0; s < samples.length; s += 1) {
      const obs = samples[s]!;
      const obsF32 = Float32Array.from(obs);
      const mainRes = forwardResMlp(model, obsF32);
      const obsBufRef = obsF32.buffer;
      const out = proc.handleMessage({
        type: "infer",
        reqId: s + 1,
        modelId,
        stepIdx: s,
        obs: obsF32,
      });
      assert.ok(out && out.response.type === "result");
      assert.equal(out.response.reqId, s + 1);
      assert.equal(out.response.modelId, modelId);
      assert.equal(out.response.stepIdx, s);
      assert.equal(out.response.obs.buffer, obsBufRef, "worker should return obs buffer for reuse");
      assert.ok(out.transfer.includes(obsBufRef), "returned obs buffer should be transferred");
      assert.ok(out.transfer.length > 1);
      assertParity(mainRes, out.response.result);
    }

    // Mismatched modelId returns error and still returns obs buffer.
    const badObs = new Float32Array(16);
    const bad = proc.handleMessage({
      type: "infer",
      reqId: 99,
      modelId: modelId + 100,
      stepIdx: 0,
      obs: badObs,
    });
    assert.ok(bad && bad.response.type === "error");
    assert.equal(bad.response.obs?.buffer, badObs.buffer);
  }

  assert.equal(proc.handleMessage({ type: "clear" }), null);
  const afterClear = proc.handleMessage({
    type: "infer",
    reqId: 100,
    modelId: 2,
    stepIdx: 0,
    obs: new Float32Array(16),
  });
  assert.ok(afterClear && afterClear.response.type === "error");
  assert.equal(afterClear.response.obs?.length, 16);
});

test("ai-network-worker recycles result buffers with zero reallocation and drops stale model recycles", () => {
  const modelId = 7;
  const model = parseVizbin(buildSyntheticVizbin({ twinCritic: true, criticLoss: "hl_gauss_popart", criticBins: 11 }));
  assert.equal(model.tensors.size, 0, "parseVizbin should clear raw tensor map after resolving direct refs");

  const proc = createWorkerProcessor();
  assert.equal(proc.handleMessage({
    type: "load",
    modelId,
    header: {
      obsDim: model.header.obsDim,
      normDim: model.header.normDim,
      dynObsSlots: model.header.dynObsSlots,
      actorDim: model.header.actorDim,
      criticDim: model.header.criticDim,
      numBlocks: model.header.numBlocks,
      twinCritic: model.header.twinCritic,
      criticLoss: model.header.criticLoss,
      criticBins: model.header.criticBins,
      heads: model.header.heads.slice(),
    },
    resolved: model.resolved,
    criticCenters: model.criticCenters,
    popartMean: model.popartMean.slice(),
    popartStd: model.popartStd.slice(),
  }), null);

  const obsA = Float32Array.from({ length: 16 }, (_, i) => Math.sin(i));
  const obsB = Float32Array.from({ length: 16 }, (_, i) => Math.cos(i));
  const out1 = proc.handleMessage({ type: "infer", reqId: 1, modelId, stepIdx: 0, obs: obsA });
  assert.ok(out1 && out1.response.type === "result");
  const slot1 = out1.response.result;
  const logitsBuf = slot1.actorLogits.buffer;
  const probsBuf = slot1.actorProbs.buffer;
  const aBlock0Buf = slot1.actorBlocks[0]!.out.buffer;
  const cBlock0Buf = slot1.criticBlocks[0]!.out.buffer;
  const shortBuf = slot1.criticProbsShort!.buffer;
  const longBuf = slot1.criticProbsLong!.buffer;

  // Recycle with wrong modelId must be ignored.
  proc.handleMessage({ type: "recycle", modelId: modelId + 1, result: slot1 });
  // Recycle with matching modelId returns slot1 to pool.
  proc.handleMessage({ type: "recycle", modelId, result: slot1 });

  const out2 = proc.handleMessage({ type: "infer", reqId: 2, modelId, stepIdx: 1, obs: obsB });
  assert.ok(out2 && out2.response.type === "result");
  const slot2 = out2.response.result;
  assert.equal(slot2.actorLogits.buffer, logitsBuf);
  assert.equal(slot2.actorProbs.buffer, probsBuf);
  assert.equal(slot2.actorBlocks[0]!.out.buffer, aBlock0Buf);
  assert.equal(slot2.criticBlocks[0]!.out.buffer, cBlock0Buf);
  assert.equal(slot2.criticProbsShort!.buffer, shortBuf);
  assert.equal(slot2.criticProbsLong!.buffer, longBuf);
  assert.equal(out2.response.obs.buffer, obsB.buffer);
  assertParity(forwardResMlp(model, obsB), slot2);
});

test("ai-bundle parses criticObsText once, stores flat Float32Array obs, drops raw bytes, and survives HUD retry", () => {
  const savedWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const savedDocument = Object.getOwnPropertyDescriptor(globalThis, "document");
  const savedStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const savedHTMLElement = Object.getOwnPropertyDescriptor(globalThis, "HTMLElement");
  const origJsonParse = JSON.parse;

  let criticObsParseCalls = 0;
  const head = { id: "", children: [] as any[], appendChild(c: any) { this.children.push(c); return c; }, append(...xs: any[]) { this.children.push(...xs); } };
  const body = { id: "", children: [] as any[], appendChild(c: any) { this.children.push(c); return c; }, append(...xs: any[]) { this.children.push(...xs); } };
  class FakeEl {
    tagName: string; id = ""; className = ""; textContent = ""; hidden = false; type = ""; title = ""; accept = "";
    width = 0; height = 0; clientWidth = 260; clientHeight = 120; innerHTML = ""; disabled = false; value = "";
    parentNode: FakeEl | null = null; children: FakeEl[] = []; dataset: Record<string, string> = {};
    style: Record<string, any> = { setProperty() {}, getPropertyValue() { return ""; } };
    classList = { add() {}, remove() {}, contains() { return false; }, toggle() { return false; } };
    constructor(tag: string) { this.tagName = tag.toUpperCase(); }
    appendChild(c: FakeEl) { c.parentNode = this; this.children.push(c); return c; }
    append(...nodes: (FakeEl | string)[]) { for (const n of nodes) if (typeof n !== "string") this.appendChild(n); }
    removeChild(c: FakeEl) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = null; return c; }
    remove() { if (this.parentNode) this.parentNode.removeChild(this); }
    setAttribute(k: string, v: string) { if (k === "id") this.id = v; }
    getAttribute() { return null; }
    addEventListener() {}
    removeEventListener() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; }
    getContext() { return null; }
    closest() { return null; }
    setPointerCapture() {}
    releasePointerCapture() {}
    click() {}
  }

  const storageMap = new Map<string, string>();
  Object.defineProperty(globalThis, "window", { value: { innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} }, configurable: true, writable: true });
  Object.defineProperty(globalThis, "document", {
    value: { head, body, cookie: "", createElement: (tag: string) => new FakeEl(tag), getElementById: () => null },
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "localStorage", {
    value: { getItem: (k: string) => storageMap.get(k) ?? null, setItem: (k: string, v: string) => { storageMap.set(k, v); }, removeItem: (k: string) => { storageMap.delete(k); }, clear: () => { storageMap.clear(); } },
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "HTMLElement", { value: FakeEl, configurable: true, writable: true });

  const criticObsDoc = {
    format: "kart-critic-trace-v1",
    meta: { critic_loss: "hl_gauss_popart", critic_bins: 3, twin_critic: false, critic_z_vmin: -3, critic_z_vmax: 3, bin_centers: [-1, 0, 1] },
    steps: [
      { step: 1, time_ms: 0, progress_m: 0, speed_kmh: 10, wall: 0, reward: 0, pred_value: 0.1, pred_std: 0.2, pred_entropy: 0.5, probs: [0.2, 0.6, 0.2], obs: Array.from({ length: 16 }, (_, i) => i * 0.25) },
      { step: 2, time_ms: 100, progress_m: 5, speed_kmh: 20, wall: 0, reward: 1, pred_value: 0.2, pred_std: 0.2, pred_entropy: 0.4, probs: [0.1, 0.8, 0.1], obs: Array.from({ length: 16 }, (_, i) => (i === 0 ? 0 : i * -0.1)) },
    ],
  };
  const flatCheck = parseObsTrace(criticObsDoc);
  assert.equal(flatCheck.obsDim, 16);
  assert.equal(flatCheck.stepCount, 2);
  assert.ok(flatCheck.obsFlat instanceof Float32Array);
  assert.equal(flatCheck.obsFlat.length, 32);
  assert.equal(flatCheck.obsFlat[16], 0);
  assert.equal(flatCheck.obsFlat[17], Math.fround(-0.1));

  const criticObsText = JSON.stringify(criticObsDoc);
  JSON.parse = ((text: string, reviver?: any) => {
    if (text === criticObsText) criticObsParseCalls += 1;
    return origJsonParse.call(JSON, text, reviver);
  }) as typeof JSON.parse;

  try {
    const bundle: AIBundleAssets = {
      keysBytes: new Uint8Array([1]),
      criticObsText,
      criticObsName: "critic-obs.json",
      vizbinBytes: buildSyntheticVizbin({ twinCritic: false, criticLoss: "mse", criticBins: 1 }),
      vizbinName: "model.vizbin",
    };
    const ai = { input: { tickMs: 50, ticks: [] }, vizBundle: bundle, restore() {} } as any;
    const host = { session: { lifecycle: { phase: 2, startAtMs: 0 } } };

    updateAICriticHud(ai, host, {}, 0);
    updateAINetworkHud(ai, host, {}, 0);
    assert.equal(criticObsParseCalls, 1, "criticObsText must be parsed exactly once across both HUDs");
    assert.equal(bundle.criticObsText, undefined, "raw criticObsText should be dropped after hydration");
    assert.equal(bundle.vizbinBytes, undefined, "raw vizbinBytes should be dropped after hydration");

    // Simulate race retry/remount with the same ai.vizBundle: must still hydrate with 0 extra parses.
    disposeAICriticHud();
    disposeAINetworkHud();
    const retryAi = { input: { tickMs: 50, ticks: [] }, vizBundle: bundle, restore() {} } as any;
    updateAICriticHud(retryAi, host, {}, 50);
    updateAINetworkHud(retryAi, host, {}, 50);
    assert.equal(criticObsParseCalls, 1, "HUD retry must reuse cached parsed state with 0 extra JSON.parse");
  } finally {
    JSON.parse = origJsonParse;
    disposeAICriticHud();
    disposeAINetworkHud();
    if (savedWindow) Object.defineProperty(globalThis, "window", savedWindow);
    else delete (globalThis as any).window;
    if (savedDocument) Object.defineProperty(globalThis, "document", savedDocument);
    else delete (globalThis as any).document;
    if (savedStorage) Object.defineProperty(globalThis, "localStorage", savedStorage);
    else delete (globalThis as any).localStorage;
    if (savedHTMLElement) Object.defineProperty(globalThis, "HTMLElement", savedHTMLElement);
    else delete (globalThis as any).HTMLElement;
  }
});

test("ai-lidar-hud caches 10 sector gradients across redraws and clears on resize/dispose", () => {
  const savedWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const savedDocument = Object.getOwnPropertyDescriptor(globalThis, "document");
  const savedStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const savedHTMLElement = Object.getOwnPropertyDescriptor(globalThis, "HTMLElement");
  const savedResizeObserver = Object.getOwnPropertyDescriptor(globalThis, "ResizeObserver");

  let radialGradCalls = 0;
  let mainCanvas: FakeCanvas | null = null;
  let roCallback: ((entries: Array<{ contentRect: { width: number; height: number } }>) => void) | null = null;

  const makeMockCtx = (isMain: boolean) => ({
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    setTransform() {},
    clearRect() {},
    fillRect() {},
    strokeRect() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arc() {},
    arcTo() {},
    quadraticCurveTo() {},
    stroke() {},
    fill() {},
    save() {},
    restore() {},
    translate() {},
    rotate() {},
    setLineDash() {},
    drawImage() {},
    fillText() {},
    measureText(t: string) { return { width: t.length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() {
      if (isMain) radialGradCalls += 1;
      return { addColorStop() {} };
    },
  });

  class FakeEl {
    tagName: string;
    id = "";
    className = "";
    textContent = "";
    hidden = false;
    type = "";
    title = "";
    width = 0;
    height = 0;
    clientWidth = 260;
    clientHeight = 222;
    innerHTML = "";
    parentNode: FakeEl | null = null;
    children: FakeEl[] = [];
    dataset: Record<string, string> = {};
    style: Record<string, any> = { setProperty() {}, getPropertyValue() { return ""; } };
    classList = { add() {}, remove() {}, contains() { return false; }, toggle() { return false; } };
    constructor(tag: string) { this.tagName = tag.toUpperCase(); }
    appendChild(c: FakeEl) { c.parentNode = this; this.children.push(c); return c; }
    append(...nodes: (FakeEl | string)[]) { for (const n of nodes) if (typeof n !== "string") this.appendChild(n); }
    removeChild(c: FakeEl) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); c.parentNode = null; return c; }
    remove() { if (this.parentNode) this.parentNode.removeChild(this); }
    setAttribute(k: string, v: string) { if (k === "id") this.id = v; }
    getAttribute() { return null; }
    addEventListener() {}
    removeEventListener() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; }
    getContext() { return null; }
    closest() { return null; }
    setPointerCapture() {}
    releasePointerCapture() {}
  }

  class FakeCanvas extends FakeEl {
    private readonly mockCtx: ReturnType<typeof makeMockCtx>;
    constructor(isMain: boolean) {
      super("canvas");
      this.mockCtx = makeMockCtx(isMain);
    }
    override getContext() { return this.mockCtx as any; }
  }

  const head = new FakeEl("head");
  const body = new FakeEl("body");
  const storageMap = new Map<string, string>();
  const storage = {
    getItem: (k: string) => storageMap.get(k) ?? null,
    setItem: (k: string, v: string) => { storageMap.set(k, v); },
    removeItem: (k: string) => { storageMap.delete(k); },
    clear: () => { storageMap.clear(); },
  };
  const document = {
    head,
    body,
    cookie: "",
    createElement(tag: string) {
      if (tag === "canvas") {
        const isMain = mainCanvas === null;
        const c = new FakeCanvas(isMain);
        if (isMain) mainCanvas = c;
        return c;
      }
      return new FakeEl(tag);
    },
    getElementById(id: string) { return id === head.id ? head : null; },
  };
  const window = { innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} };

  Object.defineProperty(globalThis, "window", { value: window, configurable: true, writable: true });
  Object.defineProperty(globalThis, "document", { value: document, configurable: true, writable: true });
  Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLElement", { value: FakeEl, configurable: true, writable: true });
  Object.defineProperty(globalThis, "ResizeObserver", {
    value: class FakeResizeObserver {
      constructor(cb: typeof roCallback) { roCallback = cb; }
      observe() {}
      disconnect() { roCallback = null; }
    },
    configurable: true,
    writable: true,
  });

  try {
    const ai = { input: { tickMs: 50, ticks: [] }, vizBundle: {}, restore() {} } as any;
    const host = {
      getPhysics: () => ({
        body: { position: { x: 0, y: 0, z: 0 }, forward: { x: 0, y: 0, z: 1 }, right: { x: 1, y: 0, z: 0 } },
        displaySpeedKmh: () => 120,
        state: { steering: 0 },
      }),
      getTrack: () => ({
        rayQuery: () => ({ fraction: 0.5 }),
        sections: [],
        getRouteState: () => null,
      }),
    };

    // First draw creates the 10 sector radial gradients on the main canvas.
    updateAILidarHud(ai, host, {}, 100);
    assert.equal(radialGradCalls, 10, "first draw should create 10 sector gradients");

    // Repeated 33ms redraws with steady rays must reuse all 10 cached gradients (0 new calls).
    updateAILidarHud(ai, host, {}, 150);
    updateAILidarHud(ai, host, {}, 200);
    updateAILidarHud(ai, host, {}, 250);
    assert.equal(radialGradCalls, 10, "steady redraws should reuse cached sector gradients");

    // Resizing canvas invalidates the cache and rebuilds the 10 gradients.
    mainCanvas!.clientWidth = 320;
    mainCanvas!.clientHeight = 222;
    roCallback!([{ contentRect: { width: 320, height: 222 } }]);
    updateAILidarHud(ai, host, {}, 300);
    assert.equal(radialGradCalls, 20, "resize should clear and rebuild 10 sector gradients");

    // Subsequent draw at new size hits cache again.
    updateAILidarHud(ai, host, {}, 350);
    assert.equal(radialGradCalls, 20, "post-resize redraw should hit cache");

    disposeAILidarHud();
  } finally {
    disposeAILidarHud();
    if (savedWindow) Object.defineProperty(globalThis, "window", savedWindow);
    else delete (globalThis as any).window;
    if (savedDocument) Object.defineProperty(globalThis, "document", savedDocument);
    else delete (globalThis as any).document;
    if (savedStorage) Object.defineProperty(globalThis, "localStorage", savedStorage);
    else delete (globalThis as any).localStorage;
    if (savedHTMLElement) Object.defineProperty(globalThis, "HTMLElement", savedHTMLElement);
    else delete (globalThis as any).HTMLElement;
    if (savedResizeObserver) Object.defineProperty(globalThis, "ResizeObserver", savedResizeObserver);
    else delete (globalThis as any).ResizeObserver;
  }
});

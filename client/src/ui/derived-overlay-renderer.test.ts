import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import * as Three from "three";
import { DerivedOverlayRenderer } from "./derived-overlay-renderer";
import type { OverlayCommand, OverlayDependencies, OverlayPlayRuntime } from "./derived-overlay-renderer";

const releasePath = new URL("../../../recovered/formatted/index.js", import.meta.url);
const hasRelease = existsSync(releasePath);

const sourceDependencies = {
  D1: Three.Scene, D2: Three.Mesh, a5: Three.Camera, Y2: Three.Vector4,
  t9: Three.BufferGeometry, _0: Three.BufferAttribute, r1: Three.DynamicDrawUsage,
  Vt: Three.RawShaderMaterial, B2: Three.Vector2, J9: Three.DataTexture,
  e9: Three.RGBAFormat, _9: Three.UnsignedByteType, v9: Three.NoColorSpace,
  S1: Three.RepeatWrapping, h9: Three.NearestFilter, u9: Three.LinearFilter,
  y1: Three.LessEqualDepth, rr: Three.GreaterEqualDepth,
  u1: Three.CustomBlending, l1: Three.SrcAlphaFactor,
  v1: Three.OneMinusSrcAlphaFactor, R9: Three.AddEquation,
  T: (node: { name?: string }, key: string) => key === "name" ? node?.name : undefined,
  Co: () => false,
  UB: (bytes: Uint8ClampedArray) => bytes,
  OR: (bytes: Uint8ClampedArray) => {
    const output = new Uint8Array(bytes);
    for (let index = 0; index < output.length; index += 4) {
      const alpha = bytes[index + 3]!;
      for (let channel = 0; channel < 3; channel++)
        output[index + channel] = Math.round(bytes[index + channel]! * alpha / 255);
    }
    return output;
  },
  xs: Math.fround(9700 / 9801),
};
let Original: (new (runtimes: Map<unknown, OverlayPlayRuntime>, alpha?: number) => DerivedOverlayRenderer) | undefined;
if (hasRelease) {
  const release = readFileSync(releasePath, "utf8");
  const before = release.slice(release.indexOf("const H5 ="), release.indexOf("function Aa(", release.indexOf("const H5 =")));
  const camera = release.slice(release.indexOf("function Aa("), release.indexOf("function jQ(", release.indexOf("function Aa(")));
  const after = release.slice(release.indexOf("function jQ("), release.indexOf("const eJ =", release.indexOf("function jQ(")));
  assert.ok(before.includes("class fn {") && after.includes("function JQ()"));
  Original = new Function(...Object.keys(sourceDependencies),
    `${before}\n${camera}\n${after}\nreturn fn;`)(...Object.values(sourceDependencies)) as
    new (runtimes: Map<unknown, OverlayPlayRuntime>, alpha?: number) => DerivedOverlayRenderer;
}

function setup() {
  const updates: number[] = [];
  const runtime: OverlayPlayRuntime = {
    scene: { object: new Three.Scene() },
    update(time) { updates.push(time); },
    dispose() { updates.push(-1); },
  };
  const deps: OverlayDependencies = {
    attribute: (node, key) => key === "name" ? (node as { name?: string })?.name : undefined,
    smoothImages: () => false,
    smoothPixels: image => sourceDependencies.OR(new Uint8ClampedArray(image.pixels)),
    setPlayCamera: () => {},
  };
  const runtimes = new Map<unknown, OverlayPlayRuntime>([["model", runtime]]);
  return { runtime, deps, runtimes, updates };
}

function fakeRenderer() {
  const calls: unknown[] = [];
  const context = { depthRange: (...args: number[]) => calls.push(["depthRange", ...args]) };
  const renderer = {
    autoClear: true,
    getViewport(target: Three.Vector4) { return target.set(1, 2, 3, 4); },
    setViewport(...args: unknown[]) {
      calls.push(["viewport", ...args.map(arg => arg instanceof Three.Vector4 ? arg.toArray() : arg)]);
    },
    render(scene: Three.Scene, camera: Three.Camera) {
      calls.push(["render", scene.name, camera.matrixWorldAutoUpdate]);
    },
    clearDepth() { calls.push(["clearDepth"]); },
    getContext() { return context; },
  };
  return { renderer: renderer as unknown as Three.WebGLRenderer, calls };
}

function state(renderer: DerivedOverlayRenderer) {
  const position = renderer.overlayGeometry.getAttribute("position");
  const uv = renderer.overlayGeometry.getAttribute("uv");
  const material = renderer.overlayMesh.material as Three.RawShaderMaterial;
  return {
    capacity: renderer.overlayQuadCapacity,
    drawRange: renderer.overlayGeometry.drawRange,
    positions: Array.from(position.array),
    uv: Array.from(uv.array),
    material: {
      name: material.name, depthFunc: material.depthFunc,
      defines: material.defines,
      color: material.uniforms.color?.value?.toArray(),
      alpha: material.uniforms.alpha?.value,
      viewport: material.uniforms.viewport!.value.toArray(),
      vertexShader: material.vertexShader,
      fragmentShader: material.fragmentShader,
    },
  };
}

test("derived overlay geometry, textured materials and viewport restoration match release",
  { skip: !hasRelease && "recovered/formatted/index.js is absent" }, () => {
  const old = setup();
  const current = setup();
  const expected = new Original!(old.runtimes);
  const actual = new DerivedOverlayRenderer(current.runtimes, 8, current.deps);
  const texture = { pixels: new Uint8Array([20, 40, 80, 128]), width: 1, height: 1 };
  const commands: OverlayCommand[] = [
    { kind: "solid-panel", node: { name: "indiBoostMask1" }, color: [10, 20, 30, 40],
      framebufferRect: { left: 1, top: 2, right: 11, bottom: 12 } },
    { kind: "panel", node: { name: "speed" }, texture, alpha: 100,
      framebufferRect: { left: 3, top: 4, right: 13, bottom: 14 },
      uv: { left: 0.1, top: 0.2, right: 0.8, bottom: 0.9 } },
    { kind: "char-panel", node: { name: "characters" }, texture,
      framebufferQuads: [
        { left: 1, top: 1, right: 5, bottom: 5 },
        { left: 6, top: 6, right: 10, bottom: 10 },
      ] },
  ];
  expected.update(commands, 1234);
  actual.update(commands, 1234);
  const oldRenderer = fakeRenderer();
  const newRenderer = fakeRenderer();
  expected.render(oldRenderer.renderer, 800, 600);
  actual.render(newRenderer.renderer, 800, 600);
  assert.deepEqual(state(actual), state(expected));
  assert.deepEqual(newRenderer.calls, oldRenderer.calls);
  assert.deepEqual(current.updates, old.updates);
  assert.equal(actual.overlayScene.name, expected.overlayScene.name);
  assert.equal(actual.playCamera.matrixWorldAutoUpdate, expected.playCamera.matrixWorldAutoUpdate);
  assert.equal(newRenderer.renderer.autoClear, oldRenderer.renderer.autoClear);
  actual.dispose(); expected.dispose();
  assert.deepEqual(current.updates, old.updates);
});

test("embedded Play1S depth range and draw steps match release",
  { skip: !hasRelease && "recovered/formatted/index.js is absent" }, () => {
  const old = setup();
  const current = setup();
  const expected = new Original!(old.runtimes);
  const actual = new DerivedOverlayRenderer(current.runtimes, 8, current.deps);
  const command: OverlayCommand = {
    kind: "play-1s-panel", binding: { node: "model", name: "kart" },
    view: Array(12).fill(0), projection: Array(16).fill(0),
    steps: ["draw", "clear-depth", "draw"],
    viewport: { x: 10, y: 20, width: 100, height: 50 },
    useV1CollisionDepthRange: true,
  };
  expected.update([command], 12);
  actual.update([command], 12);
  const oldRenderer = fakeRenderer();
  const newRenderer = fakeRenderer();
  expected.render(oldRenderer.renderer, 800, 600);
  actual.render(newRenderer.renderer, 800, 600);
  assert.deepEqual(newRenderer.calls, oldRenderer.calls);
  actual.dispose(); expected.dispose();
});

test("derived overlay smoothing preserves release texture bytes and material flags",
  { skip: !hasRelease && "recovered/formatted/index.js is absent" }, () => {
  const old = setup();
  const current = setup();
  const expected = new Original!(old.runtimes);
  const actual = new DerivedOverlayRenderer(current.runtimes, 8, current.deps);
  expected.enableUiSmoothing();
  actual.enableUiSmoothing();
  const image = { pixels: new Uint8Array([200, 100, 40, 128]), width: 1, height: 1 };
  const oldMaterial = expected.material(image, 320, 240);
  const newMaterial = actual.material(image, 320, 240);
  assert.deepEqual(newMaterial.defines, oldMaterial.defines);
  assert.equal(newMaterial.uniforms.alphaTestReference!.value,
    oldMaterial.uniforms.alphaTestReference!.value);
  assert.deepEqual(Array.from((actual.textures.get(image)!.image.data) as Uint8Array),
    Array.from((expected.textures.get(image)!.image.data) as Uint8Array));
  assert.equal(actual.textures.get(image)!.magFilter, expected.textures.get(image)!.magFilter);
  actual.dispose(); expected.dispose();
});

test("smoothed panels clamp at their edges instead of the release's repeat", () => {
  const { deps, runtimes } = setup();
  const renderer = new DerivedOverlayRenderer(runtimes, 8, deps);
  renderer.enableUiSmoothing();
  renderer.material({ pixels: new Uint8Array(16), width: 2, height: 2 }, 320, 240);
  const texture = [...renderer.textures.values()][0]!;
  // With repeat, linear filtering blends the opposite edge into the first row
  // (tacho_12_baseBG_1's opaque bottom row became a line above the XUN gauge).
  assert.equal(texture.magFilter, Three.LinearFilter);
  assert.equal(texture.wrapS, Three.ClampToEdgeWrapping);
  assert.equal(texture.wrapT, Three.ClampToEdgeWrapping);
  renderer.dispose();
});

test("derived overlay update sets updateRanges and warm pre-materializes images", () => {
  const { deps, runtimes } = setup();
  const renderer = new DerivedOverlayRenderer(runtimes, 8, deps);
  const image = { pixels: new Uint8Array([10, 20, 30, 255]), width: 1, height: 1 };
  const inited: unknown[] = [];
  let compiled = 0;
  renderer.warm({
    initTexture(texture: unknown) { inited.push(texture); },
    compile() { compiled += 1; },
  } as unknown as Three.WebGLRenderer, [image], 800, 600);
  assert.equal(inited.length, 1);
  assert.ok(compiled >= 2);
  assert.equal(renderer.materials.size, 1);

  const fake = fakeRenderer();
  renderer.render2D(fake.renderer, {
    kind: "panel", node: { name: "speed" }, texture: image,
    framebufferRect: { left: 0, top: 0, right: 10, bottom: 10 },
    uv: { left: 0, top: 0, right: 1, bottom: 1 },
  }, 800, 600);
  const pos = renderer.overlayGeometry.getAttribute("position") as Three.BufferAttribute;
  const uv = renderer.overlayGeometry.getAttribute("uv") as Three.BufferAttribute;
  assert.deepEqual(pos.updateRanges, [{ start: 0, count: 12 }]);
  assert.deepEqual(uv.updateRanges, [{ start: 0, count: 8 }]);
  renderer.dispose();
});

function captureRenderer(onRender?: (renderer: DerivedOverlayRenderer, scene: Three.Scene) => void) {
  const calls: unknown[] = [];
  const context = { depthRange: (...args: number[]) => calls.push(["depthRange", ...args]) };
  let owner: DerivedOverlayRenderer | undefined;
  const renderer = {
    autoClear: true,
    getViewport(target: Three.Vector4) { return target.set(1, 2, 3, 4); },
    setViewport(...args: unknown[]) {
      calls.push(["viewport", ...args.map(arg => arg instanceof Three.Vector4 ? arg.toArray() : arg)]);
    },
    render(scene: Three.Scene, camera: Three.Camera) {
      calls.push(["render", scene.name, camera.matrixWorldAutoUpdate]);
      if (owner) onRender?.(owner, scene);
    },
    clearDepth() { calls.push(["clearDepth"]); },
    getContext() { return context; },
  };
  return {
    renderer: renderer as unknown as Three.WebGLRenderer,
    calls,
    bind(instance: DerivedOverlayRenderer) { owner = instance; },
  };
}

test("5 consecutive matching 2D quads batch into 1 render call with exact geometry and painter order", () => {
  const { deps, runtimes } = setup();
  const overlay = new DerivedOverlayRenderer(runtimes, 8, deps);
  const texture = { pixels: new Uint8Array([255, 0, 0, 255]), width: 2, height: 2 };
  const commands: OverlayCommand[] = Array.from({ length: 5 }, (_, i) => ({
    kind: "panel",
    node: { name: `p${i}` },
    texture,
    alpha: 200,
    framebufferRect: { left: i * 10, top: i * 5, right: i * 10 + 8, bottom: i * 5 + 6 },
    uv: { left: i * 0.1, top: 0.2, right: i * 0.1 + 0.05, bottom: 0.9 },
  }));
  overlay.update(commands, 0);
  const fake = captureRenderer();
  overlay.render(fake.renderer, 800, 600);

  assert.deepEqual(fake.calls, [
    ["viewport", 0, 0, 800, 600],
    ["render", "derived-overlay", true],
    ["viewport", [1, 2, 3, 4]],
  ]);
  const pos = overlay.overlayGeometry.getAttribute("position") as Three.BufferAttribute;
  const uv = overlay.overlayGeometry.getAttribute("uv") as Three.BufferAttribute;
  const index = overlay.overlayGeometry.getIndex() as Three.BufferAttribute;
  assert.deepEqual(overlay.overlayGeometry.drawRange, { start: 0, count: 30 });
  assert.deepEqual(pos.updateRanges, [{ start: 0, count: 60 }]);
  assert.deepEqual(uv.updateRanges, [{ start: 0, count: 40 }]);
  assert.equal(overlay.overlayQuadCapacity, 8);

  const expectedZ = Math.fround(48.98989486694336 / 49.5);
  for (let i = 0; i < 5; i++) {
    const l = i * 10;
    const t = i * 5;
    const r = l + 8;
    const b = t + 6;
    const pOff = i * 12;
    assert.deepEqual(Array.from(pos.array.slice(pOff, pOff + 12)), [
      l, t, expectedZ,
      l, b, expectedZ,
      r, t, expectedZ,
      r, b, expectedZ,
    ]);
    const u0 = Math.fround(i * 0.1);
    const v0 = Math.fround(0.2);
    const u1 = Math.fround(i * 0.1 + 0.05);
    const v1 = Math.fround(0.9);
    const uOff = i * 8;
    assert.deepEqual(Array.from(uv.array.slice(uOff, uOff + 8)), [
      u0, v0, u0, v1, u1, v0, u1, v1,
    ]);
    const vBase = i * 4;
    const iOff = i * 6;
    assert.deepEqual(Array.from(index.array.slice(iOff, iOff + 6)), [
      vBase, vBase + 1, vBase + 2, vBase + 2, vBase + 1, vBase + 3,
    ]);
  }
  overlay.dispose();
});

test("matching solid panels and mixed textured kinds batch cleanly when state matches", () => {
  const { deps, runtimes } = setup();
  const overlay = new DerivedOverlayRenderer(runtimes, 8, deps);
  const texture = { pixels: new Uint8Array([0, 255, 0, 255]), width: 1, height: 1 };

  // 3 matching solid panels -> 1 render call
  overlay.update(Array.from({ length: 3 }, (_, i) => ({
    kind: "solid-panel",
    node: { name: `s${i}` },
    color: [0, 0, 0, 150],
    framebufferRect: { left: i, top: i, right: i + 10, bottom: i + 10 },
  })), 0);
  const solidFake = captureRenderer();
  overlay.render(solidFake.renderer, 640, 480);
  assert.equal(solidFake.calls.filter(c => (c as unknown[])[0] === "render").length, 1);
  assert.deepEqual(overlay.overlayGeometry.drawRange, { start: 0, count: 18 });

  // panel (default alpha) + char-panel (2 quads) + graduation (default alpha) -> 1 render call, 4 quads
  overlay.update([
    {
      kind: "panel", node: { name: "bg" }, texture,
      framebufferRect: { left: 0, top: 0, right: 10, bottom: 10 },
      uv: { left: 0, top: 0, right: 1, bottom: 1 },
    },
    {
      kind: "char-panel", node: { name: "digits" }, texture,
      framebufferQuads: [
        { left: 10, top: 0, right: 20, bottom: 10, u0: 0, v0: 0, u1: 0.5, v1: 1 },
        { left: 20, top: 0, right: 30, bottom: 10, u0: 0.5, v0: 0, u1: 1, v1: 1 },
      ],
    },
    {
      kind: "graduation", node: { name: "needle" }, texture, alpha: 255,
      framebufferPositions: [1, 2, 3, 4, 5, 6, 7, 8],
      quad: { uv: { left: 0.25, top: 0.25, right: 0.75, bottom: 0.75 } },
    },
  ], 0);
  const mixedFake = captureRenderer();
  overlay.render(mixedFake.renderer, 640, 480);
  assert.equal(mixedFake.calls.filter(c => (c as unknown[])[0] === "render").length, 1);
  assert.deepEqual(overlay.overlayGeometry.drawRange, { start: 0, count: 24 });
  const pos = overlay.overlayGeometry.getAttribute("position") as Three.BufferAttribute;
  assert.equal(pos.array[3 * 12], 1);
  assert.equal(pos.array[3 * 12 + 1], 2);
  assert.equal(pos.array[3 * 12 + 9], 7);
  assert.equal(pos.array[3 * 12 + 10], 8);
  overlay.dispose();
});

test("alternating textures, alpha, color, depthFunc, and Play1S commands flush in exact painter order", () => {
  const { deps, runtimes } = setup();
  const overlay = new DerivedOverlayRenderer(runtimes, 8, deps);
  const texA = { pixels: new Uint8Array([255, 0, 0, 255]), width: 1, height: 1 };
  const texB = { pixels: new Uint8Array([0, 0, 255, 255]), width: 1, height: 1 };
  const snapshots: Array<{
    quads: number;
    depthFunc: number;
    map: unknown;
    alpha?: number;
    color?: number[];
  }> = [];
  const fake = captureRenderer((instance, scene) => {
    if (scene.name !== "derived-overlay") return;
    const mat = instance.overlayMesh.material as Three.RawShaderMaterial;
    snapshots.push({
      quads: instance.overlayGeometry.drawRange.count / 6,
      depthFunc: mat.depthFunc,
      map: mat.uniforms.map?.value,
      alpha: mat.uniforms.alpha?.value,
      color: mat.uniforms.color?.value?.toArray(),
    });
  });
  fake.bind(overlay);

  const rect = { left: 0, top: 0, right: 10, bottom: 10 };
  const uv = { left: 0, top: 0, right: 1, bottom: 1 };
  overlay.update([
    // texture alternation: A, B, A
    { kind: "panel", node: { name: "a1" }, texture: texA, framebufferRect: rect, uv },
    { kind: "panel", node: { name: "b1" }, texture: texB, framebufferRect: rect, uv },
    { kind: "panel", node: { name: "a2" }, texture: texA, framebufferRect: rect, uv },
    // alpha alternation on same texA
    { kind: "panel", node: { name: "a3" }, texture: texA, alpha: 128, framebufferRect: rect, uv },
    // depthFunc alternation on same texA
    { kind: "panel", node: { name: "indiBoostMask1" }, texture: texA, alpha: 128, framebufferRect: rect, uv },
    // solid color alternation
    { kind: "solid-panel", node: { name: "s1" }, color: [255, 0, 0, 255], framebufferRect: rect },
    { kind: "solid-panel", node: { name: "s2" }, color: [0, 255, 0, 255], framebufferRect: rect },
    // Play1S interrupts matching texA quads
    { kind: "panel", node: { name: "beforePlay" }, texture: texA, framebufferRect: rect, uv },
    {
      kind: "play-1s-panel", binding: { node: "model", name: "kart" },
      view: Array(12).fill(0), projection: Array(16).fill(0),
      steps: ["draw"], viewport: { x: 10, y: 20, width: 100, height: 50 },
    },
    { kind: "panel", node: { name: "afterPlay" }, texture: texA, framebufferRect: rect, uv },
    // empty char-panel issues 0 draws
    { kind: "char-panel", node: { name: "empty" }, texture: texA, framebufferQuads: [] },
  ], 0);
  overlay.render(fake.renderer, 800, 600);

  const mapA = overlay.textures.get(texA);
  const mapB = overlay.textures.get(texB);
  assert.equal(snapshots.length, 9);
  assert.equal(snapshots[0]!.map, mapA);
  assert.equal(snapshots[1]!.map, mapB);
  assert.equal(snapshots[2]!.map, mapA);
  assert.equal(snapshots[2]!.alpha, 1);
  assert.equal(snapshots[3]!.alpha, 128 / 255);
  assert.equal(snapshots[3]!.depthFunc, Three.LessEqualDepth);
  assert.equal(snapshots[4]!.depthFunc, Three.GreaterEqualDepth);
  assert.deepEqual(snapshots[5]!.color, [1, 0, 0, 1]);
  assert.deepEqual(snapshots[6]!.color, [0, 1, 0, 1]);
  assert.equal(snapshots[7]!.map, mapA);
  assert.equal(snapshots[8]!.map, mapA);

  // Confirm Play1S draw + clearDepth sits between snapshots[7] and snapshots[8]
  const clearIndex = fake.calls.findIndex(c => (c as unknown[])[0] === "clearDepth");
  assert.ok(clearIndex > 0);
  const renderIndices = fake.calls
    .map((c, idx) => ((c as unknown[])[0] === "render" ? idx : -1))
    .filter(idx => idx >= 0);
  assert.equal(renderIndices.length, 10);
  assert.ok(renderIndices[8]! < clearIndex && renderIndices[9]! > clearIndex);
  overlay.dispose();
});

test("useV1CollisionDepthRange flushes around depthRange and always restores [0, 1]", () => {
  const { deps, runtimes } = setup();
  const overlay = new DerivedOverlayRenderer(runtimes, 8, deps);
  const tex = { pixels: new Uint8Array([255, 255, 255, 255]), width: 1, height: 1 };
  const rect = { left: 0, top: 0, right: 10, bottom: 10 };
  const uv = { left: 0, top: 0, right: 1, bottom: 1 };
  const near = Math.fround(9700 / 9801);

  overlay.update([
    { kind: "panel", node: { name: "d1" }, texture: tex, framebufferRect: rect, uv, useV1CollisionDepthRange: true },
    { kind: "panel", node: { name: "d2" }, texture: tex, framebufferRect: rect, uv, useV1CollisionDepthRange: true },
    { kind: "panel", node: { name: "n1" }, texture: tex, framebufferRect: rect, uv, useV1CollisionDepthRange: false },
  ], 0);
  const fake = captureRenderer();
  overlay.render(fake.renderer, 800, 600);
  assert.deepEqual(fake.calls, [
    ["viewport", 0, 0, 800, 600],
    ["depthRange", near, 1],
    ["render", "derived-overlay", true],
    ["depthRange", 0, 1],
    ["viewport", 0, 0, 800, 600],
    ["render", "derived-overlay", true],
    ["viewport", [1, 2, 3, 4]],
  ]);

  // Verify restoration even if render() throws
  const depthCalls: number[][] = [];
  const throwingRenderer = {
    autoClear: true,
    getViewport(target: Three.Vector4) { return target.set(0, 0, 800, 600); },
    setViewport() {},
    render() { throw new Error("boom"); },
    clearDepth() {},
    getContext() { return { depthRange: (n: number, f: number) => depthCalls.push([n, f]) }; },
  } as unknown as Three.WebGLRenderer;
  assert.throws(() => overlay.render(throwingRenderer, 800, 600), /boom/);
  assert.deepEqual(depthCalls, [[near, 1], [0, 1]]);
  overlay.dispose();
});

test("dispose frees replaced and current batch geometries cleanly", () => {
  const { deps, runtimes } = setup();
  const overlay = new DerivedOverlayRenderer(runtimes, 8, deps);
  let disposedGeometries = 0;
  const origInitialDispose = overlay.overlayGeometry.dispose.bind(overlay.overlayGeometry);
  overlay.overlayGeometry.dispose = () => {
    disposedGeometries += 1;
    origInitialDispose();
  };

  const tex = { pixels: new Uint8Array([10, 20, 30, 255]), width: 1, height: 1 };
  overlay.update(Array.from({ length: 5 }, (_, i) => ({
    kind: "panel", node: { name: `g${i}` }, texture: tex,
    framebufferRect: { left: i, top: 0, right: i + 1, bottom: 1 },
    uv: { left: 0, top: 0, right: 1, bottom: 1 },
  })), 0);
  const fake = captureRenderer();
  overlay.render(fake.renderer, 800, 600);
  // Initial capacity-1 geometry was disposed when growing to capacity 8
  assert.equal(disposedGeometries, 1);

  const origBatchDispose = overlay.overlayGeometry.dispose.bind(overlay.overlayGeometry);
  overlay.overlayGeometry.dispose = () => {
    disposedGeometries += 1;
    origBatchDispose();
  };
  overlay.dispose();
  assert.equal(disposedGeometries, 2);
});

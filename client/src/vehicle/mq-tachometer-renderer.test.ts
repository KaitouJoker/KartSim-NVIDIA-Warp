import assert from "node:assert/strict";
import test from "node:test";
import { createMqTachometerClass, type MqTachometerOps } from "./mq-tachometer-renderer";

class FakeAttribute {
  needsUpdateCount = 0;
  ranges: Array<[number, number]> = [];
  constructor(public array: Float32Array | Uint16Array, public itemSize: number) {}
  set needsUpdate(value: boolean) {
    if (value) this.needsUpdateCount += 1;
  }
  get needsUpdate(): boolean { return false; }
  clearUpdateRanges(): void { this.ranges.length = 0; }
  addUpdateRange(start: number, count: number): void { this.ranges.push([start, count]); }
}

class FakeGeometry {
  attributes: Record<string, FakeAttribute> = {};
  index: FakeAttribute | undefined;
  boundingSphere: unknown;
  drawRange = { start: 0, count: 0 };
  setAttribute(name: string, attr: FakeAttribute): void { this.attributes[name] = attr; }
  setIndex(attr: FakeAttribute): void { this.index = attr; }
  setDrawRange(start: number, count: number): void { this.drawRange = { start, count }; }
  dispose(): void {}
}

class FakeMesh {
  material: unknown;
  renderOrder = 0;
  visible = false;
  frustumCulled = true;
  constructor(public geometry: FakeGeometry) {}
  removeFromParent(): void {}
}

class FakeScene {
  children: unknown[] = [];
  add(child: unknown): void { this.children.push(child); }
}

class FakeVector2 {
  constructor(public x = 0, public y = 0) {}
  set(x: number, y: number): void { this.x = x; this.y = y; }
}

class FakeTexture {
  colorSpace: unknown;
  flipY = true;
  wrapS: unknown;
  wrapT: unknown;
  magFilter: unknown;
  minFilter: unknown;
  generateMipmaps = true;
  unpackAlignment = 4;
  needsUpdate = false;
  constructor(public pixels: unknown, public width: number, public height: number) {}
  dispose(): void {}
}

class FakeMaterial {
  defines: Record<string, unknown>;
  uniforms: Record<string, { value: any }>;
  constructor(options: { defines: Record<string, unknown>; uniforms: Record<string, { value: any }> }) {
    this.defines = options.defines;
    this.uniforms = options.uniforms;
  }
  dispose(): void {}
}

test("MqTachometerRenderer uploads static indices once, sets updateRanges, and warms textures", () => {
  const textureSource = { pixels: new Uint8Array([255, 0, 0, 255]), width: 1, height: 1 };
  const ops: MqTachometerOps = {
    Scene: FakeScene,
    Camera: class {},
    Geometry: FakeGeometry,
    BufferAttribute: FakeAttribute,
    Mesh: FakeMesh,
    BoundingSphere: class {},
    Vector3: class {},
    Vector2: FakeVector2,
    DataTexture: FakeTexture,
    ShaderMaterial: FakeMaterial,
    drawCommands: (_def, speed) => [{
      kind: "panel",
      framebufferRect: { left: 0, top: 0, right: 10 + speed, bottom: 20 },
      uv: { left: 0, top: 0, right: 1, bottom: 1 },
      texture: textureSource,
    }],
    systemUiSmoothing: () => false,
    resamplePixels: pixels => pixels,
    finishResampledPixels: value => value,
    depth: 0.5,
    rgbaFormat: 0,
    unsignedByteType: 0,
    srgbColorSpace: "srgb",
    clampWrapping: 0,
    linearFilter: 1,
    nearestFilter: 0,
    lessEqualDepth: 0,
    customBlending: 0,
    additiveEquation: 0,
    sourceAlpha: 0,
    oneMinusSourceAlpha: 0,
  };

  const Renderer = createMqTachometerClass(ops);
  const definition = {
    type: "MqTacho",
    textures: new Map([["bg", textureSource]]),
  };
  const instance = new Renderer(definition);

  const initedTextures: unknown[] = [];
  let compileCount = 0;
  instance.warm({
    initTexture(tex) { initedTextures.push(tex); },
    compile() { compileCount += 1; },
  }, 800, 600);
  assert.equal(initedTextures.length, 1);
  assert.equal(compileCount, 1);
  assert.equal(instance.pool[0]!.indices.needsUpdateCount, 1);
  assert.deepEqual(Array.from(instance.pool[0]!.indices.array.slice(0, 12)),
    [0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]);

  instance.update(50, 800, 600, {});
  instance.update(100, 800, 600, {});
  instance.update(150, 800, 600, {});

  const entry = instance.pool[0]!;
  // Static indices must never be re-uploaded on per-frame updates.
  assert.equal(entry.indices.needsUpdateCount, 1);
  assert.equal(entry.positions.needsUpdateCount, 3);
  assert.equal(entry.uvs.needsUpdateCount, 3);
  assert.deepEqual(entry.positions.ranges, [[0, 12]]);
  assert.deepEqual(entry.uvs.ranges, [[0, 8]]);

  instance.dispose();
});

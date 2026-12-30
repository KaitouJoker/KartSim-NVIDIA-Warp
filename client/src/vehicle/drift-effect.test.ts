import assert from "node:assert/strict";
import test from "node:test";
import { createDriftEffectClass, type DriftEffectOps } from "./drift-effect";

function makeOps() {
  const createdMaterials: any[] = [];
  const ops: DriftEffectOps = {
    Object3D: class {
      name = "";
      children: any[] = [];
      add(...items: any[]) { this.children.push(...items); }
      clear() { this.children.length = 0; }
      removeFromParent() {}
    },
    DataTexture: class {},
    MeshBasicMaterial: class {
      map: any;
      blending: unknown;
      blendEquation: unknown;
      blendSrc: unknown;
      blendDst: unknown;
      toneMapped = true;
      forceSinglePass = false;
      needsUpdateCount = 0;
      disposed = 0;
      constructor(public params: Record<string, unknown>) {
        this.map = params.map;
        createdMaterials.push(this);
      }
      set needsUpdate(value: boolean) {
        if (value) this.needsUpdateCount += 1;
      }
      dispose() { this.disposed += 1; }
    },
    BufferGeometry: class {
      attrs = new Map<string, any>();
      disposed = 0;
      setAttribute(name: string, attr: any) { this.attrs.set(name, attr); }
      getAttribute(name: string) { return this.attrs.get(name); }
      setDrawRange() {}
      dispose() { this.disposed += 1; }
    },
    BufferAttribute: class {
      updateRanges: any[] = [];
      constructor(public array: Float32Array, public itemSize: number) {}
      setUsage() { return this; }
      clearUpdateRanges() { this.updateRanges.length = 0; }
    },
    Mesh: class {
      name = "";
      visible = true;
      frustumCulled = true;
      constructor(public geometry: any, public material: any) {}
    },
    decodePng: async () => ({ pixels: new Uint8Array(), width: 1, height: 1 }),
    configureSkidMesh() {},
    configureDriftMesh() {},
    textureFormat: "rgba",
    textureType: "u8",
    colorSpace: "srgb",
    wrapping: "repeat",
    nearestFilter: "nearest",
    dynamicUsage: "dynamic",
    doubleSide: "double",
    customBlending: "custom",
    additiveEquation: "add",
    sourceAlpha: "srcAlpha",
    oneMinusSourceAlpha: "oneMinusSrcAlpha",
    oneBlend: "one",
  };
  return { ops, createdMaterials };
}

function makeTexture(name: string) {
  return { name, disposed: 0, dispose() { this.disposed += 1; } };
}

test("setDriftMode swaps pre-created materials with zero needsUpdate and exact flags", () => {
  const { ops, createdMaterials } = makeOps();
  const DriftEffect = createDriftEffectClass(ops);
  const textures = [
    makeTexture("skid"),
    makeTexture("drift"),
    makeTexture("drift2"),
    makeTexture("drift007"),
    makeTexture("drift3"),
    makeTexture("drift005"),
  ];
  const effect = new DriftEffect(
    { next: () => 0 },
    { sources: [{ x: 0, y: 0, z: 0 }], width: 1 },
    textures[0], textures[1], textures[2], textures[3], textures[4], textures[5],
  );

  // 1 skid + 3 drift + 2 drift2 variants pre-created once.
  assert.equal(createdMaterials.length, 6);
  assert.equal(effect.driftMesh.material.map, textures[1]);
  assert.equal(effect.driftMesh.material.blendDst, "oneMinusSrcAlpha");
  assert.equal(effect.drift2Mesh.visible, false);

  effect.setDriftMode(1);
  assert.equal(effect.driftMesh.material.map, textures[2]);
  assert.equal(effect.driftMesh.material.blendDst, "oneMinusSrcAlpha");
  assert.equal(effect.drift2Mesh.material.map, textures[3]);
  assert.equal(effect.drift2Mesh.material.blendDst, "oneMinusSrcAlpha");
  assert.equal(effect.drift2Mesh.visible, true);

  effect.setDriftMode(2);
  assert.equal(effect.driftMesh.material.map, textures[4]);
  assert.equal(effect.driftMesh.material.blendDst, "one");
  assert.equal(effect.drift2Mesh.material.map, textures[5]);
  assert.equal(effect.drift2Mesh.material.blendDst, "one");
  assert.equal(effect.drift2Mesh.visible, true);

  effect.setDriftMode(0);
  assert.equal(effect.driftMesh.material.map, textures[1]);
  assert.equal(effect.driftMesh.material.blendDst, "oneMinusSrcAlpha");
  assert.equal(effect.drift2Mesh.visible, false);

  // Every material variant preserves identical render flags and zero mid-race needsUpdate.
  for (const material of createdMaterials) {
    assert.equal(material.needsUpdateCount, 0);
    assert.equal(material.params.color, 16777215);
    assert.equal(material.params.transparent, true);
    assert.equal(material.params.depthTest, true);
    assert.equal(material.params.depthWrite, false);
    assert.equal(material.params.side, "double");
    assert.equal(material.params.fog, false);
    assert.equal(material.blending, "custom");
    assert.equal(material.blendEquation, "add");
    assert.equal(material.blendSrc, "srcAlpha");
    assert.equal(material.toneMapped, false);
    assert.equal(material.forceSinglePass, true);
  }

  // warmVariants exposes all 6 cached materials and clears the temporary group afterward.
  let warmedGroup: any;
  effect.warmVariants(group => {
    warmedGroup = group;
    assert.deepEqual(
      group.children.map((mesh: any) => mesh.material),
      [effect.skidMesh.material, ...effect.driftMaterials, ...effect.drift2Materials],
    );
  });
  assert.equal(warmedGroup.children.length, 0);

  effect.dispose();
  for (const material of createdMaterials) assert.equal(material.disposed, 1);
  for (const texture of textures) assert.equal(texture.disposed, 1);
});

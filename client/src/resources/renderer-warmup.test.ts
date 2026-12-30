import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import {
  BoxGeometry, BufferAttribute, BufferGeometry, Fog, Group, InstancedMesh,
  Line, LineBasicMaterial, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  PerspectiveCamera, Points, PointsMaterial, Scene, ShaderMaterial, Skeleton,
  SkinnedMesh, Bone, Sprite, SpriteMaterial, Texture, Uint16BufferAttribute,
  Vector4, type WebGLRenderer,
} from "three";
import {
  warmRendererResources, warmRendererResourcesAsync, warmRendererTextures,
} from "./renderer-warmup";

const require = createRequire(import.meta.url);
const { parse } = require("@babel/parser") as typeof import("@babel/parser");
const releaseFile = path.resolve(path.dirname(fileURLToPath(import.meta.url)),
  "../../../recovered/formatted/index.js");

async function releaseWarmup() {
  const source = await readFile(releaseFile, "utf8");
  const declaration = parse(source, { sourceType: "module" }).program.body
    .find(node => node.type === "FunctionDeclaration" && node.id?.name === "Hn");
  assert.ok(declaration);
  return new Function("Z9", "D1", "D2", "GG", "D9", "Y2",
    `${source.slice(declaration.start!, declaration.end!)}\nreturn Hn;`)(
      PerspectiveCamera, Scene, Mesh, Sprite, Texture, Vector4,
    ) as typeof warmRendererResources;
}

function fixture() {
  const texture = new Texture();
  texture.name = "shared";
  const secondary = new Texture();
  secondary.name = "uniform";
  const root = new Group();
  const mesh = new Mesh(new BoxGeometry(1, 1, 1), [
    new MeshBasicMaterial({ map: texture }),
    new ShaderMaterial({ uniforms: {
      first: { value: texture }, second: { value: secondary },
    } }),
  ]);
  mesh.position.set(2, 3, 4);
  root.add(mesh, new Sprite(new SpriteMaterial({ map: texture })));
  root.updateMatrixWorld(true);
  const environment = new Scene();
  environment.fog = new Fog(0xffffff, 1, 100);
  return { root, environment };
}

function fakeRenderer(failRender: boolean) {
  const calls: unknown[] = [];
  const target = { name: "original target" };
  const renderer = {
    sortObjects: true,
    compile(...args: unknown[]) {
      calls.push(["compile", args.length, (args[1] as PerspectiveCamera).type]);
    },
    initTexture(texture: Texture) { calls.push(["texture", texture.name]); },
    getRenderTarget() { calls.push(["get-target"]); return target; },
    getViewport(out: Vector4) {
      calls.push(["get-viewport"]); return out.set(2, 3, 400, 300);
    },
    getScissor(out: Vector4) {
      calls.push(["get-scissor"]); return out.set(4, 5, 100, 70);
    },
    getScissorTest() { calls.push(["get-scissor-test"]); return false; },
    setRenderTarget(value: unknown) {
      calls.push(["set-target", value === null ? "null" :
        value === target ? "original" : "unknown"]);
    },
    setViewport(...args: unknown[]) {
      calls.push(["set-viewport", ...args.map(value =>
        value instanceof Vector4 ? value.toArray() : value)]);
    },
    setScissor(...args: unknown[]) {
      calls.push(["set-scissor", ...args.map(value =>
        value instanceof Vector4 ? value.toArray() : value)]);
    },
    setScissorTest(value: boolean) { calls.push(["scissor-test", value]); },
    render(scene: Scene, camera: PerspectiveCamera) {
      calls.push(["render", camera.type, scene.fog?.constructor.name,
        scene.children.map(child => ({
          type: child.type, matrix: child.matrix.toArray(),
          matrixAutoUpdate: child.matrixAutoUpdate,
          frustumCulled: child.frustumCulled,
        }))]);
      if (failRender) throw new Error("render failure");
    },
  };
  return { renderer: renderer as unknown as WebGLRenderer, calls,
    state: () => renderer.sortObjects };
}

test("预编译、去重上传纹理及单像素预热与发行版一致", async () => {
  const old = await releaseWarmup();
  const { root, environment } = fixture();
  for (const withEnvironment of [false, true])
    for (const onePixel of [false, true]) {
      const expected = fakeRenderer(false);
      const actual = fakeRenderer(false);
      const scene = withEnvironment ? environment : undefined;
      old(expected.renderer, root, scene, onePixel);
      warmRendererResources(actual.renderer, root, scene, onePixel);
      assert.deepEqual(actual.calls, expected.calls);
      assert.equal(actual.state(), expected.state());
    }
});

test("单像素预热出错仍恢复渲染状态", async () => {
  const old = await releaseWarmup();
  const { root, environment } = fixture();
  const expected = fakeRenderer(true);
  const actual = fakeRenderer(true);
  assert.throws(() => old(expected.renderer, root, environment, true),
    { message: "render failure" });
  assert.throws(() => warmRendererResources(actual.renderer, root,
    environment, true), { message: "render failure" });
  assert.deepEqual(actual.calls, expected.calls);
  assert.equal(actual.state(), expected.state());
});

test("warmup collects all *Map keys, Texture[] uniforms, Points/Line/Skinned/Instanced, and compileAsync", async () => {
  const normalMap = new Texture(); normalMap.name = "normal";
  const roughnessMap = new Texture(); roughnessMap.name = "roughness";
  const arrayTex0 = new Texture(); arrayTex0.name = "arr0";
  const arrayTex1 = new Texture(); arrayTex1.name = "arr1";
  const pointsTex = new Texture(); pointsTex.name = "points";
  const lineTex = new Texture(); lineTex.name = "line";
  const extraTex = new Texture(); extraTex.name = "extra";

  const root = new Group();
  const stdMesh = new Mesh(new BoxGeometry(1, 1, 1), new MeshStandardMaterial({
    normalMap, roughnessMap,
  }));
  const arrMesh = new Mesh(new BoxGeometry(1, 1, 1), new ShaderMaterial({
    uniforms: { maps: { value: [arrayTex0, arrayTex1] } },
  }));
  const lineGeo = new BufferGeometry();
  lineGeo.setAttribute("position", new BufferAttribute(new Float32Array([0, 0, 0, 1, 1, 1]), 3));
  const line = new Line(lineGeo, new ShaderMaterial({
    uniforms: { map: { value: lineTex } },
  }));
  const pointsGeo = new BufferGeometry();
  pointsGeo.setAttribute("position", new BufferAttribute(new Float32Array([0, 0, 0]), 3));
  const points = new Points(pointsGeo, new PointsMaterial({ map: pointsTex }));
  const inst = new InstancedMesh(new BoxGeometry(1, 1, 1), new MeshBasicMaterial(), 2);
  const badSkinGeo = new BufferGeometry();
  badSkinGeo.setAttribute("position", new BufferAttribute(new Float32Array([0, 0, 0]), 3));
  const badSkin = new SkinnedMesh(badSkinGeo, new MeshBasicMaterial());
  const goodSkinGeo = new BoxGeometry(1, 1, 1);
  const count = goodSkinGeo.attributes.position!.count;
  goodSkinGeo.setAttribute("skinIndex", new Uint16BufferAttribute(new Uint16Array(count * 4), 4));
  goodSkinGeo.setAttribute("skinWeight", new BufferAttribute(new Float32Array(count * 4).fill(0.25), 4));
  const goodSkin = new SkinnedMesh(goodSkinGeo, new LineBasicMaterial() as never);
  goodSkin.bind(new Skeleton([new Bone()]));
  root.add(stdMesh, arrMesh, line, points, inst, badSkin, goodSkin);
  root.updateMatrixWorld(true);

  const f = fakeRenderer(false);
  let asyncCompiled = false;
  (f.renderer as unknown as { compileAsync: () => Promise<Scene> }).compileAsync = async () => {
    asyncCompiled = true;
    return new Scene();
  };
  await warmRendererResourcesAsync(f.renderer, root, undefined, true);
  assert.equal(asyncCompiled, true);
  const texNames = f.calls.filter((c): c is [string, string] =>
    Array.isArray(c) && c[0] === "texture").map(c => c[1]);
  for (const expected of ["normal", "roughness", "arr0", "arr1", "points", "line"]) {
    assert.ok(texNames.includes(expected), `missing ${expected}`);
  }
  const renderCall = f.calls.find(c => Array.isArray(c) && c[0] === "render") as
    [string, string, unknown, { type: string }[]];
  const types = renderCall[3].map(entry => entry.type);
  assert.ok(types.includes("Points"));
  assert.ok(types.includes("Line"));
  assert.ok(types.includes("SkinnedMesh"));
  assert.equal(types.filter(t => t === "SkinnedMesh").length, 1);

  const fFallback = fakeRenderer(false);
  await warmRendererResourcesAsync(fFallback.renderer, root, undefined, false);
  assert.ok(fFallback.calls.some(c => Array.isArray(c) && c[0] === "compile"));

  const fExtra = fakeRenderer(false);
  warmRendererTextures(fExtra.renderer, [extraTex, extraTex, null, "not-a-tex"]);
  assert.deepEqual(fExtra.calls, [["texture", "extra"]]);
});

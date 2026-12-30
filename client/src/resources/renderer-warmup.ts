import { InstancedMesh, Line, Mesh, PerspectiveCamera, Points, Scene, SkinnedMesh,
  Sprite, Texture, Vector4, type Object3D, type WebGLRenderer } from "three";

type WarmableDrawable = Object3D & {
  isMesh?: boolean;
  isSkinnedMesh?: boolean;
  isInstancedMesh?: boolean;
  isSprite?: boolean;
  isPoints?: boolean;
  isLine?: boolean;
  material?: Mesh["material"] | Sprite["material"];
  geometry?: Mesh["geometry"];
};

function isTextureLike(value: unknown): value is Texture {
  return value instanceof Texture ||
    (typeof value === "object" && value !== null &&
      (value as { isTexture?: boolean }).isTexture === true);
}

function collectMaterialTextures(material: unknown, textures: Set<Texture>): void {
  if (!material || typeof material !== "object") return;
  const record = material as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (key === "map" || key === "matcap" || key.endsWith("Map")) {
      const candidate = record[key];
      if (isTextureLike(candidate)) textures.add(candidate);
    }
  }
  const uniforms = record.uniforms as Record<string, { value?: unknown } | undefined> | undefined;
  if (!uniforms || typeof uniforms !== "object") return;
  for (const uniform of Object.values(uniforms)) {
    const value = uniform?.value;
    if (isTextureLike(value)) {
      textures.add(value);
    } else if (Array.isArray(value)) {
      for (const entry of value) {
        if (isTextureLike(entry)) textures.add(entry);
      }
    }
  }
}

function collectRootTextures(root: Object3D): Set<Texture> {
  const textures = new Set<Texture>();
  root.traverse(object => {
    const drawable = object as WarmableDrawable;
    if (!drawable.isMesh && !drawable.isSprite && !drawable.isPoints && !drawable.isLine) return;
    if (!drawable.material) return;
    const materials = Array.isArray(drawable.material)
      ? drawable.material : [drawable.material];
    for (const material of materials) collectMaterialTextures(material, textures);
  });
  return textures;
}

/** Upload explicit extra textures to the GPU before racing. */
export function warmRendererTextures(renderer: WebGLRenderer,
  textures: Iterable<unknown>): void {
  const unique = new Set<Texture>();
  for (const texture of textures) {
    if (isTextureLike(texture)) unique.add(texture);
  }
  for (const texture of unique) renderer.initTexture(texture);
}

function buildPreviewDrawable(object: Object3D): Object3D | undefined {
  const candidate = object as WarmableDrawable;
  if (candidate.isSkinnedMesh) {
    const mesh = object as SkinnedMesh;
    if (!mesh.skeleton || !mesh.geometry?.attributes?.skinIndex ||
        !mesh.geometry?.attributes?.skinWeight) return undefined;
    const previewMesh = new SkinnedMesh(mesh.geometry, mesh.material);
    previewMesh.bind(mesh.skeleton, mesh.bindMatrix);
    return previewMesh;
  }
  if (candidate.isInstancedMesh) {
    const mesh = object as InstancedMesh;
    if (!mesh.geometry?.attributes?.position || !mesh.instanceMatrix ||
        mesh.count <= 0) return undefined;
    const previewMesh = new InstancedMesh(mesh.geometry, mesh.material, mesh.count);
    previewMesh.instanceMatrix = mesh.instanceMatrix;
    return previewMesh;
  }
  if (object.type === "Mesh" || candidate.isMesh) {
    const mesh = object as Mesh;
    if (!mesh.geometry?.attributes?.position) return undefined;
    return new Mesh(mesh.geometry, mesh.material);
  }
  if (candidate.isSprite) {
    return new Sprite((object as Sprite).material);
  }
  if (candidate.isPoints) {
    const points = object as Points;
    if (!points.geometry?.attributes?.position) return undefined;
    return new Points(points.geometry, points.material);
  }
  if (candidate.isLine) {
    const line = object as Line;
    if (!line.geometry?.attributes?.position) return undefined;
    return new Line(line.geometry, line.material);
  }
  return undefined;
}

function renderOnePixelPreview(renderer: WebGLRenderer, root: Object3D,
  camera: PerspectiveCamera, environment?: Scene): void {
  // A tiny render forces texture and material initialization without showing
  // the assembled scene. Restore the caller's renderer state even on failure.
  const preview = new Scene();
  preview.fog = environment?.fog ?? null;
  root.traverse(object => {
    const drawable = buildPreviewDrawable(object);
    if (!drawable) return;
    drawable.matrixAutoUpdate = false;
    drawable.matrix.copy(object.matrixWorld);
    drawable.frustumCulled = false;
    preview.add(drawable);
  });

  const target = renderer.getRenderTarget();
  const viewport = renderer.getViewport(new Vector4());
  const scissor = renderer.getScissor(new Vector4());
  const scissorEnabled = renderer.getScissorTest();
  const sortObjects = renderer.sortObjects;
  try {
    renderer.setRenderTarget(null);
    renderer.setViewport(0, 0, 1, 1);
    renderer.setScissor(0, 0, 1, 1);
    renderer.setScissorTest(true);
    renderer.sortObjects = false;
    renderer.render(preview, camera);
  } finally {
    renderer.sortObjects = sortObjects;
    renderer.setRenderTarget(target);
    renderer.setViewport(viewport);
    renderer.setScissor(scissor);
    renderer.setScissorTest(scissorEnabled);
    preview.clear();
  }
}

/** Compile scene shaders and upload every material texture before racing. */
export function warmRendererResources(renderer: WebGLRenderer, root: Object3D,
  environment?: Scene, renderOnePixel = false): void {
  const camera = new PerspectiveCamera();
  if (environment) renderer.compile(root, camera, environment);
  else renderer.compile(root, camera);

  for (const texture of collectRootTextures(root)) renderer.initTexture(texture);
  if (!renderOnePixel) return;
  renderOnePixelPreview(renderer, root, camera, environment);
}

/** Async shader warmup using compileAsync when supported, falling back to compile. */
export async function warmRendererResourcesAsync(renderer: WebGLRenderer, root: Object3D,
  environment?: Scene, renderOnePixel = false): Promise<void> {
  const camera = new PerspectiveCamera();
  const compileAsync = (renderer as WebGLRenderer & {
    compileAsync?: (scene: Object3D, camera: PerspectiveCamera,
      targetScene?: Scene) => Promise<Object3D>;
  }).compileAsync;
  if (typeof compileAsync === "function") {
    if (environment) await compileAsync.call(renderer, root, camera, environment);
    else await compileAsync.call(renderer, root, camera);
  } else {
    if (environment) renderer.compile(root, camera, environment);
    else renderer.compile(root, camera);
  }

  for (const texture of collectRootTextures(root)) renderer.initTexture(texture);
  if (!renderOnePixel) return;
  renderOnePixelPreview(renderer, root, camera, environment);
}

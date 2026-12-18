import {
  Box3, BufferGeometry, Color, DoubleSide, Float32BufferAttribute,
  Group, Line, LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial,
  PerspectiveCamera, Plane, Points, PointsMaterial, Raycaster, Scene,
  SRGBColorSpace, Vector2, Vector3, WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Tr } from '@game/generated/library.js';
import { ha, e4, yo, jm } from '@game/generated/formats.js';
import { ul } from '@game/generated/vehicle.js';
import { _L, kv } from '@game/generated/world.js';
import { installWorldOverrides } from '@game/world/install.ts';
import { disposeTrackWorld } from '@game/world/dispose.ts';
import { validateReference } from '../map-viewer/section-data.mjs';
import { buildSectionSurface } from '../map-viewer/section-surface.mjs';
import { analyzeRouteTopology, sectionGateLayout } from '../map-viewer/section-route.mjs';
import { createRuntimeReference } from '../map-viewer/section-runtime.mjs';
import { resolveViewerTrack } from '../map-viewer/section-catalog.mjs';
import { processSections } from '../map-viewer/section-work.mjs';
import { prepareViewerResources } from '../map-viewer/viewer-resources.mjs';
import { replayTrackBase, conventionalTrackAsset } from '../race-viewer/track-asset.mjs';

const TICK = 10000;
const METRIC_LABELS = {
  pred_value: '예상 V',
  pred_std: '분포 σ',
  normalized_return: '리턴 G',
  abs_error: '오차 |V-G|',
  speed_kmh: '속도 km/h',
};

function fmt(v, d = 2) {
  return (v === null || v === undefined || Number.isNaN(v)) ? '-' : Number(v).toFixed(d);
}

function rampRgb(t) {
  const c = Math.max(0, Math.min(1, t));
  const stops = [
    [59, 130, 246],
    [16, 185, 129],
    [245, 158, 11],
    [239, 68, 68],
  ];
  const scaled = c * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx], b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

function rampCss(t) {
  const [r, g, b] = rampRgb(t);
  return `rgb(${r},${g},${b})`;
}

function geometryFor(points) {
  const geom = new BufferGeometry();
  const flat = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    flat[i * 3] = p[0];
    flat[i * 3 + 1] = p[1];
    flat[i * 3 + 2] = p[2];
  }
  geom.setAttribute('position', new Float32BufferAttribute(flat, 3));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

export function startHeatmapViewer({ root = document } = {}) {
  const $ = id => root.querySelector(`#${id}`);
  const viewport = $('viewport');
  const popoverLayer = $('popoverLayer');

  let library = null;
  let viewerCatalog = null;
  let currentTrack = '';
  let currentTrace = null;
  let world = null;
  let scene = null;
  let overlay = null;
  let heatmapGroup = null;
  let trajectoryGroup = null;
  let renderer = null;
  let camera = null;
  let controls = null;
  let reference = null;
  let mapBounds = null;
  let renderNeeded = true;
  let frameHandle = null;

  // Section lookup & meshes
  const segmentMeshes = new Map();      // segmentId -> Mesh
  const segmentAnchors = new Map();     // segmentId -> Vector3 (3D centroid)
  const sectionToSegment = new Map();   // engine sectionId -> segmentId
  const segmentStats = new Map();       // segmentId -> aggregated trace stats
  const popoverNodes = new Map();       // segmentId -> { el, canvas }

  // UI toggles
  let heatmapAllOn = true;
  let popoversAllOn = true;
  let trajectoryOn = true;
  let sceneryOn = true;
  let selectedSegmentId = null;
  const hiddenPopovers = new Set();     // individually turned OFF when popoversAllOn = true
  const pinnedPopovers = new Set();     // individually turned ON when popoversAllOn = false

  function setLoading(show, title = '', detail = '', { spinning = true, showActions = false } = {}) {
    const el = $('loading');
    el.hidden = !show;
    if ($('loadSpinner')) $('loadSpinner').hidden = !spinning;
    if ($('loadActions')) $('loadActions').hidden = !showActions;
    if (title) $('loadTitle').textContent = title;
    if (detail) $('loadDetail').textContent = detail;
  }

  function updateToggleButton(btn, label, on) {
    btn.classList.toggle('is-on', on);
    btn.setAttribute('aria-pressed', String(on));
    btn.textContent = `${label}: ${on ? 'ON' : 'OFF'}`;
  }

  function clearPopovers() {
    for (const { el } of popoverNodes.values()) el.remove();
    popoverNodes.clear();
  }

  function disposeCurrentWorld() {
    clearPopovers();
    segmentMeshes.clear();
    segmentAnchors.clear();
    sectionToSegment.clear();
    if (overlay) {
      overlay.traverse(obj => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          for (const m of Array.isArray(obj.material) ? obj.material : [obj.material]) m.dispose();
        }
      });
    }
    if (world) {
      try { disposeTrackWorld(world); } catch { /* ignore */ }
      world = null;
    }
    scene = null;
    overlay = null;
    heatmapGroup = null;
    trajectoryGroup = null;
  }

  function ensureRenderer() {
    if (renderer) return;
    renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.outputColorSpace = SRGBColorSpace;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setClearColor(new Color('#0f1622'));
    renderer.info.autoReset = false;
    viewport.prepend(renderer.domElement);

    camera = new PerspectiveCamera(48, 1, 0.2, 12000);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.12;
    controls.maxPolarAngle = Math.PI * 0.97;
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.minDistance = 3;
    controls.maxDistance = 6000;
    controls.addEventListener('change', () => { renderNeeded = true; });

    // 1:1 cursor-locked right-drag pan (world point under pointer stays pinned to cursor)
    // and fixed-step wheel zoom (constant meters per notch regardless of camera distance),
    // matching kart-train/webclone/map-viewer/viewer.js.
    const ZOOM_STEP_METERS = 25;
    const panRaycaster = new Raycaster();
    const panPointer = new Vector2();
    const panHitPoint = new Vector3();
    const panDelta = new Vector3();
    let panState = null;

    function pointerToNdc(event, out) {
      const rect = renderer.domElement.getBoundingClientRect();
      out.set(
        ((event.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
        -((event.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1,
      );
      return out;
    }

    function flushControlsPose() {
      const pos = camera.position.clone(), tgt = controls.target.clone();
      controls.enableDamping = false;
      controls.update();
      camera.position.copy(pos);
      controls.target.copy(tgt);
      controls.update();
      controls.enableDamping = true;
      renderNeeded = true;
    }

    renderer.domElement.addEventListener('contextmenu', event => { event.preventDefault(); });

    renderer.domElement.addEventListener('pointerdown', event => {
      if (event.button !== 2 || !controls.enabled) return;
      camera.updateMatrixWorld();
      pointerToNdc(event, panPointer);
      panRaycaster.setFromCamera(panPointer, camera);
      let anchor = null;
      const roadHits = panRaycaster.intersectObjects([...segmentMeshes.values()], false);
      if (roadHits.length) {
        anchor = roadHits[0].point.clone();
      } else {
        const fallbackPlane = new Plane(new Vector3(0, 1, 0), -controls.target.y);
        const hit = new Vector3();
        if (panRaycaster.ray.intersectPlane(fallbackPlane, hit) && hit.distanceTo(camera.position) < 6000) {
          anchor = hit;
        }
      }
      const camForward = new Vector3();
      camera.getWorldDirection(camForward);
      let plane;
      if (anchor && Math.abs(camForward.y) >= 0.12) {
        plane = new Plane(new Vector3(0, 1, 0), -anchor.y);
      } else {
        const planeAnchor = anchor ?? controls.target.clone();
        plane = new Plane().setFromNormalAndCoplanarPoint(camForward.clone().negate(), planeAnchor);
        if (!anchor) {
          const hit = new Vector3();
          anchor = panRaycaster.ray.intersectPlane(plane, hit) ? hit : planeAnchor;
        }
      }
      const startCamera = camera.clone();
      startCamera.updateMatrixWorld();
      panState = {
        pointerId: event.pointerId,
        plane,
        anchor,
        startCamPos: camera.position.clone(),
        startTarget: controls.target.clone(),
        startCamera,
      };
      try { renderer.domElement.setPointerCapture(event.pointerId); } catch { /* ignore */ }
    });

    renderer.domElement.addEventListener('pointermove', event => {
      if (!panState || event.pointerId !== panState.pointerId) return;
      pointerToNdc(event, panPointer);
      panRaycaster.setFromCamera(panPointer, panState.startCamera);
      if (!panRaycaster.ray.intersectPlane(panState.plane, panHitPoint)) return;
      panDelta.copy(panState.anchor).sub(panHitPoint);
      if (panDelta.length() > 4000) panDelta.setLength(4000);
      camera.position.copy(panState.startCamPos).add(panDelta);
      controls.target.copy(panState.startTarget).add(panDelta);
      flushControlsPose();
    });

    const endPan = event => {
      if (!panState || event.pointerId !== panState.pointerId) return;
      try { renderer.domElement.releasePointerCapture(event.pointerId); } catch { /* ignore */ }
      panState = null;
    };
    renderer.domElement.addEventListener('pointerup', endPan);
    renderer.domElement.addEventListener('pointercancel', endPan);

    renderer.domElement.addEventListener('wheel', event => {
      if (!controls.enabled || !event.deltaY) return;
      event.preventDefault();
      const dir = Math.sign(event.deltaY);
      const offset = camera.position.clone().sub(controls.target);
      const currentDist = offset.length();
      if (currentDist < 1e-6) return;
      const minDist = controls.minDistance ?? 3;
      const maxDist = controls.maxDistance ?? 6000;
      const nextDist = Math.max(minDist, Math.min(maxDist, currentDist + dir * ZOOM_STEP_METERS));
      offset.multiplyScalar(nextDist / currentDist);
      camera.position.copy(controls.target).add(offset);
      flushControlsPose();
    }, { passive: false });

    const resize = () => {
      const w = Math.max(1, viewport.clientWidth);
      const h = Math.max(1, viewport.clientHeight);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderNeeded = true;
    };
    new ResizeObserver(resize).observe(viewport);
    resize();

    // Click on 3D road section to toggle its individual popover ON/OFF
    const raycaster = new Raycaster();
    const pointer = new Vector2();
    let downPos = null;
    renderer.domElement.addEventListener('pointerdown', e => {
      if (e.button === 0) downPos = { x: e.clientX, y: e.clientY };
    });
    renderer.domElement.addEventListener('pointerup', e => {
      if (e.button !== 0 || !downPos || !heatmapGroup) return;
      const moved = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
      downPos = null;
      if (moved > 6) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.set(
        ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
        -((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1,
      );
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects([...segmentMeshes.values()], false);
      if (!hits.length) return;
      const segId = hits[0].object.userData.segmentId;
      if (!segId || !segmentStats.has(segId)) return;
      selectedSegmentId = segId;
      if (popoversAllOn) {
        if (hiddenPopovers.has(segId)) hiddenPopovers.delete(segId);
        else hiddenPopovers.add(segId);
      } else {
        if (pinnedPopovers.has(segId)) pinnedPopovers.delete(segId);
        else pinnedPopovers.add(segId);
      }
      syncPopoverVisibility();
      renderNeeded = true;
    });

    const loop = () => {
      frameHandle = requestAnimationFrame(loop);
      controls.update();
      if (!world || !scene || !overlay) return;
      if (renderNeeded) {
        renderNeeded = false;
        const w = Math.max(1, viewport.clientWidth);
        const h = Math.max(1, viewport.clientHeight);
        // Disable occlusion culling (null camera) so road surfaces stay solid from every viewing angle.
        world.renderScene?.update?.(TICK, null, w, h);
        renderer.autoClear = false;
        renderer.clear(true, true, true);
        renderer.setTransparentSort(jm);
        if (sceneryOn) {
          if (world.skydome) { e4(world.skydome, camera); yo(renderer, () => renderer.render(world.skydome, camera)); }
          e4(scene, camera, false);
          yo(renderer, () => renderer.render(scene, camera));
        }
        renderer.setTransparentSort(null);
        renderer.render(overlay, camera);
        renderer.autoClear = true;
      }
      updatePopoverPositions();
    };
    frameHandle = requestAnimationFrame(loop);
  }

  function frameOverview() {
    if (!mapBounds || !camera || !controls) return;
    const center = new Vector3();
    const size = new Vector3();
    mapBounds.getCenter(center);
    mapBounds.getSize(size);
    const radius = Math.max(size.length() * 0.55, 60);
    const offset = new Vector3(radius * 0.45, radius * 0.85, radius * 0.55);
    const distance = offset.length();
    controls.enableDamping = false;
    controls.minDistance = 3;
    controls.maxDistance = Math.max(6000, distance * 3);
    controls.target.copy(center);
    camera.position.copy(center).add(offset);
    camera.lookAt(center);
    controls.update();
    controls.enableDamping = true;
    renderNeeded = true;
  }

  async function ensureResources() {
    if (library && viewerCatalog) return;
    setLoading(true, '3D 게임 리소스 준비 중', '트랙 공용 리소스 및 카탈로그를 불러오고 있습니다…');
    const res = await prepareViewerResources(msg => setLoading(true, '3D 게임 리소스 준비 중', String(msg || '')));
    library = res.library;
    viewerCatalog = res.catalog;
    if (!library || !viewerCatalog) throw new Error('리소스 또는 카탈로그를 초기화하지 못했습니다.');
  }

  function resolveTrackChoice(rawTrackId) {
    const baseId = replayTrackBase(rawTrackId);
    try {
      return resolveViewerTrack(viewerCatalog, baseId);
    } catch {
      // Fall through to conventional path and tw_-stripped fallback.
    }
    const normPath = p => String(p ?? '').replaceAll('\\', '/').toLowerCase();
    const fallback = conventionalTrackAsset(baseId);
    const targetPath = normPath(fallback.path);
    const byPath = viewerCatalog.tracks.find(t => normPath(t.path) === targetPath);
    if (byPath) return { ...byPath, id: byPath.id || baseId };

    if (library?.get?.(fallback.path)) {
      return { id: baseId, path: fallback.path, title: baseId, name: baseId, reverse: fallback.reverse };
    }

    const strippedTw = /^tw_/i.test(baseId) ? baseId.replace(/^tw_(?:facelift_)?/i, '') : '';
    if (strippedTw) {
      const byStripped = viewerCatalog.tracks.find(t => t.id.toLowerCase() === strippedTw.toLowerCase());
      if (byStripped) return { ...byStripped, displayId: baseId };
      const strippedAsset = conventionalTrackAsset(strippedTw);
      if (library?.get?.(strippedAsset.path)) {
        return { id: strippedTw, displayId: baseId, path: strippedAsset.path, title: baseId, name: baseId, reverse: strippedAsset.reverse };
      }
    }

    throw new Error(`CATALOG_TRACK_NOT_FOUND: 리소스 목록에서 선택 가능한 맵 ${rawTrackId}을(를) 찾을 수 없습니다. (확인 경로: ${fallback.path})`);
  }

  async function loadTrack3D(trackId) {
    await ensureResources();
    const choice = resolveTrackChoice(trackId);
    if (currentTrack === choice.id && world) return;
    disposeCurrentWorld();
    ensureRenderer();
    installWorldOverrides(_L);
    currentTrack = choice.id;
    $('trackTitle').textContent = `${choice.name || choice.displayId || choice.id} (${choice.displayId || choice.id})`;

    setLoading(true, `${choice.id} 3D 맵 로드 중`, '원본 3D 트랙 모델과 구간 노면 메쉬를 구성하고 있습니다…');
    const secResp = await fetch(`/maps/api/sections?track=${encodeURIComponent(choice.id)}`);
    if (!secResp.ok) throw new Error(`구간 데이터 로드 실패: HTTP ${secResp.status}`);
    reference = await secResp.json();

    const source = {
      importer: new Tr(),
      toonStageBinding: new ha(),
      getLibrary: () => library,
      generationValue: () => 1,
      isGenerationCurrent: () => true,
      requireAsset: p => {
        const file = library.get(p);
        if (!file) throw new Error(`리소스 누락: ${p}`);
        return file;
      },
    };
    const map = await new ul(source).loadAssetMap(choice.path, choice.id);
    if (reference.source === 'runtime') {
      const digest = await crypto.subtle.digest('SHA-256', await source.requireAsset(map.path).bytes());
      reference = createRuntimeReference(map.data, {
        modelPath: map.path,
        sha256: [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, '0')).join(''),
      });
    }
    const triangles = validateReference(reference, map.data);
    const routeTopology = analyzeRouteTopology(map.data.sections, map.data.firstSection);

    world = new _L(map.data, map.scene, map.renderScene, map.skydome);
    scene = new Scene();
    scene.add(world.group);
    kv(scene, { fog: world.fog, cameraFar: 12000 });

    overlay = new Scene();
    heatmapGroup = new Group();
    trajectoryGroup = new Group();
    overlay.add(heatmapGroup);
    overlay.add(trajectoryGroup);

    mapBounds = new Box3();
    await processSections(reference.segments, segment => {
      for (const sid of segment.sectionIds) sectionToSegment.set(Number(sid), segment.id);
      const reachable = routeTopology.reachable.has(segment.sectionIds[0]);
      const context = { afterFinal: routeTopology.afterFinal.has(segment.sectionIds[0]) };
      let surface = { points: [] };
      if (reachable) {
        try { surface = buildSectionSurface(segment, triangles, map.data.sections[segment.sectionIds[0]], context); }
        catch { surface = { points: [] }; }
      }
      if (!surface.points.length || surface.points.length > 100000) return;
      const geom = geometryFor(surface.points);
      const mat = new MeshBasicMaterial({
        color: '#64748b',
        side: DoubleSide,
        transparent: true,
        opacity: 0.14,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -4,
        polygonOffsetUnits: -4,
      });
      const mesh = new Mesh(geom, mat);
      mesh.userData.segmentId = segment.id;
      mesh.renderOrder = 3;
      segmentMeshes.set(segment.id, mesh);
      heatmapGroup.add(mesh);

      if (geom.boundingBox) {
        mapBounds.union(geom.boundingBox);
        const c = new Vector3();
        geom.boundingBox.getCenter(c);
        c.y = geom.boundingBox.max.y + 1.2;
        segmentAnchors.set(segment.id, c);
      }
    }, {
      maxBatch: 8,
      onProgress: (done, total) => setLoading(true, `${choice.id} 노면 히트맵 메쉬 생성 중`, `${done} / ${total} 구간`),
    });

    world.resetRender(TICK, null, viewport.clientWidth, viewport.clientHeight);
    world.skydomeScene?.update(TICK, camera, viewport.clientWidth, viewport.clientHeight);
    frameOverview();
    setLoading(false);
  }

  function aggregateTraceBySegment(trace) {
    segmentStats.clear();
    const steps = trace?.steps || [];
    const buckets = new Map();
    const findNearestSeg = (x, y) => {
      let bestId = null, bestD = Infinity;
      for (const [segId, anchor] of segmentAnchors) {
        const dx = anchor.x - x, dz = anchor.z - y;
        const d = dx * dx + dz * dz;
        if (d < bestD) { bestD = d; bestId = segId; }
      }
      return bestId;
    };

    for (const s of steps) {
      let segId = (s.section !== undefined && s.section >= 0) ? sectionToSegment.get(Number(s.section)) : null;
      if (!segId && s.x !== null && s.y !== null) segId = findNearestSeg(s.x, s.y);
      if (!segId) continue;
      if (!buckets.has(segId)) buckets.set(segId, []);
      buckets.get(segId).push(s);
    }

    for (const [segId, arr] of buckets) {
      const n = arr.length;
      let sumV = 0, sumG = 0, sumStd = 0, maxStd = 0, sumErr = 0, sumSpd = 0, walls = 0;
      let probSum = null;
      for (const s of arr) {
        const v = Number(s.pred_value || 0);
        const g = Number(s.normalized_return || 0);
        const sd = Number(s.pred_std || 0);
        sumV += v;
        sumG += g;
        sumStd += sd;
        if (sd > maxStd) maxStd = sd;
        sumErr += Math.abs(v - g);
        sumSpd += Number(s.speed_kmh || 0);
        walls += s.wall ? 1 : 0;
        if (Array.isArray(s.probs) && s.probs.length) {
          if (!probSum) probSum = new Array(s.probs.length).fill(0);
          for (let i = 0; i < s.probs.length; i++) probSum[i] += Number(s.probs[i] || 0);
        }
      }
      segmentStats.set(segId, {
        segId,
        count: n,
        pred_value: sumV / n,
        normalized_return: sumG / n,
        pred_std: sumStd / n,
        max_std: maxStd,
        abs_error: sumErr / n,
        speed_kmh: sumSpd / n,
        walls,
        probs: probSum ? probSum.map(p => p / n) : null,
      });
    }
  }

  function rebuildTrajectory3D(trace) {
    if (!trajectoryGroup) return;
    while (trajectoryGroup.children.length) {
      const child = trajectoryGroup.children.pop();
      child.geometry?.dispose?.();
      child.material?.dispose?.();
    }
    const rawSteps = (trace?.steps || []).filter(s => s.x !== null && s.y !== null && s.z !== null);
    if (!rawSteps.length) {
      trajectoryGroup.visible = trajectoryOn;
      return;
    }

    // Kart 3D hitbox half-extents (fallback to standard kart body dimensions if absent)
    const hb = trace?.meta?.hitbox || {};
    const halfW = Math.max(0.2, Number(hb.halfW) || 0.95);
    const halfH = Math.max(0.2, Number(hb.halfH) || 0.5);
    const halfL = Math.max(0.3, Number(hb.halfL) || 1.55);
    const lift = 0.05;
    const hTop = halfH * 2 + lift;

    // 4 continuous longitudinal hitbox corner rails (BL, BR, TR, TL)
    const railBL = [], railBR = [], railTR = [], railTL = [];
    // Batched 12-edge (6-face) 3D hitbox wireframes for sampled ticks & wall contacts
    const boxEdges = [];
    const wallBoxEdges = [];
    const worldUp = new Vector3(0, 1, 0);
    const pos = new Vector3();
    const rVec = new Vector3(), uVec = new Vector3(), fVec = new Vector3();
    const prevPos = new Vector3(), nextPos = new Vector3();

    const sampleStride = Math.max(1, Math.round(rawSteps.length / 110));

    const pushBox12Edges = (dst, p, r, u, f) => {
      // 8 corners of tilted 3D kart hitbox (Front/Rear x Bottom/Top x Left/Right)
      const corner = (sr, su, sf) => [
        p.x + r.x * (sr * halfW) + u.x * su + f.x * (sf * halfL),
        p.y + r.y * (sr * halfW) + u.y * su + f.y * (sf * halfL),
        p.z + r.z * (sr * halfW) + u.z * su + f.z * (sf * halfL),
      ];
      const fbl = corner(-1, lift, 1), fbr = corner(1, lift, 1);
      const rbr = corner(1, lift, -1), rbl = corner(-1, lift, -1);
      const ftl = corner(-1, hTop, 1), ftr = corner(1, hTop, 1);
      const rtr = corner(1, hTop, -1), rtl = corner(-1, hTop, -1);
      // Bottom face (4 edges), Top face (4 edges), Vertical side edges (4 edges) = 12 edges of 6 faces
      dst.push(
        fbl, fbr, fbr, rbr, rbr, rbl, rbl, fbl,
        ftl, ftr, ftr, rtr, rtr, rtl, rtl, ftl,
        fbl, ftl, fbr, ftr, rbr, rtr, rbl, rtl,
      );
    };

    for (let i = 0; i < rawSteps.length; i++) {
      const s = rawSteps[i];
      pos.set(s.x, s.z, s.y);

      if (Array.isArray(s.r) && Array.isArray(s.u) && Array.isArray(s.f)) {
        rVec.set(s.r[0], s.r[1], s.r[2]).normalize();
        uVec.set(s.u[0], s.u[1], s.u[2]).normalize();
        fVec.set(s.f[0], s.f[1], s.f[2]).normalize();
      } else {
        // Fallback orthonormal tangent frame for legacy traces without stored body basis
        const i0 = Math.max(0, i - 1), i1 = Math.min(rawSteps.length - 1, i + 1);
        prevPos.set(rawSteps[i0].x, rawSteps[i0].z, rawSteps[i0].y);
        nextPos.set(rawSteps[i1].x, rawSteps[i1].z, rawSteps[i1].y);
        fVec.subVectors(nextPos, prevPos);
        if (fVec.lengthSq() < 1e-6) fVec.set(0, 0, 1);
        else fVec.normalize();
        rVec.crossVectors(worldUp, fVec);
        if (rVec.lengthSq() < 1e-6) rVec.set(1, 0, 0);
        else rVec.normalize();
        uVec.crossVectors(fVec, rVec).normalize();
      }

      railBL.push([pos.x - rVec.x * halfW + uVec.x * lift, pos.y - rVec.y * halfW + uVec.y * lift, pos.z - rVec.z * halfW + uVec.z * lift]);
      railBR.push([pos.x + rVec.x * halfW + uVec.x * lift, pos.y + rVec.y * halfW + uVec.y * lift, pos.z + rVec.z * halfW + uVec.z * lift]);
      railTR.push([pos.x + rVec.x * halfW + uVec.x * hTop, pos.y + rVec.y * halfW + uVec.y * hTop, pos.z + rVec.z * halfW + uVec.z * hTop]);
      railTL.push([pos.x - rVec.x * halfW + uVec.x * hTop, pos.y - rVec.y * halfW + uVec.y * hTop, pos.z - rVec.z * halfW + uVec.z * hTop]);

      if (s.wall) {
        pushBox12Edges(wallBoxEdges, pos, rVec, uVec, fVec);
      } else if (i === 0 || i === rawSteps.length - 1 || i % sampleStride === 0) {
        pushBox12Edges(boxEdges, pos, rVec, uVec, fVec);
      }
    }

    if (railBL.length >= 2) {
      const botMat = new LineBasicMaterial({ color: '#7dd3fc', transparent: true, opacity: 0.65 });
      const topMat = new LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.88 });
      for (const [pts, mat] of [[railBL, botMat], [railBR, botMat.clone()], [railTL, topMat], [railTR, topMat.clone()]]) {
        const line = new Line(geometryFor(pts), mat);
        line.renderOrder = 6;
        trajectoryGroup.add(line);
      }
    }
    if (boxEdges.length >= 2) {
      const wire = new LineSegments(geometryFor(boxEdges), new LineBasicMaterial({ color: '#bae6fd', transparent: true, opacity: 0.42 }));
      wire.renderOrder = 6;
      trajectoryGroup.add(wire);
    }
    if (wallBoxEdges.length >= 2) {
      const wallWire = new LineSegments(geometryFor(wallBoxEdges), new LineBasicMaterial({ color: '#f87171', transparent: true, opacity: 0.92 }));
      wallWire.renderOrder = 7;
      trajectoryGroup.add(wallWire);
    }
    trajectoryGroup.visible = trajectoryOn;
  }

  function drawMiniHistogram(canvas, stats) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const probs = stats.probs;
    const meta = currentTrace?.meta || {};
    if (!probs || !probs.length) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px sans-serif';
      ctx.fillText('MSE 단일 스칼라 (분포 없음)', 8, H / 2 + 3);
      return;
    }
    const maxP = Math.max(...probs, 0.04);
    const padX = 5, padT = 4, padB = 14;
    const plotW = W - padX * 2, plotH = H - padT - padB;
    const bw = plotW / probs.length;
    for (let i = 0; i < probs.length; i++) {
      const bh = (probs[i] / maxP) * plotH;
      ctx.fillStyle = '#4d9cff';
      ctx.fillRect(padX + i * bw, padT + plotH - bh, Math.max(1, bw - 1), bh);
    }
    const vmin = meta.critic_vmin ?? -10;
    const vmax = meta.critic_vmax ?? 10;
    const vmid = (vmin + vmax) * 0.5;
    const xOf = v => padX + Math.max(0, Math.min(1, (v - vmin) / Math.max(vmax - vmin, 1e-6))) * plotW;

    // Baseline
    ctx.beginPath(); ctx.moveTo(padX, padT + plotH); ctx.lineTo(W - padX, padT + plotH);
    ctx.strokeStyle = 'rgba(148,163,184,0.35)'; ctx.lineWidth = 1; ctx.stroke();

    // Mean G (green)
    const gx = xOf(stats.normalized_return);
    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH);
    ctx.strokeStyle = '#34d399'; ctx.lineWidth = 1.5; ctx.stroke();

    // Mean V (white dashed)
    const vx = xOf(stats.pred_value);
    ctx.beginPath(); ctx.setLineDash([3, 2]); ctx.moveTo(vx, padT); ctx.lineTo(vx, padT + plotH);
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.3; ctx.stroke();
    ctx.setLineDash([]);

    // vmin / mid / vmax axis labels
    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px sans-serif';
    ctx.textBaseline = 'bottom';
    ctx.textAlign = 'left';
    ctx.fillText(`vmin ${fmt(vmin, 1)}`, padX, H - 1);
    ctx.textAlign = 'center';
    ctx.fillText(fmt(vmid, 1), W * 0.5, H - 1);
    ctx.textAlign = 'right';
    ctx.fillText(`vmax ${fmt(vmax, 1)}`, W - padX, H - 1);
  }

  function applyHeatmapMetric() {
    if (!heatmapGroup) return;
    const metric = $('metricSelect').value;
    let minV = Infinity, maxV = -Infinity;
    for (const st of segmentStats.values()) {
      const v = Number(st[metric] ?? 0);
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    if (!Number.isFinite(minV)) { minV = 0; maxV = 1; }
    $('cbMin').textContent = fmt(minV, 2);
    $('cbMax').textContent = fmt(maxV, 2);
    const denom = Math.max(maxV - minV, 1e-6);

    for (const [segId, mesh] of segmentMeshes) {
      const st = segmentStats.get(segId);
      if (st) {
        const t = (Number(st[metric] ?? 0) - minV) / denom;
        const [r, g, b] = rampRgb(t);
        mesh.material.color.setRGB(r / 255, g / 255, b / 255);
        mesh.material.opacity = 0.72;
        st._colorCss = rampCss(t);
      } else {
        mesh.material.color.set('#475569');
        mesh.material.opacity = 0.10;
      }
      mesh.material.needsUpdate = true;
    }
    heatmapGroup.visible = heatmapAllOn;
    rebuildPopoverNodes(metric);
    renderNeeded = true;
  }

  function rebuildPopoverNodes(metric) {
    clearPopovers();
    for (const [segId, st] of segmentStats) {
      const el = document.createElement('div');
      el.className = 'hm-popover';
      el.dataset.segmentId = segId;
      el.innerHTML = `
        <div class="hm-pop-head">
          <span class="hm-pop-title"><span class="hm-pop-swatch" style="background:${st._colorCss || '#3b82f6'}"></span>${segId}</span>
          <button type="button" class="hm-pop-close" title="이 구간 팝오버 끄기 (개별 OFF)">OFF ×</button>
        </div>
        <div class="hm-pop-grid">
          <div class="hm-pop-cell"><span class="k">예상 V</span><span class="v">${fmt(st.pred_value, 2)}</span></div>
          <div class="hm-pop-cell"><span class="k">리턴 G</span><span class="v">${fmt(st.normalized_return, 2)}</span></div>
          <div class="hm-pop-cell"><span class="k">분포 σ</span><span class="v">${fmt(st.pred_std, 2)}</span></div>
          <div class="hm-pop-cell"><span class="k">오차</span><span class="v">${fmt(st.abs_error, 2)}</span></div>
          <div class="hm-pop-cell"><span class="k">속도</span><span class="v">${fmt(st.speed_kmh, 0)}</span></div>
          <div class="hm-pop-cell"><span class="k">벽 충돌</span><span class="v">${st.walls}</span></div>
        </div>
        <canvas class="hm-pop-hist" width="204" height="58"></canvas>
        <div class="hm-pop-foot"><span>${METRIC_LABELS[metric] || metric}: ${fmt(st[metric], 2)}</span><span>${st.count} ticks</span></div>
      `;
      el.querySelector('.hm-pop-close').addEventListener('click', e => {
        e.stopPropagation();
        if (popoversAllOn) hiddenPopovers.add(segId);
        else pinnedPopovers.delete(segId);
        syncPopoverVisibility();
      });
      el.addEventListener('click', () => {
        selectedSegmentId = segId;
        syncPopoverVisibility();
      });
      const histCanvas = el.querySelector('.hm-pop-hist');
      drawMiniHistogram(histCanvas, st);
      popoverLayer.appendChild(el);
      popoverNodes.set(segId, { el, canvas: histCanvas });
    }
    syncPopoverVisibility();
  }

  function isPopoverVisible(segId) {
    return popoversAllOn ? !hiddenPopovers.has(segId) : pinnedPopovers.has(segId);
  }

  function syncPopoverVisibility() {
    let visibleCount = 0;
    for (const [segId, { el }] of popoverNodes) {
      const show = isPopoverVisible(segId);
      el.hidden = !show;
      el.classList.toggle('is-selected', segId === selectedSegmentId);
      if (show) visibleCount++;
    }
    if (currentTrace?.steps?.length && segmentStats.size === 0) {
      $('hudStatus').textContent = '좌표/구간 데이터 없음 (구버전 트레이스 · 모델 재평가 필요)';
    } else {
      $('hudStatus').textContent = `구간 ${segmentStats.size}개 · 표시 팝오버 ${visibleCount}개`;
    }
  }

  const tmpProj = new Vector3();
  function updatePopoverPositions() {
    if (!camera || !popoverNodes.size) return;
    const w = viewport.clientWidth, h = viewport.clientHeight;
    for (const [segId, { el }] of popoverNodes) {
      if (el.hidden) continue;
      const anchor = segmentAnchors.get(segId);
      if (!anchor) { el.style.display = 'none'; continue; }
      tmpProj.copy(anchor).project(camera);
      if (tmpProj.z > 1 || tmpProj.z < -1) {
        el.style.display = 'none';
        continue;
      }
      const x = (tmpProj.x * 0.5 + 0.5) * w;
      const y = (-tmpProj.y * 0.5 + 0.5) * h;
      if (x < -120 || x > w + 120 || y < -80 || y > h + 80) {
        el.style.display = 'none';
        continue;
      }
      el.style.display = '';
      el.style.left = `${x.toFixed(1)}px`;
      el.style.top = `${y.toFixed(1)}px`;
    }
  }

  async function applyTrace(trace) {
    currentTrace = trace;
    hiddenPopovers.clear();
    pinnedPopovers.clear();
    selectedSegmentId = null;
    const meta = trace.meta || {};
    const trackId = meta.track || meta.track_id;
    const loss = (meta.critic_loss || 'mse').toUpperCase();
    const rangeTxt = (meta.critic_vmin !== null && meta.critic_vmin !== undefined)
      ? ` [${fmt(meta.critic_vmin, 1)}..${fmt(meta.critic_vmax, 1)}]` : '';
    $('traceSummary').textContent = `${meta.arch || 'model'} · ${loss}${rangeTxt} · ${fmt(meta.seconds, 2)}s · ${trace.steps?.length || 0} ticks`;
    if (trackId) {
      await loadTrack3D(trackId);
    }
    aggregateTraceBySegment(trace);
    rebuildTrajectory3D(trace);
    applyHeatmapMetric();
    setLoading(false);
  }

  async function loadTraceFromUrl(url) {
    setLoading(true, '트레이스 불러오는 중', url);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`트레이스 로드 실패: HTTP ${resp.status}`);
    const data = await resp.json();
    await applyTrace(data);
  }

  async function refreshTraceList(autoLoadFirst = false) {
    const sel = $('traceSelect');
    try {
      const resp = await fetch('/api/critic-traces');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload = await resp.json();
      const items = payload.traces || [];
      const jobItems = payload.jobs || [];
      const jobSel = $('jobEvalSelect');
      if (jobSel) {
        const prevJob = jobSel.value;
        jobSel.innerHTML = '';
        if (!jobItems.length) {
          jobSel.innerHTML = '<option value="">평가 가능한 모델(.pt) 없음</option>';
          $('btnEvalJob').disabled = true;
        } else {
          for (const j of jobItems) {
            const opt = document.createElement('option');
            opt.value = `${j.name}|${j.which}`;
            opt.textContent = j.label;
            jobSel.appendChild(opt);
          }
          if (prevJob && jobItems.some(j => `${j.name}|${j.which}` === prevJob)) jobSel.value = prevJob;
          $('btnEvalJob').disabled = false;
        }
      }
      sel.innerHTML = '';
      const queryTrace = new URLSearchParams(location.search).get('trace');
      if (!items.length && !queryTrace) {
        sel.innerHTML = '<option value="">저장된 트레이스 없음 (하단에서 기존 모델 즉시 평가 가능)</option>';
        setLoading(true, '저장된 크리틱 트레이스가 없습니다', '하단 [기존 모델 → 즉시 평가 → 열기]로 체크포인트(.pt)를 바로 평가하거나, [JSON 파일 열기]로 직접 불러올 수 있습니다.', { spinning: false, showActions: true });
        return;
      }
      for (const item of items) {
        const opt = document.createElement('option');
        opt.value = item.url;
        opt.textContent = item.label;
        sel.appendChild(opt);
      }
      let target = null;
      if (autoLoadFirst) {
        const queryTrace = new URLSearchParams(location.search).get('trace');
        target = queryTrace && items.some(i => i.url === queryTrace) ? queryTrace : items[0].url;
        sel.value = target;
      }
      if (target) {
        try {
          await loadTraceFromUrl(target);
        } catch (err) {
          setLoading(true, '3D 맵/트레이스 로드 실패', String(err.message || err), { spinning: false, showActions: true });
        }
      }
    } catch (err) {
      sel.innerHTML = '<option value="">트레이스 목록 로드 실패</option>';
      setLoading(true, '트레이스 목록 확인 실패', String(err.message || err), { spinning: false, showActions: true });
    }
  }

  // Wire HUD controls
  $('traceSelect').addEventListener('change', e => {
    if (e.target.value) void loadTraceFromUrl(e.target.value).catch(err => setLoading(true, '로드 오류', String(err.message || err)));
  });
  $('btnRefreshTraces').addEventListener('click', () => void refreshTraceList(false));
  $('btnEmptyRefresh')?.addEventListener('click', () => void refreshTraceList(true));
  $('btnOpenFile').addEventListener('click', () => $('traceFileInput').click());
  $('btnEmptyOpenFile')?.addEventListener('click', () => $('traceFileInput').click());
  $('btnEvalJob')?.addEventListener('click', async () => {
    const val = $('jobEvalSelect')?.value || '';
    if (!val) return;
    const sep = val.lastIndexOf('|');
    const job = sep >= 0 ? val.slice(0, sep) : val;
    const which = sep >= 0 ? val.slice(sep + 1) : 'best';
    const btn = $('btnEvalJob');
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = '평가 중…';
    setLoading(true, `${job} (${which}.pt) 평가 중`, '공식 타임어택 1회 주행 후 크리틱 트레이스(JSON)를 생성하고 있습니다… (수 초~수십 초 소요)', { spinning: true, showActions: false });
    try {
      const resp = await fetch('/api/critic-trace-eval', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job, which }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok || !data.trace?.url) throw new Error(data.error || `HTTP ${resp.status}`);
      await refreshTraceList(false);
      $('traceSelect').value = data.trace.url;
      await loadTraceFromUrl(data.trace.url);
    } catch (err) {
      setLoading(true, '크리틱 트레이스 평가 실패', String(err.message || err), { spinning: false, showActions: true });
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  });
  $('traceFileInput').addEventListener('change', async e => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      await applyTrace(data);
    } catch (err) {
      setLoading(true, 'JSON 파싱 실패', String(err.message || err));
    } finally {
      e.target.value = '';
    }
  });
  $('metricSelect').addEventListener('change', () => applyHeatmapMetric());

  $('btnHeatmapAll').addEventListener('click', () => {
    heatmapAllOn = !heatmapAllOn;
    updateToggleButton($('btnHeatmapAll'), '히트맵 전체', heatmapAllOn);
    if (heatmapGroup) heatmapGroup.visible = heatmapAllOn;
    renderNeeded = true;
  });

  $('btnPopoversAll').addEventListener('click', () => {
    popoversAllOn = !popoversAllOn;
    hiddenPopovers.clear();
    pinnedPopovers.clear();
    updateToggleButton($('btnPopoversAll'), '팝오버 전체', popoversAllOn);
    syncPopoverVisibility();
  });

  $('btnTrajectory').addEventListener('click', () => {
    trajectoryOn = !trajectoryOn;
    updateToggleButton($('btnTrajectory'), '주행 궤적', trajectoryOn);
    if (trajectoryGroup) trajectoryGroup.visible = trajectoryOn;
    renderNeeded = true;
  });

  $('btnScenery').addEventListener('click', () => {
    sceneryOn = !sceneryOn;
    updateToggleButton($('btnScenery'), '게임 배경', sceneryOn);
    renderNeeded = true;
  });

  $('btnOverview').addEventListener('click', () => frameOverview());

  void refreshTraceList(true);
}

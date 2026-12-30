import {
  Box3, BoxGeometry, BufferAttribute, BufferGeometry, Color, DoubleSide, Float32BufferAttribute,
  Frustum, Group, Line, LineBasicMaterial, Matrix4, Mesh, MeshBasicMaterial,
  NearestFilter, PerspectiveCamera, Plane, Points, PointsMaterial,
  Quaternion, Raycaster, Scene, ShaderMaterial, Sphere, SRGBColorSpace,
  Vector2, Vector3, WebGLRenderer, WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Tr } from '@game/generated/library.js';
import { ha, e4, yo, jm } from '@game/generated/formats.js';
import { ul } from '@game/generated/vehicle.js';
import { _L, kv, Vg } from '@game/generated/world.js';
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
import { raceKartIdentity } from '../race-viewer/native-kart.js';
import { updateVisibleWorldMatrices } from '@game/resources/visible-world-matrices.ts';

const TICK = 10000;
const MAX_KART_GHOSTS = 5000;
const OCC_W = 160;
const OCC_H = 90;
const OCC_MAX_DIST = 240000;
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
    [29, 78, 216],
    [6, 182, 212],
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
  let kartGhostScene = null;
  let kartGhostGroup = null;
  let currentMapEnv = null;
  let currentSource = null;
  let kartTemplateCache = new Map();    // kartId -> { isNative, hostScene?, view?, asset?, root? }
  let activeNativeKart = null;
  let kartGhostSamples = [];
  let kartGhostCount = 0;
  let kartRenderedCount = 0;
  let lastHudKartCount = -1;
  let kartGhostCapped = false;
  let heatmapRibbonMesh = null;
  let occRenderTarget = null;
  let occDepthMaterial = null;
  let occPixels = null;
  const ghostFrustum = new Frustum();
  const ghostViewProj = new Matrix4();
  const ghostSphere = new Sphere(new Vector3(), 4.5);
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
  const segmentSamplePoints = new Map(); // segmentId -> Vector3[] (visibility test points)
  const sectionToSegment = new Map();   // engine sectionId -> segmentId
  const segmentStats = new Map();       // segmentId -> aggregated trace stats
  const popoverNodes = new Map();       // segmentId -> { el, canvas, swatch, metricLabel, histDrawn }
  const segmentOcclusionCache = new Map(); // segmentId -> boolean (true if occluded)
  let lastOcclusionCamKey = '';
  let lastOcclusionCheckMs = 0;
  let occlusionSettleTimer = null;
  let popoverDirty = true;
  let lastPopoverStateKey = '';
  let popoverTraceRef = null;
  let heatmapRibbonSteps = null;
  let heatmapRibbonTrace = null;
  const TRACE_CACHE_MAX = 6;
  const traceCache = new Map();
  let traceLoadToken = 0;
  let traceLoadAbort = null;
  let currentTraceUrl = '';
  let hm2dBaseCanvas = null;
  let hm2dBaseKey = '';
  let hm2dBaseVersion = 0;

  // UI toggles
  let viewMode = '3d'; // '3d' | '2d'
  let hm2dScale = 1;
  let hm2dOffsetX = 0;
  let hm2dOffsetY = 0;
  let hm2dDrag = null;
  let hm2dHoverIdx = -1;
  let hm2dCache = { metric: 'pred_value', minV: 0, maxV: 1, denom: 1, steps: [] };
  let heatmapAllOn = true;
  let popoversAllOn = true;
  let popoverOcclusionOn = (() => {
    try {
      return localStorage.getItem('hm_popover_occlusion_gpu') === '1';
    } catch { return false; }
  })();
  let popoverUserScale = (() => {
    try {
      const saved = Number(localStorage.getItem('hm_popover_scale'));
      return Number.isFinite(saved) ? Math.max(0.3, Math.min(2.5, saved)) : 1.0;
    } catch { return 1.0; }
  })();
  let trajectoryOn = true;
  let kartGhostsOn = true;
  let kartIntervalMs = 1000;
  let sceneryOn = true;
  let selectedSegmentId = null;
  let hoveredSegmentId = null;
  let hoverLeaveTimer = null;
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
    if (hoverLeaveTimer) { clearTimeout(hoverLeaveTimer); hoverLeaveTimer = null; }
    hoveredSegmentId = null;
    for (const { el } of popoverNodes.values()) el.remove();
    popoverNodes.clear();
    popoverTraceRef = null;
    popoverDirty = true;
    lastPopoverStateKey = '';
  }

  function disposeCurrentWorld() {
    clearPopovers();
    segmentMeshes.clear();
    segmentAnchors.clear();
    segmentSamplePoints.clear();
    sectionToSegment.clear();
    segmentOcclusionCache.clear();
    lastOcclusionCamKey = '';
    if (occlusionSettleTimer) { clearTimeout(occlusionSettleTimer); occlusionSettleTimer = null; }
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
    if (kartGhostGroup) {
      kartGhostGroup.clear();
    }
    heatmapGroup = null;
    trajectoryGroup = null;
    kartGhostScene = null;
    kartGhostGroup = null;
    currentMapEnv = null;
    currentSource = null;
    kartTemplateCache.clear();
    activeNativeKart = null;
    kartGhostSamples = [];
    kartGhostCount = 0;
    kartRenderedCount = 0;
    lastHudKartCount = -1;
    kartGhostCapped = false;
    heatmapRibbonMesh = null;
    heatmapRibbonSteps = null;
    heatmapRibbonTrace = null;
    hm2dBaseVersion++;
    hm2dBaseKey = '';
  }

  function ensureRenderer() {
    if (renderer) return;
    renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.outputColorSpace = SRGBColorSpace;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setClearColor(new Color('#0f1622'));
    renderer.info.autoReset = false;
    viewport.prepend(renderer.domElement);

    camera = new PerspectiveCamera(48, 1, 0.05, 240000);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.12;
    controls.maxPolarAngle = Math.PI * 0.97;
    controls.enableRotate = false;
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.minDistance = 0.15;
    controls.maxDistance = 120000;
    controls.addEventListener('change', () => { renderNeeded = true; });

    // 1:1 cursor-locked right-drag pan (world point under pointer stays pinned to cursor)
    // and fixed-step wheel zoom (constant meters per notch regardless of camera distance),
    // matching kart-train/webclone/map-viewer/viewer.js.
    const ZOOM_STEP_RATIO = 1.35;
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

    const zoomRaycaster = new Raycaster();
    const zoomPointer = new Vector2();
    const zoomForward = new Vector3();
    const zoomToHit = new Vector3();

    viewport.addEventListener('wheel', event => {
      if (viewMode !== '3d' || !controls.enabled || !event.deltaY) return;
      if (event.target instanceof Element && event.target.closest('.hm-hud, .hm-loading, .hm-top-bar')) return;
      event.preventDefault();
      camera.updateMatrixWorld();
      const dir = Math.sign(event.deltaY);
      const minDist = controls.minDistance ?? 0.15;
      const maxDist = controls.maxDistance ?? 120000;
      camera.getWorldDirection(zoomForward).normalize();

      // Re-anchor controls.target to actual 3D road depth along the view ray so a
      // floating mid-air target never causes zoom-in to stall or lose magnification.
      const roadMeshes = [...segmentMeshes.values()];
      let surfaceDist = null;
      if (roadMeshes.length) {
        pointerToNdc(event, zoomPointer);
        zoomRaycaster.setFromCamera(zoomPointer, camera);
        let hits = zoomRaycaster.intersectObjects(roadMeshes, false);
        if (!hits.length) {
          zoomPointer.set(0, 0);
          zoomRaycaster.setFromCamera(zoomPointer, camera);
          hits = zoomRaycaster.intersectObjects(roadMeshes, false);
        }
        if (hits.length) {
          zoomToHit.copy(hits[0].point).sub(camera.position);
          const proj = zoomToHit.dot(zoomForward);
          if (Number.isFinite(proj) && proj > 0.05) {
            surfaceDist = proj;
          }
        }
      }

      if (surfaceDist !== null) {
        controls.target.copy(camera.position).addScaledVector(zoomForward, surfaceDist);
      }

      const offset = camera.position.clone().sub(controls.target);
      const currentDist = offset.length();
      if (currentDist < 1e-6) return;

      // If looking into empty space (no road hit) and already near minDist while zooming in,
      // push both camera and target forward instead of stalling against a floating air point.
      if (surfaceDist === null && dir < 0 && currentDist <= minDist * 2) {
        const advance = Math.max(2.0, currentDist);
        camera.position.addScaledVector(zoomForward, advance);
        controls.target.addScaledVector(zoomForward, advance);
        flushControlsPose();
        return;
      }

      const factor = dir < 0 ? (1 / ZOOM_STEP_RATIO) : ZOOM_STEP_RATIO;
      const nextDist = Math.max(minDist, Math.min(maxDist, currentDist * factor));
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

    // Left-drag: orbit around clicked 3D surface point with calm angular sensitivity;
    // Left-click (without drag): toggle clicked road section's individual popover ON/OFF.
    const ROTATE_RAD_PER_PX = 0.0030;
    const raycaster = new Raycaster();
    const pointer = new Vector2();
    const worldUpAxis = new Vector3(0, 1, 0);
    const orbitRightAxis = new Vector3();
    const orbitForwardCheck = new Vector3();
    const qYaw = new Quaternion();
    const qPitch = new Quaternion();
    const qCombined = new Quaternion();
    let orbitState = null;

    renderer.domElement.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !controls.enabled) return;
      camera.updateMatrixWorld();
      pointerToNdc(e, pointer);
      raycaster.setFromCamera(pointer, camera);
      let pivot = null;
      const hits = raycaster.intersectObjects([...segmentMeshes.values()], false);
      if (hits.length) {
        pivot = hits[0].point.clone();
      } else {
        const fallbackPlane = new Plane(new Vector3(0, 1, 0), -controls.target.y);
        const hit = new Vector3();
        if (raycaster.ray.intersectPlane(fallbackPlane, hit) && hit.distanceTo(camera.position) < 6000) {
          pivot = hit;
        }
      }
      if (!pivot) pivot = controls.target.clone();
      orbitState = {
        pointerId: e.pointerId,
        pivot,
        startX: e.clientX,
        startY: e.clientY,
        startCamPos: camera.position.clone(),
        startTarget: controls.target.clone(),
        startQuat: camera.quaternion.clone(),
        moved: false,
      };
      try { renderer.domElement.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    });

    renderer.domElement.addEventListener('pointermove', e => {
      if (!orbitState || e.pointerId !== orbitState.pointerId) return;
      const dx = e.clientX - orbitState.startX;
      const dy = e.clientY - orbitState.startY;
      if (!orbitState.moved && Math.hypot(dx, dy) > 4) orbitState.moved = true;
      if (!orbitState.moved) return;

      const yawAngle = -dx * ROTATE_RAD_PER_PX;
      let pitchAngle = -dy * ROTATE_RAD_PER_PX;

      // Clamp pitch against flipping past vertical
      orbitForwardCheck.set(0, 0, -1).applyQuaternion(orbitState.startQuat);
      const startElev = Math.asin(Math.max(-0.999, Math.min(0.999, orbitForwardCheck.y)));
      const minElev = -Math.PI * 0.485;
      const maxElev = Math.PI * 0.46;
      const targetElev = Math.max(minElev, Math.min(maxElev, startElev + pitchAngle));
      pitchAngle = targetElev - startElev;

      orbitRightAxis.set(1, 0, 0).applyQuaternion(orbitState.startQuat).normalize();
      qYaw.setFromAxisAngle(worldUpAxis, yawAngle);
      qPitch.setFromAxisAngle(orbitRightAxis, pitchAngle);
      qCombined.copy(qYaw).multiply(qPitch);

      camera.position.copy(orbitState.startCamPos).sub(orbitState.pivot).applyQuaternion(qCombined).add(orbitState.pivot);
      controls.target.copy(orbitState.startTarget).sub(orbitState.pivot).applyQuaternion(qCombined).add(orbitState.pivot);
      flushControlsPose();
    });

    const endOrbit = e => {
      if (!orbitState || e.pointerId !== orbitState.pointerId) return;
      const wasDrag = orbitState.moved;
      try { renderer.domElement.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
      orbitState = null;
      if (wasDrag || e.type !== 'pointerup' || !heatmapGroup) return;
      pointerToNdc(e, pointer);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects([...segmentMeshes.values()], false);
      if (!hits.length) {
        if (selectedSegmentId !== null) {
          selectedSegmentId = null;
          syncPopoverVisibility();
          updatePopoverPositions();
        }
        return;
      }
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
    };
    renderer.domElement.addEventListener('pointerup', endOrbit);
    renderer.domElement.addEventListener('pointercancel', endOrbit);

    const loop = () => {
      frameHandle = requestAnimationFrame(loop);
      if (viewMode === '2d') return;
      controls.update();
      if (!world || !scene || !overlay) return;
      if (renderNeeded) {
        renderNeeded = false;
        const w = Math.max(1, viewport.clientWidth);
        const h = Math.max(1, viewport.clientHeight);
        // Pass the active camera so ReBillboard nodes orient properly while
        // ToBlackPlane occlusion culling stays bypassed for free-orbit inspection.
        currentMapEnv?.stageBinding?.beginFrame?.(TICK);
        world.renderScene?.update?.(TICK, camera, w, h);
        renderer.autoClear = false;
        renderer.clear(true, true, true);
        renderer.setTransparentSort(jm);
        if (sceneryOn) {
          if (world.skydome) { e4(world.skydome, camera); yo(renderer, () => renderer.render(world.skydome, camera)); }
          e4(scene, camera, false);
          yo(renderer, () => renderer.render(scene, camera));
        }
        let drawnKarts = 0;
        if (kartGhostsOn) {
          ghostViewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
          ghostFrustum.setFromProjectionMatrix(ghostViewProj);
          if (activeNativeKart && kartGhostSamples.length) {
            const { hostScene, view, asset } = activeNativeKart;
            asset.imported.renderScene.setOutlinesSkipped?.(true);
            const root = view.root;
            const updateNativeMatrices = () => {
              root.matrixWorld.copy(root.matrix);
              root.matrixWorldNeedsUpdate = false;
              for (const child of root.children) if (child.visible) updateVisibleWorldMatrices(child);
            };
            for (let i = 0; i < kartGhostSamples.length; i++) {
              const s = kartGhostSamples[i];
              ghostSphere.center.copy(s.p);
              if (!ghostFrustum.intersectsSphere(ghostSphere)) continue;
              root.visible = true;
              view.update({
                x: s.p.x, y: s.p.y, z: s.p.z,
                right: s.r, up: s.u, forward: s.f,
                vx: 0, vy: 0, vz: 0, steering: 0, motorcyclePresentation: 0,
                wheelCompression: [0, 0, 0, 0], visualScale: { x: 1, y: 1, z: 1 },
              }, TICK, { displaySpeedKmh: 0, physicsState: 0, dualMode: 0 });
              updateNativeMatrices();
              asset.imported.renderScene.update(camera, w, h);
              updateNativeMatrices();
              e4(hostScene, camera, false);
              yo(renderer, () => renderer.render(hostScene, camera));
              drawnKarts++;
            }
          } else if (kartGhostScene && kartGhostGroup?.children.length) {
            for (let i = 0; i < kartGhostGroup.children.length; i++) {
              const child = kartGhostGroup.children[i];
              ghostSphere.center.copy(child.position);
              const vis = ghostFrustum.intersectsSphere(ghostSphere);
              child.visible = vis;
              if (vis) drawnKarts++;
            }
            kartGhostScene.updateMatrixWorld(true);
            e4(kartGhostScene, camera, false);
            yo(renderer, () => renderer.render(kartGhostScene, camera));
          }
        }
        kartRenderedCount = drawnKarts;
        if (kartRenderedCount !== lastHudKartCount) {
          lastHudKartCount = kartRenderedCount;
          updateHudStatus();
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
    controls.minDistance = 0.15;
    controls.maxDistance = Math.max(120000, distance * 60);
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
    currentSource = source;
    const map = await new ul(source).loadAssetMap(choice.path, choice.id);
    currentMapEnv = { environment: map.environment, stageBinding: map.stageBinding || source.toonStageBinding };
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
    // Bypass driving-level ToBlackPlane occlusion culling during free-orbit/overhead inspection.
    world.renderScene?.setBlackPlaneCulling?.(false);
    scene = new Scene();
    scene.add(world.group);
    kv(scene, { fog: world.fog, cameraFar: 12000 });

    overlay = new Scene();
    heatmapGroup = new Group();
    trajectoryGroup = new Group();
    overlay.add(heatmapGroup);
    overlay.add(trajectoryGroup);

    kartGhostScene = new Scene();
    kartGhostGroup = new Group();
    kartGhostScene.add(kartGhostGroup);
    kv(kartGhostScene, { fog: world.fog, cameraFar: 12000 });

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
        const pts = [c.clone()];
        const nPts = surface.points.length;
        if (nPts >= 6) {
          for (const frac of [0.2, 0.5, 0.8]) {
            const p = surface.points[Math.min(nPts - 1, Math.floor(nPts * frac))];
            if (p) pts.push(new Vector3(p[0], p[1] + 1.2, p[2]));
          }
        }
        segmentSamplePoints.set(segment.id, pts);
      }
    }, {
      maxBatch: 8,
      onProgress: (done, total) => setLoading(true, `${choice.id} 노면 히트맵 메쉬 생성 중`, `${done} / ${total} 구간`),
    });

    world.resetRender(TICK, camera, viewport.clientWidth, viewport.clientHeight);
    world.skydomeScene?.update(TICK, camera, viewport.clientWidth, viewport.clientHeight);
    frameOverview();
    setLoading(false);
  }

  function aggregateTraceBySegment(trace) {
    segmentStats.clear();
    const steps = trace?.steps || [];
    const accum = new Map();
    const findNearestSeg = (x, y) => {
      let bestId = null, bestD = Infinity;
      for (const [segId, anchor] of segmentAnchors) {
        const dx = anchor.x - x, dz = anchor.z - y;
        const d = dx * dx + dz * dz;
        if (d < bestD) { bestD = d; bestId = segId; }
      }
      return bestId;
    };

    for (let k = 0; k < steps.length; k++) {
      const s = steps[k];
      let segId = (s.section !== undefined && s.section >= 0) ? sectionToSegment.get(Number(s.section)) : null;
      if (!segId && s.x !== null && s.y !== null) segId = findNearestSeg(s.x, s.y);
      if (!segId) continue;
      let acc = accum.get(segId);
      if (!acc) {
        acc = { count: 0, sumV: 0, sumG: 0, sumStd: 0, maxStd: 0, sumErr: 0, sumSpd: 0, walls: 0, probSum: null };
        accum.set(segId, acc);
      }
      const v = Number(s.pred_value || 0);
      const g = Number(s.normalized_return || 0);
      const sd = Number(s.pred_std || 0);
      acc.count++;
      acc.sumV += v;
      acc.sumG += g;
      acc.sumStd += sd;
      if (sd > acc.maxStd) acc.maxStd = sd;
      acc.sumErr += Math.abs(v - g);
      acc.sumSpd += Number(s.speed_kmh || 0);
      if (s.wall) acc.walls++;
      if (Array.isArray(s.probs) && s.probs.length) {
        if (!acc.probSum) acc.probSum = new Array(s.probs.length).fill(0);
        for (let i = 0; i < s.probs.length; i++) acc.probSum[i] += Number(s.probs[i] || 0);
      }
    }

    for (const [segId, acc] of accum) {
      const n = acc.count;
      segmentStats.set(segId, {
        segId,
        count: n,
        pred_value: acc.sumV / n,
        normalized_return: acc.sumG / n,
        pred_std: acc.sumStd / n,
        max_std: acc.maxStd,
        abs_error: acc.sumErr / n,
        speed_kmh: acc.sumSpd / n,
        walls: acc.walls,
        probs: acc.probSum ? acc.probSum.map(p => p / n) : null,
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
    if (rawSteps.length < 2) {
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

    // 4 bottom corners of the tilted 3D kart hitbox (top 4 corners omitted)
    const cornerSpecs = [
      { key: 'FBL', sr: -1, su: lift, sf:  1, color: '#38bdf8', opacity: 0.85 }, // Front-Bottom-Left
      { key: 'FBR', sr:  1, su: lift, sf:  1, color: '#38bdf8', opacity: 0.85 }, // Front-Bottom-Right
      { key: 'RBL', sr: -1, su: lift, sf: -1, color: '#fbbf24', opacity: 0.72 }, // Rear-Bottom-Left
      { key: 'RBR', sr:  1, su: lift, sf: -1, color: '#fbbf24', opacity: 0.72 }, // Rear-Bottom-Right
    ];
    const cornerTrails = cornerSpecs.map(() => []);
    const wallPts = [];

    const worldUp = new Vector3(0, 1, 0);
    const pos = new Vector3();
    const rVec = new Vector3(), uVec = new Vector3(), fVec = new Vector3();
    const prevPos = new Vector3(), nextPos = new Vector3();

    for (let i = 0; i < rawSteps.length; i++) {
      const s = rawSteps[i];
      pos.set(s.x, s.z, s.y);

      if (Array.isArray(s.r) && Array.isArray(s.u) && Array.isArray(s.f)) {
        rVec.set(s.r[0], s.r[1], s.r[2]).normalize();
        uVec.set(s.u[0], s.u[1], s.u[2]).normalize();
        fVec.set(s.f[0], s.f[1], s.f[2]).normalize();
      } else {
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

      for (let c = 0; c < cornerSpecs.length; c++) {
        const { sr, su, sf } = cornerSpecs[c];
        cornerTrails[c].push([
          pos.x + rVec.x * (sr * halfW) + uVec.x * su + fVec.x * (sf * halfL),
          pos.y + rVec.y * (sr * halfW) + uVec.y * su + fVec.y * (sf * halfL),
          pos.z + rVec.z * (sr * halfW) + uVec.z * su + fVec.z * (sf * halfL),
        ]);
      }
      if (s.wall) wallPts.push([pos.x + uVec.x * halfH, pos.y + uVec.y * halfH, pos.z + uVec.z * halfH]);
    }

    for (let c = 0; c < cornerSpecs.length; c++) {
      const spec = cornerSpecs[c];
      const line = new Line(
        geometryFor(cornerTrails[c]),
        new LineBasicMaterial({ color: spec.color, transparent: true, opacity: spec.opacity }),
      );
      line.name = `hitbox-corner-${spec.key}`;
      line.renderOrder = 6;
      trajectoryGroup.add(line);
    }
    if (wallPts.length) {
      const dots = new Points(geometryFor(wallPts), new PointsMaterial({ color: '#f87171', size: 2.2, sizeAttenuation: true }));
      dots.renderOrder = 7;
      trajectoryGroup.add(dots);
    }
    trajectoryGroup.visible = trajectoryOn;
  }

  function resolveTraceKartId(trace) {
    const meta = trace?.meta || {};
    if (meta.kart !== undefined && meta.kart !== null && Number.isFinite(Number(meta.kart))) {
      return Math.max(0, Math.trunc(Number(meta.kart)));
    }
    const selVal = $('traceSelect')?.value || '';
    const m = selVal.match(/(?:^|[-_/])k(\d+)(?:[-_/]|$)/i);
    if (m) return Math.max(0, Math.trunc(Number(m[1])));
    return 0;
  }

  async function ensureKartTemplate(kartId, hitbox) {
    const key = Number(kartId) || 0;
    if (kartTemplateCache.has(key)) return kartTemplateCache.get(key);
    try {
      if (library && currentSource && currentMapEnv) {
        const builder = new ul(currentSource);
        const garage = await library.timeAttackGarageCatalog();
        const identity = raceKartIdentity(garage, key, 0);
        if (identity) {
          const itemIds = Object.fromEntries(Array.from({ length: 80 }, (_, idx) => [idx, 0]));
          itemIds[3] = identity.itemId;
          const profile = { initial: '', equipment: { kartSerial: 0, itemIds } };
          const asset = await builder.loadVehicleRuntime(
            identity.path, identity.textureKey, identity.fixedPlateId,
            library, currentMapEnv.environment, currentMapEnv.stageBinding,
            profile, undefined, undefined, undefined, identity.systemKey, false, true,
          );
          const hostScene = new Scene();
          if (world) kv(hostScene, { fog: world.fog, cameraFar: 12000 });
          const view = new Vg(hostScene);
          view.setModel(
            asset.imported.object, asset.visual, asset.imported.animation,
            asset.imported.model, asset.imported.scene,
          );
          view.root.matrixWorldAutoUpdate = false;
          view.resetAnimation?.();
          const entry = { isNative: true, hostScene, view, asset };
          kartTemplateCache.set(key, entry);
          return entry;
        }
      }
    } catch (err) {
      console.warn('실제 카트 모델 로드 실패, 기본 3D 박스로 대체합니다:', err);
    }
    // Fallback tilted 3D kart box if native model asset is unavailable
    const halfW = Math.max(0.2, Number(hitbox?.halfW) || 0.95);
    const halfH = Math.max(0.2, Number(hitbox?.halfH) || 0.5);
    const halfL = Math.max(0.3, Number(hitbox?.halfL) || 1.55);
    const fallbackRoot = new Group();
    const mesh = new Mesh(
      new BoxGeometry(halfW * 2, halfH * 2, halfL * 2),
      new MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.72 }),
    );
    mesh.position.y = halfH;
    fallbackRoot.add(mesh);
    const entry = { root: fallbackRoot, isNative: false };
    kartTemplateCache.set(key, entry);
    return entry;
  }

  let kartGhostBuildToken = 0;
  async function rebuildKartGhosts(trace) {
    if (!kartGhostGroup) return;
    const token = ++kartGhostBuildToken;
    kartGhostGroup.clear();
    activeNativeKart = null;
    kartGhostSamples = [];
    kartGhostCount = 0;
    kartRenderedCount = 0;
    lastHudKartCount = -1;
    kartGhostCapped = false;
    if (!kartGhostsOn || !trace) {
      renderNeeded = true;
      syncPopoverVisibility();
      return;
    }
    const rawSteps = (trace.steps || []).filter(s => s.x !== null && s.y !== null && s.z !== null);
    if (!rawSteps.length) {
      renderNeeded = true;
      syncPopoverVisibility();
      return;
    }

    const kartId = resolveTraceKartId(trace);
    const tpl = await ensureKartTemplate(kartId, trace?.meta?.hitbox);
    if (token !== kartGhostBuildToken || !kartGhostGroup) return;

    const worldUp = new Vector3(0, 1, 0);
    const prevPos = new Vector3(), nextPos = new Vector3();
    const basisForIndex = idx => {
      const s = rawSteps[idx];
      const p = new Vector3(s.x, s.z, s.y);
      const r = new Vector3(), u = new Vector3(), f = new Vector3();
      if (Array.isArray(s.r) && Array.isArray(s.u) && Array.isArray(s.f)) {
        r.set(s.r[0], s.r[1], s.r[2]).normalize();
        u.set(s.u[0], s.u[1], s.u[2]).normalize();
        f.set(s.f[0], s.f[1], s.f[2]).normalize();
      } else {
        const i0 = Math.max(0, idx - 1), i1 = Math.min(rawSteps.length - 1, idx + 1);
        prevPos.set(rawSteps[i0].x, rawSteps[i0].z, rawSteps[i0].y);
        nextPos.set(rawSteps[i1].x, rawSteps[i1].z, rawSteps[i1].y);
        f.subVectors(nextPos, prevPos);
        if (f.lengthSq() < 1e-6) f.set(0, 0, 1); else f.normalize();
        r.crossVectors(worldUp, f);
        if (r.lengthSq() < 1e-6) r.set(1, 0, 0); else r.normalize();
        u.crossVectors(f, r).normalize();
      }
      return { t: Number(s.time_ms ?? idx * 32), p, r, u, f };
    };

    const frames = rawSteps.map((_, idx) => basisForIndex(idx));
    const tStart = frames[0].t;
    const tEnd = frames[frames.length - 1].t;
    const stepMs = Math.max(5, Math.min(5000, Math.round(kartIntervalMs / 5) * 5));

    const samples = [];
    let cursor = 0;
    for (let t = tStart; t <= tEnd + 1e-3; t += stepMs) {
      if (samples.length >= MAX_KART_GHOSTS) {
        kartGhostCapped = true;
        break;
      }
      while (cursor + 1 < frames.length && frames[cursor + 1].t < t) cursor++;
      const a = frames[cursor];
      const b = frames[Math.min(frames.length - 1, cursor + 1)];
      const dt = b.t - a.t;
      const alpha = dt > 1e-3 ? Math.max(0, Math.min(1, (t - a.t) / dt)) : 0;
      const p = new Vector3().lerpVectors(a.p, b.p, alpha);
      const u = new Vector3().lerpVectors(a.u, b.u, alpha).normalize();
      const f = new Vector3().lerpVectors(a.f, b.f, alpha).normalize();
      const r = new Vector3().crossVectors(u, f);
      if (r.lengthSq() < 1e-6) r.copy(a.r); else r.normalize();
      u.crossVectors(f, r).normalize();
      samples.push({ p, r, u, f });
      if (tEnd <= tStart) break;
    }

    if (tpl.isNative) {
      activeNativeKart = tpl;
      kartGhostSamples = samples;
    } else {
      const rotMat = new Matrix4();
      for (const sample of samples) {
        const wrapper = new Group();
        const instance = tpl.root.clone(true);
        instance.visible = true;
        wrapper.add(instance);
        rotMat.makeBasis(sample.r, sample.u, sample.f);
        wrapper.setRotationFromMatrix(rotMat);
        wrapper.position.copy(sample.p);
        wrapper.updateMatrixWorld(true);
        kartGhostGroup.add(wrapper);
      }
    }
    kartGhostCount = samples.length;
    renderNeeded = true;
    syncPopoverVisibility();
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

    // 5 numeric x-axis ticks: vmin, vmin/2, 0.0, vmax/2, vmax (numbers only)
    const ticks = [
      { val: vmin, align: 'left' },
      { val: vmin * 0.5, align: 'center' },
      { val: 0.0, align: 'center' },
      { val: vmax * 0.5, align: 'center' },
      { val: vmax, align: 'right' },
    ];
    ctx.fillStyle = '#94a3b8';
    ctx.strokeStyle = 'rgba(148,163,184,0.45)';
    ctx.lineWidth = 1;
    ctx.font = '9px sans-serif';
    ctx.textBaseline = 'bottom';
    for (const tk of ticks) {
      const tx = xOf(tk.val);
      ctx.beginPath(); ctx.moveTo(tx, padT + plotH); ctx.lineTo(tx, padT + plotH + 2.5); ctx.stroke();
      ctx.textAlign = tk.align;
      ctx.fillText(fmt(tk.val, 1), tx, H - 0.5);
    }
  }

  function stepMetricValue(s, metric) {
    if (metric === 'abs_error') {
      return Math.abs(Number(s.pred_value || 0) - Number(s.normalized_return || 0));
    }
    return Number(s[metric] ?? 0);
  }

  function percentileRange(values) {
    if (!values.length) return [0, 1];
    const sorted = values.slice().sort((a, b) => a - b);
    const lo = sorted[Math.floor((sorted.length - 1) * 0.05)];
    const hi = sorted[Math.ceil((sorted.length - 1) * 0.95)];
    if (hi - lo > 1e-5) return [lo, hi];
    const mn = sorted[0], mx = sorted[sorted.length - 1];
    return mx - mn > 1e-6 ? [mn, mx] : [mn, mn + 1];
  }

  function buildHeatmapRibbonGeometry(trace) {
    if (heatmapRibbonMesh && heatmapGroup) {
      heatmapGroup.remove(heatmapRibbonMesh);
      heatmapRibbonMesh.geometry?.dispose?.();
      heatmapRibbonMesh.material?.dispose?.();
      heatmapRibbonMesh = null;
    }
    heatmapRibbonSteps = null;
    heatmapRibbonTrace = trace || null;
    if (!heatmapGroup || !trace) return;
    const rawSteps = (trace.steps || []).filter(s => s.x !== null && s.y !== null && s.z !== null);
    if (rawSteps.length < 2) return;

    const hb = trace?.meta?.hitbox || {};
    const ribbonHalfW = Math.max(1.2, (Number(hb.halfW) || 0.95) * 1.65);
    const roadClearance = 0.04;
    const worldUp = new Vector3(0, 1, 0);
    const downDir = new Vector3(0, -1, 0);
    const snapRay = new Raycaster();
    snapRay.near = 0;
    snapRay.far = 6.0;
    const snapOrigin = new Vector3();
    const pos = new Vector3();
    const prevPos = new Vector3(), nextPos = new Vector3();
    const rVec = new Vector3(), fVec = new Vector3();
    const allSegMeshes = [...segmentMeshes.values()];

    const sampleRoadY = (x, refY, z, primaryMesh) => {
      snapOrigin.set(x, refY + 2.5, z);
      snapRay.set(snapOrigin, downDir);
      let hits = primaryMesh ? snapRay.intersectObject(primaryMesh, false) : [];
      if (!hits.length && allSegMeshes.length) {
        hits = snapRay.intersectObjects(allSegMeshes, false);
      }
      if (!hits.length) return null;
      let bestY = hits[0].point.y;
      let bestDiff = Math.abs(bestY - refY);
      for (let h = 1; h < hits.length; h++) {
        const y = hits[h].point.y;
        const d = Math.abs(y - refY);
        if (d < bestDiff) { bestDiff = d; bestY = y; }
      }
      return bestY;
    };

    const n = rawSteps.length;
    const positions = new Float32Array(n * 2 * 3);
    const colors = new Float32Array(n * 2 * 3);
    const indices = new Uint32Array((n - 1) * 6);

    for (let i = 0; i < n; i++) {
      const s = rawSteps[i];
      pos.set(s.x, s.z, s.y);

      // Compute horizontal lateral axis (ignoring kart body roll so tilting never dips ribbon underground)
      const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1);
      prevPos.set(rawSteps[i0].x, rawSteps[i0].z, rawSteps[i0].y);
      nextPos.set(rawSteps[i1].x, rawSteps[i1].z, rawSteps[i1].y);
      fVec.subVectors(nextPos, prevPos);
      if (fVec.lengthSq() < 1e-6 && Array.isArray(s.f)) fVec.set(s.f[0], s.f[1], s.f[2]);
      fVec.y = 0;
      if (fVec.lengthSq() < 1e-6) fVec.set(0, 0, 1); else fVec.normalize();
      rVec.crossVectors(worldUp, fVec);
      if (rVec.lengthSq() < 1e-6) rVec.set(1, 0, 0); else rVec.normalize();

      const segId = (s.section !== undefined && s.section >= 0) ? sectionToSegment.get(Number(s.section)) : null;
      const primaryMesh = segId ? segmentMeshes.get(segId) : null;

      const lx = pos.x - rVec.x * ribbonHalfW;
      const lz = pos.z - rVec.z * ribbonHalfW;
      const rx = pos.x + rVec.x * ribbonHalfW;
      const rz = pos.z + rVec.z * ribbonHalfW;

      const centerRoadY = sampleRoadY(pos.x, pos.y, pos.z, primaryMesh);
      const fallbackY = centerRoadY !== null ? centerRoadY : pos.y;
      const leftRoadY = sampleRoadY(lx, fallbackY, lz, primaryMesh);
      const rightRoadY = sampleRoadY(rx, fallbackY, rz, primaryMesh);

      const ly = (leftRoadY !== null ? leftRoadY : fallbackY) + roadClearance;
      const ry = (rightRoadY !== null ? rightRoadY : fallbackY) + roadClearance;

      const vBase = i * 6;
      positions[vBase]     = lx; positions[vBase + 1] = ly; positions[vBase + 2] = lz;
      positions[vBase + 3] = rx; positions[vBase + 4] = ry; positions[vBase + 5] = rz;

      if (i < n - 1) {
        const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
        const idx = i * 6;
        indices[idx] = a; indices[idx + 1] = b; indices[idx + 2] = c;
        indices[idx + 3] = b; indices[idx + 4] = d; indices[idx + 5] = c;
      }
    }

    const geom = new BufferGeometry();
    geom.setAttribute('position', new Float32BufferAttribute(positions, 3));
    geom.setAttribute('color', new Float32BufferAttribute(colors, 3));
    geom.setIndex(new BufferAttribute(indices, 1));
    geom.computeBoundingBox();
    geom.computeBoundingSphere();

    const mat = new MeshBasicMaterial({
      vertexColors: true,
      side: DoubleSide,
      transparent: true,
      opacity: 0.7,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -6,
      polygonOffsetUnits: -6,
    });
    heatmapRibbonMesh = new Mesh(geom, mat);
    heatmapRibbonMesh.renderOrder = 4;
    heatmapGroup.add(heatmapRibbonMesh);
    heatmapRibbonSteps = rawSteps;
  }

  function updateHeatmapRibbonColors(metric, minV, denom) {
    if (!heatmapRibbonMesh || !heatmapRibbonSteps) return;
    const colorAttr = heatmapRibbonMesh.geometry?.getAttribute('color');
    if (!colorAttr) return;
    const colors = colorAttr.array;
    const rawSteps = heatmapRibbonSteps;
    for (let i = 0; i < rawSteps.length; i++) {
      const t = (stepMetricValue(rawSteps[i], metric) - minV) / denom;
      const [cr, cg, cb] = rampRgb(t);
      const rf = cr / 255, gf = cg / 255, bf = cb / 255;
      const vBase = i * 6;
      colors[vBase]     = rf; colors[vBase + 1] = gf; colors[vBase + 2] = bf;
      colors[vBase + 3] = rf; colors[vBase + 4] = gf; colors[vBase + 5] = bf;
    }
    colorAttr.needsUpdate = true;
  }

  function rebuildHeatmapRibbon(trace, metric, minV, denom) {
    buildHeatmapRibbonGeometry(trace);
    updateHeatmapRibbonColors(metric, minV, denom);
  }

  function applyHeatmapMetric() {
    if (!heatmapGroup) return;
    const metric = $('metricSelect').value;
    const stepVals = [];
    for (const s of (currentTrace?.steps || [])) {
      if (s.x !== null && s.y !== null && s.z !== null) {
        const v = stepMetricValue(s, metric);
        if (Number.isFinite(v)) stepVals.push(v);
      }
    }
    const [minV, maxV] = stepVals.length
      ? percentileRange(stepVals)
      : percentileRange([...segmentStats.values()].map(st => Number(st[metric] ?? 0)).filter(Number.isFinite));
    $('cbMin').textContent = fmt(minV, 2);
    $('cbMax').textContent = fmt(maxV, 2);
    const denom = Math.max(maxV - minV, 1e-6);

    for (const [segId, mesh] of segmentMeshes) {
      const st = segmentStats.get(segId);
      if (st) {
        const t = (Number(st[metric] ?? 0) - minV) / denom;
        const [r, g, b] = rampRgb(t);
        mesh.material.color.setRGB(r / 255, g / 255, b / 255);
        mesh.material.opacity = 0.14;
        st._colorCss = rampCss(t);
      } else {
        mesh.material.color.set('#475569');
        mesh.material.opacity = 0.05;
      }
      mesh.material.needsUpdate = true;
    }
    if (heatmapRibbonTrace !== currentTrace || (!heatmapRibbonMesh && currentTrace)) {
      rebuildHeatmapRibbon(currentTrace, metric, minV, denom);
    } else {
      updateHeatmapRibbonColors(metric, minV, denom);
    }
    hm2dCache = {
      metric,
      minV,
      maxV,
      denom,
      steps: (currentTrace?.steps || []).filter(s => s.x !== null && s.y !== null && s.z !== null),
    };
    hm2dBaseVersion++;
    heatmapGroup.visible = heatmapAllOn;
    if (popoverTraceRef === currentTrace && popoverNodes.size === segmentStats.size) {
      updatePopoverMetricUi(metric);
      syncPopoverVisibility();
    } else {
      rebuildPopoverNodes(metric);
    }
    renderNeeded = true;
    if (viewMode === '2d') drawHeatmap2D();
  }

  function ensurePopoverHistogram(segId) {
    const node = popoverNodes.get(segId);
    if (!node || node.histDrawn) return;
    const st = segmentStats.get(segId);
    if (!st) return;
    drawMiniHistogram(node.canvas, st);
    node.histDrawn = true;
  }

  function updatePopoverMetricUi(metric) {
    const label = METRIC_LABELS[metric] || metric;
    for (const [segId, node] of popoverNodes) {
      const st = segmentStats.get(segId);
      if (!st) continue;
      if (node.swatch) node.swatch.style.background = st._colorCss || '#3b82f6';
      if (node.metricLabel) node.metricLabel.textContent = `${label}: ${fmt(st[metric], 2)}`;
    }
  }

  function rebuildPopoverNodes(metric) {
    clearPopovers();
    popoverTraceRef = currentTrace;
    const label = METRIC_LABELS[metric] || metric;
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
        <div class="hm-pop-foot"><span>${label}: ${fmt(st[metric], 2)}</span><span>${st.count} ticks</span></div>
      `;
      el.querySelector('.hm-pop-close').addEventListener('click', e => {
        e.stopPropagation();
        if (popoversAllOn) hiddenPopovers.add(segId);
        else pinnedPopovers.delete(segId);
        syncPopoverVisibility();
      });
      el.addEventListener('pointerenter', () => {
        if (hoverLeaveTimer) { clearTimeout(hoverLeaveTimer); hoverLeaveTimer = null; }
        hoveredSegmentId = segId;
        ensurePopoverHistogram(segId);
        popoverDirty = true;
      });
      el.addEventListener('pointerleave', () => {
        if (hoverLeaveTimer) clearTimeout(hoverLeaveTimer);
        hoverLeaveTimer = setTimeout(() => {
          if (hoveredSegmentId === segId) {
            hoveredSegmentId = null;
            popoverDirty = true;
          }
          hoverLeaveTimer = null;
        }, 120);
      });
      el.addEventListener('click', () => {
        selectedSegmentId = selectedSegmentId === segId ? null : segId;
        if (selectedSegmentId === segId) ensurePopoverHistogram(segId);
        syncPopoverVisibility();
        updatePopoverPositions();
      });
      const histCanvas = el.querySelector('.hm-pop-hist');
      const swatch = el.querySelector('.hm-pop-swatch');
      const metricLabel = el.querySelector('.hm-pop-foot span');
      popoverLayer.appendChild(el);
      popoverNodes.set(segId, { el, canvas: histCanvas, swatch, metricLabel, histDrawn: false });
    }
    syncPopoverVisibility();
  }

  function isPopoverVisible(segId) {
    return popoversAllOn ? !hiddenPopovers.has(segId) : pinnedPopovers.has(segId);
  }

  let visiblePopoverCount = 0;
  function updateHudStatus() {
    if (currentTrace?.steps?.length && segmentStats.size === 0) {
      $('hudStatus').textContent = '좌표/구간 데이터 없음 (구버전 트레이스 · 모델 재평가 필요)';
      return;
    }
    const kartTxt = kartGhostsOn
      ? ` · 카트 ${kartRenderedCount}/${MAX_KART_GHOSTS}${kartGhostCapped ? '(상한)' : ''}`
      : ` · 카트 0/${MAX_KART_GHOSTS}`;
    $('hudStatus').textContent = `구간 ${segmentStats.size}개 · 팝오버 ${visiblePopoverCount}개${kartTxt}`;
  }

  function syncPopoverVisibility() {
    let visibleCount = 0;
    for (const [segId, { el }] of popoverNodes) {
      const show = isPopoverVisible(segId);
      el.hidden = !show;
      el.classList.toggle('is-selected', segId === selectedSegmentId);
      if (show && (segId === selectedSegmentId || segId === hoveredSegmentId)) {
        ensurePopoverHistogram(segId);
      }
      if (show) visibleCount++;
    }
    visiblePopoverCount = visibleCount;
    popoverDirty = true;
    updateHudStatus();
  }

  const tmpProj = new Vector3();
  const tmpViewPt = new Vector3();
  const occClearColorBackup = new Color();

  function ensureGpuOcclusionResources() {
    if (!occRenderTarget) {
      occRenderTarget = new WebGLRenderTarget(OCC_W, OCC_H, {
        minFilter: NearestFilter,
        magFilter: NearestFilter,
        depthBuffer: true,
        stencilBuffer: false,
      });
      occDepthMaterial = new ShaderMaterial({
        uniforms: { uMaxDist: { value: OCC_MAX_DIST } },
        vertexShader: `
          varying float vViewDist;
          void main() {
            vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
            vViewDist = -mvPos.z;
            gl_Position = projectionMatrix * mvPos;
          }
        `,
        fragmentShader: `
          uniform float uMaxDist;
          varying float vViewDist;
          void main() {
            float t = clamp(vViewDist / uMaxDist, 0.0, 1.0);
            float s = floor(t * 65535.0 + 0.5);
            float hi = floor(s / 256.0) / 255.0;
            float lo = mod(s, 256.0) / 255.0;
            gl_FragColor = vec4(hi, lo, 0.0, 1.0);
          }
        `,
        side: DoubleSide,
      });
      occPixels = new Uint8Array(OCC_W * OCC_H * 4);
    }
  }

  function updateGpuOcclusionDepth() {
    if (!renderer || !scene || !camera) return false;
    ensureGpuOcclusionResources();
    const prevTarget = renderer.getRenderTarget();
    const prevOverride = scene.overrideMaterial;
    const prevAutoClear = renderer.autoClear;
    renderer.getClearColor(occClearColorBackup);
    const prevAlpha = renderer.getClearAlpha();

    camera.updateMatrixWorld();
    scene.overrideMaterial = occDepthMaterial;
    renderer.setRenderTarget(occRenderTarget);
    renderer.autoClear = true;
    renderer.setClearColor(0xffffff, 1);
    renderer.clear(true, true, false);
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(occRenderTarget, 0, 0, OCC_W, OCC_H, occPixels);

    scene.overrideMaterial = prevOverride;
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(occClearColorBackup, prevAlpha);
    renderer.autoClear = prevAutoClear;
    return true;
  }

  function isSegmentOccludedByGpuDepth(segId) {
    if (!occPixels) return false;
    const pts = segmentSamplePoints.get(segId);
    if (!pts || !pts.length) return false;
    for (let k = 0; k < pts.length; k++) {
      const pt = pts[k];
      tmpProj.copy(pt).project(camera);
      if (tmpProj.z > 1 || tmpProj.z < -1) continue;
      const cx = Math.floor((tmpProj.x * 0.5 + 0.5) * OCC_W);
      const cy = Math.floor((tmpProj.y * 0.5 + 0.5) * OCC_H);
      if (cx < 0 || cx >= OCC_W || cy < 0 || cy >= OCC_H) continue;
      tmpViewPt.copy(pt).applyMatrix4(camera.matrixWorldInverse);
      const ptViewDist = -tmpViewPt.z;
      if (ptViewDist <= 0.1) continue;
      let maxSceneDist = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const py = Math.max(0, Math.min(OCC_H - 1, cy + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const px = Math.max(0, Math.min(OCC_W - 1, cx + dx));
          const off = (py * OCC_W + px) * 4;
          const packed = occPixels[off] * 256 + occPixels[off + 1];
          const linDist = (packed / 65535) * OCC_MAX_DIST;
          if (linDist > maxSceneDist) maxSceneDist = linDist;
        }
      }
      if (ptViewDist <= maxSceneDist + 3.0) return false;
    }
    return true;
  }

  function updatePopoverPositions(forceOcclusion = false) {
    if (!camera || !popoverNodes.size) return;
    const w = viewport.clientWidth, h = viewport.clientHeight;
    const useOcclusion = popoverOcclusionOn && sceneryOn && Boolean(world?.group);
    const p = camera.position, q = camera.quaternion;
    const stateKey = `${w}x${h}|${p.x.toFixed(2)},${p.y.toFixed(2)},${p.z.toFixed(2)}|${q.x.toFixed(4)},${q.y.toFixed(4)},${q.z.toFixed(4)},${q.w.toFixed(4)}|${popoverUserScale.toFixed(3)}|${hoveredSegmentId || ''}|${selectedSegmentId || ''}|${visiblePopoverCount}|${popoverOcclusionOn ? 1 : 0}|${sceneryOn ? 1 : 0}`;
    if (!forceOcclusion && !popoverDirty && stateKey === lastPopoverStateKey) return;
    lastPopoverStateKey = stateKey;
    popoverDirty = false;
    let recomputeOcclusion = false;
    if (useOcclusion) {
      const camKey = `${Math.round(p.x * 4)},${Math.round(p.y * 4)},${Math.round(p.z * 4)}|${Math.round(q.x * 200)},${Math.round(q.y * 200)},${Math.round(q.z * 200)},${Math.round(q.w * 200)}`;
      const now = performance.now();
      if (forceOcclusion || camKey !== lastOcclusionCamKey || !occPixels) {
        if (forceOcclusion || now - lastOcclusionCheckMs >= 60 || !occPixels) {
          lastOcclusionCamKey = camKey;
          lastOcclusionCheckMs = now;
          recomputeOcclusion = updateGpuOcclusionDepth();
          if (occlusionSettleTimer) { clearTimeout(occlusionSettleTimer); occlusionSettleTimer = null; }
        } else if (!occlusionSettleTimer) {
          occlusionSettleTimer = setTimeout(() => {
            occlusionSettleTimer = null;
            updatePopoverPositions(true);
          }, 80);
        }
      }
    }

    const uniformScale = popoverUserScale;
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
      if (useOcclusion) {
        let occluded = segmentOcclusionCache.get(segId);
        if (recomputeOcclusion || occluded === undefined) {
          occluded = isSegmentOccludedByGpuDepth(segId);
          segmentOcclusionCache.set(segId, occluded);
        }
        if (occluded) {
          el.style.display = 'none';
          continue;
        }
      }
      const isHovered = segId === hoveredSegmentId;
      const compact = !isHovered;
      el.classList.toggle('is-compact', compact);
      el.classList.toggle('is-hovered', isHovered);
      el.style.display = '';
      el.style.left = `${x.toFixed(1)}px`;
      el.style.top = `${y.toFixed(1)}px`;
      el.style.transform = `translate(-50%, calc(-100% - 6px)) scale(${uniformScale.toFixed(3)})`;
    }
  }

  async function applyTrace(trace, loadToken) {
    if (loadToken !== undefined && loadToken !== traceLoadToken) return;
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
      if (loadToken !== undefined && loadToken !== traceLoadToken) return;
    }
    aggregateTraceBySegment(trace);
    rebuildTrajectory3D(trace);
    applyHeatmapMetric();
    fitHeatmap2D();
    if (viewMode === '2d') drawHeatmap2D();
    void rebuildKartGhosts(trace);
    setLoading(false);
  }

  async function loadTraceFromUrl(url) {
    const token = ++traceLoadToken;
    if (traceLoadAbort) {
      try { traceLoadAbort.abort(); } catch { /* ignore */ }
      traceLoadAbort = null;
    }
    currentTraceUrl = url;
    const cached = traceCache.get(url);
    if (cached) {
      traceCache.delete(url);
      traceCache.set(url, cached);
      await applyTrace(cached, token);
      return;
    }
    const controller = new AbortController();
    traceLoadAbort = controller;
    setLoading(true, '트레이스 불러오는 중', url);
    try {
      const resp = await fetch(url, { signal: controller.signal });
      if (!resp.ok) throw new Error(`트레이스 로드 실패: HTTP ${resp.status}`);
      const data = await resp.json();
      if (token !== traceLoadToken) return;
      if (traceCache.has(url)) traceCache.delete(url);
      traceCache.set(url, data);
      while (traceCache.size > TRACE_CACHE_MAX) {
        traceCache.delete(traceCache.keys().next().value);
      }
      await applyTrace(data, token);
    } catch (err) {
      if (err?.name === 'AbortError' || token !== traceLoadToken) return;
      throw err;
    } finally {
      if (traceLoadAbort === controller) traceLoadAbort = null;
    }
  }

  function ensureTraceSelectOption(sel, url, label = url) {
    if (!sel || !url) return;
    if (![...sel.options].some(o => o.value === url)) {
      const opt = document.createElement('option');
      opt.value = url;
      opt.textContent = label;
      sel.appendChild(opt);
    }
    sel.value = url;
  }

  async function refreshTraceList(autoLoadFirst = false) {
    const sel = $('traceSelect');
    const queryTrace = autoLoadFirst ? new URLSearchParams(location.search).get('trace') : null;
    let queryLoadPromise = null;
    if (queryTrace) {
      ensureTraceSelectOption(sel, queryTrace);
      queryLoadPromise = loadTraceFromUrl(queryTrace).catch(err => {
        setLoading(true, '3D 맵/트레이스 로드 실패', String(err.message || err), { spinning: false, showActions: true });
      });
    }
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
      if (!items.length && !queryTrace && !currentTraceUrl) {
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
      if (queryTrace) {
        ensureTraceSelectOption(sel, currentTraceUrl || queryTrace);
      } else if (autoLoadFirst && items.length) {
        const target = items[0].url;
        sel.value = target;
        try {
          await loadTraceFromUrl(target);
        } catch (err) {
          setLoading(true, '3D 맵/트레이스 로드 실패', String(err.message || err), { spinning: false, showActions: true });
        }
      } else if (currentTraceUrl) {
        ensureTraceSelectOption(sel, currentTraceUrl);
      }
    } catch (err) {
      if (!queryTrace) {
        sel.innerHTML = '<option value="">트레이스 목록 로드 실패</option>';
        setLoading(true, '트레이스 목록 확인 실패', String(err.message || err), { spinning: false, showActions: true });
      }
    }
    if (queryLoadPromise) await queryLoadPromise;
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
      ensureTraceSelectOption($('traceSelect'), data.trace.url, data.trace.label || data.trace.url);
      void refreshTraceList(false);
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
    const token = ++traceLoadToken;
    if (traceLoadAbort) {
      try { traceLoadAbort.abort(); } catch { /* ignore */ }
      traceLoadAbort = null;
    }
    try {
      const data = JSON.parse(await file.text());
      currentTraceUrl = '';
      await applyTrace(data, token);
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
    hm2dBaseVersion++;
    renderNeeded = true;
    if (viewMode === '2d') drawHeatmap2D();
  });

  $('btnPopoversAll').addEventListener('click', () => {
    popoversAllOn = !popoversAllOn;
    hiddenPopovers.clear();
    pinnedPopovers.clear();
    updateToggleButton($('btnPopoversAll'), '팝오버 전체', popoversAllOn);
    hm2dBaseVersion++;
    syncPopoverVisibility();
    if (viewMode === '2d') drawHeatmap2D();
  });

  const popScaleInput = $('popoverScale');
  const popScaleVal = $('popoverScaleVal');
  if (popScaleInput) {
    popScaleInput.value = popoverUserScale.toFixed(1);
    if (popScaleVal) popScaleVal.textContent = `${Math.round(popoverUserScale * 100)}%`;
    const onPopScaleChange = () => {
      const v = Math.max(0.3, Math.min(2.5, Number(popScaleInput.value) || 1.0));
      popoverUserScale = v;
      if (popScaleVal) popScaleVal.textContent = `${Math.round(v * 100)}%`;
      try { localStorage.setItem('hm_popover_scale', v.toFixed(1)); } catch { /* ignore */ }
      updatePopoverPositions();
    };
    popScaleInput.addEventListener('input', onPopScaleChange);
    popScaleInput.addEventListener('change', onPopScaleChange);
  }

  const btnOcc = $('btnPopoverOcclusion');
  if (btnOcc) {
    updateToggleButton(btnOcc, '가림 숨김(GPU·실험)', popoverOcclusionOn);
    btnOcc.addEventListener('click', () => {
      popoverOcclusionOn = !popoverOcclusionOn;
      updateToggleButton(btnOcc, '가림 숨김(GPU·실험)', popoverOcclusionOn);
      try { localStorage.setItem('hm_popover_occlusion_gpu', popoverOcclusionOn ? '1' : '0'); } catch { /* ignore */ }
      segmentOcclusionCache.clear();
      lastOcclusionCamKey = '';
      updatePopoverPositions(true);
    });
  }

  $('btnTrajectory').addEventListener('click', () => {
    trajectoryOn = !trajectoryOn;
    updateToggleButton($('btnTrajectory'), '주행 궤적', trajectoryOn);
    if (trajectoryGroup) trajectoryGroup.visible = trajectoryOn;
    renderNeeded = true;
  });

  $('btnKartGhosts')?.addEventListener('click', () => {
    kartGhostsOn = !kartGhostsOn;
    updateToggleButton($('btnKartGhosts'), '카트 배치', kartGhostsOn);
    void rebuildKartGhosts(currentTrace);
  });

  const applyKartInterval = () => {
    const input = $('kartIntervalMs');
    if (!input) return;
    let val = Number(input.value);
    if (!Number.isFinite(val)) val = 1000;
    val = Math.max(5, Math.min(5000, Math.round(val / 5) * 5));
    input.value = String(val);
    if (val !== kartIntervalMs) {
      kartIntervalMs = val;
      void rebuildKartGhosts(currentTrace);
    }
  };
  $('kartIntervalMs')?.addEventListener('change', applyKartInterval);
  $('kartIntervalMs')?.addEventListener('keydown', e => { if (e.key === 'Enter') applyKartInterval(); });

  $('btnScenery').addEventListener('click', () => {
    sceneryOn = !sceneryOn;
    updateToggleButton($('btnScenery'), '게임 배경', sceneryOn);
    segmentOcclusionCache.clear();
    lastOcclusionCamKey = '';
    renderNeeded = true;
    updatePopoverPositions(true);
  });

  const canvas2d = $('heatmap2dCanvas');
  const tip2d = $('heatmap2dTip');
  const btnMode3D = $('btnMode3D');
  const btnMode2D = $('btnMode2D');
  const hintEl = $('hmHint');

  function compute2DBounds() {
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const mesh of segmentMeshes.values()) {
      const bb = mesh.geometry?.boundingBox;
      if (!bb) continue;
      if (bb.min.x < minX) minX = bb.min.x;
      if (bb.max.x > maxX) maxX = bb.max.x;
      if (bb.min.z < minZ) minZ = bb.min.z;
      if (bb.max.z > maxZ) maxZ = bb.max.z;
    }
    for (const s of hm2dCache.steps) {
      const sx = Number(s.x), sz = Number(s.y);
      if (sx < minX) minX = sx;
      if (sx > maxX) maxX = sx;
      if (sz < minZ) minZ = sz;
      if (sz > maxZ) maxZ = sz;
    }
    if (!Number.isFinite(minX)) return { minX: -50, maxX: 50, minZ: -50, maxZ: 50 };
    return { minX, maxX, minZ, maxZ };
  }

  function fitHeatmap2D() {
    if (!canvas2d) return;
    const w = Math.max(1, viewport.clientWidth);
    const h = Math.max(1, viewport.clientHeight);
    const padX = 56, padTop = 68, padBottom = 118;
    const availW = Math.max(80, w - padX * 2);
    const availH = Math.max(80, h - padTop - padBottom);
    const b = compute2DBounds();
    const spanX = Math.max(10, b.maxX - b.minX);
    const spanZ = Math.max(10, b.maxZ - b.minZ);
    hm2dScale = Math.min(availW / spanX, availH / spanZ);
    const cx = (b.minX + b.maxX) * 0.5;
    const cz = (b.minZ + b.maxZ) * 0.5;
    hm2dOffsetX = w * 0.5 - cx * hm2dScale;
    hm2dOffsetY = padTop + availH * 0.5 - cz * hm2dScale;
  }

  function worldTo2D(wx, wz) {
    return [wx * hm2dScale + hm2dOffsetX, wz * hm2dScale + hm2dOffsetY];
  }

  function drawHeatmap2D(hoverOnly = false) {
    if (!canvas2d || viewMode !== '2d') return;
    const w = Math.max(1, viewport.clientWidth);
    const h = Math.max(1, viewport.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(w * dpr), ch = Math.round(h * dpr);
    if (canvas2d.width !== cw || canvas2d.height !== ch) {
      canvas2d.width = cw;
      canvas2d.height = ch;
    }
    const { steps, metric, minV, denom } = hm2dCache;
    const baseKey = `${cw}x${ch}|${hm2dScale.toFixed(5)}|${hm2dOffsetX.toFixed(2)}|${hm2dOffsetY.toFixed(2)}|${heatmapAllOn ? 1 : 0}|${popoversAllOn ? 1 : 0}|${hm2dBaseVersion}`;
    if (!hm2dBaseCanvas) {
      hm2dBaseCanvas = document.createElement('canvas');
    }
    if (!hoverOnly || hm2dBaseKey !== baseKey) {
      if (hm2dBaseCanvas.width !== cw || hm2dBaseCanvas.height !== ch) {
        hm2dBaseCanvas.width = cw;
        hm2dBaseCanvas.height = ch;
      }
      const bctx = hm2dBaseCanvas.getContext('2d');
      bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      bctx.clearRect(0, 0, w, h);
      bctx.fillStyle = '#0b111c';
      bctx.fillRect(0, 0, w, h);

      // Subtle grid
      const gridWorld = hm2dScale > 6 ? 10 : hm2dScale > 1.5 ? 50 : 100;
      const gridPx = gridWorld * hm2dScale;
      if (gridPx >= 18) {
        bctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
        bctx.lineWidth = 1;
        bctx.beginPath();
        const startX = ((hm2dOffsetX % gridPx) + gridPx) % gridPx;
        const startY = ((hm2dOffsetY % gridPx) + gridPx) % gridPx;
        for (let x = startX; x < w; x += gridPx) { bctx.moveTo(x, 0); bctx.lineTo(x, h); }
        for (let y = startY; y < h; y += gridPx) { bctx.moveTo(0, y); bctx.lineTo(w, y); }
        bctx.stroke();
      }

      // 1. Track road surface footprint from segmentMeshes
      bctx.fillStyle = 'rgba(51, 65, 85, 0.42)';
      bctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
      bctx.lineWidth = 0.8;
      for (const mesh of segmentMeshes.values()) {
        const posAttr = mesh.geometry?.attributes?.position;
        if (!posAttr) continue;
        bctx.beginPath();
        for (let i = 0; i + 2 < posAttr.count; i += 3) {
          const [x0, y0] = worldTo2D(posAttr.getX(i), posAttr.getZ(i));
          const [x1, y1] = worldTo2D(posAttr.getX(i + 1), posAttr.getZ(i + 1));
          const [x2, y2] = worldTo2D(posAttr.getX(i + 2), posAttr.getZ(i + 2));
          bctx.moveTo(x0, y0);
          bctx.lineTo(x1, y1);
          bctx.lineTo(x2, y2);
          bctx.closePath();
        }
        bctx.fill();
      }

      // 2. Per-step 2D driving-corridor heatmap
      if (heatmapAllOn && steps.length >= 2) {
        const lineW = Math.max(3, Math.min(18, 2.8 * hm2dScale));
        bctx.lineCap = 'round';
        bctx.lineJoin = 'round';
        bctx.globalAlpha = 0.86;
        for (let i = 0; i < steps.length - 1; i++) {
          const a = steps[i], b = steps[i + 1];
          const dx = b.x - a.x, dz = b.y - a.y;
          if (dx * dx + dz * dz > 900) continue; // skip respawn teleports
          const [x0, y0] = worldTo2D(a.x, a.y);
          const [x1, y1] = worldTo2D(b.x, b.y);
          const v = (stepMetricValue(a, metric) + stepMetricValue(b, metric)) * 0.5;
          bctx.strokeStyle = rampCss((v - minV) / denom);
          bctx.lineWidth = lineW;
          bctx.beginPath();
          bctx.moveTo(x0, y0);
          bctx.lineTo(x1, y1);
          bctx.stroke();
        }
        bctx.globalAlpha = 1.0;

        // Wall contact markers
        bctx.fillStyle = '#ef4444';
        for (let i = 0; i < steps.length; i++) {
          if (!steps[i].wall) continue;
          const [wx, wy] = worldTo2D(steps[i].x, steps[i].y);
          bctx.beginPath();
          bctx.arc(wx, wy, Math.max(2.5, Math.min(5, lineW * 0.45)), 0, Math.PI * 2);
          bctx.fill();
        }

        // Start & Finish markers
        const [sx, sy] = worldTo2D(steps[0].x, steps[0].y);
        bctx.fillStyle = '#22c55e';
        bctx.beginPath(); bctx.arc(sx, sy, 5.5, 0, Math.PI * 2); bctx.fill();
        bctx.strokeStyle = '#ffffff'; bctx.lineWidth = 1.5; bctx.stroke();

        const last = steps[steps.length - 1];
        const [ex, ey] = worldTo2D(last.x, last.y);
        bctx.fillStyle = '#f43f5e';
        bctx.beginPath(); bctx.arc(ex, ey, 5.5, 0, Math.PI * 2); bctx.fill();
        bctx.strokeStyle = '#ffffff'; bctx.lineWidth = 1.5; bctx.stroke();
      }

      // 3. Section anchor labels (if popoversAllOn)
      if (popoversAllOn && segmentStats.size) {
        bctx.font = '600 10.5px sans-serif';
        bctx.textAlign = 'center';
        bctx.textBaseline = 'middle';
        for (const [segId, st] of segmentStats) {
          const anchor = segmentAnchors.get(segId);
          if (!anchor) continue;
          const [ax, ay] = worldTo2D(anchor.x, anchor.z);
          if (ax < -40 || ax > w + 40 || ay < 40 || ay > h - 80) continue;
          const shortId = segId.includes(':') ? segId.split(':').pop() : segId;
          const txt = `${shortId} (${fmt(st[metric], 2)})`;
          const tw = bctx.measureText(txt).width + 10;
          bctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
          bctx.strokeStyle = st._colorCss || 'rgba(148,163,184,0.4)';
          bctx.lineWidth = 1;
          bctx.beginPath();
          bctx.roundRect?.(ax - tw * 0.5, ay - 9, tw, 18, 5);
          if (!bctx.roundRect) bctx.rect(ax - tw * 0.5, ay - 9, tw, 18);
          bctx.fill();
          bctx.stroke();
          bctx.fillStyle = '#e2e8f0';
          bctx.fillText(txt, ax, ay);
        }
      }
      hm2dBaseKey = baseKey;
    }

    const ctx = canvas2d.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(hm2dBaseCanvas, 0, 0, w, h);

    // 4. Hovered step highlight
    if (hm2dHoverIdx >= 0 && hm2dHoverIdx < steps.length) {
      const hs = steps[hm2dHoverIdx];
      const [hx, hy] = worldTo2D(hs.x, hs.y);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, hy, 7, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function update2DTooltip(e) {
    if (!tip2d || viewMode !== '2d' || !hm2dCache.steps.length) {
      if (tip2d) tip2d.hidden = true;
      return;
    }
    const rect = canvas2d.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let bestIdx = -1, bestD2 = 22 * 22;
    const steps = hm2dCache.steps;
    for (let i = 0; i < steps.length; i++) {
      const [sx, sy] = worldTo2D(steps[i].x, steps[i].y);
      const dx = sx - mx, dy = sy - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
    }
    if (bestIdx !== hm2dHoverIdx) {
      hm2dHoverIdx = bestIdx;
      drawHeatmap2D(true);
    }
    if (bestIdx < 0) {
      tip2d.hidden = true;
      return;
    }
    const s = steps[bestIdx];
    const segId = (s.section !== undefined && s.section >= 0) ? (sectionToSegment.get(Number(s.section)) || `S${s.section}`) : '-';
    const absErr = Math.abs(Number(s.pred_value || 0) - Number(s.normalized_return || 0));
    tip2d.innerHTML = `
      <div class="hm-2d-tip-head"><span>${segId}</span><span class="hm-muted">${fmt((s.time_ms ?? bestIdx * 32) / 1000, 2)}s</span></div>
      <div class="hm-2d-tip-grid">
        <div class="hm-2d-tip-cell"><span class="k">예상 V</span><span class="v">${fmt(s.pred_value, 2)}</span></div>
        <div class="hm-2d-tip-cell"><span class="k">리턴 G</span><span class="v">${fmt(s.normalized_return, 2)}</span></div>
        <div class="hm-2d-tip-cell"><span class="k">분포 σ</span><span class="v">${fmt(s.pred_std, 2)}</span></div>
        <div class="hm-2d-tip-cell"><span class="k">오차 |V-G|</span><span class="v">${fmt(absErr, 2)}</span></div>
        <div class="hm-2d-tip-cell"><span class="k">속도</span><span class="v">${fmt(s.speed_kmh, 0)} km/h</span></div>
        <div class="hm-2d-tip-cell"><span class="k">벽 충돌</span><span class="v">${s.wall ? '충돌' : '-'}</span></div>
      </div>
    `;
    tip2d.hidden = false;
    const tw = tip2d.offsetWidth || 190;
    const th = tip2d.offsetHeight || 120;
    const tx = Math.min(rect.width - tw - 12, Math.max(12, mx + 14));
    const ty = Math.min(rect.height - th - 96, Math.max(52, my - th * 0.5));
    tip2d.style.left = `${tx.toFixed(0)}px`;
    tip2d.style.top = `${ty.toFixed(0)}px`;
  }

  if (canvas2d) {
    canvas2d.addEventListener('pointerdown', e => {
      if (viewMode !== '2d') return;
      hm2dDrag = { pointerId: e.pointerId, x: e.clientX, y: e.clientY, ox: hm2dOffsetX, oy: hm2dOffsetY };
      try { canvas2d.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    });
    canvas2d.addEventListener('pointermove', e => {
      if (viewMode !== '2d') return;
      if (hm2dDrag && e.pointerId === hm2dDrag.pointerId) {
        hm2dOffsetX = hm2dDrag.ox + (e.clientX - hm2dDrag.x);
        hm2dOffsetY = hm2dDrag.oy + (e.clientY - hm2dDrag.y);
        drawHeatmap2D();
        return;
      }
      update2DTooltip(e);
    });
    const end2dDrag = e => {
      if (!hm2dDrag || e.pointerId !== hm2dDrag.pointerId) return;
      try { canvas2d.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
      hm2dDrag = null;
    };
    canvas2d.addEventListener('pointerup', end2dDrag);
    canvas2d.addEventListener('pointercancel', end2dDrag);
    canvas2d.addEventListener('pointerleave', () => {
      hm2dHoverIdx = -1;
      if (tip2d) tip2d.hidden = true;
      drawHeatmap2D(true);
    });
    canvas2d.addEventListener('wheel', e => {
      if (viewMode !== '2d' || !e.deltaY) return;
      e.preventDefault();
      const rect = canvas2d.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      const nextScale = Math.max(0.08, Math.min(40, hm2dScale * factor));
      const ratio = nextScale / hm2dScale;
      hm2dOffsetX = mx - (mx - hm2dOffsetX) * ratio;
      hm2dOffsetY = my - (my - hm2dOffsetY) * ratio;
      hm2dScale = nextScale;
      drawHeatmap2D();
    }, { passive: false });
    new ResizeObserver(() => { if (viewMode === '2d') drawHeatmap2D(); }).observe(viewport);
  }

  function setViewMode(mode) {
    const next = mode === '2d' ? '2d' : '3d';
    if (viewMode === next) return;
    viewMode = next;
    const is2D = viewMode === '2d';
    if (btnMode3D) { btnMode3D.classList.toggle('is-active', !is2D); btnMode3D.setAttribute('aria-selected', String(!is2D)); }
    if (btnMode2D) { btnMode2D.classList.toggle('is-active', is2D); btnMode2D.setAttribute('aria-selected', String(is2D)); }
    if (canvas2d) canvas2d.hidden = !is2D;
    if (tip2d && !is2D) tip2d.hidden = true;
    if (popoverLayer) popoverLayer.style.display = is2D ? 'none' : '';
    if (hintEl) {
      hintEl.textContent = is2D
        ? '드래그: 2D 이동 · 휠: 줌 · 경로 호버: 틱별 크리틱 상세'
        : '좌클릭 드래그: 회전 · 우클릭 드래그: 이동 · 휠: 줌 · 노면 클릭: 구간 팝오버 토글';
    }
    if (is2D) {
      fitHeatmap2D();
      drawHeatmap2D();
    } else {
      renderNeeded = true;
      updatePopoverPositions(true);
    }
    try {
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: 'heatmap-mode-changed', mode: viewMode }, '*');
      }
    } catch {}
  }
  btnMode3D?.addEventListener('click', () => setViewMode('3d'));
  btnMode2D?.addEventListener('click', () => setViewMode('2d'));
  window.addEventListener('message', (event) => {
    const msg = event?.data;
    if (msg && msg.type === 'heatmap-set-mode' && (msg.mode === '2d' || msg.mode === '3d')) {
      setViewMode(msg.mode);
    }
    if (msg && msg.type === 'heatmap-load-trace' && typeof msg.url === 'string' && msg.url) {
      if (event.origin !== window.location.origin) return;
      ensureTraceSelectOption($('traceSelect'), msg.url);
      void loadTraceFromUrl(msg.url).catch(err => {
        setLoading(true, '로드 오류', String(err.message || err), { spinning: false, showActions: true });
      });
      void refreshTraceList(false);
    }
  });
  const initMode = new URLSearchParams(window.location.search).get('mode');
  if (initMode === '2d') setViewMode('2d');

  $('btnOverview').addEventListener('click', () => {
    if (viewMode === '2d') { fitHeatmap2D(); drawHeatmap2D(); }
    else frameOverview();
  });

  void refreshTraceList(true);
}

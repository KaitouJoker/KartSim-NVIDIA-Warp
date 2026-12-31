import {
  Box3, BufferGeometry, Color, DoubleSide, EdgesGeometry, Float32BufferAttribute,
  Group, Line, LineBasicMaterial, LineDashedMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial,
  PerspectiveCamera, Plane, Points, PointsMaterial, Quaternion, Raycaster, Scene, Spherical, SRGBColorSpace, Vector2, Vector3, WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Tr } from '@game/generated/library.js';
import { ha, e4, yo, jm } from '@game/generated/formats.js';
import { ul } from '@game/generated/vehicle.js';
import { _L, kv } from '@game/generated/world.js';
import { installWorldOverrides } from '@game/world/install.ts';
import { disposeTrackWorld } from '@game/world/dispose.ts';
import { sectionBounds, segmentLabel, validateReference } from './section-data.mjs';
import { buildSectionSurface, constrainSurfaceByWalls } from './section-surface.mjs';
import { analyzeRouteTopology, sectionGateLayout } from './section-route.mjs';
import { mountSectionTopology } from './section-topology.mjs';
import { createRuntimeReference } from './section-runtime.mjs';
import { resolveViewerTrack } from './section-catalog.mjs';
import { createDiagnosticReport, auditSectionSurface, auditNativeRuntime } from './section-diagnostics.mjs';
import { abortError } from './section-service.mjs';
import { createWallIndex } from './section-walls.mjs';
import { createRampJumpAnalyzer } from './section-jumps.mjs';
import { auditWallCoverage } from './section-coverage-audit.mjs';
import { processSections } from './section-work.mjs';
import { createWallEditor } from './wall-editor.mjs';
import { createShortcutEditor } from './shortcut-editor.mjs';

export function createSectionViewer({ root, signal, emit = () => {} }) {
const document = root.ownerDocument ?? root, window = document.defaultView;
const $ = id => root.querySelector(`#${id}`);
const cleanups = [];
let stopped = false, disposed = false, frameHandle = null, resizeObserver, debug;
function listen(target, type, listener, options) {
  target.addEventListener(type, listener, options);
  cleanups.push(() => target.removeEventListener(type, listener, options));
}
function assertActive() { if (stopped || signal?.aborted) throw abortError(); }
function stop() {
  stopped = true;
  if (frameHandle !== null) window.cancelAnimationFrame(frameHandle);
  frameHandle = null;
}
if (signal) listen(signal, 'abort', stop, { once: true });
let TRACK;
const TICK = 10000; // Freeze scenery animation while inspecting a segment.
const CAMERA_TRANSITION_MS = 650;
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const PALETTE = ['#36b6b5', '#5293d8', '#ab83cf', '#de8a76', '#c5ad4f', '#73aa68'];
let reference, map, world, renderer, camera, controls, scene, overlay;
let triangles = [], selected, selectedBounds, view = 'overview', renderNeeded = true;
let renderedFrames = 0, lastDrawCalls = 0, lastGameTriangles = 0;
let renderedWidth = 0, renderedHeight = 0;
let sliceCeiling = Infinity;
let selectionMesh, candidateMesh, selectedSurface, routeTopology, selectedGateLayout, topologyView;
let cameraTransition;
let viewerCatalog, loadingStage = 'catalog';
let wallIndex, wallPromise, wallReady = false, wallUpdating = false, wallEditor, shortcutEditor;
let wallGizmoDragging = false, shortcutGizmoDragging = false;
let lastClickedCoord = null;
let jumpAnalyzer, selectedJumps = { routes: [], patches: [], skipped: null };
const diagnostics = createDiagnosticReport();
const report = () => ({ track: TRACK, stage: loadingStage, modelPath: map?.path,
  provenance: reference?.provenance ? structuredClone(reference.provenance) : null, issues: diagnostics.snapshot() });
const surfaceCache = new Map();
const pickMeshes = new Map();
const wallSurfaceCache = new Map(), wallPickMeshes = new Map();
const wallsActive = () => wallReady && $('walls').checked;
const sliceUniforms = {
  viewerSliceEnabled: { value: false },
  viewerSliceCeiling: { value: 0 },
  viewerInverseViewProjection: { value: new Matrix4() },
  viewerDrawingSize: { value: new Vector2() },
};
const meshes = new Map(), buttons = new Map(), segmentIndex = new Map();
const markers = new Group();
const raycaster = new Raycaster();
const pointer = new Vector2();
const viewport = $('viewport');

function progress(title, detail = '') {
  assertActive();
  $('load-title').textContent = title;
  $('load-detail').textContent = detail;
  emit('progress', { stage: loadingStage, title, detail });
}

function renderDiagnostics() {
  const issues = diagnostics.snapshot();
  $('diagnostics-summary').textContent = `로드 진단 · 선택 가능 트랙 ${viewerCatalog?.tracks.length ?? 0}개 · ` +
    `안내 ${issues.filter(i => i.severity === 'warning').length}건 · 건너뜀 ${issues.filter(i => i.severity === 'skip').length}건` +
    (issues.some(i => i.severity === 'fatal') ? ' · 로드 오류' : '');
  const list = $('diagnostics-list');
  list.replaceChildren();
  for (const issue of issues) {
    const item = document.createElement('li');
    const label = { fatal: '오류', skip: '건너뜀', warning: '안내', info: '설명' }[issue.severity];
    const text = document.createElement('span');
    text.textContent = `${label} [${issue.code}] ${issue.message}`;
    item.append(text);
    for (const id of issue.sections.slice(0, 12)) {
      const button = document.createElement('button');
      button.type = 'button'; button.textContent = segmentLabel(id);
      button.disabled = !buttons.has(id) || !selectionMesh;
      button.addEventListener('click', () => selectSegment(id, true, 'diagnostic'));
      item.append(button);
    }
    if (issue.sections.length > 12) item.append(` 외 총 ${issue.sections.length}개 구간 (전체 목록은 읽기 전용 리포트 참고)`);
    list.append(item);
  }
  emit('diagnostics', { stage: loadingStage, issues });
}

function isVisible(object) {
  for (let o = object; o; o = o.parent) if (!o.visible) return false;
  return true;
}

function isSliceActive() {
  return Boolean(selected) && $('slice').checked &&
    !(selectedGateLayout?.finishTail && $('remote-gates').checked);
}

function geometryFor(points) {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(points.flat(), 3));
  geometry.computeBoundingSphere();
  return geometry;
}

function enableHeightSlice(material) {
  // The game uses custom shaders, so Three's built-in clipping chunks are absent.
  // Reconstruct world height from depth; this affects only this viewer's GPU draws.
  const original = material.onBeforeCompile;
  const cacheKey = material.customProgramCacheKey();
  material.onBeforeCompile = function(shader, renderer) {
    original.call(this, shader, renderer);
    Object.assign(shader.uniforms, sliceUniforms);
    // RawShaderMaterial may declare its default precision later in the source.
    // Our prepended uniforms must therefore specify their own float precision.
    shader.fragmentShader = `uniform bool viewerSliceEnabled;
      uniform highp float viewerSliceCeiling;
      uniform highp mat4 viewerInverseViewProjection;
      uniform highp vec2 viewerDrawingSize;\n` + shader.fragmentShader.replace(
      /void\s+main\s*\(\s*(?:void)?\s*\)\s*\{/,
      `void main() {
        if (viewerSliceEnabled) {
          vec4 viewerWorld = viewerInverseViewProjection * vec4(
            gl_FragCoord.xy / viewerDrawingSize * 2.0 - 1.0, gl_FragCoord.z * 2.0 - 1.0, 1.0);
          if (viewerWorld.y / viewerWorld.w > viewerSliceCeiling) discard;
        }`,
    );
  };
  material.customProgramCacheKey = () => `${cacheKey}:viewer-height-slice-v2`;
  material.needsUpdate = true;
}

async function buildRoadOverlay() {
  const groups = new Map();
  const livePartition = reference.surfacePartition.method === 'runtime-gate-clipped';
  // Both data sources use the same generic local-surface estimator for selection.
  await processSections(reference.segments, segment => {
    const reachable = routeTopology.reachable.has(segment.sectionIds[0]);
    const context = { afterFinal: routeTopology.afterFinal.has(segment.sectionIds[0]) };
    const layout = sectionGateLayout(segment, map.data.sections[segment.sectionIds[0]], context);
    let surface = { patches: [], points: [], sourceTriangleCount: 0, area: 0, guideExtended: false, endpointCapped: false };
    if (reachable) {
      try { surface = buildSectionSurface(segment, triangles, map.data.sections[segment.sectionIds[0]], context); }
      catch (error) {
        surface.skipped = 'SURFACE_ESTIMATION_FAILED';
        diagnostics.add({ code: surface.skipped, severity: 'skip', message: String(error.message), sections: [segment.id] });
      }
    }
    if (surface.points.length > 100000 || (surface.candidatePatches?.length ?? 0) > 10000)
      surface = { patches: [], points: [], sourceTriangleCount: 0, area: 0,
        guideExtended: false, endpointCapped: false, skipped: 'SURFACE_VERTEX_BUDGET' };
    auditSectionSurface(diagnostics, segment, layout, surface, reachable);
    surfaceCache.set(segment.id, surface);
    if (livePartition) groups.set(segment.id, surface.points);
  }, { assertActive, maxBatch: 8, onProgress: (done, total) =>
    progress('구간 노면 추정 중', `${done} / ${total} · 불확실한 항목은 로드 진단에 기록됩니다`) });
  reference.surfacePartition.patches.forEach((patch, index) => {
    const id = patch.segmentId ?? null;
    if (!groups.has(id)) groups.set(id, []);
    const t = triangles[index];
    // Use live full-precision collision vertices; JSON supplies only estimated ownership.
    groups.get(id).push(...[t.a, t.b, t.c].map(p => [p.x, p.y, p.z]));
  });
  for (const [id, points] of groups) {
    const material = new MeshBasicMaterial({
      color: id ? PALETTE[segmentIndex.get(id) % PALETTE.length] : '#94a8aa',
      side: DoubleSide, transparent: true, opacity: 0.25, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
    });
    enableHeightSlice(material);
    const mesh = new Mesh(geometryFor(points), material);
    mesh.userData.segmentId = id;
    mesh.renderOrder = id ? 2 : 1;
    meshes.set(id, mesh);
    overlay.add(mesh);
  }
  const selectionMaterial = new MeshBasicMaterial({
    color: '#ffb638', side: DoubleSide, transparent: true, opacity: 0.78, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5,
  });
  enableHeightSlice(selectionMaterial);
  for (const segment of reference.segments) {
    const surface = surfaceCache.get(segment.id);
    const pickMesh = new Mesh(geometryFor(surface.points), selectionMaterial);
    pickMesh.userData.segmentId = segment.id;
    pickMeshes.set(segment.id, pickMesh);
  }
  selectionMesh = new Mesh(pickMeshes.get(reference.startSegment).geometry, selectionMaterial);
  selectionMesh.renderOrder = 4;
  overlay.add(selectionMesh);
  const candidateMaterial = new MeshBasicMaterial({ color: '#df7900', wireframe: true,
    transparent: true, opacity: .88, depthTest: false, depthWrite: false });
  enableHeightSlice(candidateMaterial);
  candidateMesh = new Mesh(geometryFor([]), candidateMaterial);
  candidateMesh.renderOrder = 5;
  overlay.add(candidateMesh);
  overlay.add(markers);
  if ($('walls').checked) await prepareWallSurfaces();
}

async function prepareWallSurfaces() {
  if (wallReady) return;
  if (wallPromise) return wallPromise;
  wallUpdating = true;
  wallPromise = (async () => {
    wallIndex ??= createWallIndex(map.data.collisionTriangles);
    await processSections(reference.segments, segment => {
      const original = surfaceCache.get(segment.id);
      let surface;
      try {
        surface = constrainSurfaceByWalls(original, segment, wallIndex, map.data.sections[segment.sectionIds[0]],
          { afterFinal: routeTopology.afterFinal.has(segment.sectionIds[0]) });
      } catch (error) {
        surface = { ...original, wallConstraintSkipped: 'WALL_ESTIMATE_FAILED' };
        diagnostics.add({ code: surface.wallConstraintSkipped, severity: 'skip', stage: 'walls',
          message: error.message, sections: [segment.id] });
      }
      if (surface.wallConstraintSkipped) diagnostics.add({ code: surface.wallConstraintSkipped,
        severity: 'skip', stage: 'walls', sections: [segment.id],
        message: '이 구간의 벽 제약 계산을 건너뛰고 기존 커버리지를 유지했습니다. 계산 실패를 주행 불가 도로로 해석하지 않습니다.' });
      if (surface.wallNarrowConnections) diagnostics.add({ code: 'WALL_NARROW_CONNECTION',
        severity: 'warning', stage: 'walls', sections: [segment.id],
        message: '좁은 면으로만 연결된 영역이 있습니다. 벽 모드에서는 0.25 m 지지 임계값으로 좁은 가장자리를 유지하되 이를 통해 확장하지 않습니다. 좁은 연결부의 통행 가능 여부는 미확인이며 임계값은 카트 통과 폭이 아닙니다.' });
      if (!surface.wallConstraintSkipped) {
        const layout=sectionGateLayout(segment,map.data.sections[segment.sectionIds[0]],
          {afterFinal:routeTopology.afterFinal.has(segment.sectionIds[0])});
        surface.wallCoverageAudit=auditWallCoverage(original,surface,layout.frames);
        for (const code of surface.wallCoverageAudit.issues) diagnostics.add({code,
          severity:code==='WALL_AUDIT_SAMPLE_BUDGET'?'skip':'warning',stage:'walls',sections:[segment.id],
          message:code==='WALL_GUIDE_COVERAGE_LOSS'
            ? `벽 제약 적용 후 기존 가이드라인 샘플 ${surface.wallCoverageAudit.lost.length}개가 노면 지지를 잃었습니다. 재확인이 필요하며 장애물을 넘어 자동 보정하지 않았습니다.`
            : '벽 커버리지 자체 점검에서 이상이 발견되었거나 샘플 예산을 초과했습니다. 재확인이 필요하며 이를 근거로 통행 가능을 단정하지 않습니다.'});
      }
      wallSurfaceCache.set(segment.id, surface);
      const geometry = surface.points === original.points || surface.wallConstraintSkipped
        ? pickMeshes.get(segment.id).geometry : geometryFor(surface.points);
      const mesh = new Mesh(geometry, pickMeshes.get(segment.id).material);
      mesh.userData.segmentId = segment.id;
      wallPickMeshes.set(segment.id, mesh);
    }, { assertActive, onProgress: (done, total) =>
      progress('벽 제약 계산 중 (실험)', `${done} / ${total} · 원본 커버리지는 유지되며 스위치를 꺼 복구할 수 있습니다`) });
    assertActive(); wallReady = true;
  })().catch(error => {
    // A failed/aborted batch must not retain a rejected promise or partial GPU
    // geometry. The original cache and shared selection material stay owned by
    // the scene; a later explicit enable can retry from that original cache.
    for (const [id, mesh] of wallPickMeshes) {
      if (mesh.geometry !== pickMeshes.get(id)?.geometry) mesh.geometry.dispose();
    }
    wallPickMeshes.clear(); wallSurfaceCache.clear(); wallPromise = null;
    throw error;
  }).finally(() => { wallUpdating = false; });
  return wallPromise;
}

async function changeWallMode() {
  try {
    if ($('walls').checked && !wallReady) {
      $('loading').hidden = false; $('loading').classList.remove('waiting', 'error');
      $('choose-map').hidden = true;
      await prepareWallSurfaces();
    }
    assertActive();
    if (selected) selectSegment(selected.id, false);
    $('loading').hidden = true;
    renderDiagnostics();
  } catch (error) {
    if (stopped || signal?.aborted) return;
    $('walls').checked = false;
    diagnostics.add({ code: 'WALL_ESTIMATE_FAILED', severity: 'skip', stage: 'walls', message: error.message });
    if (selected) selectSegment(selected.id, false);
    $('loading').hidden = true; renderDiagnostics();
  }
}

function clearMarkers() {
  for (const object of [...markers.children]) {
    markers.remove(object);
    object.geometry?.dispose();
    object.material?.dispose();
  }
}

function gateMarker(gate, color, remote = false) {
  const geometry = geometryFor(gate.triangles3d);
  const mesh = new Mesh(geometry, new MeshBasicMaterial({
    color, opacity: 0.17, transparent: true, side: DoubleSide, depthWrite: false,
  }));
  mesh.renderOrder = 5;
  mesh.userData.gate = true;
  mesh.userData.remoteGate = remote;
  markers.add(mesh);
  const edges = new LineSegments(new EdgesGeometry(geometry), new LineBasicMaterial({
    color, transparent: true, opacity: 0.95, depthTest: true, depthWrite: false,
  }));
  edges.userData.gate = true;
  edges.userData.remoteGate = remote;
  edges.renderOrder = 6;
  markers.add(edges);
}

function updateAppearance() {
  if (!world) return;
  world.group.visible = $('scenery').checked;
  for (const [id, mesh] of meshes) {
    mesh.material.opacity = !$('scenery').checked ? 0.92 : $('colors').checked ? (id ? 0.25 : 0.06) : 0;
    mesh.visible = mesh.material.opacity > 0;
  }
  for (const marker of markers.children)
    marker.visible = !marker.userData.gate || ($('gates').checked &&
      (!marker.userData.remoteGate || $('remote-gates').checked));
  renderNeeded = true;
}

function selectSegment(id, focus = true, source = 'api') {
  if (stopped) return false;
  const next = reference.segments.find(s => s.id === id);
  if (!next) return false;
  const previousId = selected?.id ?? null;
  selected = next;
  selectedSurface = (wallsActive() ? wallSurfaceCache : surfaceCache).get(id);
  const reachable = routeTopology.reachable.has(selected.sectionIds[0]);
  selectedGateLayout = sectionGateLayout(selected, map.data.sections[selected.sectionIds[0]],
    { afterFinal: routeTopology.afterFinal.has(selected.sectionIds[0]) });
  selectedJumps = { routes: [], patches: [], skipped: null };
  if ($('jumps').checked) {
    try {
      jumpAnalyzer ??= createRampJumpAnalyzer({ segments: reference.segments, triangles,
        surfaces: surfaceCache, collisionTriangles: map.data.collisionTriangles });
      selectedJumps = jumpAnalyzer.analyze(selected);
    } catch (error) {
      selectedJumps = { routes: [], patches: [], skipped: 'JUMP_ANALYSIS_FAILED', error: String(error.message) };
    }
    if (selectedJumps.skipped || selectedJumps.routes.length) {
      diagnostics.add({ code: selectedJumps.skipped ?? 'CROSS_SECTION_JUMP_CANDIDATE',
        severity: selectedJumps.skipped ? 'skip' : 'warning', stage: 'jumps', sections: [id],
        message: selectedJumps.skipped ? `구간 점프 탐색을 건너뛰고 기존 커버리지를 유지했습니다. ${selectedJumps.error ?? ''}` :
          '실제 경사로와 하류 노면이 단순 점 탄도 후보 조건을 충족합니다. 유한 점 궤적이 정적 충돌면에 닿지 않았으나 카트, 속도, 체크포인트 통과 및 게임 물리는 검증되지 않았습니다.' });
      renderDiagnostics();
    }
  }
  selectionMesh.geometry = (wallsActive() ? wallPickMeshes : pickMeshes).get(id).geometry;
  selectionMesh.visible = selectedSurface.points.length > 0;
  const candidatePoints = [];
  for (const patch of [...(selectedSurface.candidatePatches ?? []), ...selectedJumps.patches]) {
    const p = patch.vertices3d;
    for (let i = 1; i + 1 < p.length; i++) candidatePoints.push(p[0], p[i], p[i + 1]);
  }
  candidateMesh.geometry.dispose();
  candidateMesh.geometry = geometryFor(candidatePoints);
  candidateMesh.visible = $('side-surfaces').checked && candidatePoints.length > 0;
  const displayFrames = $('raw-samples').checked ? selectedGateLayout.nativeFrames : selectedGateLayout.frames;
  // Keep focus/height tied to the clipped driving surface, excluding road undersides.
  const includeGate = (_, i) => !selectedGateLayout.finishTail ||
    !selectedGateLayout.exits[i].remote || $('remote-gates').checked;
  selectedBounds = sectionBounds({ ...selected, frames3d: displayFrames,
    exitGates: selected.exitGates.filter(includeGate) }, [], []);
  const visibleSurface = candidateMesh.visible ? [...selectedSurface.points, ...candidatePoints,
    ...selectedJumps.routes.flatMap(r => r.path)] : selectedSurface.points;
  for (const p of visibleSurface) for (let k = 0; k < 3; k++) {
    selectedBounds.min[k] = Math.min(selectedBounds.min[k], p[k]);
    selectedBounds.max[k] = Math.max(selectedBounds.max[k], p[k]);
  }
  const surfaceHeights = visibleSurface.map(p => p[1]);
  const measuredHeights = surfaceHeights.length ? surfaceHeights : displayFrames.map(p => p[1]);
  sliceCeiling = Math.max(...measuredHeights) + 2.5;
  for (const [key, button] of buttons) button.setAttribute('aria-current', String(key === id));
  buttons.get(id)?.scrollIntoView({ block: 'nearest' });
  topologyView.select(id);
  $('selected-id').textContent = segmentLabel(id);
  $('engine-id').textContent = String(selected.sectionIds[0]);
  $('length').textContent = `${selected.length.toFixed(1)} m`;
  $('height-label').textContent = surfaceHeights.length ? candidateMesh.visible ? '노면 / 후보 높이 범위' : '노면 높이 범위' : '중심선 샘플 높이';
  $('height').textContent = `${Math.min(...measuredHeights).toFixed(1)} – ${Math.max(...measuredHeights).toFixed(1)} m`;
  $('triangles').textContent = String(selectedSurface.sourceTriangleCount);
  $('selection-note').hidden = selectedSurface.sourceTriangleCount > 0 &&
    !selectedSurface.guideExtended && !selectedSurface.endpointCapped && !selectedSurface.alternateIslands;
  $('selection-note').textContent = selectedSurface.skipped
    ? `이 구간의 노면 추정을 건너뛰었습니다(${selectedSurface.skipped}). 사유는 "로드 진단"에서 확인하며 원본 씬과 경로는 볼 수 있습니다.`
    : selectedSurface.candidateRoutes?.length
    ? `후보 우회로 ${selectedSurface.alternateIslands}개를 발견했으며, 그중 ${selectedSurface.candidateRoutes.length}개에 단절 구간이 있습니다` +
      ` (최대 약 ${Math.max(...selectedSurface.candidateRoutes.flatMap(r => r.gaps.map(g => g.horizontalDistance))).toFixed(1)} m). ` +
      '주황색 메시가 실제 충돌면이며 점선은 단절 관계만 표시합니다. 점프 도달 가능 여부는 미확인이며 가상의 노면이나 토폴로지 엣지를 추가하지 않습니다.'
    : selectedSurface.alternateIslands
    ? `이 구간 입출구를 가로지르는 독립 충돌면 ${selectedSurface.alternateIslands}개를 발견했습니다(주황색 메시가 후보 우회로). 점프 도달 여부나 단일 구간 귀속은 미확인이며 가상 토폴로지 엣지를 추가하지 않습니다.`
    : selectedSurface.sourceTriangleCount === 0
    ? !reachable ? '원본 경로 그래프에서 도달 불가능한 잔여 노드입니다. 샘플과 체크포인트는 유지하되 주행 노면은 할당하지 않습니다.'
      : '현재 입출구와 국소 경로로 확정 가능한 노면이 형성되지 않아 실제 중심선과 입출구만 표시했습니다.'
    : selectedSurface.endpointCapped
    ? '결승선 이후 노면은 입구와 원본 샘플 끝단을 기준으로 절단 추정했습니다. 원거리 토폴로지 게이트는 로컬 강조에서 제외되며 층간 연결을 생성하지 않았습니다.'
    : '원본 중심선 샘플이 출구까지 이어지지 않아 노란색 강조는 입출구와 기존 노면 기준으로 보완 추정했으며, 구간 길이는 원본 샘플 값을 유지합니다.';
  const sampleBreak = selectedGateLayout.sampleBreak;
  $('sample-note').hidden = !sampleBreak;
  $('sample-note').textContent = sampleBreak
    ? `REMOTE_SAMPLE_JUMP: ${sampleBreak.index + 1}번째 원본 샘플이 ${sampleBreak.distance.toFixed(1)} m 급점프해 구간 양단 체크포인트에서 멀어졌습니다. 기본으로 이후 ${sampleBreak.omitted}개 점의 연결과 포커스를 건너뜁니다. 원본 구간 길이는 유지되며 체크하여 전체 샘플을 볼 수 있습니다.` : '';
  $('raw-samples-control').hidden = !sampleBreak;
  $('side-surfaces-control').hidden = !selectedSurface.alternateIslands && !selectedJumps.routes.length;
  const jumpNote = $('jump-note');
  jumpNote.replaceChildren();
  jumpNote.hidden = !$('jumps').checked;
  if ($('jumps').checked) {
    jumpNote.append(selectedJumps.skipped ? `구간 점프 탐색을 건너뛰었습니다 [${selectedJumps.skipped}].` :
      selectedJumps.routes.length ? '구간 점프 후보: 주황색은 실제 경사로와 착지 지점, 점선은 단순 탄도입니다. 카트 물리나 체크포인트 통과는 미검증입니다.' :
      '이 구간에서는 현재 경사로·착지 지점·정적 충돌 조건을 충족하는 구간 점프 후보를 찾지 못했습니다(지름길이 없다는 뜻은 아닙니다).');
    for (const route of selectedJumps.routes) {
      const button = document.createElement('button');
      button.type = 'button'; button.dataset.jumpTarget = route.targetSegment;
      button.textContent = `착지 ${segmentLabel(route.targetSegment)} · ${route.horizontalDistance.toFixed(1)} m`;
      button.title = `계산 가정: 중력 ${route.assumedGravity} m/s², 경사 접선 방향 도약, 수평 속도 약 ${(route.assumedHorizontalSpeed*3.6).toFixed(0)} km/h, 추진력/공기저항 없음(실제 게임 카트 미시뮬레이션).`;
      button.addEventListener('click', () => selectSegment(route.targetSegment, true, 'jump-candidate'));
      jumpNote.append(' ',button);
    }
  }
  const index = selected.sectionIds[0];
  const finishIn = selectedGateLayout.entries.find(e => e.edge.gate.final);
  const finishOut = selectedGateLayout.exits.find(e => e.edge.gate.final);
  const afterFinal = routeTopology.afterFinal.has(index);
  const branched = selected.entryGates.length > 1 || selected.exitGates.length > 1;
  $('route-role').textContent = !reachable ? '도달 불가 잔여 노드' : finishIn ? '마지막 랩 결승선 이후 구간' : afterFinal ? '결승선 후 / 출발선 전 연결 구간'
    : branched ? '분기 / 합류 구간'
    : finishOut ? '결승선 직전 구간' : '레이스 경로 구간';
  $('route-note').hidden = !finishIn && !finishOut && !afterFinal && !branched;
  $('route-note').textContent = selectedGateLayout.finishTail
    ? `${finishIn ? `입구 ${finishIn.edge.gate.name}에 final=true가 지정되어 있으며 마지막 랩 결승선입니다.` : '이 구간은 명시적 final 결승선 이후에 위치합니다.'} 원거리 출구 ${selectedGateLayout.exits[0].edge.gate.name}와 높이 차이는 ${selectedGateLayout.exits[0].heightGap.toFixed(1)} m로, 원본 경로 토폴로지 연결에 해당합니다.`
    : finishIn ? `입구 ${finishIn.edge.gate.name}에 final=true가 지정되어 있어 마지막 랩 정방향 통과 시 완주가 트리거됩니다.`
    : finishOut ? `출구 ${finishOut.edge.gate.name}에 final=true가 지정되어 있어 마지막 랩 정방향 통과 시 완주가 트리거됩니다.`
    : branched ? '이 구간에는 원본 체크포인트가 여러 개 포함되어 있습니다. 강조 영역은 선택 가능한 게이트 영역 합집합과 구간 샘플로 추정하며, 이전/다음 구간을 개별 선택할 수 있습니다.'
    : '원본 그래프에 결승선 이후부터 출발선 이전까지의 연결 구간이 보존되어 있습니다. 토폴로지 인접이 실제 노면 연속을 보장하지는 않습니다.';
  $('remote-control').hidden = !selectedGateLayout.finishTail;
  // Remote topology inspection needs both height levels visible. Keep the user's
  // slice preference for normal section inspection, and restore it on return.
  $('slice').disabled = selectedGateLayout.finishTail && $('remote-gates').checked;
  $('entry-key').textContent = finishIn ? `입구 ${finishIn.edge.gate.name} · 결승선` : '입구 gate';
  $('exit-key').textContent = selectedGateLayout.finishTail ? `원거리 ${selectedGateLayout.exits[0].edge.gate.name} · 토폴로지 출구` :
    finishOut ? `출구 ${finishOut.edge.gate.name} · 결승선` : '출구 gate';
  $('connections').textContent = `${selected.predecessors.map(segmentLabel).join(', ')} → ${segmentLabel(id)} → ${selected.successors.map(segmentLabel).join(', ')}`;
  $('previous').disabled = !selected.predecessors.length;
  $('next').disabled = !selected.successors.length;
  const branches = $('branch-choices');
  branches.replaceChildren();
  branches.hidden = !branched;
  for (const [label, targets] of [['이전 구간', selected.predecessors], ['다음 구간', selected.successors]]) {
    if (targets.length < 2) continue;
    for (const target of targets) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `${label} ${segmentLabel(target)}`;
      button.addEventListener('click', () => selectSegment(target, true, 'navigation'));
      branches.append(button);
    }
  }
  clearMarkers();
  if (candidateMesh.visible) for (const route of selectedSurface.candidateRoutes ?? []) for (const gap of route.gaps) {
    const line = new Line(geometryFor([gap.from,gap.to]),new LineDashedMaterial({ color:'#e39318',
      dashSize:1.5,gapSize:1,depthTest:false,transparent:true,opacity:.95,depthWrite:false }));
    line.computeLineDistances(); line.renderOrder=7; line.userData.candidateGap=true;
    markers.add(line);
  }
  if (candidateMesh.visible) for (const route of selectedJumps.routes) {
    const line = new Line(geometryFor(route.path), new LineDashedMaterial({ color: '#f48716',
      dashSize: 2, gapSize: 1, depthTest: false, transparent: true, opacity: 1, depthWrite: false }));
    line.computeLineDistances(); line.renderOrder = 8; line.userData.jumpCandidate = true;
    markers.add(line);
    for (const [size,color,order] of [[12,'#ffffff',9],[8,'#f48716',10]]) {
      const ends = new Points(geometryFor([route.from,route.to]), new PointsMaterial({ color,
        size, sizeAttenuation: false, depthTest: false, depthWrite: false }));
      ends.renderOrder = order; markers.add(ends);
    }
  }
  $('wall-note').hidden = !wallsActive();
  if (wallsActive()) {
    const before = surfaceCache.get(id).area, removed = Math.max(0, before-selectedSurface.area);
    $('wall-note').textContent = selectedSurface.wallConstraintSkipped
      ? `벽 제약을 건너뛰어 [${selectedSurface.wallConstraintSkipped}] 기존 추정치를 표시합니다.`
      : `벽 제약 실험: ${before.toFixed(1)} → ${selectedSurface.area.toFixed(1)} m² (${removed.toFixed(1)} m² 감소, ` +
        `${before ? (removed/before*100).toFixed(1) : '0.0'}%). 보라색 선은 지면 0.05–0.70 m 충돌 장애물 대역(경사면 포함)의 투영 경계이며 카트 폭 안전 구역이 아닙니다. 주황색 후보 판정은 기존과 동일합니다.`;
    if (!selectedSurface.wallConstraintSkipped && selectedSurface.wallSupportWidth) {
      $('wall-note').textContent += ` 연결 면 지지 임계값 ${selectedSurface.wallSupportWidth.toFixed(2)} m: 좁은 띠는 가장자리로만 유지하고 경유지로 사용하지 않습니다.` +
        (selectedSurface.wallNarrowConnections ? ' 미확인 좁은 연결부가 존재합니다.' : '');
    }
    const audit=selectedSurface.wallCoverageAudit;
    if (audit?.lost.length) $('wall-note').textContent+=` 경고: 가이드라인 샘플 ${audit.lost.length}/${audit.samples}개가 지지를 잃어 재확인이 필요합니다.`;
    if (audit?.heightAdjusted.length) $('wall-note').textContent+=' 국소 가이드라인 아래 중첩 바닥면을 제거하고 실제 소경사면(높이차 0.70 m 이하)으로 지지를 전환했습니다.';
    if (selectedSurface.wallSegments?.length) {
      const lines = new LineSegments(geometryFor(selectedSurface.wallSegments.flat()),
        new LineBasicMaterial({ color: '#9344b8', transparent: true, opacity: .9, depthTest: false, depthWrite: false }));
      lines.renderOrder = 7; markers.add(lines);
    }
  }
  if (displayFrames.length > 1) {
    const line = new Line(geometryFor(displayFrames.map(p => [p[0], p[1] + 0.15, p[2]])),
      new LineBasicMaterial({ color: '#ffce5c', depthTest: false, transparent: true, opacity: 0.95 }));
    line.renderOrder = 7;
    markers.add(line);
  }
  for (const edge of selected.entryGates) gateMarker(edge.gate, '#00d8f1');
  selected.exitGates.forEach((edge, i) => gateMarker(edge.gate, '#ff69b4',
    selectedGateLayout.finishTail && selectedGateLayout.exits[i].remote));
  updateAppearance();
  if (focus) focusSelected();
  else {
    cancelCameraTransition();
    if (view === 'section') $('view-name').textContent = `${segmentLabel(selected.id)} · 현재 시점`;
  }
  if (previousId !== id) emit('sectionchange', { sectionId: id, previousId, source });
  return true;
}

function cancelCameraTransition() {
  if (!cameraTransition) return;
  controls.maxDistance = Math.max(cameraTransition.maxDistance, camera.position.distanceTo(controls.target));
  cameraTransition = null;
  renderNeeded = true;
}

function advanceCameraTransition(now) {
  if (!cameraTransition) return;
  const motion = cameraTransition;
  const t = reducedMotion.matches ? 1 : Math.min(1, Math.max(0, (now - motion.start) / CAMERA_TRANSITION_MS));
  motion.progress = t;
  const ease = t * t * (3 - 2 * t); // Zero velocity at both ends.
  controls.target.lerpVectors(motion.fromTarget, motion.toTarget, ease);
  motion.offset.setFromSpherical(motion.spherical.set(
    motion.from.radius + (motion.to.radius - motion.from.radius) * ease,
    motion.from.phi + (motion.to.phi - motion.from.phi) * ease,
    motion.from.theta + motion.turn * ease,
  ));
  camera.position.copy(controls.target).add(motion.offset);
  if (t === 1) {
    controls.maxDistance = motion.maxDistance;
    cameraTransition = null;
  }
  renderNeeded = true;
}

function fitBounds(bounds, direction, animate = true) {
  const box = new Box3(new Vector3(...bounds.min), new Vector3(...bounds.max));
  const center = box.getCenter(new Vector3());
  const radius = Math.max(16, box.getSize(new Vector3()).length() / 2);
  const fov = camera.fov * Math.PI / 180;
  const horizontalFov = 2 * Math.atan(Math.tan(fov / 2) * camera.aspect);
  const distance = radius / Math.sin(Math.min(fov, horizontalFov) / 2) * 1.12;
  // Clear OrbitControls' residual pan/rotation without changing the visible pose.
  // Otherwise its damping would keep pushing the camera during the scripted flight.
  const position = camera.position.clone(), target = controls.target.clone();
  controls.enableDamping = false;
  controls.update();
  camera.position.copy(position);
  controls.target.copy(target);
  const offset = direction.normalize().multiplyScalar(distance);
  const from = new Spherical().setFromVector3(position.clone().sub(target));
  const to = new Spherical().setFromVector3(offset);
  const maxDistance = Math.max(120000, distance * 60);
  controls.minDistance = 0.15;
  // Keep a distant overview in range until the transition finishes zooming in.
  controls.maxDistance = Math.max(maxDistance, from.radius);
  if (animate && !reducedMotion.matches && from.radius > 0) {
    cameraTransition = { start: performance.now(), progress: 0, fromTarget: target,
      toTarget: center, from, to, maxDistance, offset: new Vector3(), spherical: new Spherical(),
      // Orbit along the short arc; avoid a full spin at the -π / +π boundary.
      turn: Math.atan2(Math.sin(to.theta - from.theta), Math.cos(to.theta - from.theta)) };
  } else {
    cameraTransition = null;
    controls.target.copy(center);
    camera.position.copy(center).add(offset);
    controls.maxDistance = maxDistance;
  }
  controls.update();
  controls.enableDamping = true;
  renderNeeded = true;
}

function overview(animate = true) {
  const bounds = new Box3();
  // Frame the route, not the distant auxiliary collision scenery/sea planes.
  for (const segment of reference.segments) {
    const layout = sectionGateLayout(segment, map.data.sections[segment.sectionIds[0]],
      { afterFinal: routeTopology.afterFinal.has(segment.sectionIds[0]) });
    for (const p of layout.frames) bounds.expandByPoint(new Vector3(...p));
    for (const edge of segment.exitGates)
      for (const p of edge.gate.triangles3d) bounds.expandByPoint(new Vector3(...p));
  }
  fitBounds({ min: bounds.min.toArray(), max: bounds.max.toArray() }, new Vector3(1.05, 0.9, 1.25), animate);
  view = 'overview';
  $('view-name').textContent = `전체 맵 시점 · ${TRACK}`;
}

function focusSelected() {
  if (!selected) return;
  // Look along the segment, from behind and to the side, while fitting its road/gates.
  const frames = $('raw-samples').checked ? selectedGateLayout.nativeFrames : selectedGateLayout.frames;
  const forward = new Vector3(...frames.at(-1)).sub(new Vector3(...frames[0]));
  forward.y = 0;
  if (forward.lengthSq() < 1) forward.set(0, 0, -1);
  forward.normalize();
  const side = new Vector3(-forward.z, 0, forward.x);
  const direction = forward.multiplyScalar(-0.9).addScaledVector(side, 0.7).add(new Vector3(0, 1, 0));
  fitBounds(selectedBounds, direction);
  view = 'section';
  $('view-name').textContent = `${segmentLabel(selected.id)} · 구간 시점`;
}

function renderList() {
  const fragment = document.createDocumentFragment();
  reference.segments.forEach((segment, index) => {
    segmentIndex.set(segment.id, index);
    const button = document.createElement('button');
    button.className = 'section-row';
    button.type = 'button';
    button.style.setProperty('--section-color', PALETTE[index % PALETTE.length]);
    button.dataset.segment = segment.id;
    if (!routeTopology.reachable.has(segment.sectionIds[0])) {
      button.classList.add('unreachable');
      button.title = '원본 그래프에서 출발선으로부터 도달 불가능한 잔여 노드(점검용)';
    }
    const swatch = document.createElement('span');
    swatch.className = 'swatch';
    const name = document.createElement('span');
    name.className = 'section-name';
    name.textContent = segmentLabel(segment.id);
    const length = document.createElement('small');
    length.textContent = `${segment.length.toFixed(0)} m`;
    button.append(swatch, name, length);
    button.addEventListener('click', () => selectSegment(segment.id, true, 'list'));
    fragment.append(button);
    buttons.set(segment.id, button);
  });
  $('sections').append(fragment);
  $('count').textContent = `${reference.segments.length}구간`;
  listen($('search'), 'input', () => {
    const query = $('search').value.trim().toUpperCase();
    for (const [id, button] of buttons) button.hidden = !id.toUpperCase().includes(query);
  });
}

function wireControls() {
  listen($('walls'), 'change', changeWallMode);
  listen($('jumps'), 'change', () => selectSegment(selected.id, false));
  for (const id of ['colors', 'scenery', 'slice', 'gates']) listen($(id), 'change', updateAppearance);
  listen($('remote-gates'), 'change', () => selectSegment(selected.id));
  listen($('raw-samples'), 'change', () => selectSegment(selected.id));
  listen($('side-surfaces'), 'change', () => selectSegment(selected.id));
  listen($('overview'), 'click', () => overview());
  listen($('focus'), 'click', focusSelected);
  listen($('previous'), 'click', () => selectSegment(selected.predecessors[0], true, 'navigation'));
  listen($('next'), 'click', () => selectSegment(selected.successors[0], true, 'navigation'));
  listen(window, 'keydown', event => {
    if ($('mapPickerDialog')?.open || (root !== document && !root.contains(document.activeElement))) return;
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) || event.ctrlKey || event.metaKey || event.altKey) return;
    if (wallEditor?.isEnabled() && wallEditor.keyDown(event)) { event.preventDefault(); return; }
    if (event.key.toLowerCase() === 'f') focusSelected();
    if (event.key === 'ArrowLeft' && selected.predecessors.length) { event.preventDefault(); selectSegment(selected.predecessors[0], true, 'keyboard'); }
    if (event.key === 'ArrowRight' && selected.successors.length) { event.preventDefault(); selectSegment(selected.successors[0], true, 'keyboard'); }
  });
  listen($('wallEdit'), 'change', () => {
    const on = $('wallEdit').checked;
    if (on) {
      if (shortcutEditor?.isEnabled()) shortcutEditor.setEnabled(false);
      shortcutEditor?.setVisible(Boolean($('toggle-shortcuts').checked));
      wallEditor?.setVisible(true);
      wallEditor?.setEnabled(true);
    } else {
      wallEditor?.setEnabled(false);
      wallEditor?.setVisible(false);
      if ($('toggle-shortcuts').checked && !shortcutEditor?.isEnabled()) {
        shortcutEditor?.setVisible(true);
        shortcutEditor?.setEnabled(true);
      }
    }
    renderNeeded = true;
  });
  listen($('toggle-shortcuts'), 'change', () => {
    const on = $('toggle-shortcuts').checked;
    if (on) {
      if (wallEditor?.isEnabled()) wallEditor.setEnabled(false);
      wallEditor?.setVisible(Boolean($('wallEdit').checked));
      shortcutEditor?.setVisible(true);
      shortcutEditor?.setEnabled(true);
    } else {
      shortcutEditor?.setEnabled(false);
      shortcutEditor?.setVisible(false);
      if ($('wallEdit').checked && !wallEditor?.isEnabled()) {
        wallEditor?.setVisible(true);
        wallEditor?.setEnabled(true);
      }
    }
    renderNeeded = true;
  });
  listen($('copy-clicked-coord'), 'click', async () => {
    if (!lastClickedCoord) return;
    const text = `[${lastClickedCoord.point.map(v => v.toFixed(2)).join(', ')}]`;
    const button = $('copy-clicked-coord');
    try {
      await window.navigator.clipboard.writeText(text);
    } catch {
      const temp = document.createElement('textarea');
      temp.value = text;
      temp.setAttribute('readonly', '');
      temp.style.position = 'fixed';
      temp.style.opacity = '0';
      document.body.append(temp);
      temp.select();
      try { document.execCommand('copy'); } catch { /* ignore */ }
      temp.remove();
    }
    button.textContent = '복사됨';
    window.setTimeout(() => { if (button.textContent === '복사됨') button.textContent = '좌표 복사'; }, 1200);
  });

  // Match heatmap-viewer camera controls:
  // - Left-drag: quaternion orbit around clicked 3D surface point (4 px drag threshold)
  // - Left-click (<= 4 px): pick road section (or delegate to wallEditor when enabled)
  // - Right-drag: 1:1 cursor-locked pan on horizontal/camera-facing plane (4000 m clamp)
  // - Wheel: proportional zoom (1.35x) re-anchored to road surface depth under cursor/center
  const ZOOM_STEP_RATIO = 1.35;
  const ROTATE_RAD_PER_PX = 0.0030;
  const DRAG_THRESHOLD_PX = 4;
  const inSlice = hit => !isSliceActive() || hit.point.y <= sliceCeiling;
  const activeRoadMeshes = () => [...(wallsActive() ? wallPickMeshes : pickMeshes).values()];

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

  const panRaycaster = new Raycaster();
  const panPointer = new Vector2();
  const panHitPoint = new Vector3();
  const panDelta = new Vector3();
  let panState = null;

  const zoomRaycaster = new Raycaster();
  const zoomPointer = new Vector2();
  const zoomForward = new Vector3();
  const zoomToHit = new Vector3();

  const worldUpAxis = new Vector3(0, 1, 0);
  const orbitRightAxis = new Vector3();
  const orbitForwardCheck = new Vector3();
  const qYaw = new Quaternion();
  const qPitch = new Quaternion();
  const qCombined = new Quaternion();
  let orbitState = null;

  function releaseCapture(pointerId) {
    try { renderer.domElement.releasePointerCapture(pointerId); } catch { /* ignore */ }
  }

  function clearPointerStates() {
    if (panState) {
      releaseCapture(panState.pointerId);
      panState = null;
    }
    if (orbitState) {
      releaseCapture(orbitState.pointerId);
      orbitState = null;
    }
  }

  listen(renderer.domElement, 'contextmenu', event => { event.preventDefault(); });

  listen(renderer.domElement, 'pointerdown', event => {
    // Let wallEditor observe left-clicks; TransformControls listeners were registered
    // earlier inside createWallEditor so gizmo drags already set controls.enabled = false.
    if (event.button === 0 && wallEditor?.isEnabled()) wallEditor.pointerDown(event);
    if (!controls.enabled) return;

    if (event.button === 2) {
      cancelCameraTransition();
      camera.updateMatrixWorld();
      pointerToNdc(event, panPointer);
      panRaycaster.setFromCamera(panPointer, camera);
      let anchor = null;
      const roadHits = panRaycaster.intersectObjects(activeRoadMeshes(), false).filter(inSlice);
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
      return;
    }

    if (event.button !== 0) return;
    cancelCameraTransition();
    camera.updateMatrixWorld();
    pointerToNdc(event, pointer);
    raycaster.setFromCamera(pointer, camera);
    let pivot = null;
    const hits = raycaster.intersectObjects(activeRoadMeshes(), false).filter(inSlice);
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
      pointerId: event.pointerId,
      pivot,
      startX: event.clientX,
      startY: event.clientY,
      startCamPos: camera.position.clone(),
      startTarget: controls.target.clone(),
      startQuat: camera.quaternion.clone(),
      moved: false,
    };
    try { renderer.domElement.setPointerCapture(event.pointerId); } catch { /* ignore */ }
  });

  listen(renderer.domElement, 'pointermove', event => {
    if (wallEditor?.isEnabled()) wallEditor.pointerMove(event);
    if (panState && event.pointerId === panState.pointerId) {
      pointerToNdc(event, panPointer);
      panRaycaster.setFromCamera(panPointer, panState.startCamera);
      if (!panRaycaster.ray.intersectPlane(panState.plane, panHitPoint)) return;
      panDelta.copy(panState.anchor).sub(panHitPoint);
      if (panDelta.length() > 4000) panDelta.setLength(4000);
      camera.position.copy(panState.startCamPos).add(panDelta);
      controls.target.copy(panState.startTarget).add(panDelta);
      flushControlsPose();
      return;
    }
    if (!orbitState || event.pointerId !== orbitState.pointerId) return;
    const dx = event.clientX - orbitState.startX;
    const dy = event.clientY - orbitState.startY;
    if (!orbitState.moved && Math.hypot(dx, dy) > DRAG_THRESHOLD_PX) orbitState.moved = true;
    if (!orbitState.moved) return;

    const yawAngle = -dx * ROTATE_RAD_PER_PX;
    let pitchAngle = -dy * ROTATE_RAD_PER_PX;

    // Clamp pitch against flipping past vertical.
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

  const endPointer = event => {
    if (panState && event.pointerId === panState.pointerId) {
      releaseCapture(event.pointerId);
      panState = null;
      return;
    }
    const wasOrbit = Boolean(orbitState && event.pointerId === orbitState.pointerId);
    const wasDrag = wasOrbit ? orbitState.moved : false;
    if (wasOrbit) {
      releaseCapture(event.pointerId);
      orbitState = null;
    }
    if (event.type !== 'pointerup') return;
    if (wallEditor?.isEnabled() && wallEditor.pointerUp(event)) return;
    if (!wasOrbit || wasDrag) return;
    pointerToNdc(event, pointer);
    raycaster.setFromCamera(pointer, camera);
    // Hit-test the same gate-clipped driving surfaces used for selection, even
    // when background colors are off. A tiny S003 strip must not pick S004.
    const hits = raycaster.intersectObjects(activeRoadMeshes(), false).filter(inSlice);
    if (!hits.length) return;
    const hit = hits[0];
    if ($('scenery').checked) {
      const occluder = raycaster.intersectObject(world.group, true).find(item => isVisible(item.object) && inSlice(item));
      if (occluder && occluder.distance < hit.distance - 0.4) return;
    }
    if (hit.object.userData.segmentId) {
      const segmentId = hit.object.userData.segmentId;
      const point = hit.point.toArray();
      const seg = reference.segments.find(s => s.id === segmentId);
      const engineSectionId = seg?.sectionIds?.[0] ?? null;
      lastClickedCoord = { point, sectionId: engineSectionId ?? segmentId };
      $('clicked-coord').textContent = `[${point.map(v => v.toFixed(2)).join(', ')}]`;
      $('clicked-section').textContent = `section ${engineSectionId ?? segmentId}`;
      $('copy-clicked-coord').disabled = false;
      emit('roadclick', { sectionId: segmentId, point });
      const consumed = shortcutEditor?.handleRoadClick({ sectionId: engineSectionId ?? segmentId, point });
      renderNeeded = true;
      if (!consumed) selectSegment(segmentId, false, 'road');
    }
  };
  listen(renderer.domElement, 'pointerup', endPointer);
  listen(renderer.domElement, 'pointercancel', endPointer);
  listen(window, 'blur', clearPointerStates);

  listen(renderer.domElement, 'wheel', event => {
    if (!controls.enabled || !event.deltaY) return;
    event.preventDefault();
    cancelCameraTransition();
    camera.updateMatrixWorld();
    const dir = Math.sign(event.deltaY);
    const minDist = controls.minDistance ?? 0.15;
    const maxDist = controls.maxDistance ?? 120000;
    camera.getWorldDirection(zoomForward).normalize();

    // Re-anchor controls.target to actual 3D road depth along the view ray so a
    // floating mid-air target never causes zoom-in to stall or lose magnification.
    const roadMeshes = activeRoadMeshes();
    let surfaceDist = null;
    if (roadMeshes.length) {
      pointerToNdc(event, zoomPointer);
      zoomRaycaster.setFromCamera(zoomPointer, camera);
      let hits = zoomRaycaster.intersectObjects(roadMeshes, false).filter(inSlice);
      if (!hits.length) {
        zoomPointer.set(0, 0);
        zoomRaycaster.setFromCamera(zoomPointer, camera);
        hits = zoomRaycaster.intersectObjects(roadMeshes, false).filter(inSlice);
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
}

function renderFrame(now) {
  if (stopped) return;
  frameHandle = window.requestAnimationFrame(renderFrame);
  advanceCameraTransition(now);
  const moved = controls.update();
  if (!renderNeeded && !moved) return;
  renderNeeded = false;
  const width = Math.max(1, viewport.clientWidth), height = Math.max(1, viewport.clientHeight);
  if (width !== renderedWidth || height !== renderedHeight) {
    // Resizing clears a WebGL canvas. Keep resize and redraw in the same frame,
    // including when changing section details makes the viewport taller/shorter.
    renderer.setSize(width, height, false);
    renderedWidth = width;
    renderedHeight = height;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  camera.updateMatrixWorld();
  sliceUniforms.viewerInverseViewProjection.value.copy(camera.projectionMatrix)
    .multiply(camera.matrixWorldInverse).invert();
  renderer.getDrawingBufferSize(sliceUniforms.viewerDrawingSize.value);
  sliceUniforms.viewerSliceEnabled.value = isSliceActive();
  sliceUniforms.viewerSliceCeiling.value = sliceCeiling;
  map.stageBinding?.beginFrame?.(TICK);
  // Pass the active camera so ReBillboard nodes orient properly while
  // driving-level ToBlackPlane occlusion culling stays bypassed.
  world.renderScene?.update(TICK, camera, width, height);
  world.skydomeScene?.update(TICK, camera, width, height);
  renderer.info.reset();
  renderer.autoClear = false;
  renderer.clear(true, true, true);
  renderer.setTransparentSort(jm);
  if ($('scenery').checked) {
    if (world.skydome) { e4(world.skydome, camera); yo(renderer, () => renderer.render(world.skydome, camera)); }
    e4(scene, camera, false);
    yo(renderer, () => renderer.render(scene, camera));
  }
  lastGameTriangles = renderer.info.render.triangles;
  // A separate pass avoids feeding debug geometry to the game's native sort-key builder.
  renderer.setTransparentSort(null);
  renderer.render(overlay, camera);
  renderer.autoClear = true;
  lastDrawCalls = renderer.info.render.calls;
  renderedFrames++;
  $('metrics').textContent = `${reference.segments.length} sections · ${triangles.length.toLocaleString()} road tris · ${lastDrawCalls} draws`;
}

async function boot(library) {
  assertActive();
  installWorldOverrides(_L);
  loadingStage = 'catalog';
  for (const issue of viewerCatalog.issues) diagnostics.add({ ...issue, stage: 'catalog' });
  diagnostics.add({ code: 'CATALOG_SCOPE', severity: 'info', stage: 'catalog',
    message: '현재 마운트된 리소스 중 원본 카탈로그에서 선택 가능한 스피드/아이템 트랙만 표시합니다. 기타 게임 모드, 모델 누락 및 메타데이터가 불완전한 리소스는 추측 로드하지 않습니다.' });
  renderDiagnostics();
  const choice = resolveViewerTrack(viewerCatalog, TRACK);
  TRACK = choice.id;
  const response = await fetch(`api/sections?track=${encodeURIComponent(TRACK)}`, { signal });
  if (!response.ok) throw new Error(`구간 데이터 로드 실패: HTTP ${response.status}`);
  reference = await response.json();
  assertActive();
  loadingStage = 'model';
  progress(`${TRACK} 구성 중`, '게임 원본 모델, 텍스처 및 렌더링 파이프라인 사용 중…');
  const source = {
    importer: new Tr(), toonStageBinding: new ha(), getLibrary: () => library,
    generationValue: () => 1, isGenerationCurrent: () => !stopped && !signal?.aborted,
    requireAsset: path => { const file = library.get(path); if (!file) throw new Error(`리소스 누락: ${path}`); return file; },
  };
  map = await new ul(source).loadAssetMap(choice.path, TRACK);
  assertActive();
  loadingStage = 'route';
  if (reference.source === 'runtime') {
    if (reference.track !== TRACK) throw new Error('트랙과 런타임 데이터 요청이 일치하지 않습니다.');
    const digest = await crypto.subtle.digest('SHA-256', await source.requireAsset(map.path).bytes());
    assertActive();
    reference = createRuntimeReference(map.data, { modelPath: map.path,
      sha256: [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, '0')).join('') });
  }
  triangles = validateReference(reference, map.data);
  auditNativeRuntime(diagnostics, map.data);
  // Tall layered courses benefit from a local height slice; this is user-toggleable.
  let routeLow = Infinity, routeHigh = -Infinity;
  for (const segment of reference.segments) for (const p of segment.frames3d) {
    routeLow = Math.min(routeLow, p[1]); routeHigh = Math.max(routeHigh, p[1]);
  }
  $('slice').checked = false;
  const runtimeSource = reference.provenance.source === 'runtime';
  $('model-source').textContent = ` · ${map.data.xmas ? '크리스마스 버전' : '기본 버전'} · ${runtimeSource ? '런타임 구간' : '검증 2D 내보내기'}`;
  $('model-source').title = `실제 모델: ${map.path}\n${runtimeSource ? '모델' : '구간 내보내기'} SHA-256: ${reference.provenance.sha256}`;
  routeTopology = analyzeRouteTopology(map.data.sections, map.data.firstSection);
  loadingStage = 'render';
  world = new _L(map.data, map.scene, map.renderScene, map.skydome);
  // Bypass driving-level ToBlackPlane occlusion culling during free-orbit/overhead inspection.
  world.renderScene?.setBlackPlaneCulling?.(false);
  scene = new Scene();
  scene.add(world.group);
  const materials = new Set();
  world.group.traverse(object => {
    if (object.material)
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) materials.add(material);
  });
  for (const material of materials) enableHeightSlice(material);
  // Extend inspection distance so a full-map view is not clipped by driving fog.
  kv(scene, { fog: world.fog, cameraFar: 12000 });
  overlay = new Scene();
  renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setClearColor(new Color('#b6d2e2'));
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
  // A drag, pinch or wheel gesture takes control immediately, at the current pose.
  controls.addEventListener('start', cancelCameraTransition);
  const resize = () => {
    const width = Math.max(1, viewport.clientWidth), height = Math.max(1, viewport.clientHeight);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderNeeded = true;
  };
  resizeObserver = new window.ResizeObserver(resize);
  resizeObserver.observe(viewport);
  resize();
  renderList();
  topologyView = { select() {}, locate() {} };
  try {
    if (reference.segments.length > 1500 || reference.edges.length > 6000) throw new Error('토폴로지 그래프가 1500개 노드 / 6000개 엣지 표시 예산을 초과했습니다.');
    topologyView = mountSectionTopology($('topology-scroll'), $('topology-summary'), reference,
      routeTopology, id => selectSegment(id, true, 'topology'));
  } catch (error) {
    diagnostics.add({ code: 'TOPOLOGY_DISPLAY_SKIPPED', severity: 'skip', stage: 'topology', message: error.message });
    $('topology-summary').textContent = '토폴로지 그래프를 건너뛰었습니다. 구간 목록은 계속 사용할 수 있습니다.';
  }
  $('topology-locate').disabled = false;
  listen($('topology-locate'), 'click', () => topologyView.locate());
  loadingStage = 'surface';
  await buildRoadOverlay();
  assertActive();
  const syncOrbitLock = () => {
    if (controls) controls.enabled = !(wallGizmoDragging || shortcutGizmoDragging || shortcutEditor?.isDragging?.());
  };
  const wallEditOn = Boolean($('wallEdit').checked);
  wallEditor = createWallEditor({ root, camera, renderer, overlay, pickMeshes,
    requestRender: () => { renderNeeded = true; }, fallbackHeight: () => controls.target.y,
    onGizmoDrag: active => { wallGizmoDragging = Boolean(active); syncOrbitLock(); }, notify: () => {} });
  wallEditor.reset(TRACK);
  wallEditor.setVisible(wallEditOn);
  wallEditor.setEnabled(wallEditOn);
  shortcutEditor = createShortcutEditor({
    overlay,
    camera,
    domElement: renderer.domElement,
    container: viewport,
    getRoadMeshes: () => [...(wallsActive() ? wallPickMeshes : pickMeshes).values()],
    getTrackId: () => TRACK,
    requestRender: () => { renderNeeded = true; },
    onOrbitLock: locked => { shortcutGizmoDragging = Boolean(locked); syncOrbitLock(); renderNeeded = true; },
    onActivate: () => {
      if (wallEditor?.isEnabled()) {
        wallEditor.setEnabled(false);
        wallEditor.setVisible(Boolean($('wallEdit').checked));
      }
      renderNeeded = true;
    },
    onStatus: () => { renderNeeded = true; },
  });
  shortcutEditor.reset(TRACK);
  const shortcutsOn = Boolean($('toggle-shortcuts').checked);
  if (shortcutsOn && wallEditor.isEnabled()) {
    wallEditor.setEnabled(false);
    wallEditor.setVisible(Boolean($('wallEdit').checked));
  }
  shortcutEditor.setVisible(shortcutsOn);
  shortcutEditor.setEnabled(shortcutsOn);
  wireControls();
  for (const id of ['overview', 'focus']) $(id).disabled = false;
  selectSegment(reference.startSegment, false, 'initial');
  overview(false);
  loadingStage = 'ready';
  renderDiagnostics();
  world.resetRender(TICK, camera, viewport.clientWidth, viewport.clientHeight);
  world.skydomeScene?.update(TICK, camera, viewport.clientWidth, viewport.clientHeight);
  $('loading').hidden = true;
  // Compact diagnostics for the smoke test; no control over the game/vehicle state.
  debug = {
    snapshot: ({ includeWalls = false, includeCollision = false } = {}) => ({ ...structuredClone(reference),
      ...(includeWalls ? { collisionWalls: (wallIndex ??= createWallIndex(map.data.collisionTriangles)).snapshot() } : {}),
      ...(includeCollision ? { collisionTriangles: map.data.collisionTriangles.map(t => ({
        a: [t.a.x,t.a.y,t.a.z], b: [t.b.x,t.b.y,t.b.z], c: [t.c.x,t.c.y,t.c.z],
        normal: [t.normal.x,t.normal.y,t.normal.z],
        reset: Boolean(t.roadDescriptor?.road?.attributes?.some(a => a.name === 'surface' && a.value === '리셋')),
      })) } : {}) }),
    catalog: () => structuredClone(viewerCatalog),
    report,
    collisionSource: index => {
      const triangle = triangles[index];
      if (!triangle) return null;
      const names = [];
      for (let mesh = triangle.origin?.mesh; mesh; mesh = mesh.parent) names.push(mesh.node.name);
      return { mesh: names, road: structuredClone(triangle.roadDescriptor?.road ?? null) };
    },
    state: () => ({ ready: true, track: TRACK, selected: selected.id, view,
      sectionCount: reference.segments.length, roadTriangles: triangles.length,
      wallConstraintsEnabled: wallsActive(), wallConstraintsReady: wallReady, wallConstraintsComputing: wallUpdating,
      staticWallTriangles: wallIndex?.count ?? 0,
      selectedBeforeWallArea: surfaceCache.get(selected.id).area,
      selectedWallRemovedArea: selectedSurface.wallRemovedArea ?? 0,
      selectedWallFaces: selectedSurface.wallFacesUsed ?? [],
      selectedWallSkipped: selectedSurface.wallConstraintSkipped ?? null,
      selectedWallSupportWidth: selectedSurface.wallSupportWidth ?? 0,
      selectedWallNarrowConnections: selectedSurface.wallNarrowConnections ?? 0,
      selectedWallHeightBand: selectedSurface.wallHeightBand ?? null,
      selectedWallCoverageAudit: selectedSurface.wallCoverageAudit ? structuredClone(selectedSurface.wallCoverageAudit) : null,
      estimatedOwnership: !reference.surfacePartition.exactOwnership,
      selectedTriangleCount: Number($('triangles').textContent),
      selectedFragmentCount: selectedSurface.points.length / 3, selectedSurfaceArea: selectedSurface.area,
      selectedGuideExtended: selectedSurface.guideExtended,
      selectedSampleBreak: selectedGateLayout.sampleBreak,
      selectedDisplayedFrameCount: $('raw-samples').checked ? selectedGateLayout.nativeFrames.length : selectedGateLayout.frames.length,
      selectedAlternateIslands: selectedSurface.alternateIslands ?? 0,
      selectedAlternateTriangles: selectedSurface.alternateSourceTriangles ?? [],
      selectedCandidateRoutes: structuredClone(selectedSurface.candidateRoutes ?? []),
      selectedCandidateSearchSkipped: selectedSurface.candidateSearchSkipped ?? null,
      selectedEnvelopeExpansions: selectedSurface.envelopeExpansions ?? 0,
      selectedEnvelopeSearchSkipped: selectedSurface.envelopeSearchSkipped ?? null,
      jumpAnalysisEnabled: $('jumps').checked,
      selectedJumpRoutes: structuredClone(selectedJumps.routes),
      selectedJumpSkipped: selectedJumps.skipped,
      selectedVisibleJumpArcs: markers.children.filter(o => o.userData.jumpCandidate && o.visible).length,
      selectedVisibleCandidateGaps: markers.children.filter(o => o.userData.candidateGap && o.visible).length,
      selectedCandidatesVisible: candidateMesh.visible,
      selectedSurfaceSkipped: selectedSurface.skipped ?? null,
      selectedEndpointCapped: selectedSurface.endpointCapped,
      selectedAfterFinal: routeTopology.afterFinal.has(selected.sectionIds[0]),
      selectedReachable: routeTopology.reachable.has(selected.sectionIds[0]),
      reachableSectionCount: routeTopology.reachable.size,
      selectedEntryCount: selected.entryGates.length, selectedExitCount: selected.exitGates.length,
      selectedRouteRole: $('route-role').textContent,
      selectedRemoteGateCount: selectedGateLayout.exits.filter(e => e.remote).length,
      selectedVisibleRemoteGates: markers.children.filter(o => o.userData.remoteGate && o.visible).length / 2,
      finalEdges: routeTopology.finalEdges, lapTarget: map.data.lapTarget,
      selectedSourceTriangles: [...new Set(selectedSurface.patches.map(p => p.triangleIndex))],
      selectedSurfaceBounds: selectedSurface.points.length ? {
        min: [0, 1, 2].map(k => Math.min(...selectedSurface.points.map(p => p[k]))),
        max: [0, 1, 2].map(k => Math.max(...selectedSurface.points.map(p => p[k]))),
      } : null,
      selectedFrameCount: selected.frames3d.length, selectedMarkerCount: markers.children.length,
      nativeGameTriangles: lastGameTriangles, drawCalls: lastDrawCalls, renderedFrames,
      selectedBounds, camera: camera.position.toArray(), target: controls.target.toArray(),
      cameraTransitionActive: Boolean(cameraTransition),
      cameraTransitionProgress: cameraTransition?.progress ?? 1,
      cameraFov: camera.fov, cameraAspect: camera.aspect,
      sliceActive: isSliceActive(), sliceCeiling,
      modelPath: map.path, topologyEdgeCount: reference.edges.length,
      provenance: reference.provenance }),
  };
  frameHandle = window.requestAnimationFrame(renderFrame);
}

function dispose() {
  if (disposed) return;
  disposed = true; stop();
  const errors = [], release = action => { try { action(); } catch (error) { errors.push(error.message); } };
  for (const cleanup of cleanups.splice(0).reverse()) release(cleanup);
  release(() => resizeObserver?.disconnect());
  release(() => controls?.dispose());
  release(() => topologyView?.dispose());
  release(() => wallEditor?.dispose());
  release(() => shortcutEditor?.dispose());
  const geometries = new Set(), materials = new Set();
  const collect = object => {
    if (object.geometry) geometries.add(object.geometry);
    for (const material of Array.isArray(object.material) ? object.material : [object.material])
      if (material) materials.add(material);
  };
  overlay?.traverse(collect);
  for (const mesh of pickMeshes.values()) collect(mesh);
  for (const mesh of wallPickMeshes.values()) collect(mesh);
  for (const geometry of geometries) release(() => geometry.dispose());
  for (const material of materials) release(() => material.dispose());
  if (world) release(() => world.dispose());
  else if (map?.scene) release(() => disposeTrackWorld({ group: map.scene,
    renderScene: map.renderScene, skydomeScene: map.skydome }, object => object instanceof Mesh,
    object => object?.isTexture === true));
  release(() => map?.environment?.dispose());
  release(() => renderer?.renderLists.dispose());
  release(() => renderer?.dispose());
  release(() => renderer?.forceContextLoss());
  renderer?.domElement.remove();
  for (const cache of [surfaceCache, pickMeshes, wallSurfaceCache, wallPickMeshes, meshes, buttons, segmentIndex]) cache.clear();
  jumpAnalyzer?.clear(); jumpAnalyzer = null; selectedJumps = { routes: [], patches: [], skipped: null };
  overlay?.clear(); scene?.clear(); markers.clear();
  reference = map = world = renderer = camera = controls = scene = overlay = null;
  selectionMesh = candidateMesh = selectedSurface = routeTopology = selectedGateLayout = topologyView = null;
  selected = selectedBounds = cameraTransition = debug = resizeObserver = null;
  triangles = []; wallIndex = wallPromise = null; wallEditor = null; shortcutEditor = null;
  wallGizmoDragging = false; shortcutGizmoDragging = false; lastClickedCoord = null;
  for (const id of ['sections', 'topology-scroll', 'branch-choices', 'diagnostics-list']) $(id).replaceChildren();
  for (const id of ['overview', 'focus', 'previous', 'next', 'topology-locate', 'copy-clicked-coord']) $(id).disabled = true;
  for (const id of ['selection-note', 'sample-note', 'wall-note', 'jump-note', 'raw-samples-control', 'side-surfaces-control', 'route-note', 'remote-control', 'branch-choices']) $(id).hidden = true;
  $('jump-note').replaceChildren();
  for (const id of ['engine-id', 'length', 'height', 'triangles', 'count', 'clicked-coord']) $(id).textContent = '—';
  $('clicked-section').textContent = 'section —';
  for (const id of ['remote-gates', 'raw-samples']) $(id).checked = false;
  $('slice').disabled = false;
  $('search').value = ''; $('connections').textContent = ''; $('model-source').textContent = '';
  $('selected-id').textContent = '선택 안 됨'; $('route-role').textContent = '현재 구간';
  $('view-name').textContent = '트랙 선택 대기 중'; $('metrics').textContent = '로드 대기 중';
  $('topology-summary').textContent = '트랙 선택 후 연결 표시';
  $('diagnostics-summary').textContent = '로드된 트랙 없음'; $('diagnostics').open = false;
  $('loading').hidden = false; $('loading').classList.remove('error'); $('loading').classList.add('waiting');
  $('load-title').textContent = '확인할 트랙을 선택해 주세요'; $('load-detail').textContent = '트랙을 선택하면 씬이 로드됩니다.';
  $('choose-map').hidden = false; $('choose-map').textContent = '트랙 선택';
  if (errors.length) emit('cleanupwarning', { messages: errors });
}

return {
  async load({ library, catalog, track }) {
    assertActive(); TRACK = track; viewerCatalog = catalog;
    $('loading').hidden = false;
    $('loading').classList.remove('waiting', 'error');
    $('choose-map').hidden = true;
    try { await boot(library); }
    catch (error) {
      if (stopped || signal?.aborted) throw abortError();
      diagnostics.add({ code: `LOAD_${loadingStage.toUpperCase()}_FAILED`, severity: 'fatal', stage: loadingStage, message: error.message });
      renderDiagnostics(); throw error;
    }
  },
  dispose, report,
  state: () => debug && !stopped ? debug.state() : { ready: false, track: TRACK, stage: loadingStage },
  snapshot: options => debug && !stopped ? debug.snapshot(options) : null,
  collisionSource: index => debug && !stopped ? debug.collisionSource(index) : null,
  selectSection: (id, { focus = true } = {}) => debug && !stopped ? selectSegment(id, focus, 'api') : false,
  overview: ({ animate = true } = {}) => { if (debug && !stopped) overview(animate); },
  focus: () => { if (debug && !stopped) focusSelected(); },
};
}

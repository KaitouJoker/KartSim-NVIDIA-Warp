// In-page editor for training-only collision walls.  Geometry comes from the
// shared bench module, so what the editor draws is what the headless harness
// appends to its collision surface.
import {
  BufferGeometry, DoubleSide, Float32BufferAttribute, Group, Line, LineBasicMaterial,
  LineSegments, Matrix4, Mesh, MeshBasicMaterial, Plane, Quaternion, Raycaster, Vector2, Vector3,
} from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import {
  normalizeWallDocument, virtualMapId, wallFromPoints, wallLength,
  wallLineSegments, wallMeshTriangles,
} from "../bench/virtual-walls.mjs";

const DRAFT_PREFIX = "kart-virtual-walls:draft:";
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const ROLL_EPS = 1e-6;
const MAX_HISTORY = 100;
const POS_INPUTS = [
  { id: "wallPosX", axis: 0 },
  { id: "wallPosY", axis: 1 },
  { id: "wallPosZ", axis: 2 },
];

function clamp(value, low, high) { return Math.min(high, Math.max(low, value)); }

function wrapDegrees(deg) {
  let wrapped = ((deg + 180) % 360 + 360) % 360 - 180;
  if (wrapped === -180 && deg > 0) wrapped = 180;
  return wrapped;
}

function roundAngle(deg, precision = 100) {
  const rounded = Math.round(deg * precision) / precision;
  return Object.is(rounded, -0) ? 0 : rounded;
}

function formatAngle(deg) {
  const rounded = roundAngle(deg, 10);
  return String(rounded);
}

function formatCoord(value) {
  return String(roundAngle(value, 100));
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

function normalize3(v) {
  const length = Math.hypot(v[0], v[1], v[2]);
  return length > 0 ? [v[0] / length, v[1] / length, v[2] / length] : [0, 0, 0];
}

// Orthonormal zero-roll reference frame matching virtual-walls.mjs wallFrame().
function zeroRollFrame(dir) {
  const rawSide = cross3(dir, [0, 1, 0]);
  const vertical = Math.hypot(rawSide[0], rawSide[1], rawSide[2]) < 1e-6;
  const side0 = vertical ? [1, 0, 0] : normalize3(rawSide);
  const up0 = normalize3(cross3(side0, dir));
  const sideBase = vertical ? normalize3(cross3(dir, up0)) : side0;
  return { side0: sideBase, up0 };
}

function wallFrame(wall) {
  const dx = wall.b[0] - wall.a[0], dy = wall.b[1] - wall.a[1], dz = wall.b[2] - wall.a[2];
  const len3d = Math.hypot(dx, dy, dz);
  const dir = len3d > 0 ? [dx / len3d, dy / len3d, dz / len3d] : [0, 0, 1];
  const { side0, up0 } = zeroRollFrame(dir);
  const roll = Number.isFinite(wall.roll) ? wall.roll : 0;
  const r = roll * DEG2RAD;
  const c = Math.cos(r), s = Math.sin(r);
  const up = [up0[0] * c + side0[0] * s, up0[1] * c + side0[1] * s, up0[2] * c + side0[2] * s];
  const side = [side0[0] * c - up0[0] * s, side0[1] * c - up0[1] * s, side0[2] * c - up0[2] * s];
  return { dir, up, side, side0, up0, len3d, roll };
}

function wallAngles(wall) {
  const dx = wall.b[0] - wall.a[0], dy = wall.b[1] - wall.a[1], dz = wall.b[2] - wall.a[2];
  const horiz = Math.hypot(dx, dz);
  const yaw = horiz < 1e-6 ? 0 : Math.atan2(dx, dz) * RAD2DEG;
  const pitch = Math.atan2(dy, horiz) * RAD2DEG;
  const roll = Number.isFinite(wall.roll) ? wall.roll : 0;
  return { yaw, pitch, roll };
}

function endpointsFromAngles(mid, len3d, yawDeg, pitchDeg) {
  const y = yawDeg * DEG2RAD, p = pitchDeg * DEG2RAD;
  const cp = Math.cos(p);
  const dir = [Math.sin(y) * cp, Math.sin(p), Math.cos(y) * cp];
  const half = len3d / 2;
  return {
    a: [mid[0] - dir[0] * half, mid[1] - dir[1] * half, mid[2] - dir[2] * half],
    b: [mid[0] + dir[0] * half, mid[1] + dir[1] * half, mid[2] + dir[2] * half],
  };
}

function isWallRolled(wall) {
  return Math.abs(wall?.roll ?? 0) >= ROLL_EPS;
}

function isValidSpan(a, b, roll) {
  if (Math.abs(roll) >= ROLL_EPS)
    return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) >= 0.05;
  return Math.hypot(b[0] - a[0], b[2] - a[2]) >= 0.05;
}

function setWallRoll(wall, rollDeg) {
  const wrapped = wrapDegrees(rollDeg);
  if (Math.abs(wrapped) < ROLL_EPS) delete wall.roll;
  else wall.roll = clamp(wrapped, -180, 180);
}

function displayWallLength(wall) {
  if (Math.abs(wall.b[1] - wall.a[1]) > 1e-3)
    return Math.hypot(wall.b[0] - wall.a[0], wall.b[1] - wall.a[1], wall.b[2] - wall.a[2]);
  return wallLength(wall);
}

function canvasPoint(renderer, event) {
  const rect = renderer.domElement.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) / rect.width * 2 - 1,
    y: -(event.clientY - rect.top) / rect.height * 2 + 1,
  };
}

function triangleGeometry(wall) {
  const points = [];
  for (const triangle of wallMeshTriangles(wall)) points.push(...triangle.a, ...triangle.b, ...triangle.c);
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(points, 3));
  geometry.computeBoundingSphere();
  return geometry;
}

function edgeGeometry(wall) {
  const points = wallLineSegments(wall).flat(2);
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(points, 3));
  geometry.computeBoundingSphere();
  return geometry;
}

function download(payload, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)],
    { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url; anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function createWallEditor({ root, camera, renderer, overlay, pickMeshes, requestRender,
  fallbackHeight = () => null, onGizmoDrag = () => {}, notify = () => {} }) {
  const document = root.ownerDocument ?? root;
  const $ = id => root.querySelector(`#${id}`);
  const raycaster = new Raycaster(), pointer = new Vector2();
  const group = new Group();
  group.name = "virtual-wall-editor";
  group.visible = false;
  overlay.add(group);

  const fillMaterial = new MeshBasicMaterial({ color: "#ff7a00", side: DoubleSide, transparent: true,
    opacity: 0.22, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -8, polygonOffsetUnits: -8 });
  const selectedMaterial = new MeshBasicMaterial({ color: "#ffd23f", side: DoubleSide, transparent: true,
    opacity: 0.48, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -9, polygonOffsetUnits: -9 });
  const edgeMaterial = new LineBasicMaterial({ color: "#c45100" });
  const selectedEdgeMaterial = new LineBasicMaterial({ color: "#9b6a00" });
  const previewMaterial = new LineBasicMaterial({ color: "#fff3b0" });

  let track = "", enabled = false, visible = false, walls = [], selectedIndex = -1, pending = null, pointerDown = null;
  let gizmoMode = "translate", targetMode = "wall", dragBase = null, syncingGizmo = false, gizmoDragging = false;
  let history = [], dragUndoSnapshot = null, dragMutated = false;
  const inputHistoryArmed = new Map();
  let meshes = [], edges = [];
  let preview = null;
  const cleanups = [];
  const listen = (target, type, handler, options) => {
    target.addEventListener(type, handler, options);
    cleanups.push(() => target.removeEventListener(type, handler, options));
  };
  const previewGeometry = new BufferGeometry();
  previewGeometry.setAttribute("position", new Float32BufferAttribute([0, 0, 0, 0, 0, 0], 3));
  preview = new Line(previewGeometry, previewMaterial);
  preview.visible = false;
  preview.renderOrder = 20;
  group.add(preview);

  // World-space translate arrows or local-space rotate rings for the selected wall.
  const gizmoTarget = new Group();
  gizmoTarget.name = "virtual-wall-gizmo-target";
  const gizmo = new TransformControls(camera, renderer.domElement);
  gizmo.setMode("translate");
  gizmo.setSpace("world");
  gizmo.setSize(0.9);
  const gizmoHelper = gizmo.getHelper ? gizmo.getHelper() : gizmo;
  gizmoHelper.visible = false;
  overlay.add(gizmoTarget);
  overlay.add(gizmoHelper);
  gizmo.addEventListener("dragging-changed", event => {
    gizmoDragging = !!event.value;
    onGizmoDrag(gizmoDragging);
    if (gizmoDragging) {
      dragUndoSnapshot = snapshotState();
      dragMutated = false;
    } else {
      if (dragMutated && dragUndoSnapshot) pushHistory(dragUndoSnapshot);
      dragUndoSnapshot = null;
      dragMutated = false;
      saveDraft();
      renderList();
      syncGizmoPose();
      syncInputs(walls[selectedIndex] ?? null);
    }
  });
  gizmo.addEventListener("objectChange", applyGizmo);

  function status(message, kind = "") {
    const element = $("wallStatus");
    element.textContent = message;
    element.dataset.kind = kind;
    notify(message, kind);
  }

  function draftKey() { return `${DRAFT_PREFIX}${track}`; }

  function saveDraft() {
    try {
      document.defaultView?.localStorage?.setItem(draftKey(),
        JSON.stringify({ version: 1, track, name: $("wallName").value.trim(), walls }));
    } catch { /* private mode or file URL: the server save still works */ }
  }

  function readDraft() {
    try {
      const raw = document.defaultView?.localStorage?.getItem(draftKey());
      if (!raw) return null;
      return normalizeWallDocument(JSON.parse(raw), { track });
    } catch { return null; }
  }

  function snapshotState() {
    return JSON.stringify({ walls, selectedIndex });
  }

  function pushHistory(snapshot = snapshotState()) {
    if (history.length && history[history.length - 1] === snapshot) return;
    history.push(snapshot);
    if (history.length > MAX_HISTORY) history.shift();
  }

  function consumeInputHistory(id, { commit = false } = {}) {
    if (inputHistoryArmed.has(id)) {
      const snapshot = inputHistoryArmed.get(id);
      if (snapshot !== null) {
        pushHistory(snapshot);
        inputHistoryArmed.set(id, null);
      }
      return;
    }
    pushHistory();
    if (!commit) inputHistoryArmed.set(id, null);
  }

  function undo() {
    if (!history.length) {
      status("되돌릴 작업이 없습니다.");
      return;
    }
    const prev = JSON.parse(history.pop());
    walls = Array.isArray(prev.walls) ? prev.walls : [];
    selectedIndex = Number.isInteger(prev.selectedIndex)
      ? Math.min(prev.selectedIndex, walls.length - 1)
      : walls.length - 1;
    if (walls.length && selectedIndex < 0) selectedIndex = walls.length - 1;
    pending = null;
    preview.visible = false;
    inputHistoryArmed.clear();
    saveDraft();
    rebuild();
    status("이전 상태로 되돌렸습니다.", "ok");
  }

  function clearDraft() {
    try {
      document.defaultView?.localStorage?.removeItem(draftKey());
    } catch { /* private mode or file URL: the server save still works */ }
  }

  function clearGroup() {
    for (const mesh of meshes) {
      group.remove(mesh);
      mesh.geometry.dispose();
    }
    for (const line of edges) {
      group.remove(line);
      line.geometry.dispose();
    }
    meshes = []; edges = [];
  }

  function wallPoint(wall, mode) {
    if (mode === "a") return wall.a;
    if (mode === "b") return wall.b;
    return [(wall.a[0] + wall.b[0]) / 2, (wall.a[1] + wall.b[1]) / 2, (wall.a[2] + wall.b[2]) / 2];
  }

  function moved(point, delta) {
    return [point[0] + delta[0], point[1] + delta[1], point[2] + delta[2]];
  }

  function updateWallVisual(index) {
    const wall = walls[index];
    const mesh = meshes[index], line = edges[index];
    if (!wall) return;
    if (mesh) { mesh.geometry.dispose(); mesh.geometry = triangleGeometry(wall); }
    if (line) { line.geometry.dispose(); line.geometry = edgeGeometry(wall); }
  }

  function syncFlatButton(rollValue) {
    const button = $("wallLayFlat");
    if (!button) return;
    const isFlat = Math.abs(Math.abs(rollValue) - 90) < 1e-2;
    button.classList.toggle("active", isFlat);
    button.setAttribute("aria-pressed", isFlat ? "true" : "false");
  }

  function syncInputs(wall, { skipId = "" } = {}) {
    const setVal = (id, text) => {
      if (id === skipId) return;
      const el = $(id);
      if (!el || document.activeElement === el) return;
      el.value = text;
    };
    const posLabel = $("wallPosLabel");
    if (posLabel) {
      posLabel.textContent = targetMode === "a" ? "끝점 A(m)" : (targetMode === "b" ? "끝점 B(m)" : "중심(m)");
    }
    for (const { id } of POS_INPUTS) {
      const el = $(id);
      if (el) el.disabled = !wall;
    }
    if (!wall) {
      for (const { id } of POS_INPUTS) setVal(id, "");
      const roll = Number($("wallRoll")?.value);
      syncFlatButton(Number.isFinite(roll) ? roll : 0);
      return;
    }
    const angles = wallAngles(wall);
    const point = wallPoint(wall, targetMode);
    setVal("wallHeight", String(roundAngle(wall.height, 100)));
    setVal("wallThickness", String(roundAngle(wall.thickness, 1000)));
    setVal("wallYaw", formatAngle(angles.yaw));
    setVal("wallPitch", formatAngle(angles.pitch));
    setVal("wallRoll", formatAngle(angles.roll));
    setVal("wallPosX", formatCoord(point[0]));
    setVal("wallPosY", formatCoord(point[1]));
    setVal("wallPosZ", formatCoord(point[2]));
    syncFlatButton(angles.roll);
  }

  function updateModeButtons() {
    for (const button of root.querySelectorAll("[data-wall-gizmo]")) {
      const active = button.dataset.wallGizmo === gizmoMode;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    }
    for (const button of root.querySelectorAll("[data-wall-move]")) {
      const active = gizmoMode === "translate" && button.dataset.wallMove === targetMode;
      button.classList.toggle("active", active);
      button.classList.toggle("dim", gizmoMode === "rotate");
      button.setAttribute("aria-pressed", active ? "true" : "false");
    }
  }

  function syncGizmoPose() {
    dragBase = null;
    if (!enabled || selectedIndex < 0 || selectedIndex >= walls.length) return;
    const wall = walls[selectedIndex];
    syncingGizmo = true;
    try {
      if (gizmoMode === "rotate") {
        const mid = wallPoint(wall, "wall");
        const frame = wallFrame(wall);
        const basis = new Matrix4().makeBasis(
          new Vector3(...frame.dir),
          new Vector3(...frame.up),
          new Vector3(...frame.side),
        );
        const quat0 = new Quaternion().setFromRotationMatrix(basis);
        gizmoTarget.position.set(mid[0], mid[1], mid[2]);
        gizmoTarget.quaternion.copy(quat0);
        dragBase = {
          mode: "rotate",
          mid,
          len3d: frame.len3d,
          dir0: frame.dir,
          up0: frame.up,
          side0: frame.side,
          quat0,
        };
      } else {
        const point = wallPoint(wall, targetMode);
        gizmoTarget.position.set(point[0], point[1], point[2]);
        gizmoTarget.quaternion.identity();
        dragBase = {
          mode: "translate",
          a: [...wall.a],
          b: [...wall.b],
          position: [...point],
        };
      }
    } finally {
      syncingGizmo = false;
    }
  }

  function attachGizmo() {
    dragBase = null;
    if (!enabled || selectedIndex < 0 || selectedIndex >= walls.length) {
      gizmo.detach(); gizmoHelper.visible = false;
      requestRender();
      return;
    }
    gizmo.setMode(gizmoMode);
    gizmo.setSpace(gizmoMode === "rotate" ? "local" : "world");
    syncGizmoPose();
    gizmo.attach(gizmoTarget);
    gizmoHelper.visible = true;
    requestRender();
  }

  function applyGizmo() {
    if (syncingGizmo) return;
    const wall = walls[selectedIndex];
    if (!wall || !dragBase) return;
    if (dragBase.mode === "rotate") {
      const deltaQ = gizmoTarget.quaternion.clone().multiply(dragBase.quat0.clone().invert());
      const newDirVec = new Vector3(...dragBase.dir0).applyQuaternion(deltaQ).normalize();
      const newUpVec = new Vector3(...dragBase.up0).applyQuaternion(deltaQ).normalize();
      const newDir = [newDirVec.x, newDirVec.y, newDirVec.z];
      const newUp = [newUpVec.x, newUpVec.y, newUpVec.z];
      const half = dragBase.len3d / 2;
      const nextA = [
        dragBase.mid[0] - newDir[0] * half,
        dragBase.mid[1] - newDir[1] * half,
        dragBase.mid[2] - newDir[2] * half,
      ];
      const nextB = [
        dragBase.mid[0] + newDir[0] * half,
        dragBase.mid[1] + newDir[1] * half,
        dragBase.mid[2] + newDir[2] * half,
      ];
      const { side0, up0 } = zeroRollFrame(newDir);
      const rollDeg = wrapDegrees(Math.atan2(dot3(newUp, side0), dot3(newUp, up0)) * RAD2DEG);
      const cleanRoll = Math.abs(rollDeg) < ROLL_EPS ? 0
        : (Math.abs(rollDeg) < 0.01 ? rollDeg : roundAngle(rollDeg, 100));
      if (!isValidSpan(nextA, nextB, cleanRoll)) return;
      wall.a = nextA;
      wall.b = nextB;
      setWallRoll(wall, cleanRoll);
      dragMutated = true;
      updateWallVisual(selectedIndex);
      syncInputs(wall);
      requestRender();
      return;
    }
    const delta = [gizmoTarget.position.x - dragBase.position[0],
      gizmoTarget.position.y - dragBase.position[1], gizmoTarget.position.z - dragBase.position[2]];
    const nextA = targetMode === "b" ? [...wall.a] : moved(dragBase.a, delta);
    const nextB = targetMode === "a" ? [...wall.b] : moved(dragBase.b, delta);
    if (!isValidSpan(nextA, nextB, wall.roll ?? 0)) {
      syncingGizmo = true;
      gizmoTarget.position.set(...dragBase.position);
      syncingGizmo = false;
      return;
    }
    wall.a = nextA;
    wall.b = nextB;
    dragMutated = true;
    updateWallVisual(selectedIndex);
    syncInputs(wall);
    requestRender();
  }

  function setGizmoMode(mode) {
    gizmoMode = mode === "rotate" ? "rotate" : "translate";
    updateModeButtons();
    syncInputs(walls[selectedIndex] ?? null);
    attachGizmo();
  }

  function setTargetMode(mode) {
    targetMode = ["wall", "a", "b"].includes(mode) ? mode : "wall";
    gizmoMode = "translate";
    updateModeButtons();
    syncInputs(walls[selectedIndex] ?? null);
    attachGizmo();
  }

  function rebuild() {
    clearGroup();
    walls.forEach((wall, index) => {
      const isSelected = enabled && index === selectedIndex;
      const material = isSelected ? selectedMaterial : fillMaterial;
      const mesh = new Mesh(triangleGeometry(wall), material);
      mesh.userData.wallIndex = index;
      mesh.renderOrder = isSelected ? 12 : 10;
      group.add(mesh); meshes.push(mesh);
      const line = new LineSegments(edgeGeometry(wall),
        isSelected ? selectedEdgeMaterial : edgeMaterial);
      line.userData.wallIndex = index;
      line.renderOrder = 13;
      group.add(line); edges.push(line);
    });
    group.visible = visible;
    renderList();
    syncInputs(walls[selectedIndex] ?? null);
    attachGizmo();
    requestRender();
  }

  function renderList() {
    const list = $("wallList");
    list.replaceChildren();
    walls.forEach((wall, index) => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "wall-row" + (index === selectedIndex ? " selected" : "");
      const rollLabel = isWallRolled(wall) ? ` [${formatAngle(wall.roll)}°]` : "";
      button.textContent = `${index + 1}. ${displayWallLength(wall).toFixed(1)} m · 높이 ${wall.height.toFixed(1)}${rollLabel}`;
      button.addEventListener("click", () => { selectedIndex = index; rebuild(); });
      const remove = document.createElement("button");
      remove.type = "button"; remove.className = "wall-delete"; remove.textContent = "삭제";
      remove.addEventListener("click", event => {
        event.stopPropagation();
        pushHistory();
        walls.splice(index, 1);
        if (selectedIndex >= walls.length) selectedIndex = walls.length - 1;
        changed();
      });
      item.append(button, remove);
      list.append(item);
    });
    $("wallCount").textContent = walls.length ? `${walls.length}개` : "배치된 벽 없음";
  }

  function changed() {
    if (selectedIndex >= walls.length) selectedIndex = walls.length - 1;
    saveDraft();
    rebuild();
  }

  function groundPoint(event) {
    const point = canvasPoint(renderer, event);
    pointer.set(point.x, point.y);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects([...pickMeshes.values()], false);
    if (hits.length) return hits[0].point.toArray();
    // Section surfaces leave gaps at jumps; keep the current height so a wall
    // can still span them instead of forcing the click back onto a road mesh.
    const height = pending ? pending[1] : fallbackHeight?.();
    if (!Number.isFinite(height)) return null;
    const hit = new Vector3();
    const plane = new Plane(new Vector3(0, 1, 0), -height);
    if (!raycaster.ray.intersectPlane(plane, hit)) return null;
    return raycaster.ray.origin.distanceTo(hit) < 4000 ? hit.toArray() : null;
  }

  function wallHit(event) {
    const point = canvasPoint(renderer, event);
    pointer.set(point.x, point.y);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(meshes, false)[0];
    return hit ? hit.object.userData.wallIndex : -1;
  }

  function updatePreview(point) {
    const values = previewGeometry.getAttribute("position");
    values.setXYZ(0, pending[0], pending[1] + 0.04, pending[2]);
    values.setXYZ(1, point[0], point[1] + 0.04, point[2]);
    values.needsUpdate = true;
    preview.visible = enabled;
    requestRender();
  }

  function placeAt(point) {
    if (!pending) {
      pending = point;
      $("wallHint").textContent = "시작점이 지정되었습니다. 끝점을 클릭해 벽을 완성하세요 (빈 구간은 현재 높이로 보간, Esc: 취소).";
      updatePreview(point);
      return;
    }
    let wall;
    try {
      const roll = Number($("wallRoll").value);
      const options = {
        height: Number($("wallHeight").value),
        thickness: Number($("wallThickness").value),
        id: `w${walls.length + 1}`,
      };
      if (Number.isFinite(roll) && Math.abs(roll) >= ROLL_EPS) options.roll = clamp(roll, -180, 180);
      wall = wallFromPoints(pending, point, options);
    } catch (error) {
      status(error.message, "error");
      return;
    }
    pushHistory();
    walls.push(wall);
    pending = null;
    preview.visible = false;
    selectedIndex = walls.length - 1;
    $("wallHint").textContent = "다시 클릭하면 다음 벽을 배치합니다. 벽을 선택해 XYZ 화살표로 이동할 수 있습니다 (Esc: 취소).";
    status(`${walls.length}번째 벽을 배치했습니다. 완료 후 '맵 라이브러리에 저장'을 눌러주세요.`, "ok");
    changed();
  }

  function pointerDownHandler(event) {
    if (!enabled || event.button !== 0 || gizmo.axis || gizmo.dragging) return false;
    pointerDown = { x: event.clientX, y: event.clientY };
    return true;
  }

  function pointerMoveHandler(event) {
    if (!enabled || !pending || gizmo.axis || gizmo.dragging) return false;
    const point = groundPoint(event);
    if (point) updatePreview(point);
    return false;
  }

  function pointerUpHandler(event) {
    if (!enabled) return false;
    if (gizmo.axis || gizmo.dragging) return true;
    const down = pointerDown; pointerDown = null;
    if (!down || event.button !== 0 || Math.hypot(event.clientX - down.x, event.clientY - down.y) > 5)
      return true;
    const index = wallHit(event);
    if (index >= 0) {
      selectedIndex = index;
      rebuild();
      return true;
    }
    const point = groundPoint(event);
    if (!point) {
      status("노면 또는 현재 높이 평면 위를 클릭하세요. 빈 구간은 지정된 높이로 자동 보간됩니다.", "error");
      return true;
    }
    placeAt(point);
    return true;
  }

  function keyDownHandler(event) {
    if (!enabled) return false;
    if (event.key === "Escape") {
      pending = null; preview.visible = false;
      $("wallHint").textContent = "노면을 클릭해 점을 찍으세요. 벽을 선택한 뒤 XYZ 화살표를 끌어 이동할 수 있으며, 빈 구간은 현재 높이로 보간됩니다.";
      requestRender();
      return true;
    }
    if ((event.key === "Delete" || event.key === "Backspace") && selectedIndex >= 0) {
      pushHistory();
      walls.splice(selectedIndex, 1);
      pending = null; preview.visible = false;
      changed();
      return true;
    }
    return false;
  }

  async function refreshVariants(selectId = "") {
    let entries = [];
    try {
      const response = await fetch(`api/virtual-walls?track=${encodeURIComponent(track)}`, { cache: "no-store" });
      if (response.ok) entries = (await response.json()).maps ?? [];
    } catch { /* the editor stays usable offline; save reports the real error */ }
    const select = $("wallVariants");
    select.replaceChildren();
    const blank = document.createElement("option");
    blank.value = ""; blank.textContent = entries.length ? "저장된 가상 맵 선택…" : "저장된 가상 맵이 없습니다";
    select.append(blank);
    for (const entry of entries) {
      const option = document.createElement("option");
      option.value = entry.id;
      option.textContent = `${entry.name || entry.slug} · ${entry.count ?? entry.walls?.length ?? 0}개`;
      select.append(option);
    }
    if (selectId) select.value = selectId;
    return entries;
  }

  async function loadVariant(id) {
    if (!id) return;
    try {
      const response = await fetch(`api/virtual-walls?track=${encodeURIComponent(track)}&id=${encodeURIComponent(id)}`,
        { cache: "no-store" });
      if (!response.ok) throw new Error(`불러오기 실패: HTTP ${response.status}`);
      const entry = await response.json();
      const loaded = normalizeWallDocument(entry, { track });
      walls = loaded.walls;
      selectedIndex = walls.length - 1;
      $("wallName").value = entry.name || entry.slug || "walls";
      pending = null; preview.visible = false;
      $("wallHint").textContent = `${entry.name || entry.slug} 맵을 열었습니다. 수정 후 저장하면 같은 가상 맵에 덮어씁니다.`;
      status(`${entry.id} 불러오기 완료`, "ok");
      clearDraft();
      history = [];
      inputHistoryArmed.clear();
      dragUndoSnapshot = null;
      dragMutated = false;
      rebuild();
      await refreshVariants(entry.id);
    } catch (error) {
      status(error.message, "error");
    }
  }

  async function save() {
    const name = $("wallName").value.trim();
    if (!name) { status("먼저 가상 맵 이름을 입력하세요.", "error"); return; }
    try {
      const payload = normalizeWallDocument({ track, name, walls }, { track });
      const response = await fetch(`api/virtual-walls?track=${encodeURIComponent(track)}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      const answer = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(answer.error || `저장 실패: HTTP ${response.status}`);
      clearDraft();
      status(`저장 완료! 훈련 패널에서 '${answer.mapId}' 맵을 선택해 학습할 수 있습니다.`, "ok");
      await refreshVariants(answer.id);
    } catch (error) {
      status(error.message, "error");
    }
  }

  function newSet() {
    if (walls.length) pushHistory();
    walls = []; selectedIndex = -1; pending = null; preview.visible = false;
    $("wallName").value = "walls";
    $("wallHint").textContent = "노면을 클릭해 점을 찍으세요. 벽을 선택한 뒤 XYZ 화살표를 끌어 이동할 수 있으며, 빈 구간은 현재 높이로 보간됩니다.";
    status("편집 영역을 비웠습니다. 기존에 저장된 가상 맵은 변경되지 않습니다.", "ok");
    changed();
  }

  function exportJson() {
    const name = $("wallName").value.trim() || "walls";
    const payload = normalizeWallDocument({ track, name, walls }, { track });
    download(payload, `${virtualMapId(track, name)}.json`);
    status("JSON으로 내보냈습니다.", "ok");
  }

  async function importJson(file) {
    try {
      const payload = normalizeWallDocument(JSON.parse(await file.text()), { track });
      pushHistory();
      walls = payload.walls; selectedIndex = walls.length - 1;
      if (payload.name) $("wallName").value = payload.name;
      pending = null; preview.visible = false;
      status(`벽 ${walls.length}개를 가져왔습니다.`, "ok");
      changed();
    } catch (error) {
      status(`가져오기 실패: ${error.message}`, "error");
    }
  }

  function setVisible(next) {
    visible = Boolean(next);
    group.visible = visible;
    if (!visible) preview.visible = false;
    requestRender();
  }

  function setEnabled(next) {
    enabled = Boolean(next);
    $("wallEditor").hidden = !enabled;
    group.visible = visible;
    if (!enabled) {
      pending = null;
      preview.visible = false;
      pointerDown = null;
      gizmo.detach();
      gizmoHelper.visible = false;
      dragBase = null;
      if (gizmoDragging) {
        gizmoDragging = false;
        onGizmoDrag(false);
      }
      rebuild();
    } else {
      if (selectedIndex < 0 && walls.length) selectedIndex = walls.length - 1;
      $("wallHint").textContent = "노면을 클릭해 점을 찍으세요. 벽을 선택한 뒤 XYZ 화살표를 끌어 이동할 수 있으며, 빈 구간은 현재 높이로 보간됩니다.";
      rebuild();
    }
  }

  function applyNumericInput(id, { commit = false } = {}) {
    const wall = walls[selectedIndex];
    const text = String($(id)?.value ?? "").trim();
    if (!text) return;
    const raw = Number(text);
    if (!Number.isFinite(raw)) return;
    if (!wall) {
      if (id === "wallRoll") syncFlatButton(clamp(raw, -180, 180));
      return;
    }
    let updated = false;
    if (id === "wallHeight") {
      const next = clamp(raw, 0.1, 20);
      if (next !== wall.height) {
        consumeInputHistory(id, { commit });
        wall.height = next;
        updated = true;
      }
      if (commit) $(id).value = String(roundAngle(next, 100));
    } else if (id === "wallThickness") {
      const next = clamp(raw, 0.02, 2);
      if (next !== wall.thickness) {
        consumeInputHistory(id, { commit });
        wall.thickness = next;
        updated = true;
      }
      if (commit) $(id).value = String(roundAngle(next, 1000));
    } else if (id === "wallYaw" || id === "wallPitch") {
      const angles = wallAngles(wall);
      const yaw = id === "wallYaw" ? clamp(raw, -180, 180) : angles.yaw;
      const pitch = id === "wallPitch" ? clamp(raw, -180, 180) : angles.pitch;
      const mid = wallPoint(wall, "wall");
      const len3d = Math.hypot(wall.b[0] - wall.a[0], wall.b[1] - wall.a[1], wall.b[2] - wall.a[2]);
      const { a, b } = endpointsFromAngles(mid, len3d, yaw, pitch);
      if (!isValidSpan(a, b, wall.roll ?? 0)) {
        if (commit) {
          status("수직 벽(Roll 0°)은 수평 길이가 0.05m 이상이어야 합니다. Roll을 먼저 설정하세요.", "error");
          syncInputs(wall);
        }
        return;
      }
      consumeInputHistory(id, { commit });
      wall.a = a;
      wall.b = b;
      updated = true;
      if (commit) $(id).value = formatAngle(id === "wallYaw" ? yaw : pitch);
    } else if (id === "wallRoll") {
      const next = clamp(raw, -180, 180);
      if (!isValidSpan(wall.a, wall.b, next)) {
        if (commit) {
          status("수직 벽(Roll 0°)은 수평 길이가 0.05m 이상이어야 합니다.", "error");
          syncInputs(wall);
        }
        return;
      }
      consumeInputHistory(id, { commit });
      setWallRoll(wall, next);
      syncFlatButton(wall.roll ?? 0);
      updated = true;
      if (commit) $(id).value = formatAngle(wall.roll ?? 0);
    }
    if (!updated) return;
    updateWallVisual(selectedIndex);
    renderList();
    syncGizmoPose();
    saveDraft();
    requestRender();
    if (commit) syncInputs(wall, { skipId: id });
  }

  function applyPosInput(id, axis, { commit = false } = {}) {
    const wall = walls[selectedIndex];
    const el = $(id);
    if (!wall || !el) return;
    const text = String(el.value ?? "").trim();
    const curPoint = wallPoint(wall, targetMode);
    if (!text) {
      if (commit) el.value = formatCoord(curPoint[axis]);
      return;
    }
    const raw = Number(text);
    if (!Number.isFinite(raw)) {
      if (commit) {
        status("유효한 숫자를 입력하세요.", "error");
        el.value = formatCoord(curPoint[axis]);
      }
      return;
    }
    if (commit && Math.abs(raw - roundAngle(curPoint[axis], 100)) < 1e-9) {
      el.value = formatCoord(curPoint[axis]);
      return;
    }
    if (Math.abs(raw - curPoint[axis]) < 1e-9) return;
    const nextA = [...wall.a];
    const nextB = [...wall.b];
    if (targetMode === "wall") {
      const delta = raw - curPoint[axis];
      nextA[axis] += delta;
      nextB[axis] += delta;
    } else if (targetMode === "a") {
      nextA[axis] = raw;
    } else {
      nextB[axis] = raw;
    }
    let validated;
    try {
      const options = {
        id: wall.id,
        height: wall.height,
        thickness: wall.thickness,
      };
      if (isWallRolled(wall)) options.roll = wall.roll;
      validated = wallFromPoints(nextA, nextB, options);
    } catch (error) {
      if (commit) {
        status(error.message, "error");
        el.value = formatCoord(curPoint[axis]);
      }
      return;
    }
    consumeInputHistory(id, { commit });
    wall.a = validated.a;
    wall.b = validated.b;
    updateWallVisual(selectedIndex);
    renderList();
    syncGizmoPose();
    saveDraft();
    requestRender();
    if (commit) {
      el.value = formatCoord(wallPoint(wall, targetMode)[axis]);
      syncInputs(wall, { skipId: id });
    }
  }

  function toggleLayFlat() {
    const wall = walls[selectedIndex];
    if (!wall) {
      const current = Number($("wallRoll").value) || 0;
      const next = Math.abs(Math.abs(current) - 90) < 1e-2 ? 0 : 90;
      $("wallRoll").value = String(next);
      syncFlatButton(next);
      status(next === 90 ? "다음 벽을 수평 발판(Roll 90°)으로 배치합니다." : "다음 벽을 수직 벽(Roll 0°)으로 배치합니다.", "ok");
      return;
    }
    const current = wall.roll ?? 0;
    const next = Math.abs(Math.abs(current) - 90) < 1e-2 ? 0 : 90;
    if (!isValidSpan(wall.a, wall.b, next)) {
      status("수직 벽(Roll 0°)은 수평 길이가 0.05m 이상이어야 합니다.", "error");
      return;
    }
    pushHistory();
    setWallRoll(wall, next);
    status(next === 90 ? "선택한 벽을 수평 발판(Roll 90°)으로 눕혔습니다." : "선택한 벽을 수직 벽(Roll 0°)으로 세웠습니다.", "ok");
    changed();
  }

  function reset(nextTrack) {
    track = nextTrack;
    const draft = readDraft();
    walls = draft?.walls ?? [];
    selectedIndex = walls.length - 1;
    pending = null; preview.visible = false;
    gizmoMode = "translate";
    targetMode = "wall";
    history = [];
    inputHistoryArmed.clear();
    dragUndoSnapshot = null;
    dragMutated = false;
    $("wallName").value = draft?.name || "walls";
    $("wallHeight").value = "1.6";
    $("wallThickness").value = "0.2";
    $("wallYaw").value = "0";
    $("wallPitch").value = "0";
    $("wallRoll").value = "0";
    updateModeButtons();
    $("wallHint").textContent = "노면을 클릭해 점을 찍으세요. 벽을 선택한 뒤 XYZ 화살표를 끌어 이동할 수 있으며, 빈 구간은 현재 높이로 보간됩니다.";
    status(draft?.walls?.length ? `저장되지 않은 임시 벽 ${draft.walls.length}개를 복구했습니다.` : "아직 배치된 벽이 없습니다.", draft?.walls?.length ? "ok" : "");
    rebuild();
    refreshVariants();
  }

  for (const [id, handler] of [
    ["wallSave", save],
    ["wallNew", newSet],
    ["wallUndo", undo],
    ["wallClear", () => { if (walls.length) pushHistory(); walls = []; pending = null; preview.visible = false; changed(); }],
    ["wallExport", exportJson],
    ["wallImport", () => $("wallFile").click()],
    ["wallLayFlat", toggleLayFlat],
  ]) listen($(id), "click", handler);
  for (const button of root.querySelectorAll("[data-wall-gizmo]"))
    listen(button, "click", () => setGizmoMode(button.dataset.wallGizmo));
  for (const button of root.querySelectorAll("[data-wall-move]"))
    listen(button, "click", () => setTargetMode(button.dataset.wallMove));
  listen($("wallLoad"), "click", () => loadVariant($("wallVariants").value));
  listen($("wallVariants"), "change", event => { if (event.target.value) loadVariant(event.target.value); });
  listen($("wallFile"), "change", event => {
    const file = event.target.files?.[0];
    if (file) importJson(file);
    event.target.value = "";
  });
  for (const id of ["wallHeight", "wallThickness", "wallYaw", "wallPitch", "wallRoll"]) {
    const el = $(id);
    if (!el) continue;
    listen(el, "focus", () => { inputHistoryArmed.set(id, snapshotState()); });
    listen(el, "blur", () => { inputHistoryArmed.delete(id); });
    listen(el, "input", () => applyNumericInput(id, { commit: false }));
    listen(el, "change", () => {
      applyNumericInput(id, { commit: true });
      if (document.activeElement === el) inputHistoryArmed.set(id, snapshotState());
      else inputHistoryArmed.delete(id);
    });
  }
  for (const { id, axis } of POS_INPUTS) {
    const el = $(id);
    if (!el) continue;
    listen(el, "focus", () => { inputHistoryArmed.set(id, snapshotState()); });
    listen(el, "blur", () => { inputHistoryArmed.delete(id); });
    listen(el, "input", () => applyPosInput(id, axis, { commit: false }));
    listen(el, "change", () => {
      applyPosInput(id, axis, { commit: true });
      if (document.activeElement === el) inputHistoryArmed.set(id, snapshotState());
      else inputHistoryArmed.delete(id);
    });
  }

  return {
    reset, setEnabled, setVisible,
    isEnabled: () => enabled,
    isVisible: () => visible,
    pointerDown: pointerDownHandler, pointerMove: pointerMoveHandler, pointerUp: pointerUpHandler,
    keyDown: keyDownHandler,
    clear() {
      walls = []; selectedIndex = -1; pending = null; preview.visible = false;
      history = []; inputHistoryArmed.clear(); dragUndoSnapshot = null; dragMutated = false;
    },
    dispose() {
      for (const cleanup of cleanups.splice(0).reverse()) cleanup();
      group.visible = false;
      gizmo.detach();
      gizmo.dispose();
      overlay.remove(gizmoHelper);
      overlay.remove(gizmoTarget);
      clearGroup();
      group.remove(preview);
      previewGeometry.dispose();
      previewMaterial.dispose();
      fillMaterial.dispose(); selectedMaterial.dispose();
      edgeMaterial.dispose(); selectedEdgeMaterial.dispose();
      overlay.remove(group);
    },
  };
}

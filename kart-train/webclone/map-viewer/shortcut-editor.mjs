// Self-contained 3D visualizer, click-to-place tool, and TransformControls
// editor for targeted shortcut-start JSON configs (rl/shortcut-starts/*.json).
import {
  ArrowHelper, BufferGeometry, Color, DoubleSide, Float32BufferAttribute, Group,
  Line, LineBasicMaterial, LineDashedMaterial, Mesh, MeshBasicMaterial,
  RingGeometry, SphereGeometry, Vector3,
} from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";

const DRAFT_PREFIX = "kart-shortcut-starts:draft:";
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MAX_BOOSTER_SLOTS = 2;
const VW_ID_RE = /^([A-Za-z0-9][A-Za-z0-9_-]*)-vw-[A-Za-z0-9_-]{1,32}$/;

const COLOR_SPAWN = 0x06b6d4;
const COLOR_SPAWN_SELECTED = 0xfacc15;
const COLOR_ARROW = 0x0284c7;
const COLOR_ARROW_SELECTED = 0xf59e0b;
const COLOR_NOISE = 0x38bdf8;
const COLOR_NOISE_SELECTED = 0xfde047;
const COLOR_TARGET = 0x16a34a;
const COLOR_TARGET_SELECTED = 0x4ade80;
const COLOR_LINK = 0x22c55e;
const COLOR_LINK_SELECTED = 0xfef08a;

export function baseTrackId(trackId) {
  const text = String(trackId ?? "").trim();
  const match = VW_ID_RE.exec(text);
  return match ? match[1] : text;
}

function roundTo(value, decimals = 3) {
  const factor = 10 ** decimals;
  const rounded = Math.round(value * factor) / factor;
  return Object.is(rounded, -0) ? 0 : rounded;
}

function fmtNum(value, decimals = 2) {
  return Number.isFinite(value) ? String(roundTo(value, decimals)) : "";
}

function fmtVec3(vec, decimals = 2) {
  if (!Array.isArray(vec) || vec.length !== 3) return "-";
  return `[${roundTo(vec[0], decimals)}, ${roundTo(vec[1], decimals)}, ${roundTo(vec[2], decimals)}]`;
}

function finiteOr(value, fallback) {
  if (typeof value === "boolean" || value === null || value === undefined || value === "") {
    return fallback;
  }
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

function asVec3(value, fallback = [0, 0, 0]) {
  if (!Array.isArray(value) || value.length !== 3) return [...fallback];
  return [
    finiteOr(value[0], fallback[0]),
    finiteOr(value[1], fallback[1]),
    finiteOr(value[2], fallback[2]),
  ];
}

function asRangeFloat(value, fallback) {
  let lo = fallback[0];
  let hi = fallback[1];
  if (Array.isArray(value) && value.length === 2) {
    lo = finiteOr(value[0], fallback[0]);
    hi = finiteOr(value[1], fallback[1]);
  } else if (value !== null && value !== undefined && value !== "") {
    const single = finiteOr(value, fallback[0]);
    lo = single;
    hi = single;
  }
  return lo <= hi ? [lo, hi] : [hi, lo];
}

function asRangeInt(value, fallback, loLim, hiLim) {
  let lo = fallback[0];
  let hi = fallback[1];
  if (Array.isArray(value) && value.length === 2) {
    lo = Math.round(finiteOr(value[0], fallback[0]));
    hi = Math.round(finiteOr(value[1], fallback[1]));
  } else if (value !== null && value !== undefined && value !== "") {
    const single = Math.round(finiteOr(value, fallback[0]));
    lo = single;
    hi = single;
  }
  if (lo > hi) [lo, hi] = [hi, lo];
  return [clamp(lo, loLim, hiLim), clamp(hi, loLim, hiLim)];
}

// Y-up right-handed convention matching rl/shortcut_start.py:
// yaw=0 -> +Z [0, 1], yaw=90 -> +X [1, 0].
export function normalizeFwd(fwd, yawDegFallback = 0) {
  if (Array.isArray(fwd) && (fwd.length === 2 || fwd.length === 3)) {
    const fx = finiteOr(fwd[0], NaN);
    const fz = finiteOr(fwd.length === 3 ? fwd[2] : fwd[1], NaN);
    const norm = Math.hypot(fx, fz);
    if (Number.isFinite(norm) && norm >= 1e-6) {
      return [fx / norm, fz / norm];
    }
  }
  return yawDegToFwd(yawDegFallback);
}

export function fwdToYawDeg(fwd) {
  const [fx, fz] = normalizeFwd(fwd);
  return Math.atan2(fx, fz) * RAD2DEG;
}

export function yawDegToFwd(yawDeg) {
  const rad = finiteOr(yawDeg, 0) * DEG2RAD;
  const fx = Math.sin(rad);
  const fz = Math.cos(rad);
  const norm = Math.hypot(fx, fz) || 1;
  return [fx / norm, fz / norm];
}

// Unit horizontal vector perpendicular to fwd [fx, fz] in the XZ plane.
export function perpXZ(fwd) {
  const [fx, fz] = normalizeFwd(fwd);
  return [fz, -fx];
}

// Rotate horizontal unit vector [fx, fz] by deltaRad around +Y.
export function rotateFwdXZ(fwd, deltaRad) {
  const [fx, fz] = normalizeFwd(fwd);
  const c = Math.cos(deltaRad);
  const s = Math.sin(deltaRad);
  const nx = fx * c + fz * s;
  const nz = fz * c - fx * s;
  const norm = Math.hypot(nx, nz) || 1;
  return [nx / norm, nz / norm];
}

export function normalizeSpawn(entry, index = 0) {
  const src = entry && typeof entry === "object" ? entry : {};
  const id = String(src.id || `spawn_${index}`).trim() || `spawn_${index}`;
  const pos = asVec3(src.pos, [0, 0, 0]);
  const fwd = normalizeFwd(src.fwd, finiteOr(src.yaw_deg, 0));

  const rawSec = src.section;
  const section = (rawSec === null || rawSec === undefined || typeof rawSec === "boolean")
    ? -1
    : Math.max(-1, Math.trunc(finiteOr(rawSec, -1)));

  const speedRaw = asRangeFloat(src.speed_kmh, [200.0, 240.0]);
  const speed_kmh = [Math.max(0, speedRaw[0]), Math.max(0, speedRaw[1])];

  const gaugeRaw = asRangeFloat(src.gauge, [0.5, 0.95]);
  const gauge = [clamp(gaugeRaw[0], 0, 1), clamp(gaugeRaw[1], 0, 1)];

  const boosters = asRangeInt(src.boosters, [1, MAX_BOOSTER_SLOTS], 0, MAX_BOOSTER_SLOTS);
  const lateral_noise_m = Math.max(0, finiteOr(src.lateral_noise_m, 0));
  const yaw_noise_rad = Math.max(0, finiteOr(src.yaw_noise_rad, 0));

  const rawTsec = src.target_section;
  const target_section = (rawTsec === null || rawTsec === undefined || typeof rawTsec === "boolean")
    ? -1
    : Math.max(-1, Math.trunc(finiteOr(rawTsec, -1)));

  const hasTarget = Array.isArray(src.target_pos) && src.target_pos.length === 3;
  const target_pos = hasTarget ? asVec3(src.target_pos) : null;
  const target_radius_m = hasTarget
    ? Math.max(0, finiteOr(src.target_radius_m, 15.0))
    : 0;

  const deadline_s = Math.max(0, finiteOr(src.deadline_s, 5.0));
  const weightRaw = finiteOr(src.weight, 1.0);
  const weight = weightRaw > 0 ? weightRaw : 1.0;
  const early_fail = src.early_fail === undefined ? true : Boolean(src.early_fail);

  return {
    id,
    pos: [roundTo(pos[0], 4), roundTo(pos[1], 4), roundTo(pos[2], 4)],
    fwd: [roundTo(fwd[0], 6), roundTo(fwd[1], 6)],
    section,
    speed_kmh: [roundTo(speed_kmh[0], 3), roundTo(speed_kmh[1], 3)],
    gauge: [roundTo(gauge[0], 4), roundTo(gauge[1], 4)],
    boosters,
    lateral_noise_m: roundTo(lateral_noise_m, 4),
    yaw_noise_rad: roundTo(yaw_noise_rad, 4),
    target_section,
    target_pos: target_pos
      ? [roundTo(target_pos[0], 4), roundTo(target_pos[1], 4), roundTo(target_pos[2], 4)]
      : null,
    target_radius_m: roundTo(target_radius_m, 4),
    deadline_s: roundTo(deadline_s, 4),
    weight: roundTo(weight, 4),
    early_fail,
  };
}

export function normalizeShortcutDocument(raw, fallbackTrack = "") {
  const src = raw && typeof raw === "object" ? raw : {};
  const track = baseTrackId(src.track || fallbackTrack);
  const name = String(src.name || "shortcut").trim() || "shortcut";
  const spawns = Array.isArray(src.spawns)
    ? src.spawns.map((entry, idx) => normalizeSpawn(entry, idx))
    : [];
  return { version: 1, track, name, spawns };
}

function makeDefaultSpawn(index, anchorPoint = null, sectionId = -1) {
  const pos = anchorPoint
    ? [roundTo(anchorPoint[0], 2), roundTo(anchorPoint[1], 2), roundTo(anchorPoint[2], 2)]
    : [0, 0, 0];
  return normalizeSpawn({
    id: `spawn_${index + 1}`,
    pos,
    fwd: [0, 1],
    section: Number.isInteger(sectionId) ? sectionId : -1,
    speed_kmh: [200.0, 240.0],
    gauge: [0.5, 0.95],
    boosters: [1, 2],
    lateral_noise_m: 1.5,
    yaw_noise_rad: 0.08,
    target_section: -1,
    target_pos: [roundTo(pos[0], 2), roundTo(pos[1] + 5, 2), roundTo(pos[2] + 40, 2)],
    target_radius_m: 8.5,
    deadline_s: 3.5,
    weight: 1.0,
    early_fail: true,
  }, index);
}

function downloadJson(payload, filename, doc) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
  );
  const anchor = doc.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function disposeObjectTree(root) {
  const geometries = new Set();
  const materials = new Set();
  root.traverse(obj => {
    if (obj.geometry) geometries.add(obj.geometry);
    if (Array.isArray(obj.material)) {
      for (const m of obj.material) if (m) materials.add(m);
    } else if (obj.material) {
      materials.add(obj.material);
    }
  });
  for (const g of geometries) g.dispose?.();
  for (const m of materials) m.dispose?.();
}

function buildSpawnVisual(spawn, selected) {
  const g = new Group();
  g.name = `sc-spawn-${spawn.id}`;
  const [px, py, pz] = spawn.pos;
  const [fx, fz] = normalizeFwd(spawn.fwd);
  const [rx, rz] = perpXZ([fx, fz]);

  // Spawn sphere
  const sphereColor = selected ? COLOR_SPAWN_SELECTED : COLOR_SPAWN;
  const sphere = new Mesh(
    new SphereGeometry(selected ? 1.15 : 0.85, 16, 12),
    new MeshBasicMaterial({ color: sphereColor }),
  );
  sphere.position.set(px, py + 0.55, pz);
  sphere.renderOrder = selected ? 18 : 15;
  g.add(sphere);

  // Ground ring
  const ring = new Mesh(
    new RingGeometry(selected ? 1.55 : 1.25, selected ? 2.15 : 1.75, 28),
    new MeshBasicMaterial({
      color: sphereColor,
      side: DoubleSide,
      transparent: true,
      opacity: selected ? 0.9 : 0.55,
      depthWrite: false,
    }),
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.set(px, py + 0.1, pz);
  ring.renderOrder = selected ? 17 : 14;
  g.add(ring);

  // Heading arrow
  const arrowLen = selected ? 13 : 10;
  const arrowColor = selected ? COLOR_ARROW_SELECTED : COLOR_ARROW;
  const arrow = new ArrowHelper(
    new Vector3(fx, 0, fz),
    new Vector3(px, py + 0.55, pz),
    arrowLen,
    arrowColor,
    selected ? 2.6 : 2.1,
    selected ? 1.6 : 1.25,
  );
  arrow.renderOrder = selected ? 18 : 15;
  g.add(arrow);

  // Lateral noise bar + end ticks
  const noiseColor = selected ? COLOR_NOISE_SELECTED : COLOR_NOISE;
  const lat = Number(spawn.lateral_noise_m) || 0;
  if (lat > 0) {
    const yLat = py + 0.35;
    const lx0 = px - rx * lat;
    const lz0 = pz - rz * lat;
    const lx1 = px + rx * lat;
    const lz1 = pz + rz * lat;
    const tick = 0.7;
    const barMat = new LineBasicMaterial({
      color: noiseColor,
      transparent: true,
      opacity: selected ? 0.95 : 0.6,
    });
    const addSeg = (ax, ay, az, bx, by, bz) => {
      const geo = new BufferGeometry();
      geo.setAttribute("position", new Float32BufferAttribute([ax, ay, az, bx, by, bz], 3));
      const line = new Line(geo, barMat);
      line.renderOrder = selected ? 17 : 14;
      g.add(line);
    };
    addSeg(lx0, yLat, lz0, lx1, yLat, lz1);
    addSeg(lx0 - fx * tick, yLat, lz0 - fz * tick, lx0 + fx * tick, yLat, lz0 + fz * tick);
    addSeg(lx1 - fx * tick, yLat, lz1 - fz * tick, lx1 + fx * tick, yLat, lz1 + fz * tick);
  }

  // Yaw noise fan rays + subtle arc
  const yawNoise = Number(spawn.yaw_noise_rad) || 0;
  if (yawNoise > 0) {
    const fanLen = selected ? 12 : 9.5;
    const yFan = py + 0.45;
    const fanMat = new LineBasicMaterial({
      color: noiseColor,
      transparent: true,
      opacity: selected ? 0.85 : 0.45,
    });
    for (const sign of [-1, 1]) {
      const [dx, dz] = rotateFwdXZ([fx, fz], sign * yawNoise);
      const rayGeo = new BufferGeometry();
      rayGeo.setAttribute(
        "position",
        new Float32BufferAttribute([px, yFan, pz, px + dx * fanLen, yFan, pz + dz * fanLen], 3),
      );
      const ray = new Line(rayGeo, fanMat);
      ray.renderOrder = selected ? 17 : 14;
      g.add(ray);
    }
    const steps = 12;
    const arcPts = [];
    for (let i = 0; i <= steps; i++) {
      const t = -yawNoise + (2 * yawNoise * i) / steps;
      const [dx, dz] = rotateFwdXZ([fx, fz], t);
      arcPts.push(px + dx * fanLen, yFan, pz + dz * fanLen);
    }
    const arcGeo = new BufferGeometry();
    arcGeo.setAttribute("position", new Float32BufferAttribute(arcPts, 3));
    const arc = new Line(arcGeo, fanMat);
    arc.renderOrder = selected ? 17 : 14;
    g.add(arc);
  }

  // Target sphere + dashed jump connector
  if (Array.isArray(spawn.target_pos) && spawn.target_pos.length === 3) {
    const [tx, ty, tz] = spawn.target_pos;
    const targetColor = selected ? COLOR_TARGET_SELECTED : COLOR_TARGET;

    const core = new Mesh(
      new SphereGeometry(selected ? 0.85 : 0.6, 12, 10),
      new MeshBasicMaterial({ color: targetColor }),
    );
    core.position.set(tx, ty, tz);
    core.renderOrder = selected ? 18 : 15;
    g.add(core);

    const radius = Number(spawn.target_radius_m) || 0;
    if (radius > 0) {
      const wire = new Mesh(
        new SphereGeometry(radius, 18, 12),
        new MeshBasicMaterial({
          color: targetColor,
          wireframe: true,
          transparent: true,
          opacity: selected ? 0.8 : 0.42,
          depthWrite: false,
        }),
      );
      wire.position.set(tx, ty, tz);
      wire.renderOrder = selected ? 16 : 13;
      g.add(wire);
    }

    const linkGeo = new BufferGeometry();
    linkGeo.setAttribute(
      "position",
      new Float32BufferAttribute([px, py + 0.55, pz, tx, ty, tz], 3),
    );
    const linkMat = new LineDashedMaterial({
      color: new Color(selected ? COLOR_LINK_SELECTED : COLOR_LINK),
      dashSize: 2.2,
      gapSize: 1.4,
      transparent: true,
      opacity: selected ? 0.95 : 0.55,
    });
    const link = new Line(linkGeo, linkMat);
    link.computeLineDistances();
    link.renderOrder = selected ? 17 : 14;
    g.add(link);
  }

  return g;
}

function el(doc, tag, props = {}, children = []) {
  const node = doc.createElement(tag);
  for (const [key, val] of Object.entries(props)) {
    if (key === "className") node.className = val;
    else if (key === "textContent") node.textContent = val;
    else if (key === "dataset") {
      for (const [dk, dv] of Object.entries(val)) node.dataset[dk] = dv;
    } else if (key in node && key !== "list") {
      node[key] = val;
    } else {
      node.setAttribute(key, String(val));
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

export function createShortcutEditor({
  overlay,
  camera,
  domElement,
  container,
  getRoadMeshes = () => [],
  getTrackId = () => "",
  onOrbitLock = () => {},
  onActivate = () => {},
  onStatus = () => {},
  requestRender = () => {},
}) {
  const mountRoot = container || domElement?.ownerDocument?.body || document.body;
  const doc = mountRoot.ownerDocument || document;
  const win = doc.defaultView || (typeof window !== "undefined" ? window : null);

  const visualGroup = new Group();
  visualGroup.name = "shortcut-start-visualizer";
  overlay.add(visualGroup);

  const gizmoTarget = new Group();
  gizmoTarget.name = "shortcut-start-gizmo-target";
  const gizmo = new TransformControls(camera, domElement);
  gizmo.setMode("translate");
  gizmo.setSpace("world");
  gizmo.setSize(0.95);
  const gizmoHelper = gizmo.getHelper ? gizmo.getHelper() : gizmo;
  gizmoHelper.visible = false;
  overlay.add(gizmoTarget);
  overlay.add(gizmoHelper);

  let enabled = false;
  let visible = true;
  let dragging = false;
  let syncingGizmo = false;
  let currentTrack = baseTrackId(getTrackId?.() || "");
  let currentFile = "";
  let configName = "shortcut";
  let configs = [];
  let spawns = [];
  let selectedIndex = -1;
  let mode = "move_spawn"; // "move_spawn" | "rotate_yaw" | "move_target" | "place_spawn" | "place_target"
  let lastClicked = null; // { point: [x,y,z], sectionId: number }
  let spawnVisuals = [];
  let loadSeq = 0;

  const cleanups = [];
  const listen = (target, type, handler, options) => {
    target.addEventListener(type, handler, options);
    cleanups.push(() => target.removeEventListener(type, handler, options));
  };

  // --- Build Floating Panel DOM ---
  const configSelect = el(doc, "select", { "aria-label": "지름길 설정 선택" });
  const btnOpen = el(doc, "button", { type: "button", className: "sc-btn", textContent: "열기" });
  const btnNew = el(doc, "button", { type: "button", className: "sc-btn", textContent: "새로 만들기" });
  const btnSave = el(doc, "button", { type: "button", className: "sc-btn sc-btn-primary", textContent: "저장" });
  const btnExport = el(doc, "button", { type: "button", className: "sc-btn", textContent: "JSON 내보내기" });
  const btnImport = el(doc, "button", { type: "button", className: "sc-btn", textContent: "가져오기" });
  const fileInput = el(doc, "input", { type: "file", accept: ".json,application/json", hidden: true });
  const nameInput = el(doc, "input", { type: "text", placeholder: "설정 이름", value: configName });
  const countSpan = el(doc, "span", { className: "sc-editor-count", textContent: "0개" });
  const fileBadge = el(doc, "span", { className: "sc-file-badge", textContent: "새 파일" });

  const modeButtons = [
    ["move_spawn", "스폰 이동"],
    ["rotate_yaw", "방향 회전"],
    ["move_target", "목표 이동"],
    ["place_spawn", "스폰 찍기"],
    ["place_target", "목표 찍기"],
  ].map(([key, label]) =>
    el(doc, "button", {
      type: "button",
      className: "sc-btn sc-mode-btn",
      dataset: { scMode: key },
      textContent: label,
      "aria-pressed": "false",
    }),
  );

  const btnAddSpawn = el(doc, "button", { type: "button", className: "sc-btn", textContent: "추가" });
  const btnDupSpawn = el(doc, "button", { type: "button", className: "sc-btn", textContent: "복제" });
  const btnDelSpawn = el(doc, "button", { type: "button", className: "sc-btn sc-btn-danger", textContent: "삭제" });
  const spawnListEl = el(doc, "ul", { className: "sc-spawn-list" });

  const makeInput = (type, attrs = {}) => el(doc, "input", { type, ...attrs });
  const inputs = {
    id: makeInput("text"),
    section: makeInput("number", { step: "1", min: "-1" }),
    posX: makeInput("number", { step: "0.1" }),
    posY: makeInput("number", { step: "0.1" }),
    posZ: makeInput("number", { step: "0.1" }),
    yawDeg: makeInput("number", { step: "0.5" }),
    speedMin: makeInput("number", { step: "1", min: "0" }),
    speedMax: makeInput("number", { step: "1", min: "0" }),
    gaugeMin: makeInput("number", { step: "0.05", min: "0", max: "1" }),
    gaugeMax: makeInput("number", { step: "0.05", min: "0", max: "1" }),
    boostersMin: makeInput("number", { step: "1", min: "0", max: String(MAX_BOOSTER_SLOTS) }),
    boostersMax: makeInput("number", { step: "1", min: "0", max: String(MAX_BOOSTER_SLOTS) }),
    lateralNoise: makeInput("number", { step: "0.1", min: "0" }),
    yawNoise: makeInput("number", { step: "0.01", min: "0" }),
    targetX: makeInput("number", { step: "0.1" }),
    targetY: makeInput("number", { step: "0.1" }),
    targetZ: makeInput("number", { step: "0.1" }),
    targetRadius: makeInput("number", { step: "0.5", min: "0" }),
    deadline: makeInput("number", { step: "0.1", min: "0" }),
    targetSection: makeInput("number", { step: "1", min: "-1" }),
    weight: makeInput("number", { step: "0.1", min: "0.01" }),
    earlyFail: makeInput("checkbox"),
  };

  const field = (label, input) => el(doc, "label", { className: "sc-field" }, [
    el(doc, "span", { textContent: label }),
    input,
  ]);

  const clickedText = el(doc, "span", { className: "sc-clicked-text", textContent: "노면 클릭 대기 중" });
  const btnCopyClicked = el(doc, "button", { type: "button", className: "sc-btn sc-copy-btn", textContent: "좌표 복사" });
  const btnClearTarget = el(doc, "button", { type: "button", className: "sc-btn", textContent: "목표 해제" });
  const statusEl = el(doc, "div", { className: "sc-status", dataset: { kind: "" }, textContent: "" });
  const hintEl = el(doc, "p", {
    className: "sc-hint",
    textContent: "모드 선택 후 기즈모를 드래그하거나 노면을 클릭해 스폰/목표 좌표를 배치하세요.",
  });

  const panelEl = el(doc, "section", { className: "sc-editor", hidden: true, "aria-label": "지름길 스폰 편집기" }, [
    el(doc, "div", { className: "sc-editor-head" }, [
      el(doc, "strong", { className: "sc-editor-title", textContent: "지름길 스폰 편집기" }),
      countSpan,
    ]),
    hintEl,
    el(doc, "div", { className: "sc-editor-row" }, [configSelect, btnOpen]),
    el(doc, "div", { className: "sc-editor-row" }, [nameInput, fileBadge]),
    el(doc, "div", { className: "sc-editor-row sc-editor-row-tight" }, [btnNew, btnSave, btnExport, btnImport, fileInput]),
    el(doc, "div", { className: "sc-editor-row sc-editor-row-tight" }, modeButtons),
    el(doc, "div", { className: "sc-editor-row sc-editor-row-tight" }, [btnAddSpawn, btnDupSpawn, btnDelSpawn]),
    spawnListEl,
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-2" }, [
      field("id", inputs.id),
      field("section", inputs.section),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-3" }, [
      field("pos X", inputs.posX),
      field("pos Y", inputs.posY),
      field("pos Z", inputs.posZ),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-3" }, [
      field("yaw_deg", inputs.yawDeg),
      field("lat_noise", inputs.lateralNoise),
      field("yaw_noise", inputs.yawNoise),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-2" }, [
      field("speed min", inputs.speedMin),
      field("speed max", inputs.speedMax),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-2" }, [
      field("gauge min", inputs.gaugeMin),
      field("gauge max", inputs.gaugeMax),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-2" }, [
      field("booster min", inputs.boostersMin),
      field("booster max", inputs.boostersMax),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-3" }, [
      field("target X", inputs.targetX),
      field("target Y", inputs.targetY),
      field("target Z", inputs.targetZ),
    ]),
    el(doc, "div", { className: "sc-editor-grid sc-editor-grid-3" }, [
      field("radius_m", inputs.targetRadius),
      field("deadline_s", inputs.deadline),
      field("target_sec", inputs.targetSection),
    ]),
    el(doc, "div", { className: "sc-editor-row sc-editor-row-tight" }, [
      field("weight", inputs.weight),
      el(doc, "label", { className: "sc-check" }, [
        inputs.earlyFail,
        el(doc, "span", { textContent: "early_fail" }),
      ]),
      btnClearTarget,
    ]),
    el(doc, "div", { className: "sc-clicked" }, [clickedText, btnCopyClicked]),
    statusEl,
  ]);
  mountRoot.append(panelEl);

  // --- Helpers ---
  function setStatus(msg, kind = "") {
    statusEl.textContent = msg;
    statusEl.dataset.kind = kind;
    onStatus?.(msg, kind);
  }

  function draftKey(track = currentTrack) {
    return `${DRAFT_PREFIX}${baseTrackId(track || getTrackId?.() || "")}`;
  }

  function saveDraft() {
    if (!currentTrack) return;
    try {
      win?.localStorage?.setItem(
        draftKey(currentTrack),
        JSON.stringify({
          version: 1,
          track: currentTrack,
          name: configName,
          file: currentFile,
          spawns,
        }),
      );
    } catch { /* ignore private mode / quota errors */ }
  }

  function readDraft(track = currentTrack) {
    try {
      const raw = win?.localStorage?.getItem(draftKey(track));
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") return null;
      return {
        file: typeof parsed.file === "string" ? parsed.file : "",
        doc: normalizeShortcutDocument(parsed, track),
      };
    } catch {
      return null;
    }
  }

  function clearDraft(track = currentTrack) {
    try {
      win?.localStorage?.removeItem(draftKey(track));
    } catch { /* ignore */ }
  }

  function selectedSpawn() {
    return (selectedIndex >= 0 && selectedIndex < spawns.length) ? spawns[selectedIndex] : null;
  }

  function syncModeButtons() {
    for (const btn of modeButtons) {
      const active = btn.dataset.scMode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
    if (mode === "place_spawn") {
      hintEl.textContent = "노면을 클릭하면 선택된 스폰의 위치(pos)와 section이 지정됩니다 (Esc: 취소).";
    } else if (mode === "place_target") {
      hintEl.textContent = "노면을 클릭하면 선택된 스폰의 목표 위치(target_pos)가 지정됩니다 (Esc: 취소).";
    } else if (mode === "rotate_yaw") {
      hintEl.textContent = "초록색 Y축 링을 드래그해 진행 방향(fwd / yaw_deg)을 회전하세요.";
    } else if (mode === "move_target") {
      hintEl.textContent = "화살표를 드래그해 목표 위치(target_pos)를 이동하세요.";
    } else {
      hintEl.textContent = "화살표를 드래그해 스폰 위치(pos)를 이동하거나 모드를 전환하세요.";
    }
  }

  function clearVisuals() {
    for (const obj of spawnVisuals) {
      visualGroup.remove(obj);
      disposeObjectTree(obj);
    }
    spawnVisuals = [];
  }

  function updateSpawnVisual(index) {
    const sp = spawns[index];
    if (!sp) return;
    const prev = spawnVisuals[index];
    if (prev) {
      visualGroup.remove(prev);
      disposeObjectTree(prev);
    }
    const next = buildSpawnVisual(sp, index === selectedIndex);
    spawnVisuals[index] = next;
    visualGroup.add(next);
  }

  function rebuildVisuals() {
    clearVisuals();
    spawns.forEach((sp, idx) => {
      const obj = buildSpawnVisual(sp, idx === selectedIndex);
      spawnVisuals.push(obj);
      visualGroup.add(obj);
    });
    visualGroup.visible = visible;
    requestRender();
  }

  function renderSpawnList() {
    spawnListEl.replaceChildren();
    spawns.forEach((sp, idx) => {
      const btn = el(doc, "button", {
        type: "button",
        className: "sc-spawn-row" + (idx === selectedIndex ? " selected" : ""),
        textContent: `${idx + 1}. ${sp.id} · sec ${sp.section} · ${fmtVec3(sp.pos, 1)}`,
      });
      btn.addEventListener("click", () => {
        selectedIndex = idx;
        rebuildVisuals();
        renderSpawnList();
        syncInputs();
        attachGizmo();
      });
      spawnListEl.append(el(doc, "li", {}, [btn]));
    });
    countSpan.textContent = `${spawns.length}개`;
    fileBadge.textContent = currentFile || "새 파일";
    nameInput.value = configName;
  }

  function syncInputs() {
    const sp = selectedSpawn();
    const disabled = !sp;
    for (const inp of Object.values(inputs)) inp.disabled = disabled;
    btnDupSpawn.disabled = disabled;
    btnDelSpawn.disabled = disabled || spawns.length <= 1;
    btnClearTarget.disabled = disabled || !sp?.target_pos;
    if (!sp) {
      for (const inp of Object.values(inputs)) {
        if (inp.type === "checkbox") inp.checked = false;
        else inp.value = "";
      }
      return;
    }
    inputs.id.value = sp.id;
    inputs.section.value = String(sp.section);
    inputs.posX.value = fmtNum(sp.pos[0], 2);
    inputs.posY.value = fmtNum(sp.pos[1], 2);
    inputs.posZ.value = fmtNum(sp.pos[2], 2);
    inputs.yawDeg.value = fmtNum(fwdToYawDeg(sp.fwd), 2);
    inputs.speedMin.value = fmtNum(sp.speed_kmh[0], 1);
    inputs.speedMax.value = fmtNum(sp.speed_kmh[1], 1);
    inputs.gaugeMin.value = fmtNum(sp.gauge[0], 2);
    inputs.gaugeMax.value = fmtNum(sp.gauge[1], 2);
    inputs.boostersMin.value = String(sp.boosters[0]);
    inputs.boostersMax.value = String(sp.boosters[1]);
    inputs.lateralNoise.value = fmtNum(sp.lateral_noise_m, 2);
    inputs.yawNoise.value = fmtNum(sp.yaw_noise_rad, 3);
    inputs.targetX.value = sp.target_pos ? fmtNum(sp.target_pos[0], 2) : "";
    inputs.targetY.value = sp.target_pos ? fmtNum(sp.target_pos[1], 2) : "";
    inputs.targetZ.value = sp.target_pos ? fmtNum(sp.target_pos[2], 2) : "";
    inputs.targetRadius.value = fmtNum(sp.target_radius_m, 2);
    inputs.deadline.value = fmtNum(sp.deadline_s, 2);
    inputs.targetSection.value = String(sp.target_section);
    inputs.weight.value = fmtNum(sp.weight, 2);
    inputs.earlyFail.checked = !!sp.early_fail;
  }

  function syncGizmoPose() {
    const sp = selectedSpawn();
    if (!enabled || !sp) return;
    syncingGizmo = true;
    try {
      if (mode === "rotate_yaw") {
        gizmoTarget.position.set(sp.pos[0], sp.pos[1] + 0.55, sp.pos[2]);
        const yawRad = fwdToYawDeg(sp.fwd) * DEG2RAD;
        gizmoTarget.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), yawRad);
      } else if (mode === "move_target") {
        if (!sp.target_pos) {
          const [fx, fz] = normalizeFwd(sp.fwd);
          sp.target_pos = [
            roundTo(sp.pos[0] + fx * 30, 2),
            roundTo(sp.pos[1] + 3, 2),
            roundTo(sp.pos[2] + fz * 30, 2),
          ];
          if (!(sp.target_radius_m > 0)) sp.target_radius_m = 10;
          updateSpawnVisual(selectedIndex);
          syncInputs();
        }
        gizmoTarget.position.set(sp.target_pos[0], sp.target_pos[1], sp.target_pos[2]);
        gizmoTarget.quaternion.identity();
      } else {
        gizmoTarget.position.set(sp.pos[0], sp.pos[1] + 0.55, sp.pos[2]);
        gizmoTarget.quaternion.identity();
      }
    } finally {
      syncingGizmo = false;
    }
  }

  function attachGizmo() {
    const sp = selectedSpawn();
    const needsGizmo = enabled && !!sp && (
      mode === "move_spawn" || mode === "rotate_yaw" || mode === "move_target"
    );
    if (!needsGizmo) {
      gizmo.detach();
      gizmoHelper.visible = false;
      requestRender();
      return;
    }
    if (mode === "rotate_yaw") {
      gizmo.setMode("rotate");
      gizmo.setSpace("local");
      gizmo.showX = false;
      gizmo.showY = true;
      gizmo.showZ = false;
    } else {
      gizmo.setMode("translate");
      gizmo.setSpace("world");
      gizmo.showX = true;
      gizmo.showY = true;
      gizmo.showZ = true;
    }
    syncGizmoPose();
    gizmo.attach(gizmoTarget);
    gizmoHelper.visible = true;
    requestRender();
  }

  function applyGizmoChange() {
    if (syncingGizmo) return;
    const sp = selectedSpawn();
    if (!sp) return;
    if (mode === "rotate_yaw") {
      const dir = new Vector3(0, 0, 1).applyQuaternion(gizmoTarget.quaternion);
      const norm = Math.hypot(dir.x, dir.z);
      if (norm < 1e-6) return;
      sp.fwd = [roundTo(dir.x / norm, 6), roundTo(dir.z / norm, 6)];
      inputs.yawDeg.value = fmtNum(fwdToYawDeg(sp.fwd), 2);
      updateSpawnVisual(selectedIndex);
      requestRender();
    } else if (mode === "move_target") {
      sp.target_pos = [
        roundTo(gizmoTarget.position.x, 2),
        roundTo(gizmoTarget.position.y, 2),
        roundTo(gizmoTarget.position.z, 2),
      ];
      inputs.targetX.value = fmtNum(sp.target_pos[0], 2);
      inputs.targetY.value = fmtNum(sp.target_pos[1], 2);
      inputs.targetZ.value = fmtNum(sp.target_pos[2], 2);
      updateSpawnVisual(selectedIndex);
      requestRender();
    } else if (mode === "move_spawn") {
      sp.pos = [
        roundTo(gizmoTarget.position.x, 2),
        roundTo(gizmoTarget.position.y - 0.55, 2),
        roundTo(gizmoTarget.position.z, 2),
      ];
      inputs.posX.value = fmtNum(sp.pos[0], 2);
      inputs.posY.value = fmtNum(sp.pos[1], 2);
      inputs.posZ.value = fmtNum(sp.pos[2], 2);
      updateSpawnVisual(selectedIndex);
      requestRender();
    }
  }

  function setMode(nextMode) {
    mode = nextMode;
    syncModeButtons();
    attachGizmo();
  }

  function refreshConfigSelect(selectedFile = currentFile) {
    configSelect.replaceChildren();
    if (!configs.length) {
      configSelect.append(el(doc, "option", { value: "", textContent: "저장된 설정 없음" }));
      return;
    }
    configSelect.append(el(doc, "option", { value: "", textContent: "설정 선택…" }));
    for (const item of configs) {
      const label = `${item.name || item.id} (${item.spawns ?? item.data?.spawns?.length ?? 0}개) · ${item.file}`;
      configSelect.append(el(doc, "option", { value: item.file, textContent: label }));
    }
    if (selectedFile) configSelect.value = selectedFile;
  }

  function applyLoadedConfig(item, { clearSavedDraft = true, announce = true } = {}) {
    if (!item?.data) return;
    const norm = normalizeShortcutDocument(item.data, currentTrack);
    currentTrack = norm.track || currentTrack;
    currentFile = item.file || "";
    configName = norm.name;
    spawns = norm.spawns;
    selectedIndex = spawns.length ? 0 : -1;
    if (clearSavedDraft) clearDraft(currentTrack);
    refreshConfigSelect(currentFile);
    rebuildVisuals();
    renderSpawnList();
    syncInputs();
    attachGizmo();
    if (announce) setStatus(`${currentFile} 불러옴 (${spawns.length} spawns)`, "ok");
  }

  async function fetchConfigs(trackId) {
    const res = await fetch(`api/shortcut-starts?track=${encodeURIComponent(trackId)}`, { cache: "no-store" });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(text || `HTTP ${res.status}`);
    }
    const payload = await res.json();
    return {
      track: baseTrackId(payload.track || trackId),
      items: Array.isArray(payload.items) ? payload.items : [],
    };
  }

  async function reset(trackId) {
    const seq = ++loadSeq;
    const nextTrack = baseTrackId(trackId || getTrackId?.() || "");
    currentTrack = nextTrack;
    gizmo.detach();
    gizmoHelper.visible = false;
    mode = "move_spawn";
    syncModeButtons();

    try {
      const { track, items } = await fetchConfigs(nextTrack);
      if (seq !== loadSeq) return;
      currentTrack = track || nextTrack;
      configs = items;
      if (configs.length > 0) {
        applyLoadedConfig(configs[0], { clearSavedDraft: true, announce: false });
        setStatus(`${configs[0].file} 로드 완료 (${configs[0].spawns} spawns)`, "ok");
        return;
      }
      refreshConfigSelect("");
      const draft = readDraft(currentTrack);
      if (draft?.doc?.spawns?.length) {
        currentFile = draft.file;
        configName = draft.doc.name;
        spawns = draft.doc.spawns;
        selectedIndex = 0;
        setStatus(`임시 저장된 초안(${spawns.length} spawns)을 복구했습니다.`, "ok");
      } else {
        currentFile = "";
        configName = "shortcut";
        spawns = [];
        selectedIndex = -1;
        setStatus("저장된 지름길 스폰 설정이 없습니다.", "");
      }
      rebuildVisuals();
      renderSpawnList();
      syncInputs();
      attachGizmo();
    } catch (error) {
      if (seq !== loadSeq) return;
      configs = [];
      refreshConfigSelect("");
      spawns = [];
      selectedIndex = -1;
      rebuildVisuals();
      renderSpawnList();
      syncInputs();
      setStatus(`목록 불러오기 실패: ${error.message}`, "error");
    }
  }

  function applyFieldChange({ commit = false } = {}) {
    const sp = selectedSpawn();
    if (!sp) return;
    sp.id = inputs.id.value.trim() || sp.id;
    sp.section = Math.max(-1, Math.trunc(finiteOr(inputs.section.value, sp.section)));
    sp.pos = [
      roundTo(finiteOr(inputs.posX.value, sp.pos[0]), 4),
      roundTo(finiteOr(inputs.posY.value, sp.pos[1]), 4),
      roundTo(finiteOr(inputs.posZ.value, sp.pos[2]), 4),
    ];
    if (inputs.yawDeg.value.trim() !== "") {
      const fwd = yawDegToFwd(finiteOr(inputs.yawDeg.value, fwdToYawDeg(sp.fwd)));
      sp.fwd = [roundTo(fwd[0], 6), roundTo(fwd[1], 6)];
    }
    const sLo = Math.max(0, finiteOr(inputs.speedMin.value, sp.speed_kmh[0]));
    const sHi = Math.max(0, finiteOr(inputs.speedMax.value, sp.speed_kmh[1]));
    sp.speed_kmh = sLo <= sHi ? [sLo, sHi] : [sHi, sLo];
    const gLo = clamp(finiteOr(inputs.gaugeMin.value, sp.gauge[0]), 0, 1);
    const gHi = clamp(finiteOr(inputs.gaugeMax.value, sp.gauge[1]), 0, 1);
    sp.gauge = gLo <= gHi ? [gLo, gHi] : [gHi, gLo];
    const bLo = clamp(Math.round(finiteOr(inputs.boostersMin.value, sp.boosters[0])), 0, MAX_BOOSTER_SLOTS);
    const bHi = clamp(Math.round(finiteOr(inputs.boostersMax.value, sp.boosters[1])), 0, MAX_BOOSTER_SLOTS);
    sp.boosters = bLo <= bHi ? [bLo, bHi] : [bHi, bLo];
    sp.lateral_noise_m = Math.max(0, finiteOr(inputs.lateralNoise.value, sp.lateral_noise_m));
    sp.yaw_noise_rad = Math.max(0, finiteOr(inputs.yawNoise.value, sp.yaw_noise_rad));

    const hasTargetInput = (
      inputs.targetX.value.trim() !== ""
      || inputs.targetY.value.trim() !== ""
      || inputs.targetZ.value.trim() !== ""
    );
    if (hasTargetInput) {
      const baseTarget = sp.target_pos || sp.pos;
      sp.target_pos = [
        roundTo(finiteOr(inputs.targetX.value, baseTarget[0]), 4),
        roundTo(finiteOr(inputs.targetY.value, baseTarget[1]), 4),
        roundTo(finiteOr(inputs.targetZ.value, baseTarget[2]), 4),
      ];
      sp.target_radius_m = Math.max(0, finiteOr(inputs.targetRadius.value, sp.target_radius_m || 15));
    } else {
      sp.target_pos = null;
      sp.target_radius_m = 0;
    }

    sp.deadline_s = Math.max(0, finiteOr(inputs.deadline.value, sp.deadline_s));
    sp.target_section = Math.max(-1, Math.trunc(finiteOr(inputs.targetSection.value, sp.target_section)));
    const nextWeight = finiteOr(inputs.weight.value, sp.weight);
    sp.weight = nextWeight > 0 ? nextWeight : sp.weight;
    sp.early_fail = !!inputs.earlyFail.checked;

    updateSpawnVisual(selectedIndex);
    syncGizmoPose();
    renderSpawnList();
    saveDraft();
    requestRender();
    if (commit) syncInputs();
  }

  async function save() {
    configName = nameInput.value.trim() || configName || "shortcut";
    const track = baseTrackId(currentTrack || getTrackId?.() || "");
    if (!track) {
      setStatus("현재 트랙 ID를 확인할 수 없습니다.", "error");
      return;
    }
    if (!spawns.length) {
      setStatus("최소 1개 이상의 스폰을 추가한 뒤 저장하세요.", "error");
      return;
    }
    const payload = {
      ...normalizeShortcutDocument({ version: 1, track, name: configName, spawns }, track),
    };
    if (currentFile) payload.file = currentFile;

    try {
      const res = await fetch(`api/shortcut-starts?track=${encodeURIComponent(track)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const rawText = await res.text();
      let body = {};
      try { body = rawText ? JSON.parse(rawText) : {}; } catch { body = {}; }
      if (!res.ok) {
        throw new Error(body.error || rawText || `저장 실패: HTTP ${res.status}`);
      }
      currentFile = body.file || currentFile;
      currentTrack = baseTrackId(body.track || track);
      if (body.data) {
        const norm = normalizeShortcutDocument(body.data, currentTrack);
        configName = norm.name;
        spawns = norm.spawns;
        if (selectedIndex >= spawns.length) selectedIndex = spawns.length - 1;
      }
      clearDraft(currentTrack);
      try {
        const listRes = await fetchConfigs(currentTrack);
        configs = listRes.items;
      } catch { /* save already succeeded */ }
      refreshConfigSelect(currentFile);
      rebuildVisuals();
      renderSpawnList();
      syncInputs();
      attachGizmo();
      setStatus(`저장 완료: ${currentFile}`, "ok");
    } catch (error) {
      setStatus(error.message, "error");
    }
  }

  function newConfig() {
    currentFile = "";
    configName = "shortcut";
    spawns = [makeDefaultSpawn(0, lastClicked?.point || null, lastClicked?.sectionId ?? -1)];
    selectedIndex = 0;
    mode = "move_spawn";
    syncModeButtons();
    refreshConfigSelect("");
    rebuildVisuals();
    renderSpawnList();
    syncInputs();
    attachGizmo();
    saveDraft();
    setStatus("새 지름길 스폰 설정을 시작했습니다.", "ok");
  }

  function openSelectedConfig() {
    const file = configSelect.value;
    if (!file) return;
    const item = configs.find(entry => entry.file === file);
    if (!item) return;
    applyLoadedConfig(item, { clearSavedDraft: true, announce: true });
  }

  function exportJson() {
    const track = baseTrackId(currentTrack || getTrackId?.() || "");
    const payload = normalizeShortcutDocument(
      { version: 1, track, name: nameInput.value.trim() || configName, spawns },
      track,
    );
    const filename = currentFile || `${track || "track"}-${configName.replace(/[^A-Za-z0-9_-]+/g, "-") || "shortcut"}.json`;
    downloadJson(payload, filename, doc);
    setStatus(`내보내기 완료: ${filename}`, "ok");
  }

  async function importJson(file) {
    try {
      const parsed = JSON.parse(await file.text());
      const norm = normalizeShortcutDocument(parsed, currentTrack);
      configName = norm.name;
      spawns = norm.spawns;
      selectedIndex = spawns.length ? 0 : -1;
      rebuildVisuals();
      renderSpawnList();
      syncInputs();
      attachGizmo();
      saveDraft();
      setStatus(`${file.name} 가져옴 (${spawns.length} spawns) — 저장 버튼을 눌러 반영하세요.`, "ok");
    } catch (error) {
      setStatus(`가져오기 실패: ${error.message}`, "error");
    }
  }

  function addSpawn() {
    const anchor = lastClicked?.point || selectedSpawn()?.pos || null;
    const sec = lastClicked?.sectionId ?? selectedSpawn()?.section ?? -1;
    const next = makeDefaultSpawn(spawns.length, anchor, sec);
    spawns.push(next);
    selectedIndex = spawns.length - 1;
    rebuildVisuals();
    renderSpawnList();
    syncInputs();
    attachGizmo();
    saveDraft();
    setStatus(`스폰 추가됨: ${next.id}`, "ok");
  }

  function duplicateSpawn() {
    const sp = selectedSpawn();
    if (!sp) return;
    const copy = normalizeSpawn({
      ...sp,
      id: `${sp.id}_copy`,
      pos: [sp.pos[0] + 2, sp.pos[1], sp.pos[2]],
      target_pos: sp.target_pos ? [...sp.target_pos] : null,
      speed_kmh: [...sp.speed_kmh],
      gauge: [...sp.gauge],
      boosters: [...sp.boosters],
    }, spawns.length);
    spawns.splice(selectedIndex + 1, 0, copy);
    selectedIndex += 1;
    rebuildVisuals();
    renderSpawnList();
    syncInputs();
    attachGizmo();
    saveDraft();
    setStatus(`스폰 복제됨: ${copy.id}`, "ok");
  }

  function deleteSpawn() {
    if (selectedIndex < 0 || spawns.length <= 1) return;
    const [removed] = spawns.splice(selectedIndex, 1);
    if (selectedIndex >= spawns.length) selectedIndex = spawns.length - 1;
    rebuildVisuals();
    renderSpawnList();
    syncInputs();
    attachGizmo();
    saveDraft();
    setStatus(`스폰 삭제됨: ${removed.id}`, "ok");
  }

  function parseSectionId(sectionId) {
    if (typeof sectionId === "number" && Number.isInteger(sectionId) && sectionId >= -1) {
      return sectionId;
    }
    if (typeof sectionId === "string" && /^-?\d+$/.test(sectionId.trim())) {
      const parsed = Number(sectionId.trim());
      if (parsed >= -1) return parsed;
    }
    return null;
  }

  function updateClickedReadout(sectionId, point) {
    if (!Array.isArray(point) || point.length !== 3) return;
    const parsed = parseSectionId(sectionId);
    const sec = parsed ?? -1;
    lastClicked = {
      sectionId: sec,
      point: [roundTo(point[0], 2), roundTo(point[1], 2), roundTo(point[2], 2)],
    };
    clickedText.textContent = `${fmtVec3(lastClicked.point, 2)} · section ${sec}`;
  }

  function handleRoadClick({ sectionId, point } = {}) {
    updateClickedReadout(sectionId, point);
    if (!enabled) return false;
    const sp = selectedSpawn();
    if (!sp) return false;
    if (mode === "place_spawn") {
      sp.pos = [roundTo(point[0], 2), roundTo(point[1], 2), roundTo(point[2], 2)];
      const parsed = parseSectionId(sectionId);
      if (parsed !== null) sp.section = parsed;
      mode = "move_spawn";
      syncModeButtons();
      updateSpawnVisual(selectedIndex);
      renderSpawnList();
      syncInputs();
      attachGizmo();
      saveDraft();
      setStatus(`스폰 배치: ${fmtVec3(sp.pos, 2)} (section ${sp.section})`, "ok");
      requestRender();
      return true;
    }
    if (mode === "place_target") {
      sp.target_pos = [roundTo(point[0], 2), roundTo(point[1], 2), roundTo(point[2], 2)];
      if (!(sp.target_radius_m > 0)) sp.target_radius_m = 8.5;
      mode = "move_target";
      syncModeButtons();
      updateSpawnVisual(selectedIndex);
      renderSpawnList();
      syncInputs();
      attachGizmo();
      saveDraft();
      setStatus(`목표 배치: ${fmtVec3(sp.target_pos, 2)} (r=${sp.target_radius_m}m)`, "ok");
      requestRender();
      return true;
    }
    return false;
  }

  function setEnabled(next) {
    const nextEnabled = !!next;
    const wasEnabled = enabled;
    enabled = nextEnabled;
    panelEl.hidden = !enabled;
    if (enabled) {
      if (!wasEnabled) onActivate?.();
      if (selectedIndex < 0 && spawns.length) selectedIndex = 0;
      syncModeButtons();
      renderSpawnList();
      syncInputs();
      rebuildVisuals();
      attachGizmo();
    } else {
      if (mode === "place_spawn" || mode === "place_target") {
        mode = "move_spawn";
        syncModeButtons();
      }
      gizmo.detach();
      gizmoHelper.visible = false;
      if (dragging) {
        dragging = false;
        onOrbitLock?.(false);
      }
      requestRender();
    }
  }

  function setVisible(next) {
    visible = !!next;
    visualGroup.visible = visible;
    requestRender();
  }

  // --- Wire Events ---
  gizmo.addEventListener("dragging-changed", event => {
    dragging = !!event.value;
    onOrbitLock?.(dragging);
    if (!dragging) {
      saveDraft();
      renderSpawnList();
      syncGizmoPose();
    }
  });
  gizmo.addEventListener("objectChange", applyGizmoChange);

  listen(configSelect, "change", openSelectedConfig);
  listen(btnOpen, "click", openSelectedConfig);
  listen(btnNew, "click", newConfig);
  listen(btnSave, "click", save);
  listen(btnExport, "click", exportJson);
  listen(btnImport, "click", () => fileInput.click());
  listen(fileInput, "change", event => {
    const file = event.target.files?.[0];
    if (file) importJson(file);
    event.target.value = "";
  });
  listen(nameInput, "input", () => {
    configName = nameInput.value;
    saveDraft();
  });
  for (const btn of modeButtons) {
    listen(btn, "click", () => setMode(btn.dataset.scMode));
  }
  listen(btnAddSpawn, "click", addSpawn);
  listen(btnDupSpawn, "click", duplicateSpawn);
  listen(btnDelSpawn, "click", deleteSpawn);
  listen(btnClearTarget, "click", () => {
    const sp = selectedSpawn();
    if (!sp) return;
    sp.target_pos = null;
    sp.target_radius_m = 0;
    if (mode === "move_target") {
      mode = "move_spawn";
      syncModeButtons();
    }
    updateSpawnVisual(selectedIndex);
    renderSpawnList();
    syncInputs();
    attachGizmo();
    saveDraft();
    setStatus("목표 영역을 해제했습니다.", "ok");
    requestRender();
  });
  listen(btnCopyClicked, "click", async () => {
    if (!lastClicked) {
      setStatus("복사할 노면 좌표가 없습니다.", "error");
      return;
    }
    const text = `[${lastClicked.point[0]}, ${lastClicked.point[1]}, ${lastClicked.point[2]}]`;
    try {
      await win?.navigator?.clipboard?.writeText(text);
      setStatus(`좌표 복사됨: ${text}`, "ok");
    } catch {
      setStatus(`좌표: ${text}`, "");
    }
  });
  for (const inp of Object.values(inputs)) {
    const eventName = inp.type === "checkbox" ? "change" : "input";
    listen(inp, eventName, () => applyFieldChange({ commit: false }));
    if (inp.type !== "checkbox") {
      listen(inp, "change", () => applyFieldChange({ commit: true }));
    }
  }
  if (win) {
    listen(win, "keydown", event => {
      if (!enabled) return;
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(event.target?.tagName || "")) return;
      if (event.key === "Escape" && (mode === "place_spawn" || mode === "place_target")) {
        mode = "move_spawn";
        syncModeButtons();
        attachGizmo();
        setStatus("배치 모드를 취소했습니다.", "");
      }
    });
  }

  // Keep getRoadMeshes referenced cleanly if future direct raycast is needed.
  void getRoadMeshes;

  syncModeButtons();
  syncInputs();
  renderSpawnList();

  return {
    setEnabled,
    setVisible,
    reset,
    handleRoadClick,
    isEnabled: () => enabled,
    isDragging: () => dragging || !!gizmo.dragging,
    dispose() {
      loadSeq += 1;
      for (const cleanup of cleanups.splice(0).reverse()) cleanup();
      gizmo.detach();
      gizmo.dispose();
      overlay.remove(gizmoHelper);
      overlay.remove(gizmoTarget);
      clearVisuals();
      overlay.remove(visualGroup);
      panelEl.remove();
    },
  };
}

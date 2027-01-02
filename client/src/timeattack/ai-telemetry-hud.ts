import type { AIRaceRequest } from "./ai-race";
import type { DrivingInputEvent } from "../input/driving-input";
import { isAiHudMasterHidden, registerHudHotkeys } from "./ai-hud-chrome";

const STYLE_ID = "kartsim-ai-telemetry-hud-style";
const STORAGE_PREFS_KEY = "kartsim.ai.telemetryHudPrefs.v1";
const COOKIE_PREFS_NAME = "kartsim_ai_hud_prefs";

const SCALE_MIN = 0.5;
const SCALE_MAX = 3.0;
const SCALE_STEP = 0.1;

/** kart-train/webclone/race-viewer/key-hud.js 와 동일한 스크롤 창 (과거 0.8s + 미래 2.2s) */
const ROLL_PAST_SECONDS = 0.8;
const ROLL_AHEAD_SECONDS = 2.2;
const MINI_WINDOW_SECONDS = 0.5;
const TEXT_UPDATE_INTERVAL_MS = 33;
const BOOST_STATES = new Set([1, 3, 4, 13, 14, 18]);
const START_BOOST_STATES = new Set([13, 14]);
const MINI_STATE = 2;
const DUAL_STATE = 10;

interface KeyLaneDef {
  key: "up" | "down" | "left" | "right" | "drift" | "boost" | "exceed";
  label: string;
  action: string;
  color: string;
  bit: number;
}

const KEY_LANES: readonly KeyLaneDef[] = [
  { key: "up", label: "↑", action: "전진", color: "#9be58f", bit: 1 << 0 },
  { key: "down", label: "↓", action: "브레이크", color: "#ff8f8f", bit: 1 << 1 },
  { key: "left", label: "←", action: "좌회전", color: "#7fc8ff", bit: 1 << 2 },
  { key: "right", label: "→", action: "우회전", color: "#a9b8ff", bit: 1 << 3 },
  { key: "drift", label: "Shift", action: "드리프트", color: "#ffd166", bit: 1 << 4 },
  { key: "boost", label: "Ctrl", action: "부스터", color: "#ff9f43", bit: 1 << 5 },
  { key: "exceed", label: "Space", action: "초월", color: "#c792ea", bit: 1 << 6 },
];

const KEY_LANE_BY_KEY = new Map(KEY_LANES.map(lane => [lane.key, lane]));
const BIT_LEFT = 1 << 2;
const BIT_RIGHT = 1 << 3;

/** DrivingInputEvent action ID -> INPUT_KEYS bitmask. */
const ACTION_TO_BIT: Record<number, number> = {
  2: 1 << 0, // up
  3: 1 << 1, // down
  0: 1 << 2, // left
  1: 1 << 3, // right
  4: 1 << 4, // drift
  5: 1 << 5, // boost
  8: 1 << 6, // exceed
};

const CAP_LAYOUT: readonly [KeyLaneDef["key"], number, number][] = [
  ["drift", 1, 1],
  ["boost", 1, 2],
  ["exceed", 2, 2],
  ["up", 2, 1],
  ["left", 1, 2],
  ["down", 2, 2],
  ["right", 3, 2],
];
const MODIFIERS = new Set<KeyLaneDef["key"]>(["drift", "boost", "exceed"]);

type MechanicChipKind =
  | "drift"
  | "miniOpportunity"
  | "mini"
  | "boost"
  | "dualReady"
  | "dual"
  | "exceed"
  | "draftCharge"
  | "draftBurst"
  | "wall"
  | "catchup"
  | "start";

const MECHANIC_CHIPS: readonly { kind: MechanicChipKind; label: string }[] = [
  { kind: "drift", label: "드리프트" },
  { kind: "miniOpportunity", label: "순부가능" },
  { kind: "mini", label: "순간부스트" },
  { kind: "boost", label: "부스터" },
  { kind: "dualReady", label: "듀부가능" },
  { kind: "dual", label: "듀부" },
  { kind: "exceed", label: "익시드" },
  { kind: "draftCharge", label: "드랲충전" },
  { kind: "draftBurst", label: "드래프트" },
  { kind: "wall", label: "벽충돌" },
  { kind: "catchup", label: "추격" },
  { kind: "start", label: "스타트" },
];

interface KeySegment {
  start: number;
  end: number;
}

interface KeyHold {
  index: number;
  start: number;
  mask: number;
}

interface KeyTrack {
  duration: number;
  tickMs: number;
  ticks: number;
  changes: number;
  holds: KeyHold[];
  lanes: Record<KeyLaneDef["key"], KeySegment[]>;
}

interface MechanicFlags {
  drift: boolean;
  miniOpportunity: boolean;
  mini: boolean;
  boost: boolean;
  dualReady: boolean;
  dual: boolean;
  exceed: boolean;
  draftCharge: boolean;
  draftBurst: boolean;
  wall: boolean;
  catchup: boolean;
  start: boolean;
}

interface HudPos {
  left: number;
  top: number;
}

interface PanelPref {
  visible: boolean;
  scale: number;
  pinned: boolean;
  pos?: HudPos;
}

interface HudPrefs {
  key: PanelPref;
  mech: PanelPref;
}

const HUD_CSS = `
/* kart-train/webclone/race-viewer/style.css (임베드 모드) 동일 디자인 + 드래그·스케일·핀 고정 */
.ai-key-hud, .ai-mechanic-hud {
  font-family: Inter, "Pretendard", "Malgun Gothic", system-ui, sans-serif;
  box-sizing: border-box;
  user-select: none;
}
.ai-key-hud *, .ai-mechanic-hud * { box-sizing: border-box; }
.ai-key-hud[hidden], .ai-mechanic-hud[hidden] { display: none !important; }

/* 좌측 하단 키 뷰어 HUD */
.ai-key-hud {
  --key-size: 30px;
  --hud-scale: 1;
  position: fixed; left: 12px; bottom: 12px; z-index: 40;
  width: 292px;
  padding: 8px 9px;
  color: #e8f1f3; background: rgba(8, 16, 22, 0.94); border: 1px solid #ffffff24; border-radius: 9px;
  box-shadow: 0 8px 28px #0005; font-size: 11px;
  pointer-events: auto; cursor: grab; touch-action: none;
  transform: scale(var(--hud-scale));
  transform-origin: bottom left;
}
.ai-key-hud.is-positioned { bottom: auto; transform-origin: top left; }
.ai-key-hud.ai-hud-in-stage, .ai-mechanic-hud.ai-hud-in-stage { position: absolute; }
.ai-key-hud.is-pinned, .ai-mechanic-hud.is-pinned {
  pointer-events: none; cursor: default;
}
.ai-key-hud.is-dragging, .ai-mechanic-hud.is-dragging {
  cursor: grabbing; border-color: #7fc8ff88; box-shadow: 0 12px 34px #0008;
}

.ai-key-hud-head { display: flex; align-items: center; gap: 4px; margin-bottom: 8px; white-space: nowrap; }
.ai-key-hud-head b { flex: none; font-size: 12px; letter-spacing: .4px; }
.ai-key-hud-head span {
  min-width: 0; overflow: hidden; text-overflow: ellipsis; font-size: 9px; color: #8fa6ab;
  border: 1px solid #ffffff1c; border-radius: 99px; padding: 1px 5px;
}
.ai-key-hud-head em {
  flex: none; margin-left: auto; font-size: 9px; font-style: normal; color: #8fa6ab;
  font-variant-numeric: tabular-nums;
}

.ai-hud-controls { display: inline-flex; align-items: center; gap: 3px; flex: none; pointer-events: auto; }
.ai-hud-btn {
  pointer-events: auto; cursor: pointer; flex: none;
  min-height: 19px; padding: 1px 5px; font-size: 10px; line-height: 1.2;
  color: #cfe0e3; background: #17252b; border: 1px solid #40545a; border-radius: 4px;
  font-variant-numeric: tabular-nums;
}
.ai-hud-btn:hover { background: #22353d; border-color: #637e86; color: #ffffff; }
.ai-hud-btn.is-pinned {
  color: #101619; background: #ffd166; border-color: #fff0b3; font-weight: 700;
}
.ai-hud-btn.is-pinned:hover { background: #ffdc85; border-color: #ffffff; color: #101619; }
.ai-hud-scale-val { min-width: 34px; text-align: center; padding: 1px 3px; font-size: 9px; }

.ai-key-caps { display: flex; align-items: flex-end; justify-content: center; gap: 28px; }
.ai-key-caps-group { display: grid; grid-template-columns: repeat(2, auto); grid-template-rows: repeat(2, var(--key-size)); gap: 4px; }
.ai-key-caps-arrows { grid-template-columns: repeat(3, var(--key-size)); }
.ai-key-cap {
  display: flex; align-items: center; justify-content: center;
  min-width: var(--key-size); height: var(--key-size); padding: 0 6px;
  border: 1px solid #ffffff59; border-radius: 5px;
  color: #dfe9eb; background: #232830b8; font-size: 11px; font-weight: 700;
}
.ai-key-cap.is-held {
  color: #1c1a0c; background: var(--cap-color, #ffda63); border-color: #fff;
  box-shadow: 0 0 9px var(--cap-color, #ffd75a);
}
.ai-key-hud-info { display: flex; align-items: baseline; gap: 8px; height: 17px; margin-top: 9px; white-space: nowrap; }
.ai-key-hud-info b { min-width: 0; overflow: hidden; text-overflow: ellipsis; font-size: 12px; }
.ai-key-hud-info span { flex: none; margin-left: auto; font-size: 10px; color: #9fb0b3; font-variant-numeric: tabular-nums; }
.ai-key-hud-next { display: flex; align-items: baseline; gap: 8px; height: 15px; margin-top: 1px; font-size: 10px; color: #819599; white-space: nowrap; }
.ai-key-hud-next span { min-width: 0; overflow: hidden; text-overflow: ellipsis; font-variant-numeric: tabular-nums; }
.ai-key-hud-next em { flex: none; margin-left: auto; font-style: normal; font-variant-numeric: tabular-nums; }
.ai-key-roll {
  display: grid; grid-template-columns: 28px minmax(0, 1fr); gap: 5px;
  margin-top: 7px; padding-top: 7px; border-top: 1px solid #ffffff12;
}
.ai-key-roll-labels { display: grid; grid-template-rows: repeat(7, 8px); }
.ai-key-roll-labels span {
  display: flex; align-items: center; justify-content: flex-end;
  font-size: 8px; line-height: 1; color: #819599; white-space: nowrap; overflow: hidden;
}
.ai-key-roll canvas { display: block; width: 100%; height: 56px; border-radius: 3px; }

/* 우측 하단 메커니즘 HUD */
.ai-mechanic-hud {
  --hud-scale: 1;
  position: fixed; right: 12px; bottom: 12px; z-index: 40;
  width: 310px;
  padding: 8px 9px;
  color: #e8f1f3; background: rgba(8, 16, 22, 0.94); border: 1px solid #ffffff24; border-radius: 9px;
  box-shadow: 0 8px 28px #0005; font-size: 11px;
  pointer-events: auto; cursor: grab; touch-action: none;
  transform: scale(var(--hud-scale));
  transform-origin: bottom right;
}
.ai-mechanic-hud.is-positioned { right: auto; bottom: auto; transform-origin: top left; }
.ai-mechanic-head { display: flex; align-items: center; justify-content: space-between; gap: 5px; margin-bottom: 6px; }
.ai-mechanic-head > div:first-child { display: flex; align-items: baseline; gap: 5px; min-width: 0; overflow: hidden; }
.ai-mechanic-head b { font-size: 12px; letter-spacing: .4px; flex: none; }
.ai-mechanic-head span {
  min-width: 0; font-size: 9px; color: #8fa6ab;
  border: 1px solid #ffffff1c; border-radius: 99px; padding: 1px 5px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.ai-mechanic-chips { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 4px; margin-bottom: 8px; }
.ai-mechanic-chip {
  min-width: 0; text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  opacity: .36; border: 1px solid #ffffff1c; border-radius: 99px; padding: 2px 2px; font-size: 9px;
  color: #c8d7da; background: #122027;
}
.ai-mechanic-chip.is-active { opacity: 1; color: #101619; font-weight: 700; background: #c8d7da; border-color: #fff; }
.ai-mechanic-chip[data-kind="drift"].is-active { background: #7fc8ff; border-color: #bfe8ff; }
.ai-mechanic-chip[data-kind="miniOpportunity"].is-active { background: #ffd166; border-color: #fff0b3; }
.ai-mechanic-chip[data-kind="mini"].is-active { background: #ffb02e; border-color: #ffd79a; }
.ai-mechanic-chip[data-kind="boost"].is-active { background: #ff9f43; border-color: #ffd0a0; }
.ai-mechanic-chip[data-kind="dualReady"].is-active { background: #c792ea; border-color: #e7c9ff; }
.ai-mechanic-chip[data-kind="dual"].is-active { background: #c792ea; border-color: #e7c9ff; }
.ai-mechanic-chip[data-kind="exceed"].is-active { background: #ff6b6b; border-color: #ffc0c0; }
.ai-mechanic-chip[data-kind="draftCharge"].is-active { background: #4dd0b1; border-color: #b5f5e6; }
.ai-mechanic-chip[data-kind="draftBurst"].is-active { background: #ffcf5a; border-color: #fff0b3; }
.ai-mechanic-chip[data-kind="wall"].is-active { background: #ff5d5d; border-color: #ffc0c0; color: #fff; }
.ai-mechanic-chip[data-kind="catchup"].is-active { background: #9fd0ff; border-color: #d2eaff; }
.ai-mechanic-chip[data-kind="start"].is-active { background: #b8e98c; border-color: #e3ffc4; }

.ai-key-hud [data-provenance]::after,
.ai-mechanic-hud [data-provenance]::after {
  content: attr(data-provenance); display: inline-block; margin-left: 3px; padding: 0 3px; border-radius: 3px;
  font: 700 8px/12px "Malgun Gothic", sans-serif; letter-spacing: 0; vertical-align: 1px;
}
.ai-key-hud [data-provenance="실"]::after,
.ai-mechanic-hud [data-provenance="실"]::after { color: #0c1a12; background: #8ce99a; }
.ai-mechanic-hud [data-provenance="계"]::after { color: #08151f; background: #7fc8ff; }
.ai-mechanic-hud [data-provenance="추"]::after { color: #261a02; background: #ffd166; }

.ai-mechanic-legend {
  display: flex; align-items: center; gap: 11px; height: 13px; margin: -3px 0 6px;
  color: #819599; font-size: 8px; line-height: 1; white-space: nowrap; overflow: hidden;
}
.ai-mechanic-legend span { display: inline-flex; align-items: center; }
.ai-mechanic-legend i { font-style: normal; }
.ai-mechanic-legend i::after { margin: 0 3px 0 0 !important; }

.ai-mechanic-main {
  display: grid; grid-template-columns: 1.05fr 1fr; gap: 9px; align-items: start;
  margin-bottom: 7px; height: 27px; overflow: hidden;
}
.ai-mechanic-speed { display: flex; align-items: baseline; gap: 4px; min-width: 0; height: 25px; overflow: hidden; }
.ai-mechanic-speed strong { font-size: 25px; line-height: 1; font-variant-numeric: tabular-nums; }
.ai-mechanic-speed span { font-size: 9px; color: #8fa6ab; }
.ai-mechanic-speed em {
  margin-left: auto; max-width: 62px; overflow: hidden; text-overflow: ellipsis;
  font-size: 10px; font-style: normal; color: #9fb0b3; white-space: nowrap; font-variant-numeric: tabular-nums;
}
.ai-mechanic-speed em.is-up { color: #9fe58f; }
.ai-mechanic-speed em.is-down { color: #ff9b9b; }

.ai-mechanic-angle {
  display: grid; grid-template-columns: auto auto minmax(0, 1fr); grid-template-rows: 20px 4px;
  grid-template-areas: "label value steer" "track track track";
  gap: 3px 5px; align-items: center; min-width: 0; height: 27px; overflow: hidden;
}
.ai-mechanic-angle > span { grid-area: label; font-size: 9px; color: #8fa6ab; }
.ai-mechanic-angle b { grid-area: value; font-size: 15px; font-variant-numeric: tabular-nums; }
.ai-mechanic-angle em {
  grid-area: steer; min-width: 0; justify-self: end; overflow: hidden; text-overflow: ellipsis;
  font-size: 9px; font-style: normal; color: #8fa6ab; white-space: nowrap; font-variant-numeric: tabular-nums;
}
.ai-mechanic-angle-track {
  grid-area: track; position: relative; height: 4px; border-radius: 2px;
  background: #ffffff12; overflow: hidden;
}
.ai-mechanic-angle-track::before {
  content: ""; position: absolute; left: 50%; top: -1px; bottom: -1px; width: 1px; background: #ffffff4d;
}
.ai-mechanic-angle-track i {
  position: absolute; left: 50%; width: 50%; top: 0; bottom: 0;
  background: #7fc8ff; border-radius: 2px;
  transform-origin: left; transform: scaleX(0);
}

.ai-mechanic-line {
  display: grid; grid-template-columns: 98px minmax(0, 1fr) 56px;
  gap: 6px; align-items: center; margin-top: 5px;
}
.ai-mechanic-line > span { font-size: 9px; color: #8fa6ab; white-space: nowrap; }
.ai-mechanic-line > b {
  font-size: 9px; font-weight: 500; color: #c9d9db; text-align: right;
  font-variant-numeric: tabular-nums; white-space: nowrap;
}
.ai-mechanic-bar { position: relative; height: 5px; border-radius: 3px; background: #ffffff12; overflow: hidden; }
.ai-mechanic-bar i {
  position: absolute; left: 0; top: 0; bottom: 0; width: 100%;
  background: #7fc8ff; border-radius: 3px;
  transform-origin: left; transform: scaleX(0);
  transition: transform .08s linear;
}
.ai-mech-mini-open-fill { background: #ffd166 !important; }
.ai-mech-mini-open-fill.is-hit { background: #8ce99a !important; }
.ai-mech-mini-fill { background: #ffb02e !important; }
.ai-mech-mini-fill.is-hit { background: #ff9f43 !important; }
.ai-mechanic-drift-bar u { position: absolute; top: -1px; bottom: -1px; width: 1px; background: #ffffff55; }
.ai-mechanic-drift-bar u:nth-of-type(1) { left: 20%; }
.ai-mechanic-drift-bar u:nth-of-type(2) { left: 50%; }

.ai-mechanic-notes {
  height: 34px; margin-top: 6px; padding-top: 5px; border-top: 1px solid #ffffff12;
  display: grid; grid-template-rows: 1fr 1fr; gap: 1px; overflow: hidden;
}
.ai-mechanic-note-line, .ai-mechanic-next-line {
  display: block; min-width: 0; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; font-size: 10px; line-height: 1.35;
}
.ai-mechanic-note-line { color: #b9c9cc; }
.ai-mechanic-next-line { color: #819599; }
.ai-mechanic-next-line.is-pulse { color: #ffd166; font-weight: 600; }
`;

function ensureStyles(): void {
  if (typeof document === "undefined") return;
  const existing = document.getElementById(STYLE_ID);
  if (existing) {
    if (existing.textContent !== HUD_CSS) existing.textContent = HUD_CSS;
    return;
  }
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = HUD_CSS;
  document.head.appendChild(style);
}

const textCache = new WeakMap<Element, string>();

/** Reuse the existing single Text node in place, guarded by a pure-JS cache to skip Blink DOM reads/writes. */
function setText(el: Element | null, next: string): void {
  if (!el) return;
  if (textCache.get(el) === next) return;
  textCache.set(el, next);
  const first = el.firstChild;
  if (first && first.nodeType === 3 && !first.nextSibling) {
    first.nodeValue = next;
  } else {
    el.textContent = next;
  }
}

function clampScale(value: number): number {
  const rounded = Math.round(value * 10) / 10;
  return Math.max(SCALE_MIN, Math.min(SCALE_MAX, rounded));
}

function sanitizePos(raw: unknown): HudPos | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const { left, top } = raw as { left?: unknown; top?: unknown };
  if (typeof left === "number" && Number.isFinite(left) && typeof top === "number" && Number.isFinite(top)) {
    return { left: Math.round(left), top: Math.round(top) };
  }
  return undefined;
}

function sanitizePanelPref(raw: unknown): PanelPref {
  const obj = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const scale = typeof obj.scale === "number" && Number.isFinite(obj.scale) ? clampScale(obj.scale) : 1;
  return {
    visible: obj.visible !== false,
    scale,
    pinned: obj.pinned === true,
    pos: sanitizePos(obj.pos),
  };
}

function readCookie(name: string): string | undefined {
  if (typeof document === "undefined" || !document.cookie) return undefined;
  const prefix = `${name}=`;
  for (const part of document.cookie.split(";")) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      try { return decodeURIComponent(trimmed.slice(prefix.length)); }
      catch { return undefined; }
    }
  }
  return undefined;
}

function writeCookie(name: string, value: string): void {
  if (typeof document === "undefined") return;
  try {
    document.cookie = `${name}=${encodeURIComponent(value)}; path=/; max-age=31536000; SameSite=Lax`;
  } catch { /* ignore */ }
}

/** localStorage + 1년 Cookie 이중 저장으로 서버 재시작/포트 변경 후에도 위치·크기·고정 상태 유지 */
function loadHudPrefs(): HudPrefs {
  let raw: string | null | undefined;
  try { raw = localStorage.getItem(STORAGE_PREFS_KEY); } catch { raw = undefined; }
  if (!raw) raw = readCookie(COOKIE_PREFS_NAME);
  if (raw) {
    try {
      const parsed = JSON.parse(raw);
      return {
        key: sanitizePanelPref(parsed?.key),
        mech: sanitizePanelPref(parsed?.mech),
      };
    } catch { /* fallback below */ }
  }
  return {
    key: { visible: true, scale: 1, pinned: false },
    mech: { visible: true, scale: 1, pinned: false },
  };
}

function saveHudPrefs(prefs: HudPrefs): void {
  const serialized = JSON.stringify(prefs);
  try { localStorage.setItem(STORAGE_PREFS_KEY, serialized); } catch { /* ignore */ }
  writeCookie(COOKIE_PREFS_NAME, serialized);
}

function buildKeyTrack(ticks: DrivingInputEvent[][], tickMs: number): KeyTrack {
  const tickSec = tickMs / 1000;
  const lanes = {
    up: [] as KeySegment[],
    down: [] as KeySegment[],
    left: [] as KeySegment[],
    right: [] as KeySegment[],
    drift: [] as KeySegment[],
    boost: [] as KeySegment[],
    exceed: [] as KeySegment[],
  };
  const openStart = new Map<KeyLaneDef["key"], number | undefined>();
  for (const lane of KEY_LANES) openStart.set(lane.key, undefined);

  const holds: KeyHold[] = [{ index: 0, start: 0, mask: 0 }];
  let mask = 0;

  for (let i = 0; i < ticks.length; i += 1) {
    const sec = i * tickSec;
    const edges = ticks[i];
    if (!edges || edges.length === 0) continue;
    let nextMask = mask;
    for (const edge of edges) {
      const bit = ACTION_TO_BIT[edge.action];
      if (!bit) continue;
      nextMask = edge.down ? (nextMask | bit) : (nextMask & ~bit);
    }
    if (nextMask !== mask) {
      for (const lane of KEY_LANES) {
        const wasOn = (mask & lane.bit) !== 0;
        const isOn = (nextMask & lane.bit) !== 0;
        if (!wasOn && isOn) {
          openStart.set(lane.key, sec);
        } else if (wasOn && !isOn) {
          const start = openStart.get(lane.key);
          if (start !== undefined) {
            lanes[lane.key].push({ start, end: Math.max(sec, start + tickSec) });
            openStart.set(lane.key, undefined);
          }
        }
      }
      mask = nextMask;
      holds.push({ index: holds.length, start: sec, mask });
    }
  }

  const duration = ticks.length * tickSec;
  for (const lane of KEY_LANES) {
    const start = openStart.get(lane.key);
    if (start !== undefined) {
      lanes[lane.key].push({ start, end: Math.max(duration, start + tickSec) });
    }
  }

  return { duration, tickMs, ticks: ticks.length, changes: Math.max(0, holds.length - 1), holds, lanes };
}

function holdAt(track: KeyTrack, elapsed: number): KeyHold {
  const holds = track.holds;
  let lo = 0;
  let hi = holds.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (holds[mid].start <= elapsed + 1e-6) lo = mid;
    else hi = mid - 1;
  }
  return holds[lo] ?? { index: 0, start: 0, mask: 0 };
}

function firstSegmentAfter(segments: KeySegment[], sec: number): number {
  let lo = 0;
  let hi = segments.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (segments[mid].end < sec) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function comboText(mask: number): string {
  if (!mask) return "입력 없음";
  const parts: string[] = [];
  for (const lane of KEY_LANES) {
    if (mask & lane.bit) parts.push(lane.label);
  }
  return parts.join(" + ") || "입력 없음";
}

function changeText(prevMask: number, nextMask: number): string {
  const added: string[] = [];
  const released: string[] = [];
  for (const lane of KEY_LANES) {
    const was = (prevMask & lane.bit) !== 0;
    const now = (nextMask & lane.bit) !== 0;
    if (!was && now) added.push(`+${lane.label}`);
    else if (was && !now) released.push(`-${lane.label}`);
  }
  if (added.length && released.length) return `${added.join(" ")} / ${released.join(" ")}`;
  if (added.length) return added.join(" ");
  if (released.length) return released.join(" ");
  return comboText(nextMask);
}

class AITelemetryHud {
  private readonly keyRoot: HTMLDivElement;
  private readonly keyScaleBtn: HTMLButtonElement;
  private readonly keyPinBtn: HTMLButtonElement;
  private readonly keyComboEl: HTMLElement;
  private readonly keyHeldEl: HTMLSpanElement;
  private readonly keyNextEl: HTMLSpanElement;
  private readonly keyTickEl: HTMLElement;
  private readonly keyCanvas: HTMLCanvasElement;
  private readonly keyCaps = new Map<KeyLaneDef, HTMLSpanElement>();
  private readonly keyTrack: KeyTrack;

  private readonly mechRoot: HTMLDivElement;
  private readonly mechScaleBtn: HTMLButtonElement;
  private readonly mechPinBtn: HTMLButtonElement;
  private readonly mechChips = new Map<MechanicChipKind, HTMLSpanElement>();
  private readonly mechSpeedValEl: HTMLElement;
  private readonly mechAccelEl: HTMLElement;
  private readonly mechAngleValEl: HTMLElement;
  private readonly mechSteerEl: HTMLElement;
  private readonly mechAngleBarEl: HTMLElement;
  private readonly mechDriftFillEl: HTMLElement;
  private readonly mechDriftValEl: HTMLElement;
  private readonly mechMiniOpenFillEl: HTMLElement;
  private readonly mechMiniOpenValEl: HTMLElement;
  private readonly mechBoostFillEl: HTMLElement;
  private readonly mechBoostValEl: HTMLElement;
  private readonly mechNoteEl: HTMLSpanElement;
  private readonly mechNextEl: HTMLSpanElement;

  private readonly prefs: HudPrefs;
  private prevDrift = false;
  private driftStartSec = -1;
  private lastDriftDuration = 0;
  private miniWindowStartSec = -1;
  private miniWindowUntilSec = 0;
  private lastMiniWindowEndSec = -1;
  private lastMiniWindowTriggered = false;
  private prevMini = false;
  private miniStartSec = -1;
  private lastMiniEndSec = -1;
  private lastRaceSec = -1;
  private lastKmh = 0;
  private smoothedAccel = 0;
  private smoothedSlipDeg = 0;
  private smoothedSteer = 0;
  private lastSlipSign = 1;
  private lastActiveMask = 0;
  private disposed = false;
  private readonly onWindowResize: () => void;
  private readonly unregisterHotkeys: () => void;

  // Cached canvas context, dimensions & draw gating (avoid per-frame forced reflow and redundant redraws)
  private keyCtx: CanvasRenderingContext2D | null = null;
  private keyCanvasObserver: ResizeObserver | null = null;
  private keyCanvasCssW = 0;
  private keyCanvasCssH = 0;
  private lastRollSec = NaN;
  private lastRollRatio = -1;
  private lastRollW = -1;
  private lastRollH = -1;
  private rollDirty = true;
  private readonly scratchFlags: MechanicFlags = {
    drift: false, miniOpportunity: false, mini: false, boost: false,
    dualReady: false, dual: false, exceed: false, draftCharge: false,
    draftBurst: false, wall: false, catchup: false, start: false,
  };

  // Dirty-check caches and ~30 Hz throttle timers for DOM mutations
  private lastKeyTextMs = NaN;
  private lastMechTextMs = NaN;
  private prevKeyShown = false;
  private prevMechShown = false;
  private prevKeyMode = -1;
  private prevCapHeldMask = -1;
  private prevKeyHoldIndex = -1;
  private prevKeyTickIdx = -1;
  private cachedKeyCombo = "";
  private cachedKeyNextChange = "";
  private prevKeyCombo = "";
  private prevKeyHeld = "";
  private prevKeyNext = "";
  private prevKeyTick = "";
  private prevMechPhase = -1;
  private prevMechChipMask = -1;
  private prevMechRecentOpen: boolean | null = null;
  private prevMechRecentMini: boolean | null = null;
  private prevMechSpeed = "";
  private prevMechAccel = "";
  private prevMechAccelClass = "";
  private prevMechAngle = "";
  private prevMechSteer = "";
  private prevMechAngleTransform = "";
  private prevMechDriftTransform = "";
  private prevMechDriftVal = "";
  private prevMechMiniOpenHit: boolean | null = null;
  private prevMechMiniOpenTransform = "";
  private prevMechMiniOpenVal = "";
  private prevMechBoostHit: boolean | null = null;
  private prevMechBoostTransform = "";
  private prevMechBoostVal = "";
  private prevMechNote = "";
  private prevMechNext = "";
  private prevMechNextPulse: boolean | null = null;

  constructor(ai: AIRaceRequest, container: HTMLElement) {
    ensureStyles();
    this.keyTrack = buildKeyTrack(ai.input.ticks, ai.input.tickMs);
    this.prefs = loadHudPrefs();

    const inStage = container !== document.body;

    // 1. 좌측 하단 키 뷰어 HUD
    this.keyRoot = document.createElement("div");
    this.keyRoot.className = "ai-key-hud";
    if (inStage) this.keyRoot.classList.add("ai-hud-in-stage");
    this.keyRoot.setAttribute("aria-label", "AI 키 입력");

    const keyHead = document.createElement("div");
    keyHead.className = "ai-key-hud-head";
    const keyTitle = document.createElement("b");
    keyTitle.textContent = "키 입력";
    const keySource = document.createElement("span");
    keySource.textContent = "AI";
    keySource.dataset.provenance = "실";
    const keyRate = document.createElement("em");
    const hz = 1000 / ai.input.tickMs;
    keyRate.textContent = `${Number(hz.toFixed(1))}Hz`;
    const keyControls = this.createControls(
      () => this.togglePin("key"),
      () => this.setScale("key", this.prefs.key.scale - SCALE_STEP),
      () => this.setScale("key", 1),
      () => this.setScale("key", this.prefs.key.scale + SCALE_STEP),
      () => this.setVisible("key", false),
    );
    this.keyPinBtn = keyControls.pinBtn;
    this.keyScaleBtn = keyControls.scaleBtn;
    keyHead.append(keyTitle, keySource, keyRate, keyControls.wrap);

    const capsWrap = document.createElement("div");
    capsWrap.className = "ai-key-caps";
    const modGroup = document.createElement("div");
    modGroup.className = "ai-key-caps-group";
    const arrowGroup = document.createElement("div");
    arrowGroup.className = "ai-key-caps-group ai-key-caps-arrows";
    for (const [key, col, row] of CAP_LAYOUT) {
      const item = KEY_LANE_BY_KEY.get(key)!;
      const cap = document.createElement("span");
      cap.className = "ai-key-cap";
      cap.dataset.key = key;
      cap.textContent = item.label;
      cap.title = item.action;
      cap.style.gridColumn = String(col);
      cap.style.gridRow = String(row);
      cap.style.setProperty("--cap-color", item.color);
      this.keyCaps.set(item, cap);
      (MODIFIERS.has(key) ? modGroup : arrowGroup).append(cap);
    }
    capsWrap.append(modGroup, arrowGroup);

    const keyInfo = document.createElement("div");
    keyInfo.className = "ai-key-hud-info";
    this.keyComboEl = document.createElement("b");
    this.keyComboEl.textContent = "카운트다운";
    this.keyHeldEl = document.createElement("span");
    keyInfo.append(this.keyComboEl, this.keyHeldEl);

    const keyNextRow = document.createElement("div");
    keyNextRow.className = "ai-key-hud-next";
    this.keyNextEl = document.createElement("span");
    this.keyTickEl = document.createElement("em");
    this.keyTickEl.textContent = `총 ${this.keyTrack.ticks}틱`;
    keyNextRow.append(this.keyNextEl, this.keyTickEl);

    const keyRoll = document.createElement("div");
    keyRoll.className = "ai-key-roll";
    const rollLabels = document.createElement("div");
    rollLabels.className = "ai-key-roll-labels";
    for (const item of KEY_LANES) {
      const label = document.createElement("span");
      label.textContent = item.label;
      rollLabels.appendChild(label);
    }
    this.keyCanvas = document.createElement("canvas");
    keyRoll.append(rollLabels, this.keyCanvas);

    this.keyRoot.append(keyHead, capsWrap, keyInfo, keyNextRow, keyRoll);

    // 2. 우측 하단 메커니즘 HUD
    this.mechRoot = document.createElement("div");
    this.mechRoot.className = "ai-mechanic-hud";
    if (inStage) this.mechRoot.classList.add("ai-hud-in-stage");
    this.mechRoot.setAttribute("aria-label", "주행 메커니즘");

    const mechHead = document.createElement("div");
    mechHead.className = "ai-mechanic-head";
    const mechHeadLeft = document.createElement("div");
    const mechTitle = document.createElement("b");
    mechTitle.textContent = "메커니즘";
    const mechTag = document.createElement("span");
    mechTag.textContent = "실시간";
    mechHeadLeft.append(mechTitle, mechTag);
    const mechControls = this.createControls(
      () => this.togglePin("mech"),
      () => this.setScale("mech", this.prefs.mech.scale - SCALE_STEP),
      () => this.setScale("mech", 1),
      () => this.setScale("mech", this.prefs.mech.scale + SCALE_STEP),
      () => this.setVisible("mech", false),
    );
    this.mechPinBtn = mechControls.pinBtn;
    this.mechScaleBtn = mechControls.scaleBtn;
    mechHead.append(mechHeadLeft, mechControls.wrap);

    const chipsWrap = document.createElement("div");
    chipsWrap.className = "ai-mechanic-chips";
    for (const chipDef of MECHANIC_CHIPS) {
      const chip = document.createElement("span");
      chip.className = "ai-mechanic-chip";
      chip.dataset.kind = chipDef.kind;
      chip.textContent = chipDef.label;
      chipsWrap.appendChild(chip);
      this.mechChips.set(chipDef.kind, chip);
    }

    const legend = document.createElement("div");
    legend.className = "ai-mechanic-legend";
    legend.innerHTML =
      `<span><i data-provenance="실"></i>물리 실측</span>` +
      `<span><i data-provenance="계"></i>속도 계산</span>` +
      `<span><i data-provenance="추"></i>타이밍 추정</span>`;

    const mainRow = document.createElement("div");
    mainRow.className = "ai-mechanic-main";

    const speedBox = document.createElement("div");
    speedBox.className = "ai-mechanic-speed";
    this.mechSpeedValEl = document.createElement("strong");
    this.mechSpeedValEl.textContent = "0";
    const speedUnit = document.createElement("span");
    speedUnit.textContent = "km/h";
    this.mechAccelEl = document.createElement("em");
    this.mechAccelEl.textContent = "0.0";
    speedBox.append(this.mechSpeedValEl, speedUnit, this.mechAccelEl);

    const angleBox = document.createElement("div");
    angleBox.className = "ai-mechanic-angle";
    const angleLbl = document.createElement("span");
    angleLbl.textContent = "슬립각";
    angleLbl.dataset.provenance = "계";
    this.mechAngleValEl = document.createElement("b");
    this.mechAngleValEl.textContent = "0°";
    this.mechSteerEl = document.createElement("em");
    this.mechSteerEl.textContent = "중립";
    const angleTrack = document.createElement("div");
    angleTrack.className = "ai-mechanic-angle-track";
    this.mechAngleBarEl = document.createElement("i");
    angleTrack.appendChild(this.mechAngleBarEl);
    angleBox.append(angleLbl, this.mechAngleValEl, this.mechSteerEl, angleTrack);

    mainRow.append(speedBox, angleBox);

    const driftLine = this.createMetricLine("드리프트 게이지", "추", true);
    this.mechDriftFillEl = driftLine.fill;
    this.mechDriftValEl = driftLine.value;

    const miniOpenLine = this.createMetricLine("순간 부스터 기회", "추", false, "ai-mech-mini-open-fill");
    this.mechMiniOpenFillEl = miniOpenLine.fill;
    this.mechMiniOpenValEl = miniOpenLine.value;

    const boostLine = this.createMetricLine("순간 부스터", "실", false, "ai-mech-mini-fill");
    this.mechBoostFillEl = boostLine.fill;
    this.mechBoostValEl = boostLine.value;

    const notesBox = document.createElement("div");
    notesBox.className = "ai-mechanic-notes";
    this.mechNoteEl = document.createElement("span");
    this.mechNoteEl.className = "ai-mechanic-note-line";
    this.mechNoteEl.textContent = "주행 대기 중";
    this.mechNextEl = document.createElement("span");
    this.mechNextEl.className = "ai-mechanic-next-line";
    this.mechNextEl.textContent = "카운트다운";
    notesBox.append(this.mechNoteEl, this.mechNextEl);

    this.mechRoot.append(
      mechHead,
      chipsWrap,
      legend,
      mainRow,
      driftLine.row,
      miniOpenLine.row,
      boostLine.row,
      notesBox,
    );

    container.append(this.keyRoot, this.mechRoot);

    this.unregisterHotkeys = registerHudHotkeys({
      isAnyVisible: () => !this.disposed && !isAiHudMasterHidden() && (this.prefs.key.visible || this.prefs.mech.visible),
      setAllHidden: () => {
        if (this.disposed) return;
        this.applyPanelState("key");
        this.applyPanelState("mech");
      },
      resetAll: () => {
        if (this.disposed) return;
        this.prefs.key = { visible: true, scale: 1, pinned: false };
        this.prefs.mech = { visible: true, scale: 1, pinned: false };
        saveHudPrefs(this.prefs);
        this.applyPanelState("key");
        this.applyPanelState("mech");
      },
    });

    // 드래그 & 드롭 이동 (고정 시 차단) 및 더블클릭 기본 위치 복원
    this.enableDrag(this.keyRoot, "key");
    this.enableDrag(this.mechRoot, "mech");

    this.onWindowResize = () => {
      this.applyPanelState("key");
      this.applyPanelState("mech");
    };
    window.addEventListener("resize", this.onWindowResize);

    if (typeof ResizeObserver !== "undefined") {
      this.keyCanvasObserver = new ResizeObserver(entries => {
        const entry = entries[0];
        if (!entry) return;
        const w = entry.contentRect.width;
        const h = entry.contentRect.height;
        if (w !== this.keyCanvasCssW || h !== this.keyCanvasCssH) {
          this.keyCanvasCssW = w;
          this.keyCanvasCssH = h;
          this.rollDirty = true;
        }
      });
      this.keyCanvasObserver.observe(this.keyCanvas);
    }

    this.applyPanelState("key");
    this.applyPanelState("mech");
  }

  private createControls(
    onTogglePin: () => void,
    onMinus: () => void,
    onResetScale: () => void,
    onPlus: () => void,
    onHide: () => void,
  ): { wrap: HTMLDivElement; pinBtn: HTMLButtonElement; scaleBtn: HTMLButtonElement } {
    const wrap = document.createElement("div");
    wrap.className = "ai-hud-controls";

    const pinBtn = document.createElement("button");
    pinBtn.type = "button";
    pinBtn.className = "ai-hud-btn";
    pinBtn.textContent = "핀";
    pinBtn.title = "위치 고정/해제 (고정 시 드래그 방지)";
    pinBtn.addEventListener("click", onTogglePin);

    const minusBtn = document.createElement("button");
    minusBtn.type = "button";
    minusBtn.className = "ai-hud-btn";
    minusBtn.textContent = "-";
    minusBtn.title = "HUD 축소 (최소 50%)";
    minusBtn.addEventListener("click", onMinus);

    const scaleBtn = document.createElement("button");
    scaleBtn.type = "button";
    scaleBtn.className = "ai-hud-btn ai-hud-scale-val";
    scaleBtn.title = "클릭 시 크기 100% 초기화";
    scaleBtn.addEventListener("click", onResetScale);

    const plusBtn = document.createElement("button");
    plusBtn.type = "button";
    plusBtn.className = "ai-hud-btn";
    plusBtn.textContent = "+";
    plusBtn.title = "HUD 확대 (최대 300%)";
    plusBtn.addEventListener("click", onPlus);

    const hideBtn = document.createElement("button");
    hideBtn.type = "button";
    hideBtn.className = "ai-hud-btn";
    hideBtn.textContent = "숨김";
    hideBtn.title = "HUD 숨기기 (\\: 전체 ON/OFF, `: 전체 초기화)";
    hideBtn.addEventListener("click", onHide);

    wrap.append(pinBtn, minusBtn, scaleBtn, plusBtn, hideBtn);
    return { wrap, pinBtn, scaleBtn };
  }

  private enableDrag(el: HTMLDivElement, which: "key" | "mech"): void {
    let dragging = false;
    let pointerId = -1;
    let startX = 0;
    let startY = 0;
    let originLeft = 0;
    let originTop = 0;

    el.addEventListener("pointerdown", event => {
      if (this.prefs[which].pinned) return;
      if (event.button !== 0) return;
      if ((event.target as HTMLElement | null)?.closest("button")) return;
      event.preventDefault();
      const rect = el.getBoundingClientRect();
      const cRect = this.getContainerRect(el);
      dragging = true;
      pointerId = event.pointerId;
      startX = event.clientX;
      startY = event.clientY;
      originLeft = rect.left - cRect.left;
      originTop = rect.top - cRect.top;

      const currentPos = this.clampPos(el, originLeft, originTop, cRect);
      this.prefs[which].pos = currentPos;
      this.applyPos(el, currentPos);
      el.classList.add("is-dragging");
      try { el.setPointerCapture(pointerId); } catch { /* ignore */ }
    });

    el.addEventListener("pointermove", event => {
      if (!dragging || event.pointerId !== pointerId) return;
      if (this.prefs[which].pinned) {
        dragging = false;
        el.classList.remove("is-dragging");
        return;
      }
      const next = this.clampPos(el, originLeft + (event.clientX - startX), originTop + (event.clientY - startY));
      this.prefs[which].pos = next;
      this.applyPos(el, next);
    });

    const endDrag = (event: PointerEvent) => {
      if (!dragging || event.pointerId !== pointerId) return;
      dragging = false;
      el.classList.remove("is-dragging");
      try { el.releasePointerCapture(pointerId); } catch { /* ignore */ }
      saveHudPrefs(this.prefs);
    };
    el.addEventListener("pointerup", endDrag);
    el.addEventListener("pointercancel", endDrag);

    // 고정 해제 상태에서만 더블클릭으로 기본 모서리 위치 복원
    el.addEventListener("dblclick", event => {
      if (this.prefs[which].pinned) return;
      if ((event.target as HTMLElement | null)?.closest("button")) return;
      if (!this.prefs[which].pos) return;
      this.prefs[which].pos = undefined;
      saveHudPrefs(this.prefs);
      this.applyPos(el, undefined);
    });
  }

  private getContainerRect(el: HTMLElement): { left: number; top: number; width: number; height: number } {
    const parent = el.parentElement;
    if (parent && parent !== document.body) {
      const rect = parent.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) return rect;
    }
    return { left: 0, top: 0, width: window.innerWidth, height: window.innerHeight };
  }

  private clampPos(
    el: HTMLElement,
    left: number,
    top: number,
    cRect = this.getContainerRect(el),
  ): HudPos {
    const rect = el.getBoundingClientRect();
    const visibleW = Math.min(rect.width, Math.max(80, cRect.width - 40));
    const visibleH = Math.min(rect.height, Math.max(40, cRect.height - 40));
    const maxLeft = Math.max(0, cRect.width - visibleW);
    const maxTop = Math.max(0, cRect.height - visibleH);
    return {
      left: Math.round(Math.max(0, Math.min(maxLeft, left))),
      top: Math.round(Math.max(0, Math.min(maxTop, top))),
    };
  }

  private applyPos(el: HTMLElement, pos: HudPos | undefined): void {
    if (pos) {
      el.classList.add("is-positioned");
      el.style.left = `${pos.left}px`;
      el.style.top = `${pos.top}px`;
    } else {
      el.classList.remove("is-positioned");
      el.style.left = "";
      el.style.top = "";
    }
  }

  private applyPanelState(which: "key" | "mech"): void {
    const pref = this.prefs[which];
    const el = which === "key" ? this.keyRoot : this.mechRoot;
    const scaleBtn = which === "key" ? this.keyScaleBtn : this.mechScaleBtn;
    const pinBtn = which === "key" ? this.keyPinBtn : this.mechPinBtn;

    el.hidden = !pref.visible || isAiHudMasterHidden();
    el.style.setProperty("--hud-scale", String(pref.scale));
    setText(scaleBtn, `${Math.round(pref.scale * 100)}%`);

    el.classList.toggle("is-pinned", pref.pinned);
    pinBtn.classList.toggle("is-pinned", pref.pinned);
    setText(pinBtn, pref.pinned ? "고정" : "핀");
    pinBtn.setAttribute("aria-pressed", String(pref.pinned));

    if (pref.pos) {
      this.applyPos(el, pref.pos);
      if (!el.hidden) {
        const clamped = this.clampPos(el, pref.pos.left, pref.pos.top);
        this.applyPos(el, clamped);
      }
    } else {
      this.applyPos(el, undefined);
    }
  }

  private setVisible(which: "key" | "mech", visible: boolean): void {
    this.prefs[which].visible = visible;
    saveHudPrefs(this.prefs);
    this.applyPanelState(which);
  }

  private setScale(which: "key" | "mech", scale: number): void {
    this.prefs[which].scale = clampScale(scale);
    saveHudPrefs(this.prefs);
    this.applyPanelState(which);
  }

  private togglePin(which: "key" | "mech"): void {
    const pref = this.prefs[which];
    const el = which === "key" ? this.keyRoot : this.mechRoot;
    pref.pinned = !pref.pinned;
    // 고정 시 현재 위치가 아직 저장되지 않았다면 현재 화면 좌표를 기록
    if (pref.pinned && !pref.pos && !el.hidden) {
      const rect = el.getBoundingClientRect();
      const cRect = this.getContainerRect(el);
      pref.pos = this.clampPos(el, rect.left - cRect.left, rect.top - cRect.top, cRect);
    }
    saveHudPrefs(this.prefs);
    this.applyPanelState(which);
  }

  private createMetricLine(
    labelText: string,
    provenance: "실" | "계" | "추",
    withDriftMarks: boolean,
    fillClass = "",
  ): { row: HTMLDivElement; fill: HTMLElement; value: HTMLElement } {
    const row = document.createElement("div");
    row.className = "ai-mechanic-line";
    const label = document.createElement("span");
    label.textContent = labelText;
    label.dataset.provenance = provenance;
    const bar = document.createElement("div");
    bar.className = withDriftMarks ? "ai-mechanic-bar ai-mechanic-drift-bar" : "ai-mechanic-bar";
    const fill = document.createElement("i");
    if (fillClass) fill.className = fillClass;
    bar.appendChild(fill);
    if (withDriftMarks) {
      bar.appendChild(document.createElement("u"));
      bar.appendChild(document.createElement("u"));
    }
    const value = document.createElement("b");
    value.textContent = "—";
    row.append(label, bar, value);
    return { row, fill, value };
  }

  reset(): void {
    this.prevDrift = false;
    this.driftStartSec = -1;
    this.lastDriftDuration = 0;
    this.miniWindowStartSec = -1;
    this.miniWindowUntilSec = 0;
    this.lastMiniWindowEndSec = -1;
    this.lastMiniWindowTriggered = false;
    this.prevMini = false;
    this.miniStartSec = -1;
    this.lastMiniEndSec = -1;
    this.lastRaceSec = -1;
    this.lastKmh = 0;
    this.smoothedAccel = 0;
    this.smoothedSlipDeg = 0;
    this.smoothedSteer = 0;
    this.lastSlipSign = 1;
    this.lastActiveMask = 0;
    this.lastRollSec = NaN;
    this.rollDirty = true;
    this.lastKeyTextMs = NaN;
    this.lastMechTextMs = NaN;
    this.prevKeyMode = -1;
    this.prevKeyHoldIndex = -1;
    this.prevKeyTickIdx = -1;
    this.cachedKeyCombo = "";
    this.cachedKeyNextChange = "";
    this.prevMechPhase = -1;
    this.prevMechRecentOpen = null;
    this.prevMechRecentMini = null;
  }

  update(ai: AIRaceRequest, host: any, cameraState: any, effectiveNowMs: number): void {
    if (this.disposed) return;
    const phase = host.session?.lifecycle?.phase ?? 0;
    const startAtMs = host.session?.lifecycle?.startAtMs ?? 0;
    const raceSec = phase >= 2 && startAtMs > 0
      ? Math.max(0, (effectiveNowMs - startAtMs) / 1000)
      : (startAtMs > 0 ? (effectiveNowMs - startAtMs) / 1000 : -1);

    if (this.lastRaceSec >= 0 && raceSec >= 0 && raceSec + 0.05 < this.lastRaceSec) {
      this.reset();
    }

    const isCountdown = phase < 2 || raceSec < 0;
    const isFinished = phase >= 3 || raceSec >= this.keyTrack.duration;
    const querySec = isCountdown ? 0 : Math.min(raceSec, this.keyTrack.duration);
    const hold = holdAt(this.keyTrack, querySec);
    this.lastActiveMask = (!isCountdown && !isFinished) ? hold.mask : 0;

    const masterHidden = isAiHudMasterHidden();
    const keyShown = this.prefs.key.visible && !masterHidden;
    const mechShown = this.prefs.mech.visible && !masterHidden;
    if (keyShown && !this.prevKeyShown) this.lastKeyTextMs = NaN;
    if (mechShown && !this.prevMechShown) this.lastMechTextMs = NaN;
    this.prevKeyShown = keyShown;
    this.prevMechShown = mechShown;

    if (keyShown) {
      this.updateKeyHud(raceSec, phase, hold, isCountdown, isFinished, querySec, effectiveNowMs);
    }
    if (mechShown) {
      this.updateMechanicHud(raceSec, phase, host, cameraState, effectiveNowMs);
    }
    if (raceSec >= 0) {
      this.lastRaceSec = raceSec;
    }
  }

  private updateKeyHud(
    elapsed: number,
    _phase: number,
    hold: KeyHold,
    isCountdown: boolean,
    isFinished: boolean,
    querySec: number,
    nowMs: number,
  ): void {
    const track = this.keyTrack;
    const activeMask = this.lastActiveMask;
    const keyMode = isCountdown ? 0 : isFinished ? 2 : 1;
    let keyStateChanged = false;

    if (keyMode !== this.prevKeyMode) {
      this.prevKeyMode = keyMode;
      keyStateChanged = true;
    }
    if (activeMask !== this.prevCapHeldMask) {
      const prevMask = this.prevCapHeldMask;
      this.prevCapHeldMask = activeMask;
      keyStateChanged = true;
      for (const [item, cap] of this.keyCaps) {
        const held = (activeMask & item.bit) !== 0;
        if (prevMask < 0 || ((prevMask & item.bit) !== 0) !== held) {
          cap.classList.toggle("is-held", held);
        }
      }
    }

    const keyTimeDue =
      !Number.isFinite(this.lastKeyTextMs) ||
      nowMs < this.lastKeyTextMs ||
      nowMs - this.lastKeyTextMs >= TEXT_UPDATE_INTERVAL_MS;
    if (keyStateChanged || keyTimeDue) {
      this.lastKeyTextMs = nowMs;
      if (isCountdown) {
        if (keyStateChanged) {
          this.prevKeyHoldIndex = -1;
          this.prevKeyTickIdx = -1;
          const first = track.holds.find(h => h.mask !== 0);
          const nextCombo = "카운트다운";
          const nextHeld = "";
          const nextNext = !first
            ? "입력 없음"
            : `${first.start < 0.005 ? "출발 시" : `출발 후 ${first.start.toFixed(2)}초`} · ${changeText(0, first.mask)}`;
          const nextTick = `총 ${track.ticks}틱`;
          if (nextCombo !== this.prevKeyCombo) {
            this.prevKeyCombo = nextCombo;
            setText(this.keyComboEl, nextCombo);
          }
          if (nextHeld !== this.prevKeyHeld) {
            this.prevKeyHeld = nextHeld;
            setText(this.keyHeldEl, nextHeld);
          }
          if (nextNext !== this.prevKeyNext) {
            this.prevKeyNext = nextNext;
            setText(this.keyNextEl, nextNext);
          }
          if (nextTick !== this.prevKeyTick) {
            this.prevKeyTick = nextTick;
            setText(this.keyTickEl, nextTick);
          }
        }
      } else if (isFinished) {
        if (keyStateChanged) {
          this.prevKeyHoldIndex = -1;
          this.prevKeyTickIdx = -1;
          const nextCombo = "주행 완료";
          const nextHeld = "";
          const nextNext = `총 키 전환 ${track.changes}회`;
          const nextTick = `총 ${track.ticks}틱`;
          if (nextCombo !== this.prevKeyCombo) {
            this.prevKeyCombo = nextCombo;
            setText(this.keyComboEl, nextCombo);
          }
          if (nextHeld !== this.prevKeyHeld) {
            this.prevKeyHeld = nextHeld;
            setText(this.keyHeldEl, nextHeld);
          }
          if (nextNext !== this.prevKeyNext) {
            this.prevKeyNext = nextNext;
            setText(this.keyNextEl, nextNext);
          }
          if (nextTick !== this.prevKeyTick) {
            this.prevKeyTick = nextTick;
            setText(this.keyTickEl, nextTick);
          }
        }
      } else {
        const following = track.holds[hold.index + 1];
        if (hold.index !== this.prevKeyHoldIndex) {
          this.prevKeyHoldIndex = hold.index;
          this.cachedKeyCombo = comboText(hold.mask);
          this.cachedKeyNextChange = following ? changeText(hold.mask, following.mask) : "";
        }
        const nextCombo = this.cachedKeyCombo;
        const nextHeld = `${hold.mask ? "유지" : "뗌"} ${Math.max(0, querySec - hold.start).toFixed(2)}초`;
        const nextNext = following
          ? `${Math.max(0, following.start - querySec).toFixed(2)}초 후 · ${this.cachedKeyNextChange}`
          : "이후 키 변화 없음";

        if (nextCombo !== this.prevKeyCombo) {
          this.prevKeyCombo = nextCombo;
          setText(this.keyComboEl, nextCombo);
        }
        if (nextHeld !== this.prevKeyHeld) {
          this.prevKeyHeld = nextHeld;
          setText(this.keyHeldEl, nextHeld);
        }
        if (nextNext !== this.prevKeyNext) {
          this.prevKeyNext = nextNext;
          setText(this.keyNextEl, nextNext);
        }
        const tickIdx = Math.min(track.ticks, Math.floor(querySec * 1000 / track.tickMs + 1e-6));
        if (tickIdx !== this.prevKeyTickIdx) {
          this.prevKeyTickIdx = tickIdx;
          const nextTick = `${tickIdx}틱`;
          if (nextTick !== this.prevKeyTick) {
            this.prevKeyTick = nextTick;
            setText(this.keyTickEl, nextTick);
          }
        }
      }
    }

    this.drawKeyRoll(isCountdown ? Math.min(0, elapsed) : querySec);
  }

  private drawKeyRoll(elapsed: number): void {
    const canvas = this.keyCanvas;
    let cssW = this.keyCanvasCssW;
    let cssH = this.keyCanvasCssH;
    if (cssW <= 0 || cssH <= 0) {
      // One-time fallback before first ResizeObserver delivery (or when ResizeObserver unavailable)
      cssW = canvas.clientWidth;
      cssH = canvas.clientHeight;
      if (cssW <= 0 || cssH <= 0) return;
      this.keyCanvasCssW = cssW;
      this.keyCanvasCssH = cssH;
    }

    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.round(cssW * ratio);
    const height = Math.round(cssH * ratio);
    if (
      !this.rollDirty &&
      Number.isFinite(this.lastRollSec) &&
      Math.abs(elapsed - this.lastRollSec) < 0.016 &&
      ratio === this.lastRollRatio &&
      width === this.lastRollW &&
      height === this.lastRollH
    ) {
      return;
    }
    this.rollDirty = false;
    this.lastRollSec = elapsed;
    this.lastRollRatio = ratio;
    this.lastRollW = width;
    this.lastRollH = height;

    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;

    let ctx = this.keyCtx;
    if (!ctx) {
      ctx = canvas.getContext("2d");
      if (!ctx) return;
      this.keyCtx = ctx;
    }

    const from = elapsed - ROLL_PAST_SECONDS;
    const span = ROLL_PAST_SECONDS + ROLL_AHEAD_SECONDS;
    const now = Math.round((ROLL_PAST_SECONDS / span) * width);
    const row = height / KEY_LANES.length;
    const gap = Math.max(1, Math.round(row * 0.18));

    ctx.clearRect(0, 0, width, height);
    KEY_LANES.forEach((item, index) => {
      const top = Math.round(index * row);
      const tall = Math.max(1, Math.round((index + 1) * row) - top - gap);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#ffffff0d";
      ctx.fillRect(0, top, width, tall);
      ctx.fillStyle = item.color;
      const segments = this.keyTrack.lanes[item.key];
      for (let i = firstSegmentAfter(segments, from); i < segments.length && segments[i].start < from + span; i += 1) {
        const left = Math.max(0, ((segments[i].start - from) / span) * width);
        const right = Math.min(width, Math.max(left + 1, ((segments[i].end - from) / span) * width));
        if (left < now) {
          ctx.globalAlpha = 0.34;
          ctx.fillRect(left, top, Math.min(right, now) - left, tall);
        }
        if (right > now) {
          ctx.globalAlpha = 1;
          ctx.fillRect(Math.max(left, now), top, right - Math.max(left, now), tall);
        }
      }
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#fff";
    ctx.fillRect(now - 1, 0, 2, height);
  }

  private sampleMechanicFlags(sec: number, host: any, cameraState: any): MechanicFlags {
    const physics = host.getPhysics();
    const state = physics?.state ?? {};
    const boosterState = Math.round(Number(cameraState?.stateCode ?? 0));
    const dualBoosterState = Math.round(Number(physics?.dualBoosterState?.() ?? 0));
    const dualMode = Number(physics?.dualBoosterMode?.() ?? 0);
    const draftCharge = Boolean(state.draftCharging);
    const draftBurst = Boolean(state.draftBurst);
    const drift = Boolean(state.drifting);
    const mini = boosterState === MINI_STATE;
    const start = START_BOOST_STATES.has(boosterState);
    const boost = BOOST_STATES.has(boosterState) || draftBurst;
    const dualReady = dualBoosterState === 1 || (dualMode >= 0.5 && dualMode < 1.5);
    const dual = boosterState === DUAL_STATE || dualBoosterState === 2 || dualMode >= 1.5;
    const exceed = Boolean(cameraState?.action8);
    const wall = Boolean(cameraState?.collisionMotionHit)
      || Number(cameraState?.collisionMotionStrength ?? 0) > 0
      || Boolean(state.wall);
    const catchup = Boolean(state.catchupActive);

    if (sec >= 0) {
      if (this.miniWindowStartSec >= 0 && sec >= this.miniWindowUntilSec) {
        this.lastMiniWindowEndSec = this.miniWindowUntilSec;
        this.lastMiniWindowTriggered = false;
        this.miniWindowStartSec = -1;
        this.miniWindowUntilSec = 0;
      }
      if (drift) {
        if (!this.prevDrift || this.driftStartSec < 0) this.driftStartSec = sec;
        if (this.miniWindowStartSec >= 0) {
          this.lastMiniWindowEndSec = sec;
          this.lastMiniWindowTriggered = false;
          this.miniWindowStartSec = -1;
          this.miniWindowUntilSec = 0;
        }
      } else {
        if (this.prevDrift) {
          if (this.driftStartSec >= 0) {
            this.lastDriftDuration = Math.max(0, sec - this.driftStartSec);
          }
          if (!mini && !dual) {
            this.miniWindowStartSec = sec;
            this.miniWindowUntilSec = sec + MINI_WINDOW_SECONDS;
          }
        }
        this.driftStartSec = -1;
      }
      if (mini) {
        if (!this.prevMini || this.miniStartSec < 0) this.miniStartSec = sec;
        if (this.miniWindowStartSec >= 0) {
          this.lastMiniWindowEndSec = sec;
          this.lastMiniWindowTriggered = true;
          this.miniWindowStartSec = -1;
          this.miniWindowUntilSec = 0;
        } else if (this.lastMiniWindowEndSec >= 0 && sec - this.lastMiniWindowEndSec <= 0.1) {
          this.lastMiniWindowEndSec = sec;
          this.lastMiniWindowTriggered = true;
        }
      } else {
        if (this.prevMini) {
          this.lastMiniEndSec = sec;
        }
        this.miniStartSec = -1;
        if (dual && this.miniWindowStartSec >= 0) {
          this.miniWindowStartSec = -1;
          this.miniWindowUntilSec = 0;
        }
      }
    }
    this.prevDrift = drift;
    this.prevMini = mini;
    const miniOpportunity = sec >= 0 && sec < this.miniWindowUntilSec;

    const out = this.scratchFlags;
    out.drift = drift;
    out.miniOpportunity = miniOpportunity;
    out.mini = mini;
    out.boost = boost;
    out.dualReady = dualReady;
    out.dual = dual;
    out.exceed = exceed;
    out.draftCharge = draftCharge;
    out.draftBurst = draftBurst;
    out.wall = wall;
    out.catchup = catchup;
    out.start = start;
    return out;
  }

  private computeSignedSlipAndSteer(host: any, state: any, phase: number): { slipDeg: number; steer: number } {
    const physSteer = Number(state.steering);
    const keySteer = ((this.lastActiveMask & BIT_RIGHT) ? 1 : 0) - ((this.lastActiveMask & BIT_LEFT) ? 1 : 0);
    const inputSteer = Number(host.drivingInput?.snapshot?.()?.rawSteer ?? 0);
    const instantSteer = Number.isFinite(physSteer) && Math.abs(physSteer) > 0.01
      ? Math.max(-1, Math.min(1, physSteer))
      : keySteer !== 0
        ? keySteer
        : Math.max(-1, Math.min(1, inputSteer));

    if (phase < 2) {
      this.smoothedSteer = 0;
      this.smoothedSlipDeg = 0;
      return { slipDeg: 0, steer: 0 };
    }
    this.smoothedSteer += (instantSteer - this.smoothedSteer) * 0.35;
    if (Math.abs(this.smoothedSteer) < 0.02 && instantSteer === 0) this.smoothedSteer = 0;

    const vx = Number(state.vx ?? 0);
    const vy = Number(state.vy ?? 0);
    const vz = Number(state.vz ?? 0);
    let targetSlipDeg: number | undefined;

    const rx = Number(state.rightX ?? state.right?.x);
    const ry = Number(state.rightY ?? state.right?.y);
    const rz = Number(state.rightZ ?? state.right?.z);
    const fx = Number(state.forwardX ?? state.forward?.x);
    const fy = Number(state.forwardY ?? state.forward?.y);
    const fz = Number(state.forwardZ ?? state.forward?.z);
    if (Number.isFinite(rx) && Number.isFinite(rz) && Number.isFinite(fx) && Number.isFinite(fz)) {
      const vForward = vx * fx + vy * (Number.isFinite(fy) ? fy : 0) + vz * fz;
      const vLateral = vx * rx + vy * (Number.isFinite(ry) ? ry : 0) + vz * rz;
      if (Math.hypot(vForward, vLateral) > 1) {
        targetSlipDeg = Math.atan2(vLateral, Math.max(0.5, Math.abs(vForward))) * (180 / Math.PI);
        if (Math.abs(targetSlipDeg) >= 1) this.lastSlipSign = targetSlipDeg >= 0 ? 1 : -1;
      } else {
        targetSlipDeg = 0;
      }
    }

    if (targetSlipDeg === undefined) {
      const forwardSpeed = Number(state.forwardSpeed ?? 0);
      const speedXZ = Math.hypot(vx, vz);
      if (speedXZ > 1) {
        const cosRatio = Math.max(-1, Math.min(1, Math.abs(forwardSpeed) / speedXZ));
        const absDeg = Math.acos(cosRatio) * (180 / Math.PI);
        if (instantSteer < -0.05) this.lastSlipSign = -1;
        else if (instantSteer > 0.05) this.lastSlipSign = 1;
        targetSlipDeg = absDeg >= 0.5 ? this.lastSlipSign * absDeg : 0;
      } else {
        targetSlipDeg = 0;
      }
    }

    this.smoothedSlipDeg += (targetSlipDeg - this.smoothedSlipDeg) * 0.28;
    if (Math.abs(this.smoothedSlipDeg) < 0.4 && Math.abs(targetSlipDeg) < 0.4) {
      this.smoothedSlipDeg = 0;
    }

    return { slipDeg: this.smoothedSlipDeg, steer: this.smoothedSteer };
  }

  private updateMechanicHud(sec: number, phase: number, host: any, cameraState: any, nowMs: number): void {
    const physics = host.getPhysics();
    const state = physics?.state ?? {};
    const kmh = Number(physics?.displaySpeedKmh?.() ?? 0);
    const flags = this.sampleMechanicFlags(sec, host, cameraState);

    let mechStateChanged = false;
    if (phase !== this.prevMechPhase) {
      this.prevMechPhase = phase;
      mechStateChanged = true;
    }

    let chipMask = 0;
    for (let i = 0; i < MECHANIC_CHIPS.length; i += 1) {
      if (flags[MECHANIC_CHIPS[i]!.kind]) chipMask |= (1 << i);
    }
    if (chipMask !== this.prevMechChipMask) {
      const prevMask = this.prevMechChipMask;
      this.prevMechChipMask = chipMask;
      mechStateChanged = true;
      for (let i = 0; i < MECHANIC_CHIPS.length; i += 1) {
        const active = (chipMask & (1 << i)) !== 0;
        if (prevMask < 0 || ((prevMask & (1 << i)) !== 0) !== active) {
          this.mechChips.get(MECHANIC_CHIPS[i]!.kind)?.classList.toggle("is-active", active);
        }
      }
    }

    const recentOpen = this.lastMiniWindowEndSec >= 0 && sec >= this.lastMiniWindowEndSec
      && sec - this.lastMiniWindowEndSec <= 0.35;
    const recentMini = this.lastMiniEndSec >= 0 && sec >= this.lastMiniEndSec
      && sec - this.lastMiniEndSec <= 0.35;
    if (recentOpen !== this.prevMechRecentOpen) {
      this.prevMechRecentOpen = recentOpen;
      mechStateChanged = true;
    }
    if (recentMini !== this.prevMechRecentMini) {
      this.prevMechRecentMini = recentMini;
      mechStateChanged = true;
    }

    const dt = this.lastRaceSec >= 0 && sec > this.lastRaceSec ? sec - this.lastRaceSec : 0;
    if (dt > 0.004 && dt < 0.5) {
      const rawAccel = (kmh - this.lastKmh) / dt;
      this.smoothedAccel += (rawAccel - this.smoothedAccel) * 0.25;
    } else if (phase < 2) {
      this.smoothedAccel = 0;
    }
    this.lastKmh = kmh;

    const { slipDeg, steer } = this.computeSignedSlipAndSteer(host, state, phase);

    const mechTimeDue =
      !Number.isFinite(this.lastMechTextMs) ||
      nowMs < this.lastMechTextMs ||
      nowMs - this.lastMechTextMs >= TEXT_UPDATE_INTERVAL_MS;
    if (!mechStateChanged && !mechTimeDue) return;
    this.lastMechTextMs = nowMs;

    const speedText = String(Math.round(kmh));
    if (speedText !== this.prevMechSpeed) {
      this.prevMechSpeed = speedText;
      setText(this.mechSpeedValEl, speedText);
    }
    const accelText = `${this.smoothedAccel >= 0 ? "+" : ""}${this.smoothedAccel.toFixed(1)}`;
    if (accelText !== this.prevMechAccel) {
      this.prevMechAccel = accelText;
      setText(this.mechAccelEl, accelText);
    }
    const accelClass = this.smoothedAccel >= 2 ? "is-up" : this.smoothedAccel <= -2 ? "is-down" : "";
    if (accelClass !== this.prevMechAccelClass) {
      this.prevMechAccelClass = accelClass;
      this.mechAccelEl.className = accelClass;
    }

    const angleText = `${Math.round(Math.abs(slipDeg))}°`;
    if (angleText !== this.prevMechAngle) {
      this.prevMechAngle = angleText;
      setText(this.mechAngleValEl, angleText);
    }
    const steerText = Math.abs(steer) < 0.05
      ? "중립"
      : `${steer < 0 ? "좌" : "우"} ${Math.abs(steer).toFixed(2)}`;
    if (steerText !== this.prevMechSteer) {
      this.prevMechSteer = steerText;
      setText(this.mechSteerEl, steerText);
    }

    const norm = Math.max(-1, Math.min(1, slipDeg / 45));
    const angleTransform = `scaleX(${norm.toFixed(3)})`;
    if (angleTransform !== this.prevMechAngleTransform) {
      this.prevMechAngleTransform = angleTransform;
      this.mechAngleBarEl.style.transform = angleTransform;
    }

    let driftTransform: string;
    let driftVal: string;
    if (flags.drift && this.driftStartSec >= 0 && sec >= 0) {
      const driftDur = Math.max(0, sec - this.driftStartSec);
      driftTransform = `scaleX(${Math.min(1, driftDur / 3).toFixed(3)})`;
      driftVal = `${driftDur.toFixed(1)}초`;
    } else {
      driftTransform = "scaleX(0)";
      driftVal = this.lastDriftDuration > 0
        ? `직전 ${this.lastDriftDuration.toFixed(1)}s`
        : "—";
    }
    if (driftTransform !== this.prevMechDriftTransform) {
      this.prevMechDriftTransform = driftTransform;
      this.mechDriftFillEl.style.transform = driftTransform;
    }
    if (driftVal !== this.prevMechDriftVal) {
      this.prevMechDriftVal = driftVal;
      setText(this.mechDriftValEl, driftVal);
    }

    const miniOpportunityTriggered = recentOpen && this.lastMiniWindowTriggered;
    if (miniOpportunityTriggered !== this.prevMechMiniOpenHit) {
      this.prevMechMiniOpenHit = miniOpportunityTriggered;
      this.mechMiniOpenFillEl.classList.toggle("is-hit", miniOpportunityTriggered);
    }
    let miniOpenTransform: string;
    let miniOpenVal: string;
    if (flags.miniOpportunity && this.miniWindowStartSec >= 0) {
      const rem = Math.max(0, this.miniWindowUntilSec - sec);
      const progress = Math.max(0, Math.min(1, (sec - this.miniWindowStartSec) / MINI_WINDOW_SECONDS));
      miniOpenTransform = `scaleX(${progress.toFixed(3)})`;
      miniOpenVal = `남음 ${rem.toFixed(2)}s`;
    } else if (recentOpen) {
      miniOpenTransform = "scaleX(1)";
      miniOpenVal = this.lastMiniWindowTriggered ? "발동됨" : "미사용";
    } else {
      miniOpenTransform = "scaleX(0)";
      miniOpenVal = "—";
    }
    if (miniOpenTransform !== this.prevMechMiniOpenTransform) {
      this.prevMechMiniOpenTransform = miniOpenTransform;
      this.mechMiniOpenFillEl.style.transform = miniOpenTransform;
    }
    if (miniOpenVal !== this.prevMechMiniOpenVal) {
      this.prevMechMiniOpenVal = miniOpenVal;
      setText(this.mechMiniOpenValEl, miniOpenVal);
    }

    if (flags.mini !== this.prevMechBoostHit) {
      this.prevMechBoostHit = flags.mini;
      this.mechBoostFillEl.classList.toggle("is-hit", flags.mini);
    }
    let boostTransform: string;
    let boostVal: string;
    if (flags.mini && this.miniStartSec >= 0 && sec >= 0) {
      const miniDur = Math.max(0, sec - this.miniStartSec);
      const driftBoostTick = Number(physics?.tuning?.driftBoostTick ?? 0);
      const miniDurationSec = driftBoostTick > 0 ? driftBoostTick / 1000 : 0.5;
      const progress = Math.max(0, Math.min(1, miniDur / miniDurationSec));
      boostTransform = `scaleX(${progress.toFixed(3)})`;
      boostVal = `${miniDur.toFixed(2)}s`;
    } else if (recentMini) {
      boostTransform = "scaleX(1)";
      boostVal = "방금 발동";
    } else {
      boostTransform = "scaleX(0)";
      boostVal = "—";
    }
    if (boostTransform !== this.prevMechBoostTransform) {
      this.prevMechBoostTransform = boostTransform;
      this.mechBoostFillEl.style.transform = boostTransform;
    }
    if (boostVal !== this.prevMechBoostVal) {
      this.prevMechBoostVal = boostVal;
      setText(this.mechBoostValEl, boostVal);
    }

    const activeLabels: string[] = [];
    if (flags.drift) activeLabels.push("드리프트 중");
    if (flags.dual) activeLabels.push("듀얼 부스터 가속");
    else if (flags.exceed) activeLabels.push("익시드 가속");
    else if (flags.mini) activeLabels.push("순간부스터 발동");
    else if (flags.boost) activeLabels.push("부스터 가속");
    if (flags.wall) activeLabels.push("벽 충돌");
    const noteText = activeLabels.length > 0 ? activeLabels.join(" · ") : "일반 주행";
    if (noteText !== this.prevMechNote) {
      this.prevMechNote = noteText;
      setText(this.mechNoteEl, noteText);
    }

    let nextText: string;
    let nextPulse: boolean;
    if (flags.miniOpportunity) {
      nextText = `순간부스터 입력 가능 (${Math.max(0, this.miniWindowUntilSec - sec).toFixed(2)}초)`;
      nextPulse = true;
    } else if (flags.dualReady) {
      nextText = "듀얼 부스터 대기 중";
      nextPulse = true;
    } else {
      nextPulse = false;
      nextText = phase < 2
        ? "카운트다운 대기 중"
        : phase >= 3
          ? "완주"
          : `주행 경과 ${Math.max(0, sec).toFixed(2)}초`;
    }
    if (nextPulse !== this.prevMechNextPulse) {
      this.prevMechNextPulse = nextPulse;
      this.mechNextEl.classList.toggle("is-pulse", nextPulse);
    }
    if (nextText !== this.prevMechNext) {
      this.prevMechNext = nextText;
      setText(this.mechNextEl, nextText);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unregisterHotkeys();
    this.keyCanvasObserver?.disconnect();
    this.keyCanvasObserver = null;
    window.removeEventListener("resize", this.onWindowResize);
    this.keyRoot.remove();
    this.mechRoot.remove();
  }
}

const hudByAI = new WeakMap<AIRaceRequest, AITelemetryHud>();
let activeHud: AITelemetryHud | undefined;

export function updateAITelemetryHud(
  ai: AIRaceRequest,
  host: any,
  cameraState: any,
  effectiveNowMs: number,
): void {
  if (typeof document === "undefined") return;
  let hud = hudByAI.get(ai);
  if (!hud) {
    activeHud?.dispose();
    const container: HTMLElement = host?.root instanceof HTMLElement ? host.root : document.body;
    hud = new AITelemetryHud(ai, container);
    hudByAI.set(ai, hud);
    activeHud = hud;

    const originalRestore = ai.restore.bind(ai);
    ai.restore = () => {
      disposeAITelemetryHud(ai);
      originalRestore();
    };
  }
  hud.update(ai, host, cameraState, effectiveNowMs);
}

export function disposeAITelemetryHud(ai?: AIRaceRequest): void {
  if (ai) {
    const hud = hudByAI.get(ai);
    if (hud) {
      hud.dispose();
      hudByAI.delete(ai);
      if (activeHud === hud) activeHud = undefined;
    }
    return;
  }
  activeHud?.dispose();
  activeHud = undefined;
}

export interface SpecInspectorAiJsonMeta {
  exportedAt?: string;
  trainingMap?: string;
  kartName?: string;
  mode?: string;
  speedVersion?: string;
  speedTier?: string;
  build?: string;
  flyingPetItemId?: number;
}

export interface SpecInspectorPayload {
  trackId: string;
  kartId: number;
  kartName?: string;
  engineGrade?: number;
  speed: number;
  version?: string;
  isAi: boolean;
  aiBuildCode?: string;
  aiFlyingPetId?: number;
  aiJsonTuning?: Record<string, number | boolean | string>;
  aiJsonMeta?: SpecInspectorAiJsonMeta;
  garageState: unknown;
  flyingPetItem?: { itemId?: number; internalId?: string; name?: string } | null;
  flyingPetAbility?: unknown;
  baseSpec: Record<string, unknown>;
  tunedSpec: Record<string, unknown>;
  finalSpec: Record<string, unknown>;
}

interface SpecFieldDef {
  key: string;
  label: string;
  unit?: string;
  group: "start" | "accel" | "drift" | "exceed";
}

const SPEC_FIELDS: readonly SpecFieldDef[] = [
  { key: "startBoosterTimeSpeed", label: "출발 부스터 시간 (스피드)", unit: "ms", group: "start" },
  { key: "startBoosterTimeItem", label: "출발 부스터 시간 (아이템)", unit: "ms", group: "start" },
  { key: "startForwardAccelSpeed", label: "출발 부스터 가속력 (스피드)", group: "start" },
  { key: "startForwardAccelItem", label: "출발 부스터 가속력 (아이템)", group: "start" },
  { key: "normalBoosterTime", label: "일반 부스터 지속 시간", unit: "ms", group: "start" },
  { key: "teamBoosterTime", label: "팀 부스터 지속 시간", unit: "ms", group: "start" },
  { key: "itemBoosterTime", label: "아이템 부스터 시간", unit: "ms", group: "start" },
  { key: "boostAccelFactor", label: "부스터 가속 배율", group: "start" },
  { key: "transAccelFactor", label: "변신 부스터 가속 배율", group: "start" },
  { key: "dualMulAccelFactor", label: "듀얼 부스터 가속 배율", group: "start" },
  { key: "forwardAccel", label: "전진 가속력", group: "accel" },
  { key: "backwardAccel", label: "후진 가속력", group: "accel" },
  { key: "dragFactor", label: "공기 저항 (최고속 영향)", group: "accel" },
  { key: "airFriction", label: "공기 마찰", group: "accel" },
  { key: "mass", label: "차체 질량", group: "accel" },
  { key: "gripBrake", label: "그립 제동력", group: "accel" },
  { key: "slipBrake", label: "슬립 제동력", group: "accel" },
  { key: "driftEscapeForce", label: "드리프트 탈출력", group: "drift" },
  { key: "cornerDrawFactor", label: "코너 가속 (인코스 끌림)", group: "drift" },
  { key: "driftMaxGauge", label: "부스터 게이지 최대치", group: "drift" },
  { key: "driftSlipFactor", label: "드리프트 슬립 계수", group: "drift" },
  { key: "driftTrigFactor", label: "드리프트 진입 계수", group: "drift" },
  { key: "maxSteerDeg", label: "최대 조향각", unit: "°", group: "drift" },
  { key: "steerConstraint", label: "조향 제한", group: "drift" },
  { key: "frontGripFactor", label: "전륜 그립", group: "drift" },
  { key: "rearGripFactor", label: "후륜 그립", group: "drift" },
  { key: "driftGaguePreservePercent", label: "충돌 시 게이지 보존률", group: "drift" },
  { key: "instAccelFactor", label: "익시드 가속 배율", group: "exceed" },
  { key: "instAccelGaugeLength", label: "익시드 지속 길이", unit: "ms", group: "exceed" },
  { key: "instAccelGaugeCooldownTime", label: "익시드 쿨타임", unit: "ms", group: "exceed" },
  { key: "chargeInstAccelGaugeByBoost", label: "익시드 충전 (부스터)", group: "exceed" },
  { key: "chargeInstAccelGaugeByGrip", label: "익시드 충전 (그립)", group: "exceed" },
  { key: "chargeInstAccelGaugeByWall", label: "익시드 충전 (충돌)", group: "exceed" },
];

const SPEC_FIELD_MAP = new Map<string, SpecFieldDef>(SPEC_FIELDS.map(f => [f.key, f]));

const GROUP_LABELS: Record<SpecFieldDef["group"], string> = {
  start: "출발 · 부스터",
  accel: "가속 · 저항 · 제동",
  drift: "드리프트 · 조향 · 게이지",
  exceed: "익시드 · 차지",
};

const ENGINE_GRADE_LABEL: Record<number, string> = {
  0: "C1", 1: "E2", 2: "G3", 3: "R4", 4: "PRO", 5: "SR", 6: "Z7 / HT / 9",
  7: "X 엔진", 8: "V1 엔진", 9: "迅(Xun) 엔진",
};

const SKILL_LABEL: Record<number, string> = {
  1: "일반 주행 가속",
  2: "코너 가속",
  3: "최고 속도",
  4: "부스터 시간",
  5: "팀 부스터 시간",
  6: "스타트 부스터 시간",
  7: "변신 가속도",
  8: "드리프트 최적화",
  9: "게이지 충전",
};

const UI_HIDDEN_STORAGE_KEY = "kartsim.specInspectorUiHidden";
const STYLE_ID = "ks-spec-inspector-style";
const BTN_ID = "ks-spec-inspector-btn";
const PANEL_ID = "ks-spec-inspector-panel";

const esc = (s: unknown): string =>
  String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c] ?? c));

const fmtNum = (v: unknown): string => {
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "string") return v;
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return String(v);
  return Number(v.toFixed(4)).toString();
};

const calcDelta = (a: unknown, b: unknown): { text: string; changed: boolean; sign: number } => {
  if (typeof a !== "number" || typeof b !== "number" || !Number.isFinite(a) || !Number.isFinite(b)) {
    return { text: "—", changed: false, sign: 0 };
  }
  const d = b - a;
  if (Math.abs(d) < 1e-6) return { text: "0", changed: false, sign: 0 };
  const s = Number.isInteger(d) ? String(d) : Number(d.toFixed(4)).toString();
  return { text: d > 0 ? `+${s}` : s, changed: true, sign: d > 0 ? 1 : -1 };
};

interface AiCompareRow {
  key: string;
  label: string;
  unit?: string;
  isPrimary: boolean;
  jsonVal: unknown;
  actualVal: unknown;
  deltaText: string;
  status: "match" | "mismatch" | "missing";
}

function buildAiComparison(p: SpecInspectorPayload): {
  rows: AiCompareRow[];
  matchCount: number;
  mismatchCount: number;
  missingCount: number;
} {
  if (!p.aiJsonTuning) return { rows: [], matchCount: 0, mismatchCount: 0, missingCount: 0 };
  const keys = Object.keys(p.aiJsonTuning);
  const rows: AiCompareRow[] = [];
  let matchCount = 0;
  let mismatchCount = 0;
  let missingCount = 0;

  for (const key of keys) {
    const jsonVal = p.aiJsonTuning[key];
    const actualVal = p.finalSpec?.[key];
    const def = SPEC_FIELD_MAP.get(key);
    let status: AiCompareRow["status"] = "match";
    let deltaText = "0";

    if (actualVal === undefined || actualVal === null) {
      status = "missing";
      deltaText = "—";
      missingCount++;
    } else if (typeof jsonVal === "number" && typeof actualVal === "number") {
      const diff = actualVal - jsonVal;
      const tol = Math.max(1e-4, Math.abs(jsonVal) * 1e-5);
      if (Math.abs(diff) <= tol) {
        status = "match";
        deltaText = "0";
        matchCount++;
      } else {
        status = "mismatch";
        const s = Number.isInteger(diff) ? String(diff) : Number(diff.toFixed(4)).toString();
        deltaText = diff > 0 ? `+${s}` : s;
        mismatchCount++;
      }
    } else if (jsonVal === actualVal) {
      status = "match";
      deltaText = "일치";
      matchCount++;
    } else if (
      (typeof jsonVal === "boolean" && (actualVal === 0 || actualVal === 1) && Number(jsonVal) === actualVal) ||
      (typeof actualVal === "boolean" && (jsonVal === 0 || jsonVal === 1) && Number(actualVal) === jsonVal)
    ) {
      status = "match";
      deltaText = "동등 (0/1)";
      matchCount++;
    } else {
      status = "mismatch";
      deltaText = `${String(jsonVal)} → ${String(actualVal)}`;
      mismatchCount++;
    }

    rows.push({
      key,
      label: def?.label ?? key,
      unit: def?.unit,
      isPrimary: Boolean(def),
      jsonVal,
      actualVal,
      deltaText,
      status,
    });
  }

  const order = { mismatch: 0, missing: 1, match: 2 };
  rows.sort((a, b) => {
    const d = order[a.status] - order[b.status];
    if (d !== 0) return d;
    if (a.isPrimary !== b.isPrimary) return a.isPrimary ? -1 : 1;
    return a.key.localeCompare(b.key);
  });

  return { rows, matchCount, mismatchCount, missingCount };
}

/** Safe, bounded sanitizer so huge buffers/DOM/circular objects never freeze the client. */
function sanitizeForJson(value: unknown, depth = 0, seen = new WeakSet<object>()): unknown {
  if (value === null || value === undefined) return value;
  const t = typeof value;
  if (t === "number" || t === "boolean") return value;
  if (t === "string") return value.length > 240 ? `${value.slice(0, 240)}…(${value.length} chars)` : value;
  if (t === "bigint") return String(value);
  if (t === "function" || t === "symbol") return undefined;
  if (t !== "object") return String(value);

  const obj = value as object;
  if (ArrayBuffer.isView(obj)) {
    const view = obj as ArrayBufferView;
    return `[${obj.constructor?.name || "TypedArray"}(${view.byteLength}B)]`;
  }
  if (obj instanceof ArrayBuffer) return `[ArrayBuffer(${obj.byteLength}B)]`;
  if (typeof HTMLElement !== "undefined" && obj instanceof HTMLElement) return `[HTMLElement <${obj.tagName.toLowerCase()}>]`;
  if (seen.has(obj)) return "[Circular]";
  if (depth >= 4) return Array.isArray(obj) ? `[Array(${obj.length})]` : "[Object]";

  seen.add(obj);
  if (Array.isArray(obj)) {
    const slice = obj.slice(0, 24).map(item => sanitizeForJson(item, depth + 1, seen));
    if (obj.length > 24) slice.push(`…(+${obj.length - 24} more)`);
    return slice;
  }

  const out: Record<string, unknown> = {};
  const entries = Object.entries(obj as Record<string, unknown>);
  let count = 0;
  for (const [k, v] of entries) {
    if (count >= 80) {
      out._truncated = `+${entries.length - count} more keys`;
      break;
    }
    const clean = sanitizeForJson(v, depth + 1, seen);
    if (clean !== undefined) {
      out[k] = clean;
      count++;
    }
  }
  return out;
}

function safePrettyJson(value: unknown, maxChars = 14000): string {
  try {
    const text = JSON.stringify(sanitizeForJson(value), null, 2) ?? "";
    return text.length > maxChars ? `${text.slice(0, maxChars)}\n… (truncated, ${text.length} chars total)` : text;
  } catch (err) {
    return `[JSON 직렬화 실패: ${err instanceof Error ? err.message : String(err)}]`;
  }
}

function cleanPetItem(pet: SpecInspectorPayload["flyingPetItem"]): Record<string, unknown> | null {
  if (!pet || typeof pet !== "object") return null;
  return {
    itemId: pet.itemId ?? null,
    internalId: pet.internalId ?? null,
    name: pet.name ?? null,
  };
}

let lastPayload: SpecInspectorPayload | null = null;
let currentView: "spec" | "ai-verify" = "spec";
let currentFilter: "all" | "changed" | SpecFieldDef["group"] = "all";
let aiVerifyFilter: "mismatch" | "unused" | "all" | "primary" = "all";
let keyBound = false;

function readUiHidden(): boolean {
  try { return localStorage.getItem(UI_HIDDEN_STORAGE_KEY) === "1"; }
  catch { return false; }
}

function writeUiHidden(hidden: boolean): void {
  try { localStorage.setItem(UI_HIDDEN_STORAGE_KEY, hidden ? "1" : "0"); }
  catch { /* ignore storage errors */ }
}

export function setSpecInspectorUiVisible(visible: boolean): void {
  writeUiHidden(!visible);
  const btn = document.getElementById(BTN_ID);
  const panel = document.getElementById(PANEL_ID);
  if (btn) btn.hidden = !visible;
  if (!visible && panel) panel.classList.remove("open");
}

function ensureStyles(): void {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    #${BTN_ID}[hidden] { display: none !important; }
    #${BTN_ID} {
      position: fixed; top: 12px; right: 12px; z-index: 99998;
      display: inline-flex; align-items: center; gap: 6px;
      padding: 6px 12px; border-radius: 8px;
      background: rgba(16, 20, 25, 0.88); color: #e8ecf2;
      border: 1px solid #242b35; backdrop-filter: blur(10px);
      font: 600 12.5px/18px "Segoe UI", "Malgun Gothic", sans-serif;
      cursor: pointer; transition: background 0.15s, border-color 0.15s;
    }
    #${BTN_ID}:hover { background: #1d232c; border-color: #7db1ff; }
    #${BTN_ID} .ks-dot { width: 7px; height: 7px; border-radius: 50%; background: #52c98e; display: inline-block; }
    #${BTN_ID} .ks-dot.warn { background: #e6b567; }
    #${BTN_ID} .ks-dot.bad { background: #f07774; }
    #${PANEL_ID} {
      position: fixed; top: 50px; right: 12px; z-index: 99999;
      width: min(680px, calc(100vw - 24px)); max-height: calc(100vh - 68px);
      display: none; flex-direction: column; overflow: hidden;
      background: rgba(16, 20, 25, 0.94); color: #e8ecf2;
      border: 1px solid #242b35; border-radius: 12px;
      backdrop-filter: blur(14px);
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55);
      font: 13px/1.45 "Segoe UI", "Malgun Gothic", sans-serif;
    }
    #${PANEL_ID}.open { display: flex; }
    #${PANEL_ID} .ks-head {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 12px 16px; border-bottom: 1px solid #242b35; background: #101419; flex: none;
    }
    #${PANEL_ID} .ks-head h3 { margin: 0; font-size: 14.5px; font-weight: 700; color: #e8ecf2; }
    #${PANEL_ID} .ks-head p { margin: 2px 0 0; font-size: 12px; color: #8b97a8; }
    #${PANEL_ID} .ks-actions { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
    #${PANEL_ID} .ks-btn {
      padding: 4px 10px; border-radius: 8px; border: 1px solid #242b35;
      background: #171c23; color: #e8ecf2; font: 500 12px/18px inherit; cursor: pointer;
    }
    #${PANEL_ID} .ks-btn:hover { background: #1d232c; border-color: #7db1ff; }
    #${PANEL_ID} .ks-body {
      flex: 1 1 auto; min-height: 0; padding: 12px 16px 24px;
      overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
    }
    #${PANEL_ID} .ks-viewbar {
      display: flex; gap: 6px; padding: 4px; background: #0c1015;
      border: 1px solid #1a2028; border-radius: 8px;
    }
    #${PANEL_ID} .ks-viewtab {
      flex: 1 1 0; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      padding: 6px 10px; border-radius: 6px; border: 1px solid transparent;
      background: transparent; color: #8b97a8; font: 600 12.5px/18px inherit; cursor: pointer;
    }
    #${PANEL_ID} .ks-viewtab:hover { color: #e8ecf2; }
    #${PANEL_ID} .ks-viewtab.on { background: #171c23; color: #e8ecf2; border-color: #242b35; }
    #${PANEL_ID} .ks-alert {
      padding: 9px 12px; border-radius: 8px; border: 1px solid #242b35;
      font-size: 12.5px; line-height: 1.5; background: #171c23; color: #e8ecf2;
    }
    #${PANEL_ID} .ks-alert.good { border-color: rgba(82, 201, 142, 0.45); background: rgba(82, 201, 142, 0.10); }
    #${PANEL_ID} .ks-alert.warn { border-color: rgba(230, 181, 103, 0.45); background: rgba(230, 181, 103, 0.10); }
    #${PANEL_ID} .ks-alert.bad { border-color: rgba(240, 119, 116, 0.45); background: rgba(240, 119, 116, 0.10); }
    #${PANEL_ID} .ks-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    #${PANEL_ID} .ks-card {
      background: #171c23; border: 1px solid #242b35; border-radius: 8px; padding: 9px 11px;
    }
    #${PANEL_ID} .ks-card-title { font-size: 11px; color: #8b97a8; margin-bottom: 4px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    #${PANEL_ID} .ks-card-main { font-size: 13px; font-weight: 600; color: #e8ecf2; word-break: break-all; }
    #${PANEL_ID} .ks-card-sub { font-size: 11.5px; color: #8b97a8; margin-top: 3px; line-height: 1.4; }
    #${PANEL_ID} .ks-badge {
      display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
      background: rgba(125, 177, 255, 0.14); color: #7db1ff; border: 1px solid rgba(125, 177, 255, 0.3);
    }
    #${PANEL_ID} .ks-badge.good { background: rgba(82, 201, 142, 0.14); color: #52c98e; border-color: rgba(82, 201, 142, 0.35); }
    #${PANEL_ID} .ks-badge.warn { background: rgba(230, 181, 103, 0.14); color: #e6b567; border-color: rgba(230, 181, 103, 0.35); }
    #${PANEL_ID} .ks-badge.bad { background: rgba(240, 119, 116, 0.14); color: #f07774; border-color: rgba(240, 119, 116, 0.35); }
    #${PANEL_ID} .ks-tabs { display: flex; flex-wrap: wrap; gap: 4px; background: #0c1015; padding: 4px; border-radius: 8px; border: 1px solid #1a2028; }
    #${PANEL_ID} .ks-tab {
      padding: 4px 9px; border-radius: 6px; border: none; background: transparent;
      color: #8b97a8; font: 500 12px/16px inherit; cursor: pointer;
    }
    #${PANEL_ID} .ks-tab.on { background: #171c23; color: #e8ecf2; box-shadow: inset 0 0 0 1px #242b35; }
    #${PANEL_ID} table { width: 100%; border-collapse: collapse; font-size: 12px; }
    #${PANEL_ID} th {
      text-align: right; padding: 6px 8px; color: #8b97a8; font-weight: 600; font-size: 11.5px;
      border-bottom: 1px solid #242b35; background: #0c1015; position: sticky; top: 0;
    }
    #${PANEL_ID} th:first-child { text-align: left; }
    #${PANEL_ID} td { padding: 5px 8px; border-bottom: 1px solid #1a2028; text-align: right; font-variant-numeric: tabular-nums; }
    #${PANEL_ID} td:first-child { text-align: left; }
    #${PANEL_ID} tr.ks-row-mismatch td { background: rgba(240, 119, 116, 0.08); }
    #${PANEL_ID} .ks-k { color: #e8ecf2; font-weight: 500; }
    #${PANEL_ID} .ks-k small { display: block; color: #8b97a8; font-family: Consolas, monospace; font-size: 10.5px; font-weight: 400; }
    #${PANEL_ID} .ks-pos { color: #52c98e; font-weight: 600; }
    #${PANEL_ID} .ks-neg { color: #e6b567; font-weight: 600; }
    #${PANEL_ID} .ks-bad { color: #f07774; font-weight: 600; }
    #${PANEL_ID} .ks-zero { color: #64748b; }
    #${PANEL_ID} .ks-group-row td {
      background: #131820; color: #7db1ff; font-weight: 700; font-size: 11.5px; padding: 5px 8px; text-align: left;
    }
    #${PANEL_ID} details { background: #0c1015; border: 1px solid #242b35; border-radius: 8px; padding: 8px 10px; }
    #${PANEL_ID} summary { cursor: pointer; color: #7db1ff; font-weight: 600; font-size: 12px; }
    #${PANEL_ID} pre {
      margin: 8px 0 0; padding: 8px; background: #0a0c10; border-radius: 6px; max-height: 280px; overflow: auto;
      font: 11.5px/1.45 Consolas, monospace; color: #cbd5e1; white-space: pre-wrap; word-break: break-word;
    }
  `;
  document.head.appendChild(style);
}

function summarizeGarage(garageState: unknown): { active: boolean; lines: string[] } {
  if (!garageState || typeof garageState !== "object") return { active: false, lines: ["적용된 파츠/강화 없음 (순정)"] };
  const g = garageState as Record<string, any>;
  const lines: string[] = [];
  for (const [slot, label] of [["engine", "엔진"], ["handle", "핸들"], ["wheel", "바퀴"], ["booster", "부스터"]] as const) {
    const p = g[slot];
    if (p) lines.push(`${label}: ${p.itemId ? `Lv.${p.itemId}` : ""}${p.value != null ? ` (값 ${p.value})` : ""}`);
  }
  if (g.exceedType != null) lines.push(`익시드 타입: ${g.exceedType}`);
  if (g.progression) {
    const pr = g.progression;
    if (Array.isArray(pr.skills)) {
      lines.push(
        `迅 강화 스킬 (Lv.${pr.level ?? "?"}): ` +
        pr.skills.map((s: any) => `${SKILL_LABEL[s.id] ?? `#${s.id}`} ${s.points}`).join(" · ")
      );
    } else if (Array.isArray(pr.points)) {
      lines.push(`강화 포인트 (Lv.${pr.level ?? "?"}): [${pr.points.join(", ")}]`);
    }
  }
  if (g.factory?.active && Array.isArray(g.factory.abilities)) {
    lines.push(`파츠 큐브: [${g.factory.abilities.join(", ")}]`);
  }
  return { active: lines.length > 0, lines: lines.length ? lines : ["적용된 파츠/강화 없음 (순정)"] };
}

function summarizePetAbility(ability: unknown): string[] {
  if (!ability || typeof ability !== "object") return [];
  const obj = (ability as any).stats && typeof (ability as any).stats === "object" ? (ability as any).stats : ability;
  const out: string[] = [];
  for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
    if (typeof v === "number" && Math.abs(v) > 1e-6) {
      out.push(`${k}: ${v > 0 ? `+${fmtNum(v)}` : fmtNum(v)}`);
    }
  }
  return out;
}

function renderAiVerifyBody(p: SpecInspectorPayload, garage: { active: boolean; lines: string[] }): string {
  const cmp = buildAiComparison(p);
  const meta = p.aiJsonMeta;
  const hasJsonTuning = Boolean(p.aiJsonTuning && cmp.rows.length > 0);
  const actualPetId = p.flyingPetItem?.itemId ?? null;
  const jsonPetId = meta?.flyingPetItemId ?? p.aiFlyingPetId ?? null;
  const petMatch = (jsonPetId ?? 0) === (actualPetId ?? 0);

  let alertHtml = "";
  if (!p.isAi) {
    alertHtml = `<div class="ks-alert warn">현재 일반 주행(타임어택) 모드입니다. AI 타임어택에서 JSON 파일을 불러오면 JSON 스펙과 실제 AI 주행 스펙을 자동으로 대조합니다.</div>`;
  } else if (!hasJsonTuning) {
    alertHtml = `<div class="ks-alert warn">불러온 AI JSON 파일에 <code>environment.tuning</code> 항목이 없어 세부 물리 수치 대조를 수행할 수 없습니다.</div>`;
  } else if (cmp.mismatchCount === 0) {
    alertHtml = `<div class="ks-alert good">✓ JSON 스펙(<code>environment.tuning</code>)과 실제 AI 주행 스펙(<code>finalSpec</code>)이 모두 일치합니다. (검증 ${cmp.matchCount}개 일치${cmp.missingCount ? `, 클라이언트 미사용 키 ${cmp.missingCount}개` : ""})</div>`;
  } else {
    alertHtml = `<div class="ks-alert bad">⚠ JSON 스펙과 실제 AI 주행 스펙 간 <strong>불일치 ${cmp.mismatchCount}개</strong>가 감지되었습니다. (총 ${cmp.rows.length}개 중 ${cmp.matchCount}개 일치${cmp.missingCount ? `, 누락 ${cmp.missingCount}개` : ""})</div>`;
  }

  const filtered = cmp.rows.filter(r => {
    if (aiVerifyFilter === "mismatch") return r.status === "mismatch";
    if (aiVerifyFilter === "unused") return r.status === "missing";
    if (aiVerifyFilter === "primary") return r.isPrimary;
    return true;
  });

  const compareRowsHtml = filtered.length
    ? filtered.map(r => {
        const badgeCls = r.status === "match" ? "good" : r.status === "mismatch" ? "bad" : "";
        const badgeText = r.status === "match" ? "일치" : r.status === "mismatch" ? "불일치" : "미사용";
        const deltaCls = r.status === "mismatch" ? "ks-bad" : "ks-zero";
        return `<tr class="${r.status === "mismatch" ? "ks-row-mismatch" : ""}">
          <td><div class="ks-k">${esc(r.label)}${r.unit ? ` (${r.unit})` : ""}<small>${esc(r.key)}</small></div></td>
          <td>${fmtNum(r.jsonVal)}</td>
          <td style="font-weight:700;color:#f8fafc">${fmtNum(r.actualVal)}</td>
          <td class="${deltaCls}">${esc(r.deltaText)}</td>
          <td><span class="ks-badge ${badgeCls}">${badgeText}</span></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="5" style="text-align:center;color:#8b97a8;padding:16px">${hasJsonTuning ? "표시할 불일치 항목이 없습니다." : "비교할 AI JSON 튜닝 데이터가 없습니다."}</td></tr>`;

  const verifyTabs: Array<{ id: typeof aiVerifyFilter; label: string }> = [
    { id: "all", label: `전체 비교 (${cmp.rows.length})` },
    { id: "mismatch", label: `불일치 (${cmp.mismatchCount})` },
    { id: "unused", label: `미사용 키 (${cmp.missingCount})` },
    { id: "primary", label: `주요 항목 (${cmp.rows.filter(r => r.isPrimary).length})` },
  ];

  return `
    ${alertHtml}

    <div class="ks-grid">
      <div class="ks-card">
        <div class="ks-card-title"><span>JSON 빌드 vs 실제 적용 빌드</span><span class="ks-badge ${garage.active ? "good" : "warn"}">${garage.active ? "강화 적용" : "순정"}</span></div>
        <div class="ks-card-main">${esc(meta?.build || p.aiBuildCode || "(JSON 빌드 없음)")}</div>
        <div class="ks-card-sub">실제 적용: ${p.aiBuildCode ? `AI JSON 빌드 (${esc(p.aiBuildCode)})` : (garage.active ? "타임어택 차고 데이터 상속" : "순정 카트")}</div>
      </div>
      <div class="ks-card">
        <div class="ks-card-title"><span>JSON 플라잉펫 vs 실제 장착</span><span class="ks-badge ${petMatch ? "good" : "bad"}">${petMatch ? "일치" : "불일치"}</span></div>
        <div class="ks-card-main">JSON: ${jsonPetId ? `#${jsonPetId}` : "없음"} · 실제: ${actualPetId ? `#${actualPetId}` : "없음"}</div>
        <div class="ks-card-sub">경기 규칙(JSON): ${esc([meta?.speedVersion, meta?.mode, meta?.speedTier].filter(Boolean).join(" · ") || "정보 없음")}</div>
      </div>
    </div>

    <div class="ks-tabs">
      ${verifyTabs.map(t => `<button type="button" class="ks-tab${aiVerifyFilter === t.id ? " on" : ""}" data-ks-ai-tab="${t.id}">${t.label}</button>`).join("")}
    </div>

    <div style="border:1px solid #242b35;border-radius:8px;overflow:hidden">
      <table>
        <thead>
          <tr>
            <th>물리 파라미터</th>
            <th>JSON 스펙</th>
            <th>실제 AI 주행</th>
            <th>차이</th>
            <th>판정</th>
          </tr>
        </thead>
        <tbody>${compareRowsHtml}</tbody>
      </table>
    </div>
  `;
}

function renderPanel(): void {
  if (!lastPayload) return;
  const panel = document.getElementById(PANEL_ID);
  if (!panel) return;
  const p = lastPayload;
  const garage = summarizeGarage(p.garageState);
  const petStats = summarizePetAbility(p.flyingPetAbility);
  const aiCmp = buildAiComparison(p);

  const changedCount = SPEC_FIELDS.filter(f => calcDelta(p.baseSpec?.[f.key], p.finalSpec?.[f.key]).changed).length;
  const fields = SPEC_FIELDS.filter(f => {
    if (currentFilter === "all") return true;
    if (currentFilter === "changed") return calcDelta(p.baseSpec?.[f.key], p.finalSpec?.[f.key]).changed;
    return f.group === currentFilter;
  });

  let rowsHtml = "";
  let lastGroup = "";
  for (const f of fields) {
    if (currentFilter === "all" && f.group !== lastGroup) {
      lastGroup = f.group;
      rowsHtml += `<tr class="ks-group-row"><td colspan="5">${GROUP_LABELS[f.group]}</td></tr>`;
    }
    const b = p.baseSpec?.[f.key];
    const t = p.tunedSpec?.[f.key];
    const fin = p.finalSpec?.[f.key];
    const d = calcDelta(b, fin);
    const cls = d.changed ? (d.sign > 0 ? "ks-pos" : "ks-neg") : "ks-zero";
    rowsHtml += `<tr>
      <td><div class="ks-k">${esc(f.label)}${f.unit ? ` (${f.unit})` : ""}<small>${esc(f.key)}</small></div></td>
      <td>${fmtNum(b)}</td>
      <td>${fmtNum(t)}</td>
      <td style="font-weight:700;color:#f8fafc">${fmtNum(fin)}</td>
      <td class="${cls}">${d.text}</td>
    </tr>`;
  }
  if (!rowsHtml) {
    rowsHtml = `<tr><td colspan="5" style="text-align:center;color:#8b97a8;padding:16px">순정 대비 변경된 물리 수치가 없습니다.</td></tr>`;
  }

  const tabs: Array<{ id: typeof currentFilter; label: string }> = [
    { id: "all", label: `전체 (${SPEC_FIELDS.length})` },
    { id: "changed", label: `변경됨 (${changedCount})` },
    { id: "start", label: "출발·부스터" },
    { id: "accel", label: "가속·저항" },
    { id: "drift", label: "드리프트·조향" },
    { id: "exceed", label: "익시드" },
  ];

  const gradeText = p.engineGrade != null ? (ENGINE_GRADE_LABEL[p.engineGrade] ?? `grade ${p.engineGrade}`) : "?";
  const petName = p.flyingPetItem
    ? `#${p.flyingPetItem.itemId ?? "?"} ${p.flyingPetItem.name || p.flyingPetItem.internalId || ""}`
    : "미장착";

  const aiTabBadge = p.isAi && p.aiJsonTuning
    ? (aiCmp.mismatchCount === 0
        ? `<span class="ks-badge good">일치</span>`
        : `<span class="ks-badge bad">불일치 ${aiCmp.mismatchCount}</span>`)
    : "";

  const specBodyHtml = `
    <div class="ks-grid">
      <div class="ks-card">
        <div class="ks-card-title"><span>적용 출처 · 모드</span><span class="ks-badge">${p.isAi ? "AI 리플레이" : "유저 주행"}</span></div>
        <div class="ks-card-main">${p.isAi ? (p.aiBuildCode ? `AI JSON 빌드: ${esc(p.aiBuildCode)}` : (garage.active ? "타임어택 차고 데이터 상속" : "AI 기본(순정)")) : "프로필 차고 데이터"}</div>
        <div class="ks-card-sub">AI 입력 pet: ${p.aiFlyingPetId ?? "없음"} · 변경 파라미터: ${changedCount}개</div>
      </div>
      <div class="ks-card">
        <div class="ks-card-title"><span>파츠 · 강화 · 迅 스킬</span><span class="ks-badge ${garage.active ? "good" : "bad"}">${garage.active ? "적용됨" : "순정(미적용)"}</span></div>
        <div class="ks-card-sub" style="color:#e8ecf2;margin-top:0">${garage.lines.map(esc).join("<br>")}</div>
      </div>
      <div class="ks-card" style="grid-column:1 / -1">
        <div class="ks-card-title"><span>플라잉펫 적용 상태</span><span class="ks-badge ${p.flyingPetItem ? "good" : "warn"}">${p.flyingPetItem ? "장착됨" : "미장착"}</span></div>
        <div class="ks-card-main">${esc(petName)}</div>
        <div class="ks-card-sub">${petStats.length ? esc(petStats.join(" · ")) : (p.flyingPetItem ? "능력치 세부 수치 없음" : "플라잉펫 보정 미적용")}</div>
      </div>
    </div>

    <div class="ks-tabs">
      ${tabs.map(t => `<button type="button" class="ks-tab${currentFilter === t.id ? " on" : ""}" data-ks-tab="${t.id}">${t.label}</button>`).join("")}
    </div>

    <div style="border:1px solid #242b35;border-radius:8px;overflow:hidden">
      <table>
        <thead>
          <tr>
            <th>물리 파라미터</th>
            <th>순정</th>
            <th>파츠후</th>
            <th>최종</th>
            <th>Δ (순정→최종)</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
  `;

  panel.innerHTML = `
    <div class="ks-head">
      <div>
        <h3>차량 물리 스펙 진단 (Web Client)</h3>
        <p>${esc(p.trackId)} · #${p.kartId} ${esc(p.kartName || "")} (${esc(gradeText)}) · speed=${p.speed} · version=${esc(p.version || "?")}</p>
      </div>
      <div class="ks-actions">
        <button type="button" class="ks-btn" id="ks-spec-copy">JSON 복사</button>
        <button type="button" class="ks-btn" id="ks-spec-hide-ui" title="버튼과 패널을 모두 숨깁니다 (다시 표시: Shift+F6 또는 Alt+F6)">UI 숨김 (Shift+F6)</button>
        <button type="button" class="ks-btn" id="ks-spec-close">×</button>
      </div>
    </div>
    <div class="ks-body">
      <div class="ks-viewbar" role="tablist">
        <button type="button" class="ks-viewtab${currentView === "spec" ? " on" : ""}" data-ks-view="spec">물리 스펙 (순정→최종)</button>
        <button type="button" class="ks-viewtab${currentView === "ai-verify" ? " on" : ""}" data-ks-view="ai-verify">AI JSON vs 실제 주행 검증 ${aiTabBadge}</button>
      </div>

      ${currentView === "ai-verify" ? renderAiVerifyBody(p, garage) : specBodyHtml}

      <details id="ks-spec-raw-details">
        <summary>원본 garageState / flyingPetAbility / AI JSON 보기</summary>
        <pre id="ks-spec-raw-pre"></pre>
      </details>
    </div>
  `;

  panel.querySelectorAll<HTMLButtonElement>("[data-ks-view]").forEach(btn => {
    btn.onclick = () => {
      currentView = (btn.dataset.ksView as typeof currentView) || "spec";
      renderPanel();
    };
  });

  panel.querySelectorAll<HTMLButtonElement>("[data-ks-tab]").forEach(btn => {
    btn.onclick = () => {
      currentFilter = (btn.dataset.ksTab as typeof currentFilter) || "all";
      renderPanel();
    };
  });

  panel.querySelectorAll<HTMLButtonElement>("[data-ks-ai-tab]").forEach(btn => {
    btn.onclick = () => {
      aiVerifyFilter = (btn.dataset.ksAiTab as typeof aiVerifyFilter) || "all";
      renderPanel();
    };
  });

  const rawDetails = panel.querySelector<HTMLDetailsElement>("#ks-spec-raw-details");
  const rawPre = panel.querySelector<HTMLPreElement>("#ks-spec-raw-pre");
  if (rawDetails && rawPre) {
    rawDetails.addEventListener("toggle", () => {
      if (rawDetails.open && !rawPre.textContent) {
        rawPre.textContent = safePrettyJson({
          garageState: p.garageState,
          flyingPetItem: cleanPetItem(p.flyingPetItem),
          flyingPetAbility: p.flyingPetAbility,
          aiJsonMeta: p.aiJsonMeta ?? null,
          aiJsonTuning: p.aiJsonTuning ?? null,
        });
      }
    });
  }

  const closeBtn = panel.querySelector<HTMLButtonElement>("#ks-spec-close");
  if (closeBtn) closeBtn.onclick = () => panel.classList.remove("open");

  const hideUiBtn = panel.querySelector<HTMLButtonElement>("#ks-spec-hide-ui");
  if (hideUiBtn) hideUiBtn.onclick = () => setSpecInspectorUiVisible(false);

  const copyBtn = panel.querySelector<HTMLButtonElement>("#ks-spec-copy");
  if (copyBtn) {
    copyBtn.onclick = () => {
      const dump = {
        source: "web-client",
        trackId: p.trackId,
        kartId: p.kartId,
        kartName: p.kartName,
        engineGrade: p.engineGrade,
        speed: p.speed,
        version: p.version,
        isAi: p.isAi,
        aiBuildCode: p.aiBuildCode,
        aiFlyingPetId: p.aiFlyingPetId,
        aiJsonMeta: p.aiJsonMeta ?? null,
        aiVerifySummary: p.aiJsonTuning ? {
          matchCount: aiCmp.matchCount,
          mismatchCount: aiCmp.mismatchCount,
          missingCount: aiCmp.missingCount,
          mismatches: aiCmp.rows.filter(r => r.status === "mismatch"),
        } : null,
        garageState: p.garageState,
        flyingPetItem: cleanPetItem(p.flyingPetItem),
        flyingPetAbility: p.flyingPetAbility,
        baseSpec: Object.fromEntries(SPEC_FIELDS.map(f => [f.key, p.baseSpec?.[f.key]])),
        tunedSpec: Object.fromEntries(SPEC_FIELDS.map(f => [f.key, p.tunedSpec?.[f.key]])),
        finalSpec: Object.fromEntries(SPEC_FIELDS.map(f => [f.key, p.finalSpec?.[f.key]])),
      };
      navigator.clipboard?.writeText(safePrettyJson(dump, 30000));
      copyBtn.textContent = "복사됨";
      setTimeout(() => { copyBtn.textContent = "JSON 복사"; }, 1200);
    };
  }
}

export function updateSpecInspector(payload: SpecInspectorPayload): void {
  lastPayload = payload;
  if (payload.isAi && payload.aiJsonTuning) {
    const cmp = buildAiComparison(payload);
    if (cmp.mismatchCount > 0) aiVerifyFilter = "mismatch";
    else aiVerifyFilter = "all";
  } else {
    currentView = "spec";
  }
  if (typeof document === "undefined" || !document.body) return;
  ensureStyles();

  let btn = document.getElementById(BTN_ID) as HTMLButtonElement | null;
  let panel = document.getElementById(PANEL_ID) as HTMLDivElement | null;

  if (!btn) {
    btn = document.createElement("button");
    btn.id = BTN_ID;
    btn.type = "button";
    btn.onclick = () => {
      const el = document.getElementById(PANEL_ID);
      if (el) el.classList.toggle("open");
    };
    document.body.appendChild(btn);
  }

  if (!panel) {
    panel = document.createElement("div");
    panel.id = PANEL_ID;
    document.body.appendChild(panel);
  }

  const changedCount = SPEC_FIELDS.filter(f => calcDelta(payload.baseSpec?.[f.key], payload.finalSpec?.[f.key]).changed).length;
  const aiCmp = buildAiComparison(payload);
  const hasMismatch = payload.isAi && payload.aiJsonTuning && aiCmp.mismatchCount > 0;
  const dotCls = hasMismatch ? " bad" : changedCount === 0 ? " warn" : "";
  const extraLabel = hasMismatch ? ` · 불일치 ${aiCmp.mismatchCount}` : "";
  btn.innerHTML = `<span class="ks-dot${dotCls}"></span>차량 스펙 진단 (F6)${extraLabel}`;
  btn.hidden = readUiHidden();
  if (btn.hidden) panel.classList.remove("open");

  if (!keyBound) {
    keyBound = true;
    window.addEventListener("keydown", e => {
      if (e.key !== "F6") return;
      e.preventDefault();
      if (e.shiftKey || e.altKey) {
        const currentBtn = document.getElementById(BTN_ID);
        const nextVisible = currentBtn ? currentBtn.hidden : true;
        setSpecInspectorUiVisible(nextVisible);
        return;
      }
      const el = document.getElementById(PANEL_ID);
      if (el) el.classList.toggle("open");
    });
  }

  renderPanel();
}

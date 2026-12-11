// The AI page's glue between the game and the trained driver. vite.ai.config.ts adds calls to the game's
// time-attack code:
//   aiBeforePlacement(host)    where a race puts the kart on the start grid (src/timeattack/start-grid.ts),
//   aiBeforeInput(stage, now)  once per frame, right before the game reads that frame's keys (driving-loop.ts),
//   aiKeepsRecord(host)        where a finished race becomes the player's record (action-dispatch.ts),
//   aiReadyShown(controller)   after the ready screen has been rebuilt (ready-flow.ts).
// For a time-attack race on a map that has a driver file, this module
//   - starts the kart in the middle of the grid, where training starts it (the game moves the player one slot
//     aside when a ghost is shown),
//   - holds the page clock to steps of exactly 16 ms and lands one step exactly on the start instant,
//   - looks at the kart every `repeat` physics ticks and presses keys the way the touch buttons do,
//   - lets go when the race is over (or F8 is pressed), and says what it is doing in a corner of the page,
//   - keeps the race out of the player's records and ghosts: the AI drove it.
// The game's rules and physics code are not changed, and the kart is the game's own. Two things the game takes from
// the kart model, its collision box and the lengths of its transform clips, the training environment has as numbers
// (webclone/bench/kartenv.ts); the driver file carries them ("rules") and takeover requires matching values.
import { clock } from "./live-clock";
import { startWithAppearance } from "./live-appearance";
import { Policy, type PolicyFile } from "./live-policy";
import { Observer, buildLiveTrack } from "./live-observe";
import { Driver, type DriverKeys } from "./live-driver";
import { DrivingAction } from "./src/input/driving-input";
import { START_OBSTACLE_PHASE_MS } from "./src/timeattack/lifecycle";
import { parseTrajectory, TrajectoryDriver, trajectoryDifference, edgesBetween, standardConfiguration, EDGE_KEY, type ReplayEdge, type Trajectory } from "./live-trajectory";

/** What the game takes from the kart model and the training environment has as numbers. */
interface Rules {
  shape: { rawHalfWidth: number; rawHalfLength: number; scaleX: number; scaleY: number; rawHeight: number };
  /** How long each clip of the transform animation lasts (ms), by animation state. */
  clipMs: Record<string, number>;
  visual?: { autoChargeLowSpeed: number; transformTime: number; isTransformAutoCharge: boolean };
}
interface DriverFile extends PolicyFile {
  driverVersion?: number;
  finishDriftGuard?: boolean;
  kart?: number;
  kartName?: string;
  /** The kart's numbers in the race the driver was timed in (live-ref.ts). */
  tuning?: Record<string, number | boolean>;
  /** The training environment's collision box and transform clip lengths in that race. */
  rules?: Rules;
  profileDigest?: string;
  /** The race settings the model was trained with. Missing values are the original solo CN-server standard race. */
  mode?: string;
  speedVersion?: string;
  speedTier?: string;
  speed?: number;
  booster?: number;
  /** The kart's garage build (튜닝) the model was trained with, as a kart-build.ts code; absent for the stock kart. */
  build?: string;
  buildLabel?: string;
}

// the order RlEnv's KartEnv presses keys in (webclone/bench/kartenv.ts KEY_ORDER)
const KEYS: [keyof DriverKeys, number][] = [
  ["up", DrivingAction.Forward], ["down", DrivingAction.Reverse],
  ["left", DrivingAction.SteerLeft], ["right", DrivingAction.SteerRight],
  ["drift", DrivingAction.Drift], ["boost", DrivingAction.UseItemOrBooster],
  ["exceed", DrivingAction.GaugeState],
];
const DRIVING = new Set(KEYS.map(([, action]) => action));
const COUNTDOWN = 1, RACING = 2;
const DEFAULT_REPEAT = 2;
const repeatOf = (file?: { repeat?: number }) => file?.repeat ?? DEFAULT_REPEAT;

interface Race {
  host: any; lifecycle: any; startAtMs: number; file: DriverFile | Trajectory; driver: Driver | TrajectoryDriver;
  replay?: Trajectory;
  environment: { tuning: Record<string, number | boolean>; rules: Rules };
  firstDifference?: string;
  v: any;
  /** 더블 부스터: whether the kart armed its dual booster by itself in this race (the export says so), and how to put the player's setting back. */
  dualBoostAuto: boolean; restoreDualBoost?: () => void;
  /** The page time of the last frame the driver acted in. */
  nowMs?: number;
  held: Record<string, boolean>;
  /** beforeTick() was called for a physics tick whose result has not been looked at yet. */
  pending: boolean;
  /** The kart after every physics tick (live-ref.ts writes the same columns), and before the first one. */
  trace: number[][]; start: number[];
  tickKeys: Record<string, boolean>[];
  /** The key events really dispatched before every physics tick, in order (키 입력 표준: ticks[].edges). */
  tickEdges: ReplayEdge[][]; pendingEdges: ReplayEdge[];
  /** Every change of the actual held-key set, with the physics tick it first applied to. */
  keyChanges: { tick: number; timeMs: number; keys: Record<string, boolean> }[];
  /** Individual key presses/releases across all keyChanges. */
  keyFlips: number;
  keySignature?: string;
  metadata: { trackId: string; trackName: string; kart: { itemId: number; name: string }; flyingPet: { equipped: boolean; itemId: number | null };
    laps: number; tickMs: number; repeat: number; mode?: string; speedVersion?: string; speedTier?: string; speed?: number; booster?: number };
  state: "countdown" | "driving" | "finished";
  /** Game frames without a call from the race (it was left, or is paused). */
  idle: number;
  notes: string[];
  warmupStarted?: boolean;
}

const drivers = new Map<string, DriverFile>();
// A driver chosen from the roster is pinned for its track/kart. Automatic
// takeover may fall back to another rhythm, but never silently replace a row
// the player explicitly pressed "입장 후 관전" on.
let pinnedDriver: DriverFile | undefined;
// One driver per map/kart/race/rhythm; every default keeps the old key so a page with only original drivers
// behaves exactly as before.
const SPEED_TAGS: [string, string, string][] = [
  ["国服", "无限", "cn-inf"], ["国服", "真无限", "cn-inf2"], ["国服", "S0", "cn-s0"],
  ["国服", "S1", "cn-s1"], ["国服", "S2", "cn-s2"], ["国服", "S3", "cn-s3"],
  ["国服复古", "新手", "cnretro-newbie"], ["国服复古", "初级", "cnretro-junior"],
  ["国服复古", "L3", "cnretro-l3"], ["国服复古", "L2", "cnretro-l2"],
  ["国服复古", "L1", "cnretro-l1"], ["国服复古", "Pro", "cnretro-pro"],
  ["韩服复古", "新手", "krretro-newbie"], ["韩服复古", "初级", "krretro-junior"],
  ["韩服复古", "L3", "krretro-l3"], ["韩服复古", "L2", "krretro-l2"],
  ["韩服复古", "L1", "krretro-l1"], ["韩服复古", "Pro", "krretro-pro"],
];
const raceOf = (file?: DriverFile) => ({
  mode: file?.mode ?? "个人", speedVersion: file?.speedVersion ?? "国服", speedTier: file?.speedTier ?? "标准",
});
const raceSuffix = (file?: DriverFile) => {
  const race = raceOf(file), parts: string[] = [];
  if (race.mode === "组队") parts.push("team");
  const tag = SPEED_TAGS.find(([version, tier]) => version === race.speedVersion && tier === race.speedTier)?.[2];
  if (tag) parts.push(tag);
  // A built kart is another kart: its drivers never share a key with the stock kart's.
  if (file?.build) parts.push(`kb${file.build}`);
  return parts.length ? "-" + parts.join("-") : "";
};
const driverKey = (track: string, kart: number, repeat?: number, file?: DriverFile) => {
  const base = kart ? `${track.toLowerCase()}-k${kart}` : track.toLowerCase();
  const rhythm = repeat ?? DEFAULT_REPEAT;
  return base + raceSuffix(file) + (rhythm !== DEFAULT_REPEAT ? `-rpt${rhythm}` : "");
};
const driverHz = (repeat?: number) => `${1000 / (16 * (repeat ?? DEFAULT_REPEAT))}`;
const RACE_DISPLAY_LABELS: Record<string, string> = {
  "个人": "개인전", "组队": "팀전",
  "国服": "중국 서버", "国服复古": "중국 서버 클래식", "韩服复古": "한국 서버 클래식",
  "标准": "표준", "无限": "무한", "真无限": "진무한", "新手": "루키", "初级": "초보",
  "竞速": "스피드전", "道具": "아이템전",
};
const raceText = (value: string) => RACE_DISPLAY_LABELS[value] ?? value;
const driverRace = (file: DriverFile) => {
  const race = raceOf(file);
  return `${raceText(race.mode)} · ${raceText(race.speedTier)}` + (race.speedVersion === "国服" ? "" : ` · ${raceText(race.speedVersion)}`)
    + (file.build ? ` · 튜닝 ${file.buildLabel ?? file.build}` : "");
};
const selectedKart = (host: any): number => host.session.selection?.vehicleItemId ?? 0;
const kartName = (file: DriverFile | Trajectory) => file.kartName ?? "연습용 카트 V1";
let loading = "AI 드라이버 불러오는 중…";
type DriveMode = "manual" | "ai" | "replay";
/**
 * Whether the page was opened for AI driving: the training panel's "AI 주행" link adds ?ai to the address.
 * Only then are the 주행 모드 panel and the AI driver list on the page, and only then may a driver or a recording
 * take the wheel. Opened plainly, the page is the game: nothing is drawn over it and the player drives.
 */
const AI_PAGE = typeof location !== "undefined" && /(?:^\?|&)ai(?:=|&|$)/.test(location.search ?? "");
let driveMode: DriveMode = AI_PAGE ? "ai" : "manual";
let lastAutoMode: DriveMode = "ai";
let enabled = AI_PAGE;
let updateControls = () => {};
let readyController: any;
let launching: DriverFile | Trajectory | undefined;
let launchMessage = "";
let imported: Trajectory | undefined;
let race: Race | undefined;
/** What the last race came to (kept for the page corner and the self-test). */
let last: any;
let exportBusy = false, exportMessage = "";
let seenLifecycle: unknown, seenStartAtMs = 0;
/** The race the driver took last (it may have been left since). */
let touched: { lifecycle: unknown; startAtMs: number } | undefined;

const seconds = (ms: number) => `${(ms / 1000).toFixed(3)}초`;
const raceTime = (value: number) => {
  const ticks = Math.round(Math.max(0, value) * 100);
  return `${Math.floor(ticks / 6000)}:${String(Math.floor(ticks / 100) % 60).padStart(2, "0")}:${String(ticks % 100).padStart(2, "0")}`;
};

// ---- the AI's actual held keys (the driver uses actions, so labels use the game's default bindings) ----
let keysVisible = (() => {
  try { return localStorage.getItem("kart.live.showKeys") !== "0"; }
  catch { return true; }
})();
let keyBox: HTMLDivElement | undefined;
let keyStyle = "current";
const keyLights = new Map<keyof DriverKeys, HTMLSpanElement>();
function setKeyStyle(value: unknown): void {
  if (value !== "current" && value !== "compact" && value !== "minimal") return;
  keyStyle = value;
  if (keyBox) keyBox.dataset.style = keyStyle;
}
async function refreshKeyStyle(): Promise<void> {
  try {
    const response = await fetch("/ai/appearance", { cache: "no-store" });
    if (!response.ok) return;
    const data = await response.json();
    setKeyStyle(data?.settings?.keyStyle);
  } catch { /* Keep the current style when preferences cannot be read. */ }
}
function showKeys(keys?: Partial<DriverKeys>): void {
  if (typeof document === "undefined" || !AI_PAGE) return;
  if (!keysVisible) keys = undefined;
  if (!keyBox && !keys) return;
  if (!keyBox) {
    const style = document.createElement("style");
    style.textContent = `
      .ks-ai-keys{--key-size:clamp(28px,4.5vw,42px);position:fixed;right:max(12px,env(safe-area-inset-right));
        bottom:max(12px,env(safe-area-inset-bottom));z-index:2147483000;padding:9px;
        color:#fff;background:rgba(0,0,0,.38);font:12px/1.2 'Microsoft YaHei',sans-serif;
        pointer-events:none;user-select:none}
      .ks-ai-keys[hidden]{display:none}
      .ks-ai-keys-layout{display:flex;align-items:flex-end;gap:clamp(20px,4vw,52px);margin-top:6px}
      .ks-ai-keys-group{display:grid;grid-template-columns:repeat(2,var(--key-size));
        grid-template-rows:repeat(2,var(--key-size));gap:5px}
      .ks-ai-keys-arrows{grid-template-columns:repeat(3,var(--key-size))}
      .ks-ai-key{box-sizing:border-box;display:flex;align-items:center;justify-content:center;
        border:1px solid rgba(255,255,255,.65);background:rgba(35,40,48,.72);font-weight:bold}
      .ks-ai-key.is-held{color:#25200c;background:#ffda63;border-color:#fff3b5;box-shadow:0 0 8px #ffd75a80}
      .ks-ai-keys[data-style="compact"]{padding:5px;background:rgba(0,0,0,.48)}
      .ks-ai-keys[data-style="compact"] .ks-ai-keys-title{display:none}
      .ks-ai-keys[data-style="compact"] .ks-ai-keys-layout{gap:8px;margin-top:0}
      .ks-ai-keys[data-style="compact"] .ks-ai-keys-group{display:flex;gap:3px}
      .ks-ai-keys[data-style="compact"] .ks-ai-key{width:auto;min-width:26px;height:26px;padding:0 6px}
      .ks-ai-keys[data-style="minimal"]{padding:0;background:transparent}
      .ks-ai-keys[data-style="minimal"] .ks-ai-keys-title{display:none}
      .ks-ai-keys[data-style="minimal"] .ks-ai-keys-layout{gap:4px;margin-top:0}
      .ks-ai-keys[data-style="minimal"] .ks-ai-keys-group{display:flex;gap:2px}
      .ks-ai-keys[data-style="minimal"] .ks-ai-key{width:auto;min-width:22px;height:20px;padding:0 4px;
        border:0;border-radius:5px;background:rgba(10,15,24,.5);font-size:10px;opacity:.55}
      .ks-ai-keys[data-style="minimal"] .ks-ai-key.is-held{opacity:1;background:#ffda63;box-shadow:0 0 6px #ffd75a80}
    `;
    document.head.appendChild(style);
    keyBox = document.createElement("div");
    keyBox.className = "ks-ai-keys";
    keyBox.dataset.style = keyStyle;
    keyBox.setAttribute("role", "group");
    keyBox.setAttribute("aria-label", "AI 실시간 키 입력");
    const title = document.createElement("div");
    title.className = "ks-ai-keys-title";
    title.textContent = "AI 키 입력";
    const layoutBox = document.createElement("div");
    layoutBox.className = "ks-ai-keys-layout";
    const modifiers = document.createElement("div"), arrows = document.createElement("div");
    modifiers.className = "ks-ai-keys-group";
    arrows.className = "ks-ai-keys-group ks-ai-keys-arrows";
    const layout: [keyof DriverKeys, string, string, number, number][] = [
      ["drift", "Shift", "드리프트", 1, 1], ["boost", "Ctrl", "부스터", 1, 2],
      ["exceed", "Space", "익시드", 2, 2], ["up", "↑", "전진", 2, 1],
      ["left", "←", "좌회전", 1, 2], ["down", "↓", "브레이크 / 후진", 2, 2], ["right", "→", "우회전", 3, 2],
    ];
    for (const [name, label, action, column, row] of layout) {
      const light = document.createElement("span");
      light.className = "ks-ai-key";
      light.dataset.key = name;
      light.textContent = label;
      light.setAttribute("aria-label", `${label} ${action}`);
      light.style.gridColumn = String(column);
      light.style.gridRow = String(row);
      keyLights.set(name, light);
      (name === "drift" || name === "boost" || name === "exceed" ? modifiers : arrows).appendChild(light);
    }
    layoutBox.append(modifiers, arrows);
    keyBox.append(title, layoutBox);
    document.body.appendChild(keyBox);
  }
  keyBox.hidden = !keys;
  for (const [name, light] of keyLights) light.classList.toggle("is-held", !!keys?.[name]);
}

// ---- the corner of the page ----
let box: HTMLDivElement | undefined;
let shown = "";
function sortedDrivers(): DriverFile[] {
  return [...drivers.values()].sort((a, b) => a.track.toLowerCase().localeCompare(b.track.toLowerCase())
    || repeatOf(a) - repeatOf(b) || a.seconds - b.seconds || (a.kart ?? 0) - (b.kart ?? 0));
}
function show(text: string, files?: DriverFile[]): void {
  if (typeof document === "undefined") return;
  if (text === shown) return;
  shown = text;
  if (!AI_PAGE) return;  // the game as it is: no AI driver list over it
  if (!box) {
    const style = document.createElement("style");
    style.textContent = `
      .ks-ai-driver-hint{position:fixed;left:12px;bottom:12px;z-index:2147483000;box-sizing:border-box;
        width:600px;max-width:calc(100vw - 24px);padding:12px 14px;font:12px/1.5 'Microsoft YaHei',sans-serif;
        color:#e8eef5;background:rgba(16,24,35,.95);border:1px solid #405169;border-radius:12px;box-shadow:0 6px 24px #0005;
        white-space:pre-wrap;overflow-wrap:anywhere}
      .ks-ai-list-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px;font-size:13px}
      .ks-ai-list-count,.ks-ai-list-foot{color:#b1c0d2;font-size:12px}
      .ks-ai-list-scroll{max-height:min(32vh,300px);overflow:auto;overscroll-behavior:contain;scrollbar-width:thin}
      .ks-ai-list{width:100%;border-collapse:collapse;table-layout:fixed;white-space:normal}
      .ks-ai-list th{position:sticky;top:0;background:#182332;color:#b1c0d2;font-weight:normal;text-align:left}
      .ks-ai-list th,.ks-ai-list td{padding:6px 8px;border-bottom:1px solid #ffffff0d;vertical-align:top}
      .ks-ai-list th:first-child{width:24%}.ks-ai-list th:nth-child(3){width:116px}
      .ks-ai-list th:nth-child(4){width:72px}.ks-ai-list th:nth-child(5){width:78px}
      .ks-ai-list th:last-child{width:98px}
      .ks-ai-list th:last-child,.ks-ai-list td:last-child{text-align:right}
      .ks-ai-list td:nth-child(3){color:#9fd0ff;white-space:nowrap}
      .ks-ai-list td:nth-child(4){color:#9fd0ff;white-space:nowrap}
      .ks-ai-list td:nth-child(5){color:#ffd77a;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
      .ks-ai-watch{font:inherit;white-space:nowrap;cursor:pointer;padding:4px 7px;border-radius:6px;
        border:1px solid #70b3ff;color:#e8f3ff;background:#315d8d}
      .ks-ai-watch:focus-visible{outline:2px solid #a6d1ff;outline-offset:2px}
      .ks-ai-watch:disabled{opacity:.5;cursor:wait}
      .ks-ai-launch-status{margin-top:8px;color:#ffd77a;white-space:normal}
      .ks-ai-list .ks-ai-map-start td{border-top:1px solid #405169}
      .ks-ai-list-foot{margin-top:8px;white-space:normal}
      .ks-ai-race-screen :is(.ks-language-picker,.ks-ai-driver-hint){display:none}
      @media(max-width:600px){.ks-ai-driver-hint{left:8px;bottom:8px;max-width:calc(100vw - 16px);padding:10px}
        .ks-ai-list th,.ks-ai-list td{padding:5px 4px}.ks-ai-list th:nth-child(3){width:92px}
        .ks-ai-list th:nth-child(4){width:62px}.ks-ai-list th:nth-child(5){width:68px}
        .ks-ai-list th:last-child{width:86px}.ks-ai-watch{padding:4px}}
    `;
    document.head.appendChild(style);
    box = document.createElement("div");
    box.className = "ks-ai-driver-hint";
    document.body.appendChild(box);
  }
  if (files) {
    const node = (tag: string, text = "", className = "") => {
      const element = document.createElement(tag); element.textContent = text; element.className = className; return element;
    };
    const header = node("div", "", "ks-ai-list-head");
    header.append(node("b", "사용 가능한 AI 드라이버"), node("span", `트랙 ${new Set(files.map(file => file.track.toLowerCase())).size}개 · 모델 ${files.length}개`, "ks-ai-list-count"));
    const scroll = node("div", "", "ks-ai-list-scroll");
    scroll.tabIndex = 0; scroll.setAttribute("aria-label", "AI 드라이버 목록(트랙별 그룹, 같은 트랙은 기록 오름차순)");
    const table = node("table", "", "ks-ai-list"), head = node("thead"), labels = node("tr"), body = node("tbody");
    for (const label of ["트랙", "카트", "경기", "주기", "기록 ↑", "관전"]) { const th = node("th", label); th.setAttribute("scope", "col"); labels.append(th); }
    head.append(labels);
    let previous = "";
    for (const file of files) {
      const track = file.track.toLowerCase(), row = node("tr", "", previous && previous !== track ? "ks-ai-map-start" : "");
      const rhythm = `${driverHz(file.repeat)} Hz${repeatOf(file) === DEFAULT_REPEAT ? " · 기본" : ""}`;
      row.append(node("td", file.name), node("td", kartName(file)), node("td", driverRace(file)),
        node("td", rhythm), node("td", raceTime(file.seconds)));
      const action = node("td"), button = node("button", launching === file ? "준비 중…" : "입장 후 관전", "ks-ai-watch") as HTMLButtonElement;
      button.type = "button"; button.disabled = Boolean(launching) || !readyController;
      button.dataset.aiWatch = driverKey(file.track, file.kart ?? 0, file.repeat, file);
      button.setAttribute("aria-label", `입장 후 관전 ${file.name} · ${kartName(file)}`);
      button.addEventListener("click", () => { void watchDriver(file); });
      action.append(button); row.append(action);
      body.append(row); previous = track;
    }
    table.append(head, body); scroll.append(table);
    const footer = node("div", `${last ? `이전 경기: ${last.track} ${last.state}\n` : ""}${readyController ? "입장 후 관전을 클릭하면 트랙과 카트를 자동 선택하고 출발합니다" : "로그인 후 로비에 입장하면 원클릭으로 관전할 수 있습니다"} · F8 수동 전환`, "ks-ai-list-foot");
    const status = node("div", launchMessage, "ks-ai-launch-status"); status.hidden = !launchMessage;
    status.setAttribute("role", "status"); status.setAttribute("aria-live", "polite");
    box.replaceChildren(header, scroll, status, footer);
    return;
  }
  box.textContent = text;
}
function showIdle(): void {
  show(idleText(), enabled && driveMode === "ai" && !loading ? sortedDrivers() : undefined);
}
function idleText(): string {
  if (!enabled) return "직접 주행: 플레이어가 직접 카트를 조종하며 개인 기록이 정상 저장됩니다. F8 키로 AI / 수동 전환.";
  if (driveMode === "replay" && !imported) return "키 입력 리플레이: 먼저 JSON 파일을 선택한 뒤 ‘원클릭 리플레이 시작’을 클릭하세요.";
  if (driveMode === "replay" && imported) return `키 입력 리플레이: ${imported.name} · ${kartName(imported)} · #${imported.kart}\n` +
    `${imported.ticks.length}틱 · ${imported.laps}랩 · 플라잉 펫 ${imported.flyingPet.equipped ? imported.flyingPet.itemId : "없음"}` +
    ` · ${imported.problems.length ? "구버전 키 입력(키 유지 상태 기준 재생)" : "표준 키 입력"}${imported.warnings.length ? `\n주의: ${imported.warnings.join("; ")}` : ""}\n` +
    `${launchMessage || "‘원클릭 리플레이 시작’을 클릭하면 기록된 트랙, 카트, 플라잉 펫을 자동 선택하고 출발합니다."}\n${last ? `이전 경기: ${last.state}\n` : ""}F8 키로 제어 해제.`;
  if (loading) return `AI 드라이버: ${loading}`;
  const list = sortedDrivers().map(file => `${file.name} · ${kartName(file)} · ${driverRace(file)} · ${driverHz(repeatOf(file))} Hz · ${raceTime(file.seconds)}`).join("\n");
  const before = last ? `이전 경기: ${last.track} ${last.state}\n` : "";
  return `${before}사용 가능한 AI 드라이버(트랙별 그룹, 같은 트랙은 기록 오름차순)\n${list}\n${launchMessage}\nF8 키로 AI 해제 및 직접 주행`;
}

/** Download the record the live server saved for the race that just finished. */
async function downloadLast(): Promise<void> {
  if (!last || exportBusy) return;
  exportBusy = true; exportMessage = "이전 경기 키 입력 파일 준비 중…"; updateControls();
  try {
    let response: Response | undefined;
    for (let attempt = 0; attempt < 8; attempt++) {
      response = await fetch("/ai/race-export", { cache: "no-store" });
      if (response.ok) break;
      if (attempt < 7) await new Promise(resolve => setTimeout(resolve, 250));
    }
    if (!response?.ok) throw new Error(`서버에 이 경기의 키 입력 파일이 아직 저장되지 않았습니다(HTTP ${response?.status ?? "?"})`);
    const blob = await response.blob();
    const name = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || "kart-ai-trajectory.json";
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url; link.download = name;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    exportMessage = `다운로드 시작: ${name}`;
  } catch (error) {
    exportMessage = `내보내기 실패: ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    exportBusy = false; updateControls();
  }
}

/** Launch through the game's Ready flow, with the exact catalog identity, not simulated clicks. */
async function watchDriver(file: DriverFile | Trajectory): Promise<void> {
  const replay = (file as any).mode === "replay" ? file as Trajectory : undefined;
  const model = replay ? undefined : file as DriverFile;
  if (launching || driveMode !== (replay ? "replay" : "ai") || !enabled || (replay && replay !== imported)) return;
  const previousDriver = pinnedDriver;
  const controller = readyController, host = controller?.host;
  const unavailable = () => !controller || controller.disposed || controller !== readyController || race ||
    host.shell.started || host.shell.current !== "Ready" || host.shell.isReadyStageOpening ||
    host.shell.modal || controller.readyModalBusy() || controller.multiplayer || controller.activeGarage || controller.activeHouse;
  if (unavailable()) {
    launchMessage = "먼저 로비 또는 타임어택 준비 화면으로 돌아가 다른 창을 닫은 뒤 시작해 주세요."; updateControls(); showIdle(); return;
  }
  launching = file; launchMessage = `준비 중: ${file.name} · ${kartName(file)}…`;
  updateControls(); showIdle();
  const previous = host.getSelection(), previousOptions = host.getReadyOptions();
  const previousProfile = replay ? host.getProfile() : undefined;
  const previousGroup = controller.activeRandomGroup;
  let changed = false;
  try {
    const library = host.getLibrary();
    const [tracks, garage] = await Promise.all([library.timeAttackTrackCatalog(), library.timeAttackGarageCatalog()]);
    if (unavailable()) throw new Error("게임 화면이 변경되었습니다. 로비 또는 타임어택 준비 화면으로 돌아가 다시 시도해 주세요.");
    const track = tracks.find((entry: any) => String(entry.id).toLowerCase() === file.track.toLowerCase());
    const kart = garage.karts.find((entry: any) => entry.itemId === (file.kart ?? 0) &&
      (file.kart ? true : entry.systemKey === "practiceKart"));
    if (!track) throw new Error(`트랙을 찾을 수 없습니다: ${file.name}`);
    if (!kart) throw new Error(`카트를 찾을 수 없습니다: ${kartName(file)}`);
    if (!previous?.characterPath || !previous.characterItemId) throw new Error("캐릭터가 아직 준비되지 않았습니다. 로그인 후 다시 시도해 주세요.");
    if (replay?.flyingPet.equipped && !garage.equipment.some((entry: any) =>
      entry.category === 52 && entry.itemId === replay.flyingPet.itemId))
      throw new Error(`기록에 있는 플라잉 펫을 찾을 수 없습니다: ${replay.flyingPet.itemId}`);
    const selection = { ...previous, mapPath: track.path, trackId: track.id,
      vehiclePath: kart.path, vehicleItemId: kart.itemId, vehicleSystemKey: kart.systemKey,
      story: undefined, ranked: undefined };
    const race = raceOf(model), speed = model?.speed ?? 7;
    // The Ready screen's `speed` is the legacy S7/S4 choice; the tier itself belongs in
    // `settingSpeed`. Writing a newer tier code into `speed` makes the old UI look for a
    // speed icon that does not exist and fail-close the whole Ready stage.
    const options = { ...previousOptions, speed: speed === 4 || speed === 6 ? 4 : 7, settingSpeed: speed,
      version: race.speedVersion, booster: model?.booster ?? (race.mode === "组队" ? 1 : 0), showGhost: false };
    controller.activeRandomGroup = undefined;
    controller.randomTrackSession.selectGroup(undefined);
    changed = true;
    if (replay) {
      const itemIds = { ...previousProfile.equipment.itemIds };
      if (replay.flyingPet.equipped) itemIds[52] = replay.flyingPet.itemId;
      else delete itemIds[52];
      host.setProfile({ ...previousProfile, equipment: { ...previousProfile.equipment, itemIds } });
    }
    // Pin before starting: the game can enter countdown before this await resolves.
    if (!replay) pinnedDriver = file as DriverFile;
    await controller.startRaceFromReady(selection, options);
    // The shared starter reports load errors itself and resolves; require a published race.
    if (!host.shell.started || host.shell.current === "Ready") throw new Error("경기를 시작하지 못했습니다. 게임 안내를 확인한 후 다시 시도해 주세요.");
    launchMessage = "";
  } catch (error) {
    if (!replay) pinnedDriver = previousDriver;
    if (changed && !host.shell.started && !controller.disposed) {
      host.setSelection(previous); host.setReadyOptions(previousOptions);
      if (replay) host.setProfile(previousProfile);
      controller.activeRandomGroup = previousGroup;
      controller.randomTrackSession.selectGroup(previousGroup?.id);
    }
    launchMessage = `입장 실패: ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    launching = undefined; updateControls();
    if (!race) showIdle();
  }
}

/** Every Ready start uses the latest global appearance, regardless of driving mode. */
export async function aiStartRace(host: any, selection: any): Promise<void> {
  await startWithAppearance(host, selection);
}

/** A mode change never starts automation halfway through an existing race. */
function selectMode(mode: DriveMode): void {
  if (launching) return;
  if (mode === driveMode) { updateControls(); showIdle(); return; }
  if (race) leave("주행 모드가 전환되어 자동 주행을 해제했습니다. 이번 경기는 개인 기록에 반영되지 않습니다");
  driveMode = mode;
  enabled = mode !== "manual";
  if (enabled) lastAutoMode = mode;
  updateControls();
  showIdle();
}

function mountImport(): void {
  const style = document.createElement("style");
  style.textContent = `
    .ks-ai-import{position:fixed;right:12px;top:max(96px,calc(env(safe-area-inset-top) + 96px));z-index:2147483000;
      width:min(390px,calc(100vw - 24px));padding:12px;color:#e8eef5;background:rgba(16,24,35,.95);
      border:1px solid #405169;border-radius:12px;font:13px/1.5 'Microsoft YaHei',sans-serif;box-shadow:0 6px 24px #0005}
    .ks-drive-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px}
    .ks-ai-import button{font:inherit;cursor:pointer;border:1px solid #3c4b5e;border-radius:7px;padding:6px 10px;color:#d7e3f2;background:#202c3c}
    .ks-ai-import button:focus-visible{outline:2px solid #78b8ff;outline-offset:2px}
    .ks-ai-import button:disabled{opacity:.5;cursor:default}
    .ks-drive-files .ks-replay-start{margin-top:8px;background:#315d8d;border-color:#70b3ff;color:white}
    .ks-drive-modes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px}
    .ks-drive-modes button{padding:7px 4px;white-space:nowrap}
    .ks-drive-modes button[aria-pressed=true]{background:#315d8d;border-color:#70b3ff;color:white}
    .ks-drive-result{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:10px;padding-top:9px;
      border-top:1px solid #2b3d54;color:#b1c0d2;font-size:12px}
    .ks-drive-result span{min-width:0;overflow-wrap:anywhere}
    .ks-drive-result[hidden]{display:none}
    .ks-drive-status{color:#b1c0d2;margin-top:9px;max-height:150px;overflow-y:auto;overflow-wrap:anywhere;font-size:12px;white-space:pre-wrap}
    .ks-drive-files{margin-top:10px}.ks-drive-files button{margin-right:6px}
    .ks-drive-key-setting{display:flex;align-items:center;gap:8px;margin-top:10px;color:#d7e3f2;cursor:pointer}
    .ks-drive-key-setting input{width:16px;height:16px;margin:0;accent-color:#70b3ff;cursor:pointer}
    .ks-drive-details[hidden],.ks-drive-files[hidden],.ks-drive-key-setting[hidden],.ks-ai-import button[hidden]{display:none}
    .ks-ai-race-screen .ks-ai-import{display:none}
    @media(max-width:600px){.ks-ai-import{top:76px;font-size:12px}}
  `;
  document.head.appendChild(style);
  const controls = document.createElement("div"); controls.className = "ks-ai-import";
  controls.setAttribute("aria-label", "주행 모드");
  const heading = document.createElement("div"); heading.className = "ks-drive-head";
  const title = document.createElement("b"); title.textContent = "주행 모드";
  const toggle = document.createElement("button"); toggle.type = "button";
  heading.append(title, toggle);
  const modes = document.createElement("div"); modes.className = "ks-drive-modes";
  modes.setAttribute("role", "group"); modes.setAttribute("aria-label", "주행 방식 선택");
  const buttons = new Map<DriveMode, HTMLButtonElement>();
  for (const [mode, label] of [["ai", "AI 주행"], ["replay", "키 입력 리플레이"], ["manual", "직접 주행"]] as const) {
    const button = document.createElement("button"); button.type = "button"; button.textContent = label;
    button.dataset.driveMode = mode; button.addEventListener("click", () => { importError = ""; selectMode(mode); });
    modes.appendChild(button); buttons.set(mode, button);
  }
  const result = document.createElement("div"); result.className = "ks-drive-result";
  const resultText = document.createElement("span");
  const exportLast = document.createElement("button");
  exportLast.type = "button"; exportLast.textContent = "이전 경기 키 입력 내보내기 · JSON"; exportLast.dataset.exportLast = "";
  exportLast.addEventListener("click", () => { void downloadLast(); });
  result.append(resultText, exportLast);
  const details = document.createElement("div"); details.className = "ks-drive-details";
  const keySetting = document.createElement("label"); keySetting.className = "ks-drive-key-setting";
  const keyCheckbox = document.createElement("input"); keyCheckbox.type = "checkbox"; keyCheckbox.checked = keysVisible;
  keyCheckbox.dataset.showKeys = ""; keyCheckbox.setAttribute("role", "switch");
  const keyLabel = document.createElement("span"); keyLabel.textContent = "키 표시";
  keySetting.append(keyCheckbox, keyLabel);
  keyCheckbox.addEventListener("change", () => {
    keysVisible = keyCheckbox.checked;
    try { localStorage.setItem("kart.live.showKeys", keysVisible ? "1" : "0"); } catch { /* Session choice still applies. */ }
    showKeys(race?.held);
  });
  const files = document.createElement("div"); files.className = "ks-drive-files";
  const pick = document.createElement("button"), clear = document.createElement("button"), start = document.createElement("button"), status = document.createElement("div");
  const input = document.createElement("input");
  pick.type = clear.type = "button"; pick.textContent = "키 입력 JSON 선택"; clear.textContent = "파일 지우기";
  start.type = "button"; start.className = "ks-replay-start"; start.dataset.replayStart = "";
  input.type = "file"; input.accept = ".json,application/json"; input.hidden = true;
  input.setAttribute("aria-label", "틱별 키 입력 JSON 가져오기");
  status.className = "ks-drive-status"; status.setAttribute("role", "status");
  files.append(pick, clear, start); details.append(keySetting, files, status);
  let collapsed = false, importError = "";
  updateControls = () => {
    for (const [mode, button] of buttons) button.setAttribute("aria-pressed", String(mode === driveMode));
    for (const button of buttons.values()) button.disabled = Boolean(launching);
    details.hidden = collapsed; files.hidden = driveMode !== "replay";
    keySetting.hidden = driveMode === "manual"; keyCheckbox.checked = keysVisible;
    const finished = Boolean(last) && !race && !launching;
    result.hidden = !finished;
    if (finished) {
      const ms = Number(last.ms);
      resultText.textContent = exportMessage || `이전 경기: ${Number.isFinite(ms) ? seconds(ms) : last.state}`;
      exportLast.disabled = exportBusy;
      exportLast.textContent = exportBusy ? "준비 중…" : "이전 경기 키 입력 내보내기 · JSON";
    }
    clear.hidden = !imported; pick.disabled = clear.disabled = Boolean(race || launching);
    start.hidden = !imported; start.disabled = !imported || Boolean(race || launching);
    start.textContent = launching ? "준비 중…" : "원클릭 리플레이 시작";
    toggle.textContent = collapsed ? "펼치기" : "접기";
    toggle.setAttribute("aria-expanded", String(!collapsed));
    status.textContent = importError || (driveMode === "manual" ? "방향키로 주행, Shift 드리프트, Ctrl 부스터, Space 익시드. 개인 기록과 리플레이가 정상 저장됩니다."
      : driveMode === "ai" ? `${launchMessage || loading || `AI 드라이버 ${drivers.size}개가 준비되었습니다. 왼쪽 아래 ‘입장 후 관전’을 클릭하면 트랙과 카트를 자동 선택하고 타임어택을 시작합니다.`}\nAI는 다음 경기 출발 시 제어권을 넘겨받으며 F8 키로 언제든 해제할 수 있습니다. AI가 주행한 경기는 개인 기록에 반영되지 않습니다.`
      : imported ? `불러옴: ${imported.name} / ${imported.track} / k${imported.kart} / ${imported.laps}랩 / 플라잉 펫 ${imported.flyingPet.equipped ? imported.flyingPet.itemId : "없음"}.\n${launchMessage || "‘원클릭 리플레이 시작’을 클릭하면 트랙과 카트를 자동 선택하고 타임어택을 시작합니다."}${imported.environment ? "" : "구버전 기록에는 차량 파라미터가 없어 출발 상태와 궤적 편차를 점검합니다."}`
      : "로컬 틱별 키 입력 JSON을 선택하면 원클릭으로 리플레이를 시작할 수 있습니다. 파일을 불러오지 않으면 자동 주행하지 않습니다.");
  };
  toggle.addEventListener("click", () => { collapsed = !collapsed; updateControls(); });
  start.addEventListener("click", () => { if (imported) { importError = ""; void watchDriver(imported); } });
  pick.addEventListener("click", () => { if (!race && !launching) input.click(); });
  input.addEventListener("change", async () => {
    const file = input.files?.[0];
    if (!file || race || launching) return;
    try {
      if (!/\.json$/i.test(file.name) || /[<>:"/\\|?*\x00-\x1f]/.test(file.name) || /[. ]$/.test(file.name) ||
          /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(file.name)) throw new Error("파일 이름이 올바르지 않습니다. 유효한 .json 파일을 선택해 주세요.");
      if (file.size > 32 * 1024 * 1024) throw new Error("JSON 파일 크기는 32 MB를 초과할 수 없습니다.");
      const recording = parseTrajectory(JSON.parse(await file.text()));
      if (race || launching) throw new Error("현재 경기를 종료하거나 준비가 완료된 후 기록을 가져와 주세요.");
      imported = recording; last = undefined; importError = ""; launchMessage = "";
      exportMessage = "";
      selectMode("replay");
    } catch (error) { importError = "가져오기 실패: " + (error instanceof Error ? error.message : String(error)); updateControls(); }
    finally { input.value = ""; }
  });
  clear.addEventListener("click", () => {
    if (race || launching) return;
    imported = undefined; importError = ""; launchMessage = ""; updateControls(); showIdle();
  });
  controls.append(heading, modes, result, input, details); document.body.appendChild(controls); updateControls();
}

/** Restore the overlays only after Ready is shown, not when the driver lets go. */
export function aiReadyShown(controller?: any): void {
  if (typeof document === "undefined") return;
  if (controller) readyController = controller;
  void refreshKeyStyle();
  if (race) leave("준비 화면으로 돌아가 AI 제어를 해제했습니다(개인 기록 미반영)");
  showKeys();
  shown = "";
  showIdle();
  document.documentElement.classList.remove("ks-ai-race-screen");
  updateControls();
}

// ---- driver files ----
async function loadDrivers(): Promise<void> {
  try {
    const list: { id?: string; track: string }[] = await (await fetch("/ai/drivers", { cache: "no-store" })).json();
    for (const { id, track } of list) {
      const file: DriverFile = await (await fetch(`/ai/driver/${encodeURIComponent(id ?? track)}.json`, { cache: "no-store" })).json();
      file.repeat = repeatOf(file);
      new Policy(file);  // throws on a damaged file
      drivers.set(driverKey(file.track, file.kart ?? 0, file.repeat, file), file);
    }
    loading = drivers.size ? "" : "준비된 AI 드라이버가 없습니다(먼저 `python webclone\\live\\live.py driver <트랙>`을 실행하세요)";
  } catch (error) {
    loading = `AI 드라이버 불러오기 실패: ${error instanceof Error ? error.message : error}`;
  }
  updateControls();
  if (!race) showIdle();
}

// ---- one race ----
function row(v: any, action: number): number[] {
  const p = v.body.position, u = v.body.linearVelocity;
  return [p.x, p.y, p.z, u.x, u.y, u.z, v.state.boostGauge, v.state.nitro, v.runtime.physicsState, v.runtime.animationSlot, action];
}

// The page keeps these as 32-bit floats, training as doubles; the physics rounds them to 32 bits where it uses
// them (src/driving/wheel-probe.ts), so the same 32-bit number is the same kart.
const SINGLE = new Set(["wheelPosition"]);

function tuningDifferences(file: { tuning?: Record<string, number | boolean> }, v: any): string[] {
  const differing: string[] = [];
  for (const [name, value] of Object.entries(file.tuning ?? {})) {
    const here = v.tuning?.[name];
    const same = typeof value !== "number" ? here === value
      : typeof here === "number" && (SINGLE.has(name) ? Math.fround(here) === Math.fround(value)
        : Math.abs(here - value) <= 1e-9 * Math.max(1, Math.abs(value)));
    if (!same) differing.push(name);
  }
  return differing;
}

/** The kart of the last race the driver took, as the game has it (the self-test prints it). */
let kart: Rules | undefined;

/** The box the game sized from the kart model, and the lengths of the model's transform clips. */
function pageRules(host: any, v: any): Rules {
  const { rawHalfWidth, rawHalfLength, scaleX, scaleY, rawHeight } = v.collisionShape;
  const clipMs: Record<string, number> = {};
  ((host.kartView?.animation?.clips ?? []) as any[]).forEach((clip, state) => { if (clip) clipMs[state] = clip.maximum; });
  const { autoChargeLowSpeed, transformTime, isTransformAutoCharge } = host.kartView.visualConfig;
  return { shape: { rawHalfWidth, rawHalfLength, scaleX, scaleY, rawHeight }, clipMs,
    visual: { autoChargeLowSpeed, transformTime, isTransformAutoCharge } };
}

function ruleDifferences(trained: Rules, page: Rules): string[] {
  const differing: string[] = [];
  if (Object.entries(trained.shape).some(([name, value]) => (page.shape as any)[name] !== value)) differing.push("차체 크기");
  if (Object.keys(trained.clipMs).length !== Object.keys(page.clipMs).length ||
      Object.entries(trained.clipMs).some(([state, ms]) => page.clipMs[state] !== ms)) differing.push("변신 애니메이션 길이");
  if (trained.visual && Object.entries(trained.visual).some(([name, value]) => (page.visual as any)?.[name] !== value))
    differing.push("변신 트리거 설정");
  return differing;
}

function begin(host: any, lifecycle: any, file: DriverFile | Trajectory, nowMs: number): Race {
  const v = host.getPhysics(), track = host.getTrack();
  const notes: string[] = [];
  const replay = (file as any).mode === "replay" ? file as Trajectory : undefined;
  if (String(track.data.trackId).toLowerCase() !== file.track.toLowerCase() || selectedKart(host) !== (file.kart ?? 0))
    throw new Error(`키 입력 기록에는 트랙 ${file.track}, 카트 #${file.kart ?? 0}이(가) 필요합니다. 준비 화면에서 선택한 뒤 F8 키로 활성화해 주세요`);
  if (replay) {
    const pet = Number(host.userProfile?.equipment?.itemIds?.[52] ?? 0);
    if (pet !== (replay.flyingPet.itemId ?? 0)) throw new Error(`플라잉 펫 불일치: 기록에는 ${replay.flyingPet.equipped ? replay.flyingPet.itemId : "플라잉 펫 없음"}이(가) 필요합니다`);
    if (!replay.environment) notes.push("구버전 기록에는 차량 파라미터가 없어 리플레이 중 궤적 편차를 모니터링합니다");
  }
  const model = replay ? undefined : file as DriverFile;
  if (model && model.driverVersion !== 8) throw new Error("AI 드라이버가 구버전 학습 환경을 사용하고 있습니다. 학습 패널에서 ‘미업데이트 드라이버 전체 업데이트’를 클릭한 후 이 페이지를 새로고침하세요");
  const differing = tuningDifferences(replay?.environment ?? model ?? {}, v);
  if (differing.length) throw new Error(replay
    ? `차량 파라미터가 키 입력 기록과 일치하지 않습니다(${differing.slice(0, 3).join(", ")}). 녹화 당시의 차량 설정을 사용해 주세요`
    : model?.build
      ? `차량 파라미터가 AI 기준과 일치하지 않아(${differing.slice(0, 3).join(", ")}) AI가 제어권을 넘겨받지 않았습니다. 이 드라이버는 튜닝 상태로 학습되었습니다(${model.buildLabel ?? model.build}). 먼저 차고에서 동일한 튜닝으로 맞춰 주세요`
      : `차량 파라미터가 AI 기준과 일치하지 않아(${differing.slice(0, 3).join(", ")}) AI가 제어권을 넘겨받지 않았습니다. 학습 패널에서 ‘미업데이트 드라이버 전체 업데이트’를 클릭한 후 새로고침하세요. 차고에서 카트를 튜닝했다면 학습 패널에서 동일한 튜닝을 입력해 다시 학습해 주세요`);
  if (track.data.lapTarget !== file.laps) throw new Error(`랩 수가 ${replay ? "키 입력 기록" : "AI 기준"}과 일치하지 않습니다: 현재 ${track.data.lapTarget}랩, 필요 ${file.laps}랩`);
  kart = pageRules(host, v);
  if (model && (!model.rules?.visual || !model.tuning || !model.profileDigest)) throw new Error("AI 드라이버에 실제 카트 리소스 설정이 없습니다. 학습 패널에서 ‘미업데이트 드라이버 전체 업데이트’를 클릭한 후 이 페이지를 새로고침하세요");
  const rulesToCheck = replay?.environment?.rules ?? model?.rules;
  if (rulesToCheck) {
    const rules = ruleDifferences(rulesToCheck, kart);
    if (rules.length) throw new Error(replay
      ? `차량 리소스가 키 입력 기록과 일치하지 않습니다(${rules.join(", ")}). 녹화 당시의 게임 버전과 차량 설정을 사용해 주세요`
      : `차량 리소스가 AI 기준과 일치하지 않아(${rules.join(", ")}) AI가 제어권을 넘겨받지 않았습니다. 학습 패널에서 ‘미업데이트 드라이버 전체 업데이트’를 클릭한 후 이 페이지를 새로고침하세요`);
  }
  // Options of the touch layout that change what a key press does; the training environment has neither.
  if (host.autoForward?.enabled) { host.autoForward.setEnabled(false); notes.push("‘자동 전진’을 껐습니다"); }
  if (host.nitroSeamless && host.nitroSeamless.mode !== "off") { host.nitroSeamless.setMode("off"); notes.push("‘연속 부스터’를 껐습니다"); }
  // 더블 부스터: a recording is replayed under the rule it was driven with: the AI 랭킹's (only the file's own booster-key
  // taps arm the dual booster) or the automatic one. A driver keeps the player's setting, and the export names it.
  const playerDualBoost = !!v.dualBoostAuto;
  let restoreDualBoost: (() => void) | undefined;
  if (replay && replay.dualBoostAuto !== playerDualBoost && typeof v.setDualBoostAuto === "function") {
    v.setDualBoostAuto(replay.dualBoostAuto, selectedKart(host));
    restoreDualBoost = () => v.setDualBoostAuto(playerDualBoost, selectedKart(host));
    notes.push(replay.dualBoostAuto ? "이 키 입력 파일은 자동 더블 부스터에 의존하므로 이번 경기에서는 자동 더블 부스터를 켠 채 리플레이합니다" : "이 키 입력 파일은 AI 랭킹 규칙으로 기록되어 이번 경기에서는 자동 더블 부스터를 끄고 리플레이합니다");
  }
  // Keys the player was holding are let go, so the driver starts from nothing pressed like in training.
  host.input.cancelGameplayInput();
  exportMessage = "";
  clock.hold(file.tickMs, () => { if (race && !race.host.paused && ++race.idle > 120) leave("경기가 중단되어 AI 제어를 해제했습니다"); }, nowMs);
  const driver = replay ? new TrajectoryDriver(replay) : new Driver(new Policy(model!),
    new Observer(track.surface, buildLiveTrack(track.data.sections, track.surface, track.data.trackId, track.data.firstSection),
      model!.obsDim, file.laps, model!.finishDriftGuard === true));
  return { host, lifecycle, startAtMs: lifecycle.startAtMs, file, driver, replay,
    environment: { tuning: { ...v.tuning }, rules: kart }, v, dualBoostAuto: !!v.dualBoostAuto, restoreDualBoost,
    held: {}, pending: false, trace: [], tickKeys: [], tickEdges: [], pendingEdges: [], keyChanges: [], keyFlips: 0, start: [], state: "countdown", idle: 0, notes,
    metadata: { trackId: String(track.data.trackId ?? ""), trackName: String(track.data.trackName ?? track.data.name ?? track.data.trackId ?? ""),
      kart: { itemId: selectedKart(host), name: file.kartName ?? kartName(file) },
      flyingPet: (() => { const id = Number(host.userProfile?.equipment?.itemIds?.[52] ?? 0); return { equipped: id > 0, itemId: id > 0 ? id : null }; })(),
      laps: track.data.lapTarget, tickMs: file.tickMs, repeat: repeatOf(file),
      mode: model?.mode ?? "个人", speedVersion: model?.speedVersion ?? "国服", speedTier: model?.speedTier ?? "标准",
      ...(model?.build ? { build: model.build } : {}),
      speed: model?.speed ?? 7, booster: model?.booster ?? (model?.mode === "组队" ? 1 : 0) } };
}

function recordKeyChange(current: Race): void {
  let flips = 0;
  KEYS.forEach(([name], index) => {
    if ((current.keySignature?.[index] ?? "0") !== (current.held[name] ? "1" : "0")) flips++;
  });
  const signature = KEYS.map(([name]) => current.held[name] ? "1" : "0").join("");
  if (signature === current.keySignature) return;
  current.keySignature = signature;
  current.keyFlips += flips;
  const tick = Math.max(0, current.driver.ticks - 1);
  current.keyChanges.push({ tick, timeMs: tick * current.file.tickMs, keys: { ...current.held } });
}

function press(current: Race, keys: DriverKeys | undefined, edges?: ReplayEdge[]): void {
  const input = current.host.input;
  if (!input.isEnabled) return;
  if (edges) {
    for (const edge of edges) {
      input.setTouchAction(edge.action, edge.down);
      // A standard file may also carry the game's other driving actions (6 reorder items, 11 reset): they are
      // dispatched like any key, and are not among the seven held keys the page shows.
      const key = EDGE_KEY[edge.action];
      if (key) current.held[key] = edge.down;
    }
    current.pendingEdges = edges.map(edge => ({ action: edge.action, down: edge.down }));
    recordKeyChange(current);
    showKeys(current.held);
    return;
  }
  // Held keys become key events here, in the KEYS order: the events the export records for this tick.
  current.pendingEdges = keys ? edgesBetween(current.held, keys) : [];
  for (const [name, action] of KEYS) {
    const want = !!keys?.[name];
    if (want !== !!current.held[name]) { input.setTouchAction(action, want); current.held[name] = want; }
  }
  if (keys) recordKeyChange(current);
  showKeys(current.held);
}

/** The player's own driving keys do not reach the kart while the driver has it (other keys do). */
function dropPlayerKeys(input: any): void {
  const records: any[] = input.records;
  if (!records.some(record => "code" in record)) return;
  for (let i = records.length - 1; i >= 0; i--) {
    const record = records[i];
    if (!("code" in record)) continue;
    const actions: number[] = input.resolveActions(record.code, input.keyMap);
    if (actions.some(action => DRIVING.has(action))) { records.splice(i, 1); input.keyboardRecordCount = Math.max(0, input.keyboardRecordCount - 1); }
  }
}

function leave(why: string, ms = 0): void {
  const current = race;
  if (!current) return;
  race = undefined;
  try { press(current, undefined); } catch { /* the race is gone */ }
  try { current.restoreDualBoost?.(); } catch { /* the race is gone */ }
  showKeys();
  clock.release();
  const repeat = repeatOf(current.file);
  const timing = { tickMs: current.file.tickMs, tickHz: 1000 / current.file.tickMs, repeat,
    decisionMs: current.file.tickMs * repeat, decisionHz: 1000 / (current.file.tickMs * repeat),
    actionGranularity: "per-physics-tick",
    decisions: current.driver instanceof Driver ? current.driver.decisions : undefined,
    keyChanges: current.keyChanges.length, keyFlips: current.keyFlips };
  if (current.replay) {
    const summary = `키 입력 리플레이 ${current.trace.length}/${current.replay.ticks.length}틱`;
    why += `; ${summary}; ${current.firstDifference ?? (current.replay.start ? "재생 구간에서 궤적 편차가 감지되지 않았습니다" : "이 키 입력 파일에는 키 이벤트만 있고 대조할 차량 상태가 없습니다")}`;
  }
  // A 키 입력 표준 file (FINGERING_STANDARD.md): the race it was driven in and every tick's ordered key events are
  // the core; held keys, the trainer's action id and the kart's state are diagnostic extensions.
  const raced = current.metadata, built = (raced as { build?: string }).build;
  last = { format: "kart-ai-live-trajectory-v1", source: "web-live", exportedAt: new Date().toISOString(),
    conversion: { sourceConfiguration: standardConfiguration({ trackId: raced.trackId, kart: raced.kart.itemId,
      region: raced.speedVersion, speed: raced.speed, booster: raced.booster, startSlot: 0 }) },
    environment: current.environment, playback: current.replay ? { firstDifference: current.firstDifference ?? null, expectedTicks: current.replay.ticks.length } : undefined,
    // dualBoostAuto true: the kart armed its dual boosters by itself and the file has no key presses for them. The
    // game's AI 랭킹 turns that off; the panel writes the taps into such a file before it hands it out (키 입력 표준, 더블 부스터).
    race: { ...current.metadata, dualBoostAuto: current.dualBoostAuto, state: why, raceMs: ms, ticks: current.trace.length,
      // The garage build (튜닝) travels as race.build; the game's AI 랭킹 drives stock karts only.
      notes: built ? [...current.notes, `튜닝 카트로 주행한 기록(튜닝 코드 ${built}): 게임 AI 랭킹은 순정 카트만 사용하므로 등록 시 주행 라인과 기록이 달라질 수 있습니다`] : current.notes }, timing,
    keyChanges: current.keyChanges,
    keys: { order: KEYS.map(([name]) => name), labels: { up: "전진", down: "브레이크/후진", left: "좌회전", right: "우회전", drift: "드리프트", boost: "부스터", exceed: "익시드" } },
    ticks: current.trace.map((state, tick) => ({ tick, timeMs: tick * timing.tickMs, action: state[10], keys: current.tickKeys[tick] ?? {}, state,
      edges: current.tickEdges[tick] ?? [] })),
    track: current.file.name, state: why, ms, tickCount: current.trace.length, trace: current.trace, start: current.start, notes: current.notes };
  if (current.trace.length) void fetch("/ai/race-export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(last) })
    .then(response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      console.info(`AI trajectory export saved (${current.trace.length} ticks)`);
    })
    .catch(error => console.warn("AI trajectory export failed:", error));
  updateControls();
  showIdle();
}

function raceMatches(file: DriverFile, options?: any): boolean {
  if (!options) return true;
  const speed = Number(options.settingSpeed ?? options.speed ?? 7);
  const version = String(options.version ?? "国服");
  const booster = Number(options.booster ?? 0);
  const fileBooster = Number(file.booster ?? ((file.mode ?? "个人") === "组队" ? 1 : 0));
  return Number(file.speed ?? 7) === speed && (file.speedVersion ?? "国服") === version && fileBooster === booster;
}

function driverFor(trackId: string, kartId: number, options?: any, v?: any): DriverFile | undefined {
  const matches = (file: DriverFile) => file.track.toLowerCase() === trackId.toLowerCase()
    && (file.kart ?? 0) === kartId && raceMatches(file, options);
  if (pinnedDriver && matches(pinnedDriver)) return pinnedDriver;
  const preferred = (repeat: number) => {
    const file = drivers.get(driverKey(trackId, kartId, repeat));
    return file && raceMatches(file, options) ? file : undefined;
  };
  // One kart can have a driver per garage build. The stock driver keeps its old precedence while the page's
  // kart is the kart it was timed on; otherwise the driver trained on the kart as the garage has it now wins.
  const fits = (file: DriverFile) => !v || !file.tuning || !tuningDifferences(file, v).length;
  const stock = preferred(2) || preferred(4);
  if (stock && fits(stock)) return stock;
  const found = [...drivers.values()].filter(matches);
  return found.find(fits) || stock || found[0];
}

function beforeInput(stage: any, nowMs: number): void {
  const host = stage.host, lifecycle = host.session.lifecycle, phase: number = lifecycle.phase;
  if (typeof document !== "undefined" && (phase === COUNTDOWN || phase === RACING))
    document.documentElement.classList.add("ks-ai-race-screen");
  if (race && (race.lifecycle !== lifecycle || race.startAtMs !== lifecycle.startAtMs)) leave("경기가 변경되어 AI 제어를 해제했습니다");
  if (!race) {
    // A race is taken from its countdown only, once.
    if (phase !== COUNTDOWN || (seenLifecycle === lifecycle && seenStartAtMs === lifecycle.startAtMs)) return;
    seenLifecycle = lifecycle; seenStartAtMs = lifecycle.startAtMs;
    if (!enabled) return;
    const id = String(host.getTrack().data.trackId ?? "");
    const kartId = selectedKart(host);
    const file = driveMode === "replay" ? imported
      : driverFor(id, kartId, host.getReadyOptions?.(), host.getPhysics?.());
    if (driveMode === "replay" && !file) { showIdle(); return; }
    if (!file) {
      show(`AI 드라이버: ${loading || `이 트랙(${id})에 현재 카트(${kartId || "연습용 카트 V1"})용 AI 드라이버가 없습니다`}. 이번 경기는 직접 주행해 주세요`);
      return;
    }
    race = begin(host, lifecycle, file, nowMs);
    updateControls();
    showKeys(race.held);
    touched = { lifecycle, startAtMs: lifecycle.startAtMs };
    if (typeof document !== "undefined") document.documentElement.classList.add("ks-ai-race-screen");
  }
  const current = race, v = host.getPhysics(), { driver, file } = current;
  current.idle = 0;
  dropPlayerKeys(host.input);
  const head = current.replay ? `키 입력 리플레이: ${file.name} · ${kartName(file)}` : `AI 드라이버: ${file.name} · ${kartName(file)} (기준 기록 ${seconds(file.seconds * 1000)})`, notes = current.notes.length ? `\n주의: ${current.notes.join("; ")}` : "";
  if (phase === COUNTDOWN) {
    current.nowMs = nowMs;
    // One step has to land exactly on the start instant: the 7 s countdown is not a whole number of steps.
    const rest = (lifecycle.startAtMs - nowMs) % file.tickMs;
    if (rest > 0) clock.stretchNext(rest);
    // Training settles the kart for 30 fixed ticks (the first with no elapsed time), then starts.
    // The page's 7 s countdown must not advance physics beyond that, or the suspension's residual
    // velocity differs by a few millionths and the policy eventually makes another decision.
    const warmupAt = lifecycle.startAtMs - (Math.round(START_OBSTACLE_PHASE_MS / file.tickMs) + 1) * file.tickMs;
    if (!current.warmupStarted) {
      v.synchronizeClock(nowMs);
      if (nowMs >= warmupAt) current.warmupStarted = true;
    }
    show(`${head}\n카운트다운 종료 후 AI가 주행합니다(F8 키로 직접 주행 전환)${notes}`);
    return;
  }
  // A frame in which the page clock stood still (the display refreshes faster than the steps): no physics step came
  // before it and none follows, so there is nothing to look at and nothing to press.
  if (phase === RACING && nowMs === current.nowMs) return;
  current.nowMs = nowMs;
  if (current.pending) {
    current.pending = false;
    driver.afterTick(v);
    current.trace.push(row(v, driver.action));
    current.tickKeys.push(Object.fromEntries(KEYS.map(([name]) => [name, !!current.held[name]])));
    current.tickEdges.push(current.pendingEdges); current.pendingEdges = [];
    // A file with key events only (the standard core) has no recorded kart state to compare this run with.
    const expected = current.replay?.ticks[current.trace.length - 1]?.state;
    if (expected && !current.firstDifference) {
      const i = current.trace.length - 1;
      const difference = trajectoryDifference(current.trace[i]!, expected);
      if (difference) { current.firstDifference = `${i + 1}번째 틱부터 편차 발생: ${difference}`; current.notes.push(current.firstDifference); }
    }
  }
  if (phase !== RACING) {
    const ms: number = lifecycle.finishElapsedMs;
    // The page's race clock is at 0 on the tick of the start instant, training's at 16 ms: one tick less here.
    const expected = current.replay ? current.replay.raceMs : Math.round(file.seconds * 1000) - file.tickMs;
    const same = current.replay
      ? !current.replay.timed ? "" : ms === expected ? ", 원본 기록과 동일한 완주 시간" : `, 원본 기록 ${seconds(expected)}`
      : ms === expected ? ", 학습 시와 완전히 동일하며 웹 타이머가 학습 환경보다 1틱 적게 기록됩니다"
      : `, 학습 시와 다소 다릅니다(학습 기준 예상 기록: ${seconds(expected)})`;
    leave(lifecycle.finishAtMs ? `${current.replay ? "키 입력 리플레이" : "AI"} 완주: ${seconds(ms)}${same} (개인 기록 미반영)` : "경기 종료", ms);
    return;
  }
  if (host.shell.halted) return;
  if (current.state === "countdown") {
    current.state = "driving"; current.start = row(v, 0);
    if (current.replay?.start) {
      const difference = trajectoryDifference(current.start, current.replay.start);
      if (difference) { leave(`출발 상태가 일치하지 않아 키 입력 리플레이를 취소했습니다: ${difference}`); return; }
    }
  }
  if (current.replay && driver.ticks >= current.replay.ticks.length) {
    leave("키 입력 기록 재생이 끝나 제어를 해제했습니다(결승선 미도달)"); return;
  }
  const forward = !!current.held.up;
  const route = host.getTrack().getRouteState(v);
  const keys = driver.beforeTick(v, route.section, route);
  // The game's start-boost window is one frame longer than the training environment's: the frame 112 ms after the
  // start still counts here. A driver that first presses forward on exactly that frame gets a boost only here.
  if (!current.replay && driver.ticks === 7 && keys.up !== forward && v.runtime.physicsState === 0)
    current.notes.push("스타트 부스터 타이밍이 웹과 학습 환경의 판정이 갈리는 프레임에 걸려 기록이 학습 환경과 다를 수 있습니다");
  press(current, keys, driver instanceof TrajectoryDriver ? driver.edges : undefined);
  current.pending = true;
  if (driver.ticks % 8 === 1) show(`${head}\nAI 주행 중 · ${seconds((nowMs - lifecycle.startAtMs))} (F8 키로 직접 주행 전환)${notes}`);
}

/** Called by the game where a race puts the kart on the start grid, before it works out the slot's place. */
export function aiBeforePlacement(host: any): void {
  try {
    if (enabled && (driveMode === "replay" ? !!imported && String(host.getTrack().data.trackId).toLowerCase() === imported.track.toLowerCase() && selectedKart(host) === imported.kart
      : [...drivers.values()].some(file => file.track.toLowerCase() === String(host.getTrack().data.trackId ?? "").toLowerCase()
        && (file.kart ?? 0) === selectedKart(host) && raceMatches(file, host.getReadyOptions?.())))) host.currentPlayerSlot = 0;
  } catch (error) { console.error("AI driver, start grid:", error); }
}

/** Asked by the game before it saves a finished race as the player's record: not one the driver took. */
export function aiKeepsRecord(host: any): boolean {
  const lifecycle = host.session?.lifecycle;
  return !(touched && lifecycle && touched.lifecycle === lifecycle && touched.startAtMs === lifecycle.startAtMs);
}

/** Called by the game once per time-attack frame, right before it reads that frame's keys. */
export function aiBeforeInput(stage: any, nowMs: number): void {
  try { beforeInput(stage, nowMs); }
  catch (error) {
    enabled = false; driveMode = "manual"; updateControls();
    const text = error instanceof Error ? error.stack ?? error.message : String(error);
    console.error("AI driver stopped:", error);
    leave(`AI 오류로 제어를 해제했습니다: ${text.split("\n")[0]}`);
    show(`AI 드라이버: 오류 발생으로 종료됨(${text.split("\n")[0]})`);
  }
}

let drivingLifecycle: object | undefined;
let drivingNowMs: number | undefined;

export function aiAllowsDrivingStep(stage: any, nowMs: number): boolean {
  const lifecycle = stage.host.session.lifecycle;
  if (!clock.held) {
    drivingLifecycle = undefined;
    drivingNowMs = undefined;
    return true;
  }
  if (lifecycle === drivingLifecycle && nowMs === drivingNowMs) return false;
  drivingLifecycle = lifecycle;
  drivingNowMs = nowMs;
  return true;
}

if (typeof window !== "undefined") {
  window.addEventListener("keydown", event => {
    if (!AI_PAGE || event.code !== "F8" || event.repeat) return;
    event.preventDefault();
    selectMode(enabled ? "manual" : lastAutoMode);
  }, true);
  // for the self-test (live.py selftest) and for looking around in the console
  (window as any).__aiLive = {
    clock,
    /** Opened for AI driving (?ai); otherwise this is the plain game and nothing here takes the wheel. */
    aiPage: AI_PAGE,
    get enabled() { return enabled; }, set enabled(value: boolean) { if (AI_PAGE) selectMode(value ? lastAutoMode : "manual"); },
    get mode() { return driveMode; },
    get loading() { return loading; },
    get drivers() { return [...drivers.keys()]; },
    get race() { return race && { state: race.state, ticks: race.driver.ticks, notes: race.notes,
      track: race.file.track, kart: race.file.kart ?? 0, name: race.file.name, repeat: repeatOf(race.file),
      decisions: race.driver instanceof Driver ? race.driver.decisions : undefined, keyChanges: race.keyChanges.length,
      keyFlips: race.keyFlips, decisionHz: 1000 / (race.file.tickMs * repeatOf(race.file)) }; },
    get last() { return last; },
    get text() { return shown; },
    get kart() { return kart; },
    get keyStyle() { return keyStyle; },
  };
  const initialize = () => {
    if (!AI_PAGE) { loading = ""; return; }
    mountImport(); void loadDrivers(); void refreshKeyStyle();
  };
  if (document.body) initialize(); else window.addEventListener("DOMContentLoaded", initialize);
}

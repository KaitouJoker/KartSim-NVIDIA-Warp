import type { DriverKeys } from "./live-driver";

// 키 입력 JSON (저장소의 모든 도구가 읽고 쓰는 형식): FINGERING_STANDARD.md 참고.
// 게임의 AI 랭킹 (client/src/timeattack/ai-input-file.ts, server-go/internal/data/airuns/input.go), 이 페이지,
// and the panel's exports all use the one file. What makes a file a standard file is its core:
//   format, timing.tickMs, conversion.sourceConfiguration, race.{trackId, kart.itemId, laps} and, for every
//   physics tick (16 ms, or 8 ms in a file that says so), the ordered key events `edges` ({action: the game's
//   DrivingAction id, down}).
// Everything else (held keys, the trainer's action id, the kart's state, tuning) is a diagnostic extension:
// written when known, checked when present, never needed to replay.

export const REPLAY_KEYS = ["up", "down", "left", "right", "drift", "boost", "exceed"] as const;
/** The seven keys this project's drivers press, by the game's DrivingAction id. */
export const EDGE_KEY: Record<number, keyof DriverKeys> = { 0: "left", 1: "right", 2: "up", 3: "down", 4: "drift", 5: "boost", 8: "exceed" };
/** The order one tick's key changes are dispatched in when only held states are known (KartEnv KEY_ORDER, the page's KEYS). */
export const EDGE_ORDER = [["up", 2], ["down", 3], ["left", 0], ["right", 1], ["drift", 4], ["boost", 5], ["exceed", 8]] as const;
export const STANDARD_FORMAT = "kart-ai-live-trajectory-v1";
/** The tick length of a file that every export so far has been written in. */
export const STANDARD_TICK_MS = 16;
/**
 * The tick lengths a standard file may be written in. A file is driven at its own: the kart's physics runs in 2 ms
 * slices either way, but the game does part of its work once per tick (the kart's transform state, booster expiry,
 * lap counting), so the same key events drive differently at another tick length. A file is never re-timed.
 */
export const STANDARD_TICKS_MS: readonly number[] = [16, 8];
/** The longest race a standard file may hold: ten minutes. */
export const STANDARD_MAX_MS = 600_000;
/** How many ticks ten minutes are at a tick length (37,500 at 16 ms, 75,000 at 8 ms). */
export const standardMaxTicks = (tickMs: number): number => Math.floor(STANDARD_MAX_MS / tickMs);
/** Whether a value is a tick length of the standard. */
export const isStandardTick = (value: unknown): value is number => typeof value === "number" && STANDARD_TICKS_MS.includes(value);
/** Every DrivingAction id a standard file may carry: the seven above, 6 (reorder items) and 11 (reset). */
export const STANDARD_ACTIONS: readonly number[] = [0, 1, 2, 3, 4, 5, 6, 8, 11];
export const STANDARD_MAX_TICKS = standardMaxTicks(STANDARD_TICK_MS);  // ten minutes of 16 ms ticks
export const STANDARD_MAX_EDGES = 64;      // per tick
export const STANDARD_RESOURCE = "p3553";
export const RESET_ACTION = 11;
export const BOOST_ACTION = 5;
/**
 * Tools of this project whose exports, before race.dualBoostAuto was written, came from a kart that arms its dual
 * booster (더블 부스터) by itself: the game's 자동 더블 부스터 setting, on by default and in the training environment. The
 * game's AI 랭킹 turns it off, so such a file drives differently there until dualBoostTaps() has run on it.
 */
const AUTO_DUAL_BOOST_SOURCES: readonly unknown[] = ["training-model", "web-live", "converted-key-edges"];

/**
 * Whether a file's keys count on the kart arming its dual booster by itself (see FINGERING_STANDARD.md, 더블 부스터).
 * race.dualBoostAuto says so; a file without it is read by where it came from. false is the standard's own rule,
 * the AI 랭킹's: the dual booster fires only when the file taps the booster key for it.
 */
export function dualBoostAuto(value: unknown): boolean {
  const data = value as any, flag = data?.race?.dualBoostAuto;
  return typeof flag === "boolean" ? flag : AUTO_DUAL_BOOST_SOURCES.includes(data?.source);
}

export interface ReplayEdge { action: number; down: boolean }
/** conversion.sourceConfiguration: the race the keys were made for. */
export interface StandardConfiguration {
  track: string; kart: number; region: string; speed: number; resourceVersion: string; personalNitro: boolean; startSlot: number;
}
export interface Trajectory {
  mode: "replay";
  track: string; name: string; kart: number; kartName: string;
  laps: number; tickMs: number; repeat: number; seconds: number;
  /** The recorded race time; the file's length when it does not say (`timed` false). */
  raceMs: number; timed: boolean;
  flyingPet: { equipped: boolean; itemId: number | null };
  /** The race settings: from conversion.sourceConfiguration, or the solo CN-server standard race of an older export. */
  region: string; speed: number; booster: number; startSlot: number;
  /** The kart's garage build (튜닝) the keys were driven with, as a bench/kart-build.ts code; absent for the stock kart. */
  build?: string;
  /** The keys count on the kart arming its dual booster by itself; false is the AI 랭킹's rule (dualBoostAuto()). */
  dualBoostAuto: boolean;
  /** Why the file is not a standard file (an export older than the standard); empty when it is one. */
  problems: string[];
  /** Diagnostic extensions that were malformed and left out. */
  warnings: string[];
  /** The kart's state before the first tick; absent in a file that carries the key events only. */
  start?: number[];
  ticks: { keys: DriverKeys; action: number; state?: number[]; edges?: ReplayEdge[] }[];
  environment?: { tuning: Record<string, number | boolean>; rules: {
    shape: { rawHalfWidth: number; rawHalfLength: number; scaleX: number; scaleY: number; rawHeight: number };
    clipMs: Record<string, number>;
    visual?: { autoChargeLowSpeed: number; transformTime: number; isTransformAutoCharge: boolean };
  } };
}

const isObject = (value: unknown): value is Record<string, any> => !!value && typeof value === "object" && !Array.isArray(value);
const isInteger = (value: unknown, min: number, max: number): value is number =>
  typeof value === "number" && Number.isInteger(value) && value >= min && value <= max;

/** The trainer's action id for a set of held keys (bench/action-space.ts encodeAction, kept in step by test). */
export function actionOf(keys: DriverKeys): number {
  const accel = keys.up ? 1 : keys.down ? 2 : 0, rest = +keys.drift, boost = +keys.boost, exceed = +keys.exceed;
  return keys.left && keys.right ? 72 + accel + 3 * rest + 6 * boost + 12 * exceed
    : (keys.left ? 1 : keys.right ? 2 : 0) + 3 * accel + 9 * rest + 18 * boost + 36 * exceed;
}

/** The key events that turn one tick's held keys into the next tick's, in the order they are dispatched. */
export function edgesBetween(before: Partial<DriverKeys>, after: Partial<DriverKeys>): ReplayEdge[] {
  return EDGE_ORDER.filter(([key]) => !!before[key] !== !!after[key]).map(([key, action]) => ({ action, down: !!after[key] }));
}

/**
 * Why a file is not a 키 입력 표준 file; an empty list means every tool here and the game's AI 랭킹 parser accept it.
 * The same rules as the game's parseAIInput and the server's airuns.Parse, without their admission limits
 * (rankingProblems): a file for another server's rules is still a standard file.
 */
export function standardProblems(value: unknown): string[] {
  const problems: string[] = [];
  if (!isObject(value)) return ["파일이 JSON 객체가 아닙니다"];
  if (value.format !== STANDARD_FORMAT) problems.push(`format은 ${STANDARD_FORMAT}여야 합니다`);
  const tickOk = isObject(value.timing) && isStandardTick(value.timing.tickMs);
  if (!tickOk) problems.push(`timing.tickMs는 ${STANDARD_TICKS_MS.join(" 또는 ")}여야 합니다`);
  // A file with another tick length is read as 16 ms ticks for the rest of the check; it is not a standard file either way.
  const tickMs: number = tickOk ? value.timing.tickMs : STANDARD_TICK_MS, maxTicks = standardMaxTicks(tickMs);
  const race = isObject(value.race) ? value.race : {};
  const source = isObject(value.conversion) && isObject(value.conversion.sourceConfiguration) ? value.conversion.sourceConfiguration : undefined;
  const trackOk = typeof race.trackId === "string" && /^[A-Za-z0-9_]{1,64}$/.test(race.trackId);
  if (!trackOk) problems.push("race.trackId는 게임 트랙 ID(영문자, 숫자, 밑줄, 최대 64자)여야 합니다");
  if (!isObject(race.kart) || !isInteger(race.kart.itemId, 0, 65535)) problems.push("race.kart.itemId는 0~65535 범위의 카트 번호여야 합니다");
  if (!isInteger(race.laps, 1, 9)) problems.push("race.laps는 1~9 사이여야 합니다");
  if (!source) problems.push("conversion.sourceConfiguration(트랙, 카트, 서버, 속도, 리소스 버전, 개인/팀 부스터, 출발 위치)가 누락되었습니다");
  else {
    if (typeof source.track !== "string" || !trackOk || source.track.toLowerCase() !== race.trackId.toLowerCase())
      problems.push("conversion.sourceConfiguration.track과 race.trackId가 일치하지 않습니다");
    if (!isInteger(source.kart, 0, 65535) || !isObject(race.kart) || source.kart !== race.kart.itemId)
      problems.push("conversion.sourceConfiguration.kart와 race.kart.itemId가 일치하지 않습니다");
    if (typeof source.region !== "string" || !source.region) problems.push("conversion.sourceConfiguration.region에 서버 규칙을 명시해야 합니다");
    if (typeof source.resourceVersion !== "string" || !source.resourceVersion) problems.push("conversion.sourceConfiguration.resourceVersion에 리소스 버전(예: p3553)을 명시해야 합니다");
    if (!isInteger(source.speed, 0, 9)) problems.push("conversion.sourceConfiguration.speed는 0~9 범위의 속도 번호여야 합니다");
    if (typeof source.personalNitro !== "boolean") problems.push("conversion.sourceConfiguration.personalNitro는 true(개인전) 또는 false(팀전)여야 합니다");
    if (!isInteger(source.startSlot, 0, 8)) problems.push("conversion.sourceConfiguration.startSlot은 0~8 범위의 출발 위치여야 합니다");
  }
  const ticks = value.ticks;
  if (!Array.isArray(ticks) || ticks.length < 1 || ticks.length > maxTicks)
    return [...problems, `ticks는 1~${maxTicks}틱(최대 10분)이어야 합니다`];
  for (let i = 0; i < ticks.length; i++) {
    const tick = ticks[i];
    if (!isObject(tick) || tick.tick !== i || tick.timeMs !== i * tickMs) return [...problems, `${i + 1}번째 틱의 tick / timeMs가 연속적이지 않습니다`];
    if (!Array.isArray(tick.edges)) return [...problems, `${i + 1}번째 틱에 키 입력 이벤트 edges가 없습니다(이벤트가 없으면 빈 배열 작성)`];
    if (tick.edges.length > STANDARD_MAX_EDGES) return [...problems, `${i + 1}번째 틱의 키 입력 이벤트가 ${STANDARD_MAX_EDGES}개를 초과했습니다`];
    for (const edge of tick.edges)
      if (!isObject(edge) || !STANDARD_ACTIONS.includes(edge.action) || typeof edge.down !== "boolean")
        return [...problems, `${i + 1}번째 틱에 표준 외의 키 입력 이벤트가 포함되어 있습니다`];
  }
  return problems;
}

/** What keeps a standard file off the game's AI 랭킹 as it is today: it admits CN-server p3553 races only. */
export function rankingProblems(value: unknown): string[] {
  const problems = standardProblems(value);
  if (problems.length) return problems;
  const source = (value as any).conversion.sourceConfiguration;
  if (source.region !== "国服") problems.push(`AI 랭킹은 현재 중국 서버 규칙의 키 입력 파일만 허용합니다(이 파일: ${source.region})`);
  if (source.resourceVersion !== STANDARD_RESOURCE) problems.push(`AI 랭킹은 현재 ${STANDARD_RESOURCE} 리소스 버전의 키 입력 파일만 허용합니다`);
  return problems;
}

/** What every tool says about a file that still counts on the automatic dual booster. */
export const AUTO_DUAL_BOOST_TEXT = "이 키 입력 파일은 ‘자동 더블 부스터’를 켠 상태로 주행한 기록입니다. 게임 AI 랭킹에서는 자동 더블 부스터가 꺼지므로, 그대로 등록하면 경로가 틀어지거나 벽에 충돌할 수 있습니다. 먼저 더블 부스터를 키 입력으로 변환해 주세요(학습 패널의 ‘KSV 리플레이 → 키 입력’에서 이 파일을 선택해 다시 다운로드하거나, 작업 카드에서 다시 내보내기).";

/** conversion.sourceConfiguration of a race, for the tools that write a standard file. */
export function standardConfiguration(race: { trackId: string; kart: number; region?: string; speed?: number; booster?: number | boolean;
  startSlot?: number }): StandardConfiguration {
  return { track: race.trackId, kart: race.kart, region: race.region ?? "国服", speed: race.speed ?? 7,
    resourceVersion: STANDARD_RESOURCE, personalNitro: !(race.booster === true || race.booster === 1), startSlot: race.startSlot ?? 0 };
}

/**
 * Reads a 키 입력 JSON: a standard file (with or without the diagnostic extensions), or an export older than the
 * standard (held keys per tick, no events, no sourceConfiguration), which still replays and says so in `problems`.
 *
 * What a file must have is checked strictly. A diagnostic extension that is malformed is left out and named in
 * `warnings` instead: the game's AI 랭킹 never reads the extensions, and a file it accepts has to load here too.
 * Never evaluates imported content.
 */
export function parseTrajectory(value: unknown): Trajectory {
  const data = value as any;
  const fail = (message: string): never => { throw new Error(message); };
  const warnings: string[] = [];
  if (!data || data.format !== STANDARD_FORMAT) fail("키 입력 JSON(kart-ai-live-trajectory-v1)을 선택해 주세요.");
  const r = data.race, t = data.timing;
  if (!r || !/^[A-Za-z0-9_-]+$/.test(r.trackId ?? "") || !Number.isSafeInteger(r.kart?.itemId) || r.kart.itemId < 0 ||
      !Number.isSafeInteger(r.laps) || r.laps < 1)
    fail("JSON에 유효한 트랙, 카트 또는 랩 수가 없습니다.");
  if (!isStandardTick(t?.tickMs)) fail(`지원하지 않는 물리 틱 길이입니다(틱당 ${STANDARD_TICKS_MS.join(" 또는 ")} ms여야 함).`);
  if (!Array.isArray(data.ticks) || !data.ticks.length || data.ticks.length > 200000) fail("JSON의 틱 기록이 비어 있거나 너무 깁니다.");
  const source = data.conversion?.sourceConfiguration;
  if (source !== undefined) {
    // A file that names its race twice has to name the same race: nothing downstream may pick the other one.
    if (!isObject(source) || typeof source.track !== "string" || source.track.toLowerCase() !== r.trackId.toLowerCase() ||
        source.kart !== r.kart.itemId || typeof source.personalNitro !== "boolean" || !isInteger(source.speed, 0, 9) ||
        !isInteger(source.startSlot, 0, 8) || typeof source.region !== "string" || !source.region)
      fail("JSON의 conversion.sourceConfiguration이 올바르지 않거나 race의 트랙·카트와 일치하지 않습니다.");
  }
  const hasEdges = data.ticks.some((tick: any) => tick?.edges !== undefined);

  // The diagnostic extensions.
  const none = { equipped: false, itemId: null as number | null };
  let pet = r.flyingPet ?? none;
  if (typeof pet.equipped !== "boolean" || (pet.equipped ? !Number.isSafeInteger(pet.itemId) || pet.itemId <= 0 : pet.itemId !== null)) {
    warnings.push("플라잉 펫 설정이 올바르지 않아 미장착으로 처리합니다"); pet = none;
  }
  let repeat = t.repeat ?? 1;
  if (!Number.isSafeInteger(repeat) || repeat < 1) { warnings.push("timing.repeat가 올바르지 않아 무시했습니다"); repeat = 1; }
  if (t.actionGranularity !== undefined && t.actionGranularity !== "per-physics-tick") warnings.push("timing.actionGranularity가 물리 틱 단위가 아니므로 무시하고 틱별 기록으로 읽습니다");
  if (r.ticks !== undefined && r.ticks !== data.ticks.length) warnings.push("race.ticks가 실제 틱 수와 일치하지 않아 실제 틱 수를 기준으로 처리합니다");
  let timed = r.raceMs !== undefined;
  if (timed && (!Number.isFinite(r.raceMs) || r.raceMs < 0)) { warnings.push("race.raceMs가 올바르지 않아 무시했습니다"); timed = false; }
  const validRow = (row: unknown): row is number[] => Array.isArray(row) && row.length === 11 && row.every(Number.isFinite);
  let hasState = data.start !== undefined || data.ticks.some((tick: any) => tick?.state !== undefined);
  if (hasState && !(validRow(data.start) && data.ticks.every((tick: any) => validRow(tick?.state)))) {
    warnings.push("차량 상태 기록이 불완전하거나 올바르지 않아 무시했습니다(리플레이 시 틱별 대조 생략)"); hasState = false;
  }
  let build: string | undefined = r.build === undefined || r.build === "" ? undefined : r.build;
  if (build !== undefined && (typeof build !== "string" || !/^[A-Za-z0-9]{1,128}$/.test(build))) {
    warnings.push("튜닝 코드 race.build가 올바르지 않아 무시하고 순정 카트로 처리합니다"); build = undefined;
  }
  if (r.dualBoostAuto !== undefined && typeof r.dualBoostAuto !== "boolean") warnings.push("race.dualBoostAuto는 true 또는 false여야 합니다. 무시하고 파일 출처에 따라 판단합니다");
  let keysMismatch = false, actionInvalid = false;

  const held = Object.fromEntries(REPLAY_KEYS.map(key => [key, false])) as unknown as DriverKeys;
  const ticks = data.ticks.map((tick: any, i: number) => {
    if (!tick || tick.tick !== i || tick.timeMs !== i * t.tickMs) fail(`${i + 1}번째 틱의 시간이 올바르지 않습니다.`);
    const keysOk = !!tick.keys && typeof tick.keys === "object" && REPLAY_KEYS.every(key => typeof tick.keys[key] === "boolean");
    let edges: ReplayEdge[] | undefined;
    if (hasEdges) {
      if (!Array.isArray(tick.edges) || tick.edges.length > 1024) fail(`${i + 1}번째 틱의 키 입력 이벤트가 올바르지 않습니다.`);
      edges = tick.edges.map((edge: any) => {
        if (!edge || !STANDARD_ACTIONS.includes(edge.action) || typeof edge.down !== "boolean")
          fail(`${i + 1}번째 틱에 지원하지 않는 키 입력 이벤트가 포함되어 있습니다.`);
        const key = EDGE_KEY[edge.action];
        if (key) held[key] = edge.down;
        return { action: edge.action, down: edge.down };
      });
      // The events are what is replayed; held keys beside them are a convenience that must not say otherwise.
      if (tick.keys !== undefined && (!keysOk || REPLAY_KEYS.some(key => held[key] !== tick.keys[key]))) keysMismatch = true;
    } else if (!keysOk) fail(`${i + 1}번째 틱에 키 입력 이벤트(edges)와 키 유지 상태(keys)가 모두 없습니다.`);
    const keys = Object.fromEntries(REPLAY_KEYS.map(key => [key, hasEdges ? held[key] : tick.keys[key]])) as unknown as DriverKeys;
    let action = tick.action;
    if (action !== undefined && (!Number.isSafeInteger(action) || action < 0)) { actionInvalid = true; action = undefined; }
    return { keys, action: action ?? actionOf(keys), state: hasState ? [...tick.state] : undefined, edges };
  });
  if (keysMismatch) warnings.push("키 유지 상태(keys)와 키 입력 이벤트(edges)가 일치하지 않아 키 입력 이벤트를 기준으로 처리합니다");
  if (actionInvalid) warnings.push("일부 동작 번호(action)가 올바르지 않아 키 입력 기준으로 다시 계산했습니다");
  // New exports carry the actual page configuration. Older exports can still be replayed, with a visible note.
  let environment: Trajectory["environment"];
  if (data.environment != null) {
    const { tuning, rules } = data.environment;
    if (!tuning || typeof tuning !== "object" || Array.isArray(tuning) ||
        Object.values(tuning).some(v => typeof v !== "boolean" && (typeof v !== "number" || !Number.isFinite(v))) ||
        !rules?.shape || ["rawHalfWidth", "rawHalfLength", "scaleX", "scaleY", "rawHeight"].some(k => !Number.isFinite(rules.shape[k])) ||
        !rules.clipMs || typeof rules.clipMs !== "object" || Object.values(rules.clipMs).some(v => typeof v !== "number" || !Number.isFinite(v)) ||
        !rules.visual || !Number.isFinite(rules.visual.autoChargeLowSpeed) || !Number.isFinite(rules.visual.transformTime) ||
        typeof rules.visual.isTransformAutoCharge !== "boolean") warnings.push("차량 파라미터 기록이 불완전하여 무시했습니다(리플레이 시 차량 파라미터 대조 생략)");
    else environment = { tuning: { ...tuning }, rules };
  }
  const raceMs = timed ? r.raceMs : (ticks.length - 1) * t.tickMs;
  // The race fields of exports older than the standard: the trainer's own (speed, booster), else the solo CN-server standard race.
  const speed = source?.speed ?? (isInteger(r.speed, 0, 9) ? r.speed : 7);
  const booster = source ? +!source.personalNitro : r.booster === 1 || r.mode === "组队" ? 1 : 0;
  return { mode: "replay", track: r.trackId, name: String(r.trackName || r.trackId), kart: r.kart.itemId,
    kartName: String(r.kart.name || `카트 ${r.kart.itemId}`), laps: r.laps, tickMs: t.tickMs, repeat,
    seconds: (raceMs + t.tickMs) / 1000, raceMs, timed, flyingPet: { ...pet },
    region: source?.region ?? String(r.speedVersion ?? "国服"), speed, booster, startSlot: source?.startSlot ?? 0, build,
    dualBoostAuto: dualBoostAuto(data),
    problems: standardProblems(data), warnings, start: hasState ? [...data.start] : undefined, ticks, environment };
}

/**
 * An export older than the standard as a standard file: the key events are worked out from the held keys, in the
 * order the page dispatched them, and the race is written into conversion.sourceConfiguration. The diagnostic
 * extensions stay as they were. A file that already is a standard file comes back unchanged.
 */
export function upgradeTrajectory(value: unknown): any {
  const parsed = parseTrajectory(value), data = value as any;
  if (!parsed.problems.length) return data;
  let before: Partial<DriverKeys> = {};
  const ticks = data.ticks.map((tick: any, i: number) => {
    const edges = parsed.ticks[i]!.edges ?? edgesBetween(before, parsed.ticks[i]!.keys);
    before = parsed.ticks[i]!.keys;
    return { ...tick, edges };
  });
  // A virtual training map (rl/virtual_walls.py: <base track>-vw-<name>) is its base track plus air walls; the game has the base track.
  const virtual = /^([A-Za-z0-9][A-Za-z0-9_-]*)-vw-([A-Za-z0-9_-]{1,32})$/.exec(parsed.track);
  const trackId = virtual ? virtual[1]! : parsed.track;
  const race = virtual ? { ...data.race, trackId, trainingMap: data.race.trainingMap ?? parsed.track } : data.race;
  const source = data.conversion?.sourceConfiguration;
  const upgraded = { ...data, race, conversion: { ...data.conversion, sourceConfiguration: source ? { ...source, track: trackId } :
    standardConfiguration({ trackId, kart: parsed.kart, region: parsed.region, speed: parsed.speed,
      booster: parsed.booster, startSlot: parsed.startSlot }) }, ticks };
  const left = standardProblems(upgraded);
  if (left.length) throw new Error(`이 키 입력 파일을 표준 형식으로 업그레이드할 수 없습니다: ${left.join("; ")}`);
  return upgraded;
}

/**
 * The standard core of a file, without the diagnostic extensions: what the game's AI 랭킹 reads, and nothing else.
 * The core cannot say that its keys count on the automatic dual booster, and the AI 랭킹 would drive such keys
 * differently, so a file that does is refused: bench/fingering-dual-boost.ts puts the taps into it first.
 */
export function standardCore(value: unknown): any {
  if (dualBoostAuto(value)) throw new Error(AUTO_DUAL_BOOST_TEXT);
  const data = upgradeTrajectory(value), source = data.conversion.sourceConfiguration;
  return { format: STANDARD_FORMAT, timing: { tickMs: data.timing.tickMs },
    conversion: { sourceConfiguration: { track: source.track, kart: source.kart, region: source.region, speed: source.speed,
      resourceVersion: source.resourceVersion, personalNitro: source.personalNitro, startSlot: source.startSlot } },
    race: { trackId: data.race.trackId, kart: { itemId: data.race.kart.itemId }, laps: data.race.laps },
    ticks: data.ticks.map((tick: any) => ({ tick: tick.tick, timeMs: tick.timeMs,
      edges: tick.edges.map((edge: any) => ({ action: edge.action, down: edge.down })) })) };
}

/** Advance once per physics tick, independently of the model's decision repeat interval. */
export class TrajectoryDriver {
  ticks = 0;
  action = 0;
  edges?: ReplayEdge[];
  constructor(readonly recording: Trajectory) {}
  beforeTick(): DriverKeys {
    const tick = this.recording.ticks[this.ticks];
    if (!tick) throw new Error("키 입력 기록 재생이 완료되었습니다.");
    this.ticks++;
    this.action = tick.action;
    this.edges = tick.edges;
    return tick.keys;
  }
  afterTick(_v: unknown): void {}
}

/**
 * Drives a KartEnv (bench/kartenv.ts) with a file's ordered key events instead of held keys, so pulses inside one
 * tick survive. Set `edges` before each env.step(); `held` is what the events have left pressed.
 * When the env has put the kart back on the road (its rescue forgets the keyboard), the held keys are pressed
 * again the way the env's own key handling does, which is how the run that wrote the file went.
 */
export function driveByEdges(env: any): { edges: ReplayEdge[]; readonly held: DriverKeys } {
  const held = Object.fromEntries(REPLAY_KEYS.map(key => [key, false])) as unknown as DriverKeys;
  const applyKeys = env.applyKeys.bind(env);
  const drive = { edges: [] as ReplayEdge[], held };
  let rescues = env.rescues ?? 0;
  env.applyKeys = () => {
    for (const edge of drive.edges) {
      if (edge.action === RESET_ACTION && edge.down)
        throw new Error("이 키 입력 파일에는 리셋 키(R) 입력이 포함되어 있습니다. 로컬 시뮬레이션 환경에서는 수동 리셋을 지원하지 않으므로 게임 내 AI 랭킹에서 실행해 주세요.");
      const key = EDGE_KEY[edge.action];
      if (key) held[key] = edge.down;
    }
    if ((env.rescues ?? 0) !== rescues) { rescues = env.rescues; applyKeys(held); return; }
    env.acc.dispatch(drive.edges, (effect: any) => env.route(effect));
    env.held = { ...held };
  };
  return drive;
}

/** State is diagnostic only: replay always drives through keys, never teleports the kart. */
export function trajectoryDifference(actual: number[], expected: number[]): string | undefined {
  const position = Math.hypot(...actual.slice(0, 3).map((v, i) => v - expected[i]!));
  const velocity = Math.hypot(...actual.slice(3, 6).map((v, i) => v - expected[i + 3]!));
  if (position > 0.01 || velocity > 0.01 || Math.abs(actual[6]! - expected[6]!) > 0.0001 ||
      actual.slice(7, 10).some((v, i) => v !== expected[i + 7]))
    return `위치 차이 ${position.toFixed(3)} m, 속도 차이 ${velocity.toFixed(3)} m/s`;
  return undefined;
}

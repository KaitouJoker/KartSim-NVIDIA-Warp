// The simulation/viewer boundary. Keep native physics and rendering out of this module.
export const FORMAT = 'kart-race';
export const VERSION = 1;
// The merged KSV start slot is a one-byte field, so 256 is the file-format
// ceiling rather than the old eight-racer game-client limit.
export const MAX_PARTICIPANTS = 256;
export const COLUMNS = Object.freeze(('x,y,z,rightX,rightY,rightZ,upX,upY,upZ,forwardX,forwardY,forwardZ,' +
  'kmh,distance,lap,wall,boost,vx,vy,vz,steering,motorcyclePresentation,wheel0,wheel1,wheel2,wheel3,' +
  'rawSteer,tireTransient,boosterState,forwardSpeed,instantAccelerationActive,landingSequence,collisionSequence,' +
  'collisionStrength,visualScaleMode,dualMode,scaleX,scaleY,scaleZ,draftCharging,draftCharge,draftBurst,' +
  'draftMultiplier,draftCount,draftCooldownMs,drifting,dualBoosterState,landingShockStrength').split(','));
export const S = Object.freeze(Object.fromEntries(COLUMNS.map((name, index) => [name, index])));
export const CONTINUOUS = new Set(COLUMNS.flatMap((_, i) => i < 14 || (i >= 17 && i <= 25) ||
  i === S.forwardSpeed || (i >= S.scaleX && i <= S.scaleZ) ? [i] : []));

/** Optional recorded driving input. Bit i of a mask is INPUT_KEYS[i]. */
export const INPUT_KEYS = Object.freeze(['up', 'down', 'left', 'right', 'drift', 'boost', 'exceed']);
export const keyMask = keys => INPUT_KEYS.reduce((mask, key, bit) => keys?.[key] ? mask | 1 << bit : mask, 0);

/** One racer's held keys as a change list: [tick, mask] holds from that physics tick until the next entry. */
export class InputRecorder {
  changes = [];
  held = 0;
  /** Call once per physics tick (or once per decision), in order, with the keys held during it. */
  hold(tick, mask) {
    if (mask === this.held) return;
    this.held = mask;
    this.changes.push([tick, mask]);
  }
}

const integer = (v, min = 0) => Number.isSafeInteger(v) && v >= min;
const positive = v => Number.isFinite(v) && v > 0;
const fail = text => { throw Error(`경기 데이터가 올바르지 않습니다: ${text}`); };
const requireValue = (condition, text) => { if (!condition) fail(text); };

export function trackAssetPath(trackId) {
  const reverse = /_rvs$/i.test(trackId);
  return `track_/${reverse ? trackId.slice(0, -4) : trackId}/${reverse ? 'track_rvs.1s' : 'track.1s'}`;
}

/** One compatibility boundary for the original 48-column experiment files. */
export function importLegacyReplay(old) {
  requireValue(old?.track === 'village_R01' && old.replay?.sampleMs === 32 && old.tickMs === 16,
    '구버전 리플레이는 village_R01, 16 ms 물리 스텝, 32 ms 샘플링이 필요합니다');
  requireValue(old.replay.columns === COLUMNS.join(','), '구버전 리플레이에 전체 48개 상태 열이 누락되었습니다. 다시 생성해 주세요');
  return {
    format: FORMAT, version: VERSION,
    metadata: { track: { id: old.track, name: '빌리지 고가의 질주', asset: trackAssetPath(old.track) },
      laps: 2, tickMs: old.tickMs, ticks: old.ticks, presentationOffsetMs: 10480,
      kart: { id: old.kart ?? 0, name: '연습용 카트 V1', chargeBoostBySpeed: old.audio?.chargeBoostBySpeed ?? 350 },
      rules: { collisions: !!old.collisions, slipstream: { enabled: !!old.slipstream?.enabled,
        chargeMs: old.slipstream?.chargeMs ?? 2500, cooldownMs: old.slipstream?.cooldownMs ?? 3000 } } },
    participants: Array.from({ length: 8 }, (_, slot) => ({ slot, id: `ai-${slot + 1}`, name: `AI ${slot + 1}`,
      model: { source: old.driver ?? '', sha256: old.sources?.driverSha256 ?? '' } })),
    state: { columns: [...COLUMNS] },
    frames: old.replay.frames.map((cars, i) => ({ tick: Math.min(old.ticks, i * 2), cars })),
    standings: old.standings,
    events: (old.slipstream?.events ?? []).map(event => ({ type: 'slipstream-burst', slot: event.slot,
      timeMs: event.raceMs })),
    provenance: { ...old.sources, importedFrom: 'race-probe-legacy' },
    statistics: { contacts: old.contacts, wallSeconds: old.wallSeconds },
  };
}

/** Validate once on ingestion, never in the animation loop. Unknown versions fail closed. */
export function readRace(input) {
  const race = input?.format === undefined ? importLegacyReplay(input) : input;
  requireValue(race.format === FORMAT && race.version === VERSION, '지원하지 않는 형식 또는 버전입니다');
  const meta = race.metadata;
  const expectedAsset = trackAssetPath(meta?.track?.id ?? '');
  const legacyReverseAsset = `track_/${meta?.track?.id ?? ''}/track.1s`;
  requireValue(meta && /^[a-z0-9_-]+$/i.test(meta.track?.id ?? '') &&
    (meta.track.asset === expectedAsset || meta.track.asset === legacyReverseAsset) &&
    typeof meta.track.name === 'string', '트랙 정보');
  requireValue(integer(meta.laps, 1) && positive(meta.tickMs) && integer(meta.ticks, 1) &&
    Number.isFinite(meta.presentationOffsetMs), '랩 수 또는 타이머');
  requireValue(integer(meta.kart?.id) && typeof meta.kart.name === 'string' &&
    Number.isFinite(meta.kart.chargeBoostBySpeed), '카트 정보');
  requireValue(meta.audio === undefined || typeof meta.audio?.collisionEvents === 'boolean', '사운드 이벤트 기능');
  requireValue(typeof meta.rules?.collisions === 'boolean' && typeof meta.rules.slipstream?.enabled === 'boolean' &&
    positive(meta.rules.slipstream.chargeMs) && positive(meta.rules.slipstream.cooldownMs), '경기 규칙');
  requireValue(meta.rules.catchup === undefined || typeof meta.rules.catchup === 'boolean', '추격 보정 스위치');
  const roster = race.participants;
  requireValue(Array.isArray(roster) && roster.length >= 1 && roster.length <= MAX_PARTICIPANTS,
    `1~${MAX_PARTICIPANTS}명의 참가자만 지원합니다`);
  const ids = new Set();
  roster.forEach((racer, slot) => {
    requireValue(racer.slot === slot && typeof racer.id === 'string' && racer.id.length > 0 && !ids.has(racer.id) &&
      typeof racer.name === 'string' && racer.name.trim().length > 0 && racer.name.length <= 64, '참가자 ID, 이름 또는 순서');
    ids.add(racer.id);
  });
  requireValue(Array.isArray(race.state?.columns) && race.state.columns.length === COLUMNS.length &&
    race.state.columns.every((column, i) => column === COLUMNS[i]), '상태 열 정의');
  requireValue(Array.isArray(race.frames) && race.frames.length >= 2, '경기 프레임 누락');
  let last = -1;
  for (const frame of race.frames) {
    requireValue(integer(frame.tick) && frame.tick > last && frame.tick <= meta.ticks, '프레임 시간은 엄격히 증가해야 합니다');
    last = frame.tick;
    requireValue(Array.isArray(frame.cars) && frame.cars.length === roster.length && frame.cars.every(row =>
      Array.isArray(row) && row.length === COLUMNS.length && row.every(Number.isFinite)), '프레임 참가자 수 또는 상태 값');
    requireValue(frame.catchup === undefined || (meta.rules.catchup === true && Array.isArray(frame.catchup) &&
      frame.catchup.length === roster.length && frame.catchup.every(state => state &&
        Number.isFinite(state.gap) && state.gap >= 0 && Number.isFinite(state.drag) &&
        state.drag >= Math.fround(.85) && state.drag <= 1 && Number.isFinite(state.steering) &&
        state.steering >= Math.fround(.95) && state.steering <= 1)), '프레임 추격 보정 상태');
  }
  requireValue(race.frames[0].tick === 0 && last === meta.ticks, '프레임은 경기 시작점과 종료점을 모두 포함해야 합니다');
  // Recordings made before key capture, and KSV imports, simply have no `inputs`.
  if (race.inputs !== undefined) {
    const inputs = race.inputs;
    requireValue(Array.isArray(inputs?.keys) && inputs.keys.length === INPUT_KEYS.length &&
      inputs.keys.every((key, i) => key === INPUT_KEYS[i]) && Array.isArray(inputs.slots) &&
      inputs.slots.length === roster.length &&
      (inputs.tickMs === undefined || positive(inputs.tickMs)) &&
      (inputs.ticks === undefined || integer(inputs.ticks)), '키 입력 기록 정의');
    const inputTicks = inputs.ticks ?? meta.ticks;
    for (const record of inputs.slots) {
      if (record === null) continue; // This racer's keys were not recorded.
      requireValue(record && (record.repeat === undefined || integer(record.repeat, 1)) &&
        Array.isArray(record.changes), '키 입력 기록');
      let tick = -1;
      for (const change of record.changes) {
        requireValue(Array.isArray(change) && change.length === 2 && integer(change[0]) && change[0] > tick &&
          change[0] <= inputTicks && integer(change[1]) && change[1] < 1 << INPUT_KEYS.length, '키 입력 기록의 시간 또는 키 값');
        tick = change[0];
      }
    }
  }
  const slots = new Set();
  requireValue(Array.isArray(race.standings) && race.standings.length === roster.length, '참가자 결과 누락');
  const outcomes = ['finished', 'fell', 'stuck', 'timeout'];
  race.standings.forEach((row, i) => {
    requireValue(integer(row.slot) && row.slot < roster.length && !slots.has(row.slot) && row.rank === i + 1 &&
      outcomes.includes(row.outcome) && (row.outcome === 'finished' ? Number.isFinite(row.raceMs) && row.raceMs >= 0 &&
        row.raceMs <= meta.ticks * meta.tickMs : row.raceMs === null), '결과 순서 또는 완주 시간');
    slots.add(row.slot);
  });
  requireValue(Array.isArray(race.events) && race.events.every(event =>
    (event.type === 'slipstream-burst' || (event.type === 'collision' &&
      ['wall', 'kart'].includes(event.kind) && positive(event.strength))) &&
    integer(event.slot) && event.slot < roster.length && Number.isFinite(event.timeMs) &&
    event.timeMs >= 0 && event.timeMs <= meta.ticks * meta.tickMs), '이벤트');
  return race;
}

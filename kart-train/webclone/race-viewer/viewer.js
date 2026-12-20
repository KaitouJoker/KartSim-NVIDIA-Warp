import { Box3, Group, Mesh, MeshBasicMaterial,
  PerspectiveCamera, RingGeometry, Scene,
  SRGBColorSpace, Vector3, WebGLRenderer, Matrix4, Frustum, Sphere } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Sw, Tr, U1 } from '@game/generated/library.js';
import { ha, e4, yo, jm, f5, Hn, Ol } from '@game/generated/formats.js';
import { ul } from '@game/generated/vehicle.js';
import { _L } from '@game/generated/world.js';
import { installWorldOverrides } from '@game/world/install.ts';
import { loadLegacyResourceBundle } from '@game/resources/legacy-adapter.ts';
import { resolveOpfsStorage } from './memory-opfs.mjs';
import { START_OBSTACLE_PHASE_MS } from '@game/timeattack/lifecycle.ts';
import { loadRaceKarts, updateNativeKart, renderNativeKart } from './native-kart.js';
import { FULL_DETAIL_KARTS, kartDetail, renderPixelRatio } from './detail-policy.mjs';
import { RaceExtras } from './kart-extras.js';
import { RaceAudio } from './race-audio.js';
import { ReplaySource } from './replay-source.mjs';
import { FrameMetrics } from './frame-metrics.mjs';
import { resolveTrackAsset } from './track-asset.mjs';
import { DEFAULT_CAMERA_MODE, restoreSpectatorCamera } from './camera-mode.mjs';
import { MECHANIC_LANES, boosterLabel, buildMechanicTrack, mechanicFlags, miniWindowAt,
  motionOf, nextEvent, segmentAt } from './mechanic-track.mjs';
import { KeyHud } from './key-hud.js';
import { S } from '../race/race-format.mjs';

const $ = id => document.getElementById(id);
const profiling = new URLSearchParams(location.search).has('profile');
const embedded = new URLSearchParams(location.search).get('embed') === '1';
document.body.classList.toggle('embed-mode', embedded);
const frameMetrics = profiling ? new FrameMetrics($('render-stats')) : undefined;
const COLORS = ['#a9e785', '#7bbaf4', '#f4ae78', '#d3a0ef', '#80d5c9', '#ed92a8', '#d9cb7b', '#b2c5d3',
  '#ff7b6e', '#79c0ff', '#ffd166', '#c792ea', '#4dd0b1', '#ff9f43', '#b0ff6a', '#e0aaff'];
let replay, map, world, renderer, camera, controls, scenery, overlay, vehicles, driveCamera;
let elapsed = -3, playing = true, selected = 0, speed = 1, mode = DEFAULT_CAMERA_MODE, previousNow;
let width = 0, height = 0, rendered = 0, cameraSnap = true, uiClock = -1, renderError;
let rows = [], current = [], totalSeconds, trackBounds;
let redraw = true, viewportSize = { width: 1, height: 1 };
let nativeCars, raceAudio, extras;
let raceSource, meta, participants;
let soundWanted = embedded;
const readBoolPref = (key, fallback) => {
  try {
    const saved = localStorage.getItem(key);
    return saved === null ? fallback : saved === '1';
  } catch { return fallback; }
};
const writeBoolPref = (key, enabled) => {
  try { localStorage.setItem(key, enabled ? '1' : '0'); } catch {}
};
let shadowEnabled = readBoolPref('raceViewer.shadow', false);
let boostBlurEnabled = readBoolPref('raceViewer.boostBlur', false);
let mechanicVisible = true, mechanicTrack, mechanicSlot = -1;
let mechanicPreviousRow, mechanicPreviousTime;
let mechanicClock = -1, mechanicWatched = 0, mechanicCatchup;
let mechanicPulse = '', mechanicPulseUntil = 0;
let mechanicChipElements = new Map();
let mechanicElements;
let keyHud;
const racerName = slot => participants[slot]?.name ?? `라이더 ${slot + 1}`;
const presentationTime = () => meta.presentationOffsetMs + Math.max(0, elapsed) * 1000;
let cleanView = false, nativeFullscreen = false;
const namePosition = new Vector3(), nameRay = new Vector3(), carPosition = new Vector3();
let highlightIndex = -1;
const cameraPosition = new Vector3(), cameraTarget = new Vector3(), rotation = new Matrix4();
const basisRight = new Vector3(), basisUp = new Vector3(), basisForward = new Vector3();
const carFrustum = new Frustum(), viewProjection = new Matrix4(), carSphere = new Sphere(new Vector3(), 8);
const progress = (title, detail = '') => { $('load-title').textContent = title; $('load-detail').textContent = detail; };
const formatTime = seconds => {
  const ms = Math.max(0, Math.round(seconds * 1000));
  return `${String(Math.floor(ms / 60000)).padStart(2, '0')}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}.${String(ms % 1000).padStart(3, '0')}`;
};

function kart(slot) {
  const root = new Group();
  const material = color => new MeshBasicMaterial({ color });
  const ring = new Mesh(new RingGeometry(1.65, 1.82, 40), material(COLORS[slot]));
  ring.rotation.x = -Math.PI / 2; ring.position.y = .12; ring.visible = slot === selected; root.add(ring);
  const label = document.createElement('span'); label.className = 'racer-name';
  label.textContent = racerName(slot); label.dataset.slot = slot; label.hidden = true;
  $('racer-names').append(label);
  root.userData = { ring, label };
  return root;
}

function updateNames() {
  const scale = Math.max(.8, Math.min(1.3, height / 900));
  vehicles.forEach((car, slot) => {
    const row = current[slot], label = car.userData.label;
    // Anchor above the rider in world space, then draw sharp outlined text in screen space.
    namePosition.set(row[S.x] + row[S.upX] * 2.7, row[S.y] + row[S.upY] * 2.7, row[S.z] + row[S.upZ] * 2.7);
    nameRay.subVectors(namePosition, camera.position);
    const distance = nameRay.length();
    namePosition.project(camera);
    label.hidden = namePosition.z < -1 || namePosition.z > 1 ||
      Math.abs(namePosition.x) > 1.05 || Math.abs(namePosition.y) > 1.05 || (mode !== 'overview' && distance > 220);
    // Cull first; querying a far-away car can otherwise walk the entire track's spatial grid.
    if (!label.hidden && mode !== 'overview')
      label.hidden = world.surface.queryBest(camera.position, nameRay, true) < .98;
    if (label.hidden) return;
    const size = 18 * scale * Math.max(.75, Math.min(1, 35 / Math.max(1, distance)));
    const fontSize = `${Math.round(size * 10) / 10}px`, zIndex = String(Math.max(0, 10000 - Math.round(distance)));
    if (label.style.fontSize !== fontSize) label.style.fontSize = fontSize;
    label.style.transform = `translate(${(namePosition.x + 1) * width / 2}px,${(1 - namePosition.y) * height / 2}px) translate(-50%,-100%)`;
    if (label.style.zIndex !== zIndex) label.style.zIndex = zIndex;
  });
}

function setCleanView(enabled) {
  redraw = true;
  cleanView = enabled;
  document.body.classList.toggle('game-fullscreen', enabled);
  $('fullscreen').setAttribute('aria-pressed', String(enabled));
  $('fullscreen').textContent = enabled ? '전체 화면 종료' : '전체 화면';
  $('race-stage').focus({ preventScroll: true });
}

async function toggleFullscreen() {
  const stage = $('race-stage');
  if (cleanView) {
    try { if (document.fullscreenElement === stage) await document.exitFullscreen(); }
    catch { /* Escape may already have exited the browser's fullscreen. */ }
    setCleanView(false);
    return;
  }
  setCleanView(true);
  // Embedded browsers may forbid native fullscreen; the same clean view still fills the tab.
  try { await stage.requestFullscreen?.(); } catch { /* Keep the tab-sized game view. */ }
}

function finished(slot) { return raceSource.finished(slot, elapsed); }

function ranking() {
  const finishTimes = raceSource.finishTimes;
  return current.map((data, slot) => ({ slot, distance: elapsed < 0 ? -slot : data[S.distance], finished: finished(slot), ms: finishTimes.get(slot) }))
    .sort((a, b) => a.finished && b.finished ? a.ms - b.ms || a.slot - b.slot
      : a.finished ? -1 : b.finished ? 1 : b.distance - a.distance || a.slot - b.slot);
}

function watchedSlot() { return mode === 'leader' ? ranking()[0].slot : selected; }

const MECHANIC_CHIPS = Object.freeze([
  ['drift', '드리프트'], ['miniOpportunity', '순간 부스터 가능'], ['mini', '순간 부스터 중'], ['boost', '부스터'],
  ['dualReady', '더블 부스터 가능'], ['dual', '더블 부스터 중'], ['exceed', '익시드'], ['draftCharge', '드래프트 충전'],
  ['draftBurst', '드래프트 발동'], ['wall', '벽 충돌'], ['catchup', '추격'], ['start', '스타트'],
]);
const MECHANIC_EVENT_LABELS = Object.freeze({
  start: '스타트 부스터', miniReady: '순간 부스터 가능', mini: '순간 부스터 시작', dualReady: '더블 부스터 가능',
  dual: '더블 부스터', exceed: '익시드', draftCharge: '드래프트 충전', draft: '드래프트 발동', wall: '벽 충돌',
});
const clampPercent = value => Math.max(0, Math.min(100, value));

function resetMechanicMotion() {
  mechanicPreviousRow = undefined;
  mechanicPreviousTime = undefined;
  mechanicPulse = '';
  mechanicPulseUntil = 0;
}

function setShadowEnabled(enabled) {
  shadowEnabled = Boolean(enabled);
  writeBoolPref('raceViewer.shadow', shadowEnabled);
  const btn = $('shadow-toggle');
  if (btn) {
    btn.setAttribute('aria-pressed', String(shadowEnabled));
    btn.textContent = shadowEnabled ? '그림자: 켜짐' : '그림자: 꺼짐';
  }
  if (!shadowEnabled) nativeCars?.forEach(car => car.shadow?.hide?.());
  redraw = true;
}

function setBoostBlurEnabled(enabled) {
  boostBlurEnabled = Boolean(enabled);
  writeBoolPref('raceViewer.boostBlur', boostBlurEnabled);
  const btn = $('blur-toggle');
  if (btn) {
    btn.setAttribute('aria-pressed', String(boostBlurEnabled));
    btn.textContent = boostBlurEnabled ? '부스터 번짐: 켜짐' : '부스터 번짐: 꺼짐';
  }
  if (!boostBlurEnabled) extras?.cars?.forEach(own => own.blur?.reset?.());
  redraw = true;
}

function setMechanicVisible(enabled) {
  mechanicVisible = enabled;
  if (!mechanicElements) return;
  const available = !!mechanicTrack;
  mechanicElements.hud.hidden = !enabled || !available;
  mechanicElements.rail.hidden = !enabled || !available;
  mechanicElements.toggle.setAttribute('aria-pressed', String(enabled));
  mechanicElements.toggle.textContent = enabled ? '메커니즘 숨기기' : '메커니즘 표시';
  mechanicElements.toggle.title = `M 키로 숨겨진 메커니즘 HUD 및 타임라인 ${enabled ? '숨기기' : '표시'}`;
}

function renderMechanicRail() {
  if (!mechanicElements || !mechanicTrack) return;
  mechanicElements.rail.style.setProperty('--mechanic-lanes', String(MECHANIC_LANES.length));
  const duration = Math.max(.001, mechanicTrack.duration || totalSeconds || 1);
  const labels = document.createDocumentFragment();
  for (const lane of MECHANIC_LANES) {
    const label = document.createElement('span');
    label.textContent = lane.label;
    label.title = lane.opportunity
      ? `${lane.label}: 기회/준비 구간`
      : `${lane.label} 발생 구간`;
    labels.append(label);
  }
  mechanicElements.labels.replaceChildren(labels);

  const lanes = document.createDocumentFragment();
  for (const lane of MECHANIC_LANES) {
    const track = document.createElement('div');
    track.className = 'mechanic-rail-track';
    track.dataset.lane = lane.key;
    track.title = `${lane.label}: ${mechanicTrack.lanes[lane.key].length}구간${lane.opportunity ? ' (기회 창)' : ''}`;
    for (const segment of mechanicTrack.lanes[lane.key]) {
      const band = document.createElement('i');
      band.className = `mechanic-band${lane.opportunity ? ' is-opportunity' : ''}` +
        `${segment.triggered ? ' is-spent' : ''}`;
      const left = segment.start / duration * 100, width = (segment.end - segment.start) / duration * 100;
      band.style.left = `${left}%`;
      band.style.width = `${Math.max(.14, width)}%`;
      band.style.setProperty('--band-color', lane.color);
      if (!lane.opportunity) band.style.background = lane.color;
      const state = lane.key === 'miniOpportunity'
        ? segment.triggered ? ' · 발동됨' : ' · 미사용'
        : '';
      band.title = `${lane.label}${state} ${formatTime(segment.start)} – ${formatTime(segment.end)}`;
      track.append(band);
    }
    lanes.append(track);
  }
  mechanicElements.lanes.replaceChildren(lanes);

  const marks = document.createDocumentFragment();
  for (const event of mechanicTrack.events) {
    const mark = document.createElement('i');
    mark.className = 'mechanic-mark';
    mark.dataset.kind = event.kind;
    mark.style.left = `${event.time / duration * 100}%`;
    const strength = event.kind === 'wall' && Number.isFinite(event.strength)
      ? ` · 충격 ${event.strength.toFixed(1)}` : '';
    mark.title = `${MECHANIC_EVENT_LABELS[event.kind] ?? event.kind} ${formatTime(event.time)}${strength}`;
    marks.append(mark);
  }
  mechanicElements.marks.replaceChildren(marks);
  mechanicElements.rail.title = '타임라인 클릭 시 이동 · 각 행은 관측 가능한 메커니즘을 나타냅니다';
}

function rebuildMechanicTrack(slot) {
  mechanicTrack = buildMechanicTrack(replay, slot);
  mechanicSlot = slot;
  resetMechanicMotion();
  renderMechanicRail();
  if (mechanicElements) {
    const ksv = meta.replay?.source === 'dual-ksv';
    mechanicElements.source.textContent = ksv ? 'KSV 상태 · 기회 창 추정' : '원본 상태 · 기회 창 추정';
    mechanicElements.source.title = ksv
      ? 'KSV에는 더블 부스터 준비 필드가 없으며, 순간 부스터 가능 구간은 0.5초 규칙으로 추정합니다'
      : '원본 리플레이는 더블 부스터 준비를 기록하며, 순간 부스터 가능 구간은 0.5초 규칙으로 추정합니다';
  }
  setMechanicVisible(mechanicVisible);
}

function latestEventWithin(events, kind, seconds, within) {
  for (let index = events.length - 1; index >= 0; index--) {
    const event = events[index];
    if (event.time > seconds) continue;
    if (seconds - event.time > within) return undefined;
    if (event.kind === kind) return event;
  }
  return undefined;
}

function latestSegmentBefore(segments, seconds) {
  for (let index = segments.length - 1; index >= 0; index--)
    if (segments[index].end <= seconds) return segments[index];
  return undefined;
}

function updateMechanicPlayhead() {
  if (!mechanicElements || !mechanicTrack || !mechanicVisible) return;
  const duration = Math.max(.001, mechanicTrack.duration || totalSeconds || 1);
  mechanicElements.playhead.style.left = `${clampPercent(elapsed / duration * 100)}%`;
}

function updateMechanicHud(watched, data, catchup) {
  if (!mechanicElements || !data) return;
  if (mechanicSlot !== watched || !mechanicTrack) rebuildMechanicTrack(watched);
  const track = mechanicTrack, seconds = Math.max(0, elapsed);
  const previousSeconds = mechanicPreviousTime;
  const delta = mechanicPreviousTime === undefined ? 0 : Math.max(0, seconds - mechanicPreviousTime);
  const motion = motionOf(data, delta > 0 ? mechanicPreviousRow : undefined, delta);
  if (elapsed >= 0 && previousSeconds !== undefined && seconds > previousSeconds && seconds - previousSeconds < 1) {
    const crossed = [];
    for (let index = track.events.length - 1; index >= 0; index--) {
      const event = track.events[index];
      if (event.time > seconds) continue;
      if (event.time <= previousSeconds) break;
      crossed.push(event);
    }
    if (crossed.length) {
      crossed.reverse();
      mechanicPulse = crossed.slice(-2).map(event => {
        const strength = event.kind === 'wall' && Number.isFinite(event.strength)
          ? ` ${event.strength.toFixed(1)}` : '';
        return `${MECHANIC_EVENT_LABELS[event.kind] ?? event.kind}${strength}`;
      }).join(' + ');
      mechanicPulseUntil = performance.now() + 2200;
    }
  }
  if (elapsed >= 0) {
    mechanicPreviousRow = data.slice();
    mechanicPreviousTime = seconds;
  }
  const flags = mechanicFlags(data);
  const drift = segmentAt(track.lanes.drift, seconds);
  const miniOpportunity = miniWindowAt(track, seconds);
  const miniActive = segmentAt(track.lanes.mini, seconds);
  const wall = latestEventWithin(track.events, 'wall', seconds, .45);
  const start = latestEventWithin(track.events, 'start', seconds, 1.1);
  const catchupActive = !!catchup && catchup.drag < 1 && elapsed >= 0 && !finished(watched);
  const active = {
    drift: !!drift, miniOpportunity: !!miniOpportunity, mini: !!miniActive || flags.mini,
    boost: flags.boost, dualReady: flags.dualReady, dual: flags.dual,
    exceed: flags.exceed, draftCharge: flags.draftCharge, draftBurst: flags.draftBurst, wall: !!wall,
    catchup: catchupActive, start: !!start || flags.start,
  };
  for (const [kind, chip] of mechanicChipElements)
    chip.classList.toggle('is-active', !!active[kind] && elapsed >= 0);

  mechanicElements.speed.textContent = Math.max(0, Number(data[S.kmh]) || 0).toFixed(0);
  const acceleration = motion.acceleration;
  mechanicElements.accel.textContent = `${acceleration >= 0 ? '+' : ''}${acceleration.toFixed(1)}`;
  mechanicElements.accel.title = `종방향 속도 변화 ${acceleration.toFixed(1)} km/h/s`;
  mechanicElements.accel.classList.toggle('is-up', acceleration > 1);
  mechanicElements.accel.classList.toggle('is-down', acceleration < -1);
  mechanicElements.slip.textContent = `${motion.slipAngle >= 0 ? '+' : ''}${motion.slipAngle.toFixed(1)}°`;
  mechanicElements.slip.title = '실제 진행 방향과 차체 전방 방향 사이의 각도';
  mechanicElements.steer.textContent = `조향 ${motion.steering >= 0 ? '+' : ''}${motion.steering.toFixed(2)}`;
  mechanicElements.steer.title = '리플레이에 기록된 정규화 조향값(앞바퀴 각도와 직접 일치하지 않음)';
  const slipWidth = Math.min(50, Math.abs(motion.slipAngle) / 45 * 50);
  if (motion.slipAngle >= 0) {
    mechanicElements.slipFill.style.left = '50%';
    mechanicElements.slipFill.style.width = `${slipWidth}%`;
  } else {
    mechanicElements.slipFill.style.left = `${50 - slipWidth}%`;
    mechanicElements.slipFill.style.width = `${slipWidth}%`;
  }

  if (drift) {
    const duration = seconds - drift.start;
    mechanicElements.driftFill.style.width = `${Math.min(100, duration / 3 * 100)}%`;
    mechanicElements.driftValue.textContent = `${duration.toFixed(1)}초`;
    mechanicElements.driftFill.parentElement.title = '드리프트 지속 시간 기반 추정(리플레이에 정확한 게이지 수치는 미기록)';
  } else {
    const last = latestSegmentBefore(track.lanes.drift, seconds);
    mechanicElements.driftFill.style.width = '0%';
    mechanicElements.driftValue.textContent = last ? `직전 ${(last.end - last.start).toFixed(1)}s` : '—';
  }

  const miniOpportunityTriggered = !!miniOpportunity?.triggered &&
    Number.isFinite(miniOpportunity.trigger) && seconds >= miniOpportunity.trigger - .001;
  mechanicElements.miniOpenFill.classList.toggle('is-hit', miniOpportunityTriggered);
  if (miniOpportunity) {
    const remaining = Math.max(0, miniOpportunity.end - seconds);
    const progress = (seconds - miniOpportunity.start) / Math.max(.001, miniOpportunity.end - miniOpportunity.start);
    mechanicElements.miniOpenFill.style.width = `${clampPercent(progress * 100)}%`;
    mechanicElements.miniOpenValue.textContent = miniOpportunityTriggered
      ? '발동됨' : `남음 ${remaining.toFixed(2)}s`;
    mechanicElements.miniOpenValue.title = miniOpportunityTriggered
      ? '0.5초 순간 부스터 가능 구간이 이 시점에 발동됨(드리프트 종료 시점 기준 추정)'
      : '0.5초 순간 부스터 가능 구간, 전진 키 입력으로 발동 가능(드리프트 종료 시점 기준 추정)';
  } else {
    const recentOpen = latestSegmentBefore(track.lanes.miniOpportunity, seconds);
    const recent = recentOpen && seconds - recentOpen.end <= .35 ? recentOpen : undefined;
    mechanicElements.miniOpenFill.style.width = recent ? '100%' : '0%';
    mechanicElements.miniOpenValue.textContent = recent
      ? (recent.triggered ? '발동됨' : '미사용') : '—';
    mechanicElements.miniOpenValue.title = recent && !recent.triggered
      ? '직전 순간 부스터 가능 구간이 발동 없이 종료됨' : '';
  }
  mechanicElements.miniFill.classList.toggle('is-hit', !!miniActive || flags.mini);
  if (miniActive) {
    const progress = (seconds - miniActive.start) / Math.max(.001, miniActive.end - miniActive.start);
    mechanicElements.miniFill.style.width = `${clampPercent(progress * 100)}%`;
    mechanicElements.miniValue.textContent = `${Math.max(0, seconds - miniActive.start).toFixed(2)}s`;
    mechanicElements.miniValue.title = '순간 부스터 진행 중(리플레이 활성 상태 기준, 인게임에서 전진 키를 떼면 취소 가능)';
  } else {
    const recentMini = latestEventWithin(track.events, 'mini', seconds, .35);
    mechanicElements.miniFill.style.width = recentMini ? '100%' : '0%';
    mechanicElements.miniValue.textContent = recentMini ? '방금 발동' : '—';
    mechanicElements.miniValue.title = '';
  }

  const notes = [];
  if (elapsed < 0) notes.push('카운트다운 중 · 출발 후 메커니즘 집계 시작');
  else if (finished(watched)) notes.push('완주 · 메커니즘 상태 고정');
  else {
    if (miniOpportunity) notes.push(miniOpportunityTriggered
      ? '순간 부스터 구간 발동됨 (추정)' : `순간 부스터 가능 · 남음 ${(miniOpportunity.end - seconds).toFixed(2)}초 (추정)`);
    if (miniActive || flags.mini) notes.push('순간 부스터 중 · 전진 키 해제 시 취소');
    if (drift) notes.push(`드리프트 중 · 슬립각 ${motion.slipAngle.toFixed(1)}°`);
    if (flags.boost) notes.push(boosterLabel(data[S.boosterState]));
    if (flags.dualReady) notes.push('더블 부스터 준비됨 (기록)');
    if (flags.dual) notes.push('더블 부스터');
    if (flags.exceed) notes.push('익시드 가속');
    if (flags.draftBurst) notes.push('드래프트 발동');
    else if (flags.draftCharge) notes.push(`드래프트 충전 ${Math.round(data[S.draftCharge] * 100)}%`);
    if (catchupActive) notes.push(`추격 저항 감소 ${((1 - catchup.drag) * 100).toFixed(1)}% · 선두와 거리 ${catchup.gap.toFixed(0)} m`);
    if (wall) notes.push(`벽 충돌${Number.isFinite(wall.strength) ? ` · 충격 ${wall.strength.toFixed(1)}` : ''}`);
    if (!notes.length) notes.push('현재 발동된 메커니즘 없음');
  }
  mechanicElements.note.textContent = notes.join(' · ');
  mechanicElements.note.title = notes.join(' · ');
  const pulseLive = mechanicPulse && ((!playing && elapsed < totalSeconds) || performance.now() < mechanicPulseUntil);
  const upcoming = nextEvent(track.events, seconds);
  mechanicElements.next.textContent = pulseLive ? `방금: ${mechanicPulse}`
    : upcoming ? `다음 메커니즘: ${MECHANIC_EVENT_LABELS[upcoming.kind] ?? upcoming.kind} ${formatTime(upcoming.time)}`
    : '예정된 메커니즘 없음';
  mechanicElements.next.title = mechanicElements.next.textContent;
  mechanicElements.next.classList.toggle('is-pulse', !!pulseLive);
  mechanicElements.hud.hidden = !mechanicVisible;
  mechanicElements.rail.hidden = !mechanicVisible;
}

function updateSoundUi() {
  if (!raceAudio) return;
  redraw = true;
  const state = raceAudio.snapshot(), button = $('sound'), status = $('sound-status');
  button.textContent = embedded
    ? state.loading ? '사운드…' : state.enabled ? '사운드: 켜짐' : '사운드: 꺼짐'
    : state.loading ? '사운드 불러오는 중…' : state.enabled ? '사운드 끄기' : '사운드 켜기';
  button.setAttribute('aria-pressed', String(state.enabled));
  status.textContent = state.error ? `사운드 로드 실패: ${state.error}` : state.loading ? '원작 사운드 불러오는 중…'
    : !state.enabled ? '현재 관전 중인 카트만 재생' : !state.ready ? '클릭하여 원작 사운드 켜기'
    : !playing ? '사운드 일시정지됨' : elapsed < 0 ? '출발 대기 중'
    : finished(watchedSlot()) ? '현재 카트 완주함' : `${racerName(watchedSlot())} 사운드만 청취 중`;
  for (const [key, value] of Object.entries(state)) status.dataset[key] = String(value);
}

async function requestSound() {
  if (!raceAudio || !soundWanted || raceAudio.enabled) return;
  await raceAudio.enable();
  updateSoundUi();
}

function updateUi(force = false) {
  if (force) redraw = true;
  updateMechanicPlayhead();
  // Keys change every 16 ms tick, so they follow each drawn frame rather than the 10 Hz HUD clock.
  keyHud?.update(mode === 'leader' ? mechanicWatched : selected, elapsed, force);
  const mechanicBucket = Math.floor(Math.max(0, elapsed) * 30);
  const mechanicDue = force || mechanicClock !== mechanicBucket;
  if (mechanicDue && !force) {
    mechanicClock = mechanicBucket;
    updateMechanicHud(mechanicWatched, current[mechanicWatched], mechanicCatchup);
  }
  const bucket = Math.floor(elapsed * 10);
  if (!force && uiClock === bucket) return;
  uiClock = bucket;
  $('clock').textContent = formatTime(elapsed);
  $('timeline').value = Math.max(0, elapsed);
  $('play').textContent = playing ? '일시정지' : elapsed >= totalSeconds ? '다시 보기' : '레이스 재생';
  $('play').setAttribute('aria-pressed', String(playing));
  $('countdown').textContent = elapsed < 0 ? Math.ceil(-elapsed) : elapsed < .8 ? 'GO' : '';
  const order = ranking(), watched = watchedSlot();
  const rank = order.findIndex(row => row.slot === watched) + 1, data = current[watched];
  const switched = watched !== mechanicWatched;
  $('camera-label').textContent = mode === 'leader' ? `선두 추적 ${racerName(order[0].slot)}`
    : mode === 'follow' ? `${racerName(selected)} 추적`
    : mode === 'play' ? `플레이 시점 ${racerName(selected)}` : { pack: '선두 그룹 조감', overview: '전체 트랙', free: '자유 카메라' }[mode];
  $('camera-play').textContent = mode === 'play' ? '관전 시점' : '플레이 시점';
  $('camera-play').setAttribute('aria-pressed', String(mode === 'play'));
  $('selected-stat').textContent = `${racerName(watched)} · ${rank}위\n${Math.max(0, data[S.kmh]).toFixed(0)} km/h · ${finished(watched) ? '완주' : `${Math.max(1, Math.min(meta.laps, data[S.lap]))} / ${meta.laps}랩`}`;
  const catchup = raceSource.catchupAt(watched, elapsed);
  mechanicWatched = watched;
  mechanicCatchup = catchup;
  if (mechanicDue && (force || switched)) {
    mechanicClock = mechanicBucket;
    updateMechanicHud(watched, data, catchup);
  }
  if (catchup && elapsed >= 0 && !finished(watched) && catchup.drag < 1)
    $('selected-stat').textContent += `\n추격 저항 감소 ${((1 - catchup.drag) * 100).toFixed(1)}% · 선두와 거리 ${catchup.gap.toFixed(0)} m`;
  const burst = !!data[S.draftBurst] && elapsed >= 0, charging = !!data[S.draftCharging] && elapsed >= 0;
  const cooldown = elapsed >= 0 ? data[S.draftCooldownMs] : 0;
  $('draft-label').textContent = !meta.rules.slipstream.enabled ? '드래프트 꺼짐 (대조군)'
    : burst ? `${racerName(watched)} 드래프트 발동 · 추진력 +${Math.round((data[S.draftMultiplier] - 1) * 100)}%`
    : cooldown > 0 ? `${racerName(watched)} 드래프트 쿨타임 ${(cooldown / 1000).toFixed(1)}초 · 발동 ${data[S.draftCount]}회`
    : charging ? `${racerName(watched)} 추종 충전 ${Math.round(data[S.draftCharge] * 100)}%`
    : `${racerName(watched)} 추종 대기 · 발동 ${data[S.draftCount]}회`;
  $('draft-charge').value = burst ? 1 : cooldown > 0 ? cooldown / meta.rules.slipstream.cooldownMs : charging ? data[S.draftCharge] : 0;
  $('draft-charge').setAttribute('aria-label', cooldown > 0 ? '드래프트 쿨타임' : '드래프트 충전');
  $('draft-status').classList.toggle('burst', burst);
  $('draft-status').classList.toggle('cooldown', cooldown > 0);
  $('finish-count').textContent = `${order.filter(row => row.finished).length} / ${participants.length} 완주`;
  updateSoundUi();
  for (let rankIndex = 0; rankIndex < order.length; rankIndex++) {
    const row = order[rankIndex], element = rows[row.slot];
    element.style.order = rankIndex;
    element.classList.toggle('selected', row.slot === selected);
    element.setAttribute('aria-pressed', String(row.slot === selected));
    element.querySelector('.rank').textContent = rankIndex + 1;
    element.querySelector('.result').textContent = row.finished ? formatTime(row.ms / 1000)
      : elapsed < 0 ? '준비' : current[row.slot][S.draftBurst] ? '드래프트 발동'
      : current[row.slot][S.draftCooldownMs] > 0 ? `쿨타임 ${(current[row.slot][S.draftCooldownMs] / 1000).toFixed(1)}s`
      : current[row.slot][S.draftCharging] ? `충전 ${Math.round(current[row.slot][S.draftCharge] * 100)}%`
      : row.slot === order[0].slot ? '선두' : `+${Math.max(0, order[0].distance - row.distance).toFixed(0)} m`;
    element.classList.toggle('drafting', !!current[row.slot][S.draftBurst] && !row.finished);
  }
}

function updateCars() {
  current = raceSource.sample(elapsed, current);
  current.forEach((row, slot) => {
    const car = vehicles[slot];
    // Original simulation basis: local X right, Y up, Z forward.
    rotation.makeBasis(basisRight.set(row[S.rightX], row[S.rightY], row[S.rightZ]).normalize(),
      basisUp.set(row[S.upX], row[S.upY], row[S.upZ]).normalize(), basisForward.set(row[S.forwardX], row[S.forwardY], row[S.forwardZ]).normalize());
    car.setRotationFromMatrix(rotation); car.position.set(row[S.x], row[S.y] + .12, row[S.z]);
    car.userData.ring.visible = !cleanView && slot === selected;
    updateNativeKart(nativeCars[slot], row, presentationTime(), finished(slot),
      { ksvSteering: Boolean(meta.replay?.ksvSteering) || meta.replay?.source === 'dual-ksv' });
  });
}

function useOrbitCamera() {
  restoreSpectatorCamera(camera);
}

function moveCamera(dt) {
  if (mode !== 'play') useOrbitCamera();
  const far = ['overview', 'pack', 'free'].includes(mode) ? 15000 : world.cameraFar ?? 300;
  if (camera.far !== far) { camera.far = far; camera.updateProjectionMatrix(); }
  if (mode === 'free') return;
  const active = mode === 'leader' ? ranking()[0].slot : selected;
  const row = current[active], p = new Vector3(row[S.x], row[S.y], row[S.z]);
  const forward = new Vector3(row[S.forwardX], 0, row[S.forwardZ]).normalize(), right = new Vector3(row[S.rightX], 0, row[S.rightZ]).normalize();
  if (mode === 'play') {
    // The release driving camera: low, centered chase view that pulls back
    // and widens with speed, like the player's own race camera.
    const up = new Vector3(row[S.upX], row[S.upY], row[S.upZ]).normalize();
    if (cameraSnap) driveCamera.reset();
    const body = { position: p, right: new Vector3(row[S.rightX], row[S.rightY], row[S.rightZ]),
      forward: new Vector3(row[S.forwardX], row[S.forwardY], row[S.forwardZ]), up,
      linearVelocity: new Vector3(row[S.vx], row[S.vy], row[S.vz]) };
    // As the game's race camera: it looks at the kart moved by the camera shake and wave of the stretch of
    // track it is on, and reads that stretch's label for its own zoom stretches.
    const stretch = extras?.driveCamera(row, presentationTime(), body, cameraSnap);
    const frame = driveCamera.update({
      timestampMs: presentationTime(), motionMode: 0,
      body: stretch ? { ...body, position: stretch.position } : body,
      wheelContact: true, motorcycleType: false, mrContact: false, hwContact: false,
      averageWheelHitNormal: up, effectiveReverseScalar: 1,
      stateCode: row[S.boosterState], action8: !!row[S.instantAccelerationActive],
      eventScaleSecondary: { x: 1, y: 1, z: 1 }, routeSurface: stretch?.routeSurface,
    });
    frame.far = far;
    driveCamera.apply(camera, frame);
    // Keep the orbit pivot near the watched kart when switching to free camera.
    controls.target.copy(p).addScaledVector(forward, 7).add(new Vector3(0, 1.7, 0));
    cameraSnap = false;
    return;
  }
  if (mode === 'follow' || mode === 'leader') {
    cameraTarget.copy(p).addScaledVector(forward, 7).add(new Vector3(0, 1.7, 0));
    cameraPosition.copy(p).addScaledVector(forward, -13).addScaledVector(right, 4).add(new Vector3(0, 7, 0));
  } else if (mode === 'pack') {
    cameraTarget.set(0, 0, 0);
    const cars = current.filter((_, slot) => !finished(slot));
    const cluster = cars.length ? cars : [row];
    cluster.forEach(r => cameraTarget.add(new Vector3(r[0], r[1], r[2]))); cameraTarget.divideScalar(cluster.length);
    const spread = Math.max(30, ...cluster.map(r => cameraTarget.distanceTo(new Vector3(r[0], r[1], r[2]))));
    cameraPosition.copy(cameraTarget).add(new Vector3(0, Math.min(500, spread * 1.6 + 45), spread * .65 + 20));
  } else {
    trackBounds.getCenter(cameraTarget);
    const size = trackBounds.getSize(new Vector3()), distance = Math.max(size.x, size.z) * .9;
    cameraPosition.copy(cameraTarget).add(new Vector3(distance * .15, distance * 1.15, distance * .55));
  }
  const alpha = cameraSnap ? 1 : 1 - Math.exp(-dt * 7);
  camera.position.lerp(cameraPosition, alpha); controls.target.lerp(cameraTarget, alpha);
  camera.lookAt(controls.target); cameraSnap = false;
}

function draw(now) {
  requestAnimationFrame(draw);
  if (renderError || document.hidden) { previousNow = undefined; return; }
  try {
    const dt = previousNow === undefined ? 0 : Math.max(0, (now - previousNow) / 1000); previousNow = now;
    if (mode === 'free') controls.update();
    // Paused replay has no animated clock. Redraw only for camera/UI/size changes.
    if (!playing && !redraw) return;
    redraw = false;
    frameMetrics?.begin(now);
    renderer.info.reset();
    if (playing) elapsed = Math.min(totalSeconds, elapsed + dt * speed);
    if (elapsed >= totalSeconds) playing = false;
    updateCars();
    // A jump of the replay clock or another watched kart: the player effects start clean before the camera asks.
    extras?.begin(presentationTime(), watchedSlot());
    // A pause freezes the presentation; settle the follow camera in this draw.
    if (!playing) cameraSnap = true;
    moveCamera(Math.min(.1, dt)); frameMetrics?.mark('cars');
    const watched = watchedSlot();
    raceAudio.update(watched, current[watched], elapsed, playing, finished(watched), speed);
    updateUi(); frameMetrics?.mark('uiAudio');
    const w = viewportSize.width, h = viewportSize.height;
    const ratio = renderPixelRatio(devicePixelRatio, w, h);
    if (w !== width || h !== height || ratio !== renderer.getPixelRatio()) {
      // As sharp as the game draws this size on this display (detail-policy.mjs).
      width = w; height = h; renderer.setPixelRatio(ratio); renderer.setSize(w, h, false);
      camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    camera.updateMatrixWorld();
    updateNames(); frameMetrics?.mark('names');
    const tick = presentationTime();
    map.stageBinding?.beginFrame?.(tick); world.updateRender(tick, camera, width, height);
    frameMetrics?.mark('world');
    carFrustum.setFromProjectionMatrix(viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    nativeCars.forEach((car, slot) => {
      carPosition.set(current[slot][S.x], current[slot][S.y], current[slot][S.z]);
      carSphere.center.copy(carPosition);
      // Up to eight karts (the game's grid) every one is drawn in full; only a larger merged field is thinned out.
      renderNativeKart(car, tick, camera, width, height, world, frameMetrics,
        kartDetail(nativeCars.length, { watched: slot === watched, visible: carFrustum.intersectsSphere(carSphere),
          distance: camera.position.distanceTo(carPosition), frame: rendered, slot }),
        { shadow: shadowEnabled });
      // Drift marks and smoke, road dust, exhaust, crash sparks, shock wave. They age by drawn frames like in the
      // game, so a paused replay leaves them as they are.
      if (playing) extras?.updateKart(slot, current[slot], tick, camera, width, height, car.view.root, car.view.root.visible);
    });
    if (playing) extras?.updateWatched(watched, current[watched], tick, camera, mode === 'play' && boostBlurEnabled);
    nativeCars.outlineBatch.flush();
    frameMetrics?.mark('native');
    renderer.autoClear = false; renderer.clear(true, true, true); renderer.setTransparentSort(jm);
    if (world.skydome) { e4(world.skydome, camera); yo(renderer, () => renderer.render(world.skydome, camera)); }
    e4(scenery, camera, false); frameMetrics?.mark('sort');
    yo(renderer, () => renderer.render(scenery, camera));
    // The boost blur goes over the finished picture of the driving camera, where the game draws it.
    if (playing && mode === 'play' && boostBlurEnabled) extras?.renderPost(renderer, tick);
    renderer.setTransparentSort(null); overlay.updateMatrixWorld(); renderer.render(overlay, camera); renderer.autoClear = true; rendered++;
    frameMetrics?.mark('render');
    frameMetrics?.end({ elapsed, playing, rendered, width, height, far: camera.far, pixelRatio: renderer.getPixelRatio(),
      calls: renderer.info.render.calls, triangles: renderer.info.render.triangles });
  } catch (error) {
    renderError = String(error.stack || error); playing = false; raceAudio?.reset(); $('loading').hidden = false;
    progress('관전 화면 오류 발생', error.message); console.error(error);
  }
}

function choose(slot) {
  if (slot < 0 || slot >= participants.length) return;
  raceAudio?.reset();
  selected = slot;
  if (mode !== 'play') mode = 'follow';
  $('camera').value = mode; cameraSnap = true; updateUi(true);
}

function resetPresentation() {
  raceAudio?.reset();
  resetMechanicMotion();
  nativeCars.forEach(car => { car.previousTime = undefined; });
}

function seekTo(seconds) {
  elapsed = Math.max(0, Math.min(totalSeconds, Number(seconds) || 0));
  cameraSnap = true;
  resetPresentation();
  updateCars();
  updateUi(true);
}

function wireMechanics() {
  mechanicElements = {
    hud: $('mechanic-hud'), rail: $('mechanic-rail'), toggle: $('mechanic-toggle'),
    source: $('mechanic-source'), chips: $('mechanic-chips'), labels: $('mechanic-rail-labels'),
    lanes: $('mechanic-rail-lanes'), body: $('mechanic-rail-body'), marks: $('mechanic-marks'),
    playhead: $('mechanic-playhead'), speed: $('mechanic-speed'), accel: $('mechanic-accel'),
    slip: $('mechanic-slip'), steer: $('mechanic-steer'), slipFill: $('mechanic-slip-fill'),
    driftFill: $('mechanic-drift-fill'), driftValue: $('mechanic-drift-value'),
    miniOpenFill: $('mechanic-mini-open-fill'), miniOpenValue: $('mechanic-mini-open-value'),
    miniFill: $('mechanic-mini-fill'), miniValue: $('mechanic-mini-value'), note: $('mechanic-note'),
    next: $('mechanic-next'),
  };
  mechanicChipElements = new Map();
  const chips = document.createDocumentFragment();
  for (const [kind, label] of MECHANIC_CHIPS) {
    const chip = document.createElement('span');
    chip.className = 'mechanic-chip';
    chip.dataset.kind = kind;
    chip.textContent = label;
    chips.append(chip);
    mechanicChipElements.set(kind, chip);
  }
  mechanicElements.chips.replaceChildren(chips);
  mechanicElements.toggle.disabled = false;
  mechanicElements.toggle.addEventListener('click', () => {
    setMechanicVisible(!mechanicVisible);
    updateMechanicPlayhead();
  });
  $('mechanic-hide').addEventListener('click', () => {
    setMechanicVisible(false);
    updateMechanicPlayhead();
  });
  mechanicElements.body.addEventListener('click', event => {
    if (!mechanicTrack) return;
    const rect = mechanicElements.body.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    seekTo(ratio * Math.min(mechanicTrack.duration || totalSeconds, totalSeconds));
  });
  setMechanicVisible(true);
}

function wire() {
  $('leaderboard').style.display = 'flex'; $('leaderboard').style.flexDirection = 'column';
  rows = participants.map((participant, slot) => {
    const color = COLORS[slot];
    const button = document.createElement('button'); button.className = 'racer';
    button.innerHTML = `<span class="rank">${slot + 1}</span><span class="swatch" style="background:${color}"></span><span class="name"></span><span class="result">준비</span>`;
    button.querySelector('.name').textContent = participant.name;
    button.addEventListener('click', () => choose(slot)); $('leaderboard').append(button); return button;
  });
  $('play').disabled = false; $('restart').disabled = false; $('timeline').disabled = false;
  $('sound').disabled = false;
  $('fullscreen').disabled = false;
  $('camera-play').disabled = false;
  if ($('shadow-toggle')) {
    $('shadow-toggle').disabled = false;
    setShadowEnabled(shadowEnabled);
    $('shadow-toggle').addEventListener('click', () => setShadowEnabled(!shadowEnabled));
  }
  if ($('blur-toggle')) {
    $('blur-toggle').disabled = false;
    setBoostBlurEnabled(boostBlurEnabled);
    $('blur-toggle').addEventListener('click', () => setBoostBlurEnabled(!boostBlurEnabled));
  }
  $('camera').value = mode;
  wireMechanics();
  keyHud = new KeyHud({ race: replay, embedded, racerName, seek: seekTo, onChange: () => { redraw = true; } });
  const togglePlayCamera = () => {
    raceAudio.reset(); mode = mode === 'play' ? 'follow' : 'play';
    $('camera').value = mode; cameraSnap = true; updateUi(true);
  };
  $('camera-play').addEventListener('click', togglePlayCamera);
  $('fullscreen').addEventListener('click', () => { void toggleFullscreen(); });
  $('viewport').addEventListener('dblclick', () => { void toggleFullscreen(); });
  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement === $('race-stage')) { nativeFullscreen = true; setCleanView(true); }
    else if (nativeFullscreen) { nativeFullscreen = false; setCleanView(false); }
  });
  $('sound').addEventListener('click', () => {
    if (raceAudio.enabled) { soundWanted = false; raceAudio.disable(); }
    else { soundWanted = true; void requestSound(); }
  });
  $('volume').addEventListener('input', () => raceAudio.setVolume(Number($('volume').value) / 100));
  const highlights = replay.events.filter(event => event.type === 'slipstream-burst');
  $('draft-highlight').disabled = highlights.length === 0;
  if (embedded) {
    const retrySound = () => {
      if (!soundWanted) return;
      if (!raceAudio.enabled) void requestSound();
      else if (raceAudio.context?.state !== 'running') void raceAudio.context.resume().catch(() => {});
    };
    document.addEventListener('pointerdown', retrySound, { passive: true });
    document.addEventListener('keydown', retrySound);
    void requestSound();
  }
  const solo = participants.length === 1;
  if (solo) {
    $('draft-highlight').hidden = true;
    $('draft-status').hidden = true;
    for (const value of ['leader', 'pack']) $('camera').querySelector(`option[value="${value}"]`)?.remove();
    const stageNote = document.querySelector('.stage-note');
    if (stageNote) stageNote.textContent = '마우스 드래그 회전 · 휠 확대/축소 · Space 일시정지 · K 키 표시 · F 전체화면 · Esc 복귀';
  } else {
    const stageNote = document.querySelector('.stage-note');
    const switchCars = participants.length > 9 ? '숫자 1–9 또는 [ / ] 카트 전환' : `숫자 1–${participants.length} 카트 전환`;
    if (stageNote) stageNote.textContent = `마우스 드래그 회전 · 휠 확대/축소 · Space 일시정지 · ${switchCars} · K 키 표시 · F 전체화면 · Esc 복귀`;
  }
  $('draft-highlight').addEventListener('click', () => {
    highlightIndex = (highlightIndex + 1) % highlights.length;
    const event = highlights[highlightIndex];
    elapsed = Math.max(0, event.timeMs / 1000 - (meta.rules.slipstream.chargeMs + 300) / 1000); playing = true;
    speed = .5; $('speed').value = '0.5';
    resetPresentation(); choose(event.slot); updateCars(); updateUi(true);
  });
  $('timeline').max = totalSeconds; $('duration').textContent = `전체 ${formatTime(totalSeconds)}`;
  $('play').addEventListener('click', () => { if (elapsed >= totalSeconds) { elapsed = -3; cameraSnap = true; resetPresentation(); } playing = !playing; if (!playing) raceAudio.reset(); updateUi(true); });
  $('restart').addEventListener('click', () => { elapsed = -3; playing = true; cameraSnap = true; resetPresentation(); updateUi(true); });
  $('speed').addEventListener('change', () => { speed = Number($('speed').value); });
  $('camera').addEventListener('change', () => {
    raceAudio.reset(); mode = $('camera').value;
    if (mode !== 'play') useOrbitCamera();
    cameraSnap = true; updateUi(true);
  });
  $('timeline').addEventListener('input', () => seekTo($('timeline').value));
  const freeCamera = () => {
    useOrbitCamera(); mode = 'free'; $('camera').value = mode; updateUi(true);
  };
  let pointerStart;
  renderer.domElement.addEventListener('pointerdown', event => { pointerStart = [event.clientX, event.clientY]; });
  renderer.domElement.addEventListener('pointermove', event => {
    if (pointerStart && Math.hypot(event.clientX - pointerStart[0], event.clientY - pointerStart[1]) > 4) freeCamera();
  });
  renderer.domElement.addEventListener('pointerup', () => { pointerStart = undefined; });
  renderer.domElement.addEventListener('pointercancel', () => { pointerStart = undefined; });
  renderer.domElement.addEventListener('wheel', freeCamera, { passive: true });
  window.addEventListener('keydown', event => {
    if (event.key === 'Escape' && cleanView) { void toggleFullscreen(); return; }
    if (event.code === 'KeyF' && !['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) {
      event.preventDefault(); if (!event.repeat) void toggleFullscreen(); return;
    }
    if (event.code === 'KeyP' && !['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) {
      event.preventDefault(); if (!event.repeat) togglePlayCamera(); return;
    }
    if (event.code === 'KeyK' && !['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) {
      event.preventDefault(); if (!event.repeat) keyHud.setVisible(!keyHud.visible); return;
    }
    if (event.code === 'KeyM' && !['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) {
      event.preventDefault(); if (!event.repeat) {
        setMechanicVisible(!mechanicVisible); updateMechanicPlayhead();
      }
      return;
    }
    if (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(event.target.tagName)) return;
    if (event.code === 'Space') { event.preventDefault(); $('play').click(); }
    if (/^[1-9]$/.test(event.key) && Number(event.key) <= participants.length) choose(Number(event.key) - 1);
    if (event.code === 'BracketLeft') choose((selected - 1 + participants.length) % participants.length);
    if (event.code === 'BracketRight') choose((selected + 1) % participants.length);
  });
  document.addEventListener('visibilitychange', () => { previousNow = undefined; redraw = true; if (document.hidden) raceAudio.reset(); });
  window.addEventListener('pagehide', () => { raceAudio.disable(); void raceAudio.context?.close(); });
  const finishCount = replay.standings.filter(row => row.raceMs !== null).length;
  const unfinished = replay.standings.find(row => row.raceMs === null);
  const farthest = unfinished && Number.isFinite(unfinished.distance) ? ` · 미완주 · 최장 ${Math.round(unfinished.distance)} m` : "";
  const mergedKsv = meta.replay?.source === 'dual-ksv';
  const ksvInputs = Math.max(0, Number(meta.replay?.inputs?.length) || 0);
  const ksvLabel = ksvInputs === 1 ? 'KSV 리플레이' : 'KSV 합성 리플레이';
  $('race-summary').textContent = solo
    ? `${mergedKsv ? ksvLabel : '단독 타임어택 리플레이'} · ${finishCount}/1 완주${farthest} · 16 ms 물리 스텝 · 원작 카트 및 이펙트`
    : `${mergedKsv ? ksvLabel : '실제 레이스 리플레이'} · ${finishCount}/${participants.length} 완주 · 드래프트 ${meta.rules.slipstream.enabled ? '켜짐' : '꺼짐'} · 추격 보정 ${meta.rules.catchup ? '켜짐' : '꺼짐'} · 전체 발동 ${highlights.length}회 · 원작 카트 및 이펙트`;
}

async function boot() {
  const replayId = new URLSearchParams(location.search).get('id');
  raceSource = await ReplaySource.load(replayId ? `/api/race?id=${encodeURIComponent(replayId)}` : '/api/race');
  replay = raceSource.race; meta = replay.metadata; participants = replay.participants;
  totalSeconds = raceSource.durationSeconds;
  const solo = participants.length === 1;
  const mergedKsv = meta.replay?.source === 'dual-ksv';
  const ksvInputs = Math.max(0, Number(meta.replay?.inputs?.length) || 0);
  const ksvLabel = ksvInputs === 1 ? 'KSV 리플레이' : 'KSV 합성 리플레이';
  const ksvSourceText = ksvInputs === 1 ? '이 리플레이는 KSV 1개를 직접 불러왔습니다'
    : ksvInputs > 1 ? `이 리플레이는 KSV ${ksvInputs}개를 합성했습니다` : '이 리플레이는 여러 KSV를 합성했습니다';
  document.title = mergedKsv ? `${meta.track.name} · ${ksvInputs === 1 ? ksvLabel : `${participants.length}인 동시 리플레이`}`
    : solo ? `${meta.track.name} · AI 단독 타임어택` : `${meta.track.name} · AI 레이스 관전`;
  $('race-title').textContent = mergedKsv ? (ksvInputs === 1 ? ksvLabel : `${participants.length}인 동시 리플레이`)
    : solo ? 'AI 단독 타임어택' : `AI ${participants.length}대 동시 레이스`;
  const winner = replay.standings.find(row => row.rank === 1) || replay.standings[0];
  const finishText = Number.isFinite(winner?.raceMs) ? ` · 완주 ${formatTime(winner.raceMs / 1000)}`
    : Number.isFinite(winner?.distance) ? ` · 미완주 · 최장 ${Math.round(winner.distance)} m` : '';
  const kartNames = [...new Set(participants.map(row => row.kart?.name || meta.kart.name))];
  const kartText = kartNames.length === 1 ? `${kartNames[0]} ${participants.length}대`
    : `카트 ${participants.length}대 (${kartNames.join(' / ')})`;
  $('race-meta').textContent = `${meta.track.name} · ${meta.laps}랩 · ${kartText}${finishText}`;
  const draft = meta.rules.slipstream;
  $('rules-note').textContent = mergedKsv
    ? `${ksvSourceText}(라이더 ${participants.length}명). 라이더를 클릭해 추적 대상을 전환할 수 있으며 위치·방향은 리플레이 기록, 속도·랩·완주 시간은 프레임 계산값입니다. 모델은 업데이트하지 않습니다.`
    : solo ? '이 리플레이에는 카트 1대만 단독으로 계측되며 모델은 업데이트하지 않습니다.'
    : `라이더를 클릭해 추적 대상을 전환합니다. ${draft.enabled ? `드래프트: 추종 충전 ${draft.chargeMs / 1000}초 → 발동 → 쿨타임 ${draft.cooldownMs / 1000}초 후 재충전.` : '이 레이스는 드래프트 꺼짐.'} 각 카트는 독립 계측되며 기존 AI를 사용해 모델은 업데이트하지 않습니다.`;
  installWorldOverrides(_L);
  const bundle = await loadLegacyResourceBundle('p3553', event => {
    if (!event.background) progress('원작 게임 맵 씬 불러오는 중', `${event.file} · ${(event.loadedBytes / 1048576).toFixed(1)} MB`);
  }, undefined, { storage: resolveOpfsStorage() });
  const library = await Sw.load(bundle.sources, undefined, bundle.archiveIndexes);
  // Same bold font resource as the native multiplayer name/rank display.
  await f5('KartSim Spectator Names', await U1(library, ['gui_/font'], 'SourceHanSansCN-Bold', '.otf').bytes());
  progress(`${meta.track.name} 구성 중`, mergedKsv ? (ksvInputs === 1 ? 'KSV 리플레이를 곧 시작합니다…'
    : `라이더 ${participants.length}명의 KSV 합성 리플레이를 곧 시작합니다…`)
    : solo ? '단독 타임어택을 곧 시작합니다…' : `AI ${participants.length}대 동시 레이스를 곧 시작합니다…`);
  const source = { importer: new Tr(), toonStageBinding: new ha(), getLibrary: () => library,
    generationValue: () => 1, isGenerationCurrent: () => true,
    requireAsset: path => { const file = library.get(path); if (!file) throw Error(`리소스 누락: ${path}`); return file; } };
  const builder = new ul(source);
  // A virtual map is collision-only; its artwork and audio come from the base track.
  // Reverse recordings use the same folder's track_rvs.1s, never an _rvs folder.
  const trackAsset = await resolveTrackAsset(library, meta.track.id);
  const baseTrackId = trackAsset.trackId;
  map = await builder.loadAssetMap(trackAsset.path, baseTrackId);
  world = new _L(map.data, map.scene, map.renderScene, map.skydome);
  // The game anchors its animated track at START - phase; the replay clock starts at START.
  // Without this, presses and other PRS obstacles show about 464 ms late in the viewer.
  world.resetSceneClock?.(meta.presentationOffsetMs - START_OBSTACLE_PHASE_MS);
  scenery = new Scene(); scenery.matrixWorldAutoUpdate = false; scenery.add(world.group);
  let appearance;
  if (location.pathname.startsWith('/race/')) {
    try {
      const response = await fetch('/api/appearance', { cache: 'no-store' });
      if (response.ok) appearance = (await response.json())?.settings;
    } catch { /* Standalone viewer or unavailable settings: fall back to defaults. */ }
  }
  nativeCars = await loadRaceKarts(builder, library, map, scenery,
    participants.map(row => ({
      kartId: row.kart?.id ?? meta.kart.id,
      characterId: appearance?.character ?? row.character?.id,
      paintId: appearance?.paint ?? undefined,
      dyeId: appearance?.dye ?? undefined,
    })),
    progress, participants.length);
  // The effects of a driven kart, for a race of up to eight (a larger merged field is thinned out instead, see
  // detail-policy.mjs). A replay still plays when they cannot be loaded.
  extras = participants.length > FULL_DETAIL_KARTS ? undefined
    : await RaceExtras.load(library, map, scenery, world, nativeCars,
      participants.map(row => row.kart?.id ?? meta.kart.id), progress)
      .catch(error => { console.warn('리플레이 주행 이펙트가 로드되지 않았습니다:', error); return undefined; });
  raceAudio = new RaceAudio(library, { ...nativeCars[0].audioConfig,
    trackId: baseTrackId, presentationOffsetMs: meta.presentationOffsetMs }, meta.kart.chargeBoostBySpeed,
    updateSoundUi, raceSource);
  nativeCars.forEach((car, slot) => { COLORS[slot] = car.color; });
  overlay = new Scene(); vehicles = participants.map((_, slot) => kart(slot)); vehicles.forEach(car => overlay.add(car));
  trackBounds = new Box3();
  map.data.sections.forEach(section => section.frames.forEach(frame => trackBounds.expandByPoint(new Vector3(frame.position.x, frame.position.y, frame.position.z))));
  renderer = new WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(renderPixelRatio(devicePixelRatio, $('viewport').clientWidth, $('viewport').clientHeight));
  renderer.info.autoReset = false;
  renderer.outputColorSpace = SRGBColorSpace; renderer.setClearColor('#7fa6b7'); $('viewport').append(renderer.domElement);
  camera = new PerspectiveCamera(65, 1, .15, 15000); controls = new OrbitControls(camera, renderer.domElement);
  driveCamera = new Ol(); driveCamera.configureP3528ResolutionMode();
  controls.enableDamping = true; controls.maxDistance = 6000; controls.minDistance = 4;
  controls.addEventListener('change', () => { redraw = true; });
  const viewport = $('viewport');
  viewportSize = { width: Math.max(1, viewport.clientWidth), height: Math.max(1, viewport.clientHeight) };
  new ResizeObserver(([entry]) => {
    viewportSize = { width: Math.max(1, Math.round(entry.contentRect.width)),
      height: Math.max(1, Math.round(entry.contentRect.height)) };
    redraw = true;
  }).observe(viewport);
  progress('카트와 씬 예열 중', '머티리얼 사전 컴파일 및 텍스처 업로드로 첫 프레임 끊김을 줄입니다…');
  Hn(renderer, scenery);
  if (world.skydome) Hn(renderer, world.skydome);
  wire(); updateCars(); moveCamera(0); updateUi(true); $('loading').hidden = true;
  window.__raceViewer = {
    snapshot: () => ({ ready: true, elapsed, playing, selected, mode, rendered, error: renderError,
      vehicleCount: vehicles.length, track: meta.track.id, loadedModel: map.path,
      fullDetail: kartDetail(nativeCars.length, {}) === undefined, shadowEnabled, boostBlurEnabled, pixelRatio: renderer.getPixelRatio(),
      kartsDrawn: nativeCars.filter(car => car.view.root.visible).length,
      extras: extras?.snapshot() ?? null,
      nativeModels: nativeCars.map(car => ({ kart: car.modelPath, character: car.characterPath,
        animationState: car.asset.imported.animation.state, wheelAngle: car.view.wheelPresentation.mainAngle,
        riderVertices: car.character?.object.getObjectByName('ReCharacter:P3528Cull')?.children.length ?? 0 })),
      order: ranking().map(row => row.slot), positions: current.map(row => row.slice(0, 3)),
      nativeTriangles: renderer.info.render.triangles, totalSeconds, audio: raceAudio.snapshot(),
      keys: keyHud.snapshot() }),
    seek: seconds => seekTo(seconds),
    // The player effects themselves, for a look at them from the console.
    extras,
  };
  requestAnimationFrame(draw);
}

boot().catch(error => { console.error(error); progress('레이스 관전 로드 실패', error.message); window.__raceViewerError = String(error.stack || error); });

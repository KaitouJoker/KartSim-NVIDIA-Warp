// The watched racer's recorded keys: live keycaps, the current hold in words, a scrolling fingering
// strip on the stage, and a whole-run fingering rail under the timeline. Pure lookups live in key-track.mjs.
import { KEY_LANES, buildKeyTrack, changeText, comboText, firstSegmentAfter, holdAfter, holdAt } from './key-track.mjs';

const $ = id => document.getElementById(id);
const STORAGE_KEY = 'kart.race.showKeys';
const STYLES = new Set(['current', 'compact', 'minimal']);
/** The strip shows a little of what was just pressed and more of what comes next. */
const ROLL_PAST_SECONDS = 0.8, ROLL_AHEAD_SECONDS = 2.2;
const CAP_LAYOUT = [['drift', 1, 1], ['boost', 1, 2], ['exceed', 2, 2],
  ['up', 2, 1], ['left', 1, 2], ['down', 2, 2], ['right', 3, 2]];
const MODIFIERS = new Set(['drift', 'boost', 'exceed']);
const lane = key => KEY_LANES.find(item => item.key === key);

export class KeyHud {
  constructor({ race, embedded, racerName, seek, onChange }) {
    this.race = race; this.embedded = embedded; this.racerName = racerName; this.seek = seek;
    this.onChange = onChange ?? (() => {});
    this.slot = -1; this.track = undefined;
    this.mask = -1; this.holdIndex = -2; this.clock = NaN; this.style = 'current';
    this.rollSize = { width: 0, height: 0 }; this.railSize = { width: 0, height: 0 };
    try { this.visible = localStorage.getItem(STORAGE_KEY) !== '0'; } catch { this.visible = true; }
    this.elements = {
      hud: $('key-hud'), source: $('key-hud-source'), rate: $('key-hud-rate'), live: $('key-hud-live'),
      caps: $('key-caps'), combo: $('key-hud-combo'), held: $('key-hud-held'), next: $('key-hud-next'),
      tick: $('key-hud-tick'), roll: $('key-roll'), rollLabels: $('key-roll-labels'), empty: $('key-hud-empty'),
      toggle: $('keys-toggle'), rail: $('key-rail'), railLabels: $('key-rail-labels'), railBody: $('key-rail-body'),
      railCanvas: $('key-rail-canvas'), playhead: $('key-rail-playhead'),
    };
    this.caps = new Map();
    this.buildCaps();
    for (const element of [this.elements.rollLabels, this.elements.railLabels])
      element.replaceChildren(...KEY_LANES.map(item => {
        const label = document.createElement('span');
        label.textContent = item.label;
        label.dataset.key = item.key;
        return label;
      }));
    this.elements.toggle.disabled = false;
    this.elements.toggle.addEventListener('click', () => this.setVisible(!this.visible));
    this.elements.railBody.addEventListener('click', event => {
      if (!this.track?.available) return;
      const rect = this.elements.railBody.getBoundingClientRect();
      if (rect.width > 0) this.seek(Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * this.track.duration);
    });
    // A hidden canvas reports no size; the observer also fires when it is shown again.
    new ResizeObserver(([entry]) => { this.rollSize = this.fit(this.elements.roll, entry); this.onChange(); })
      .observe(this.elements.roll);
    new ResizeObserver(([entry]) => {
      this.railSize = this.fit(this.elements.railCanvas, entry); this.drawRail(); this.onChange();
    }).observe(this.elements.railBody);
    void this.loadStyle();
    this.applyVisibility();
  }

  buildCaps() {
    const modifiers = document.createElement('div'), arrows = document.createElement('div');
    modifiers.className = 'key-caps-group'; arrows.className = 'key-caps-group key-caps-arrows';
    for (const [key, column, row] of CAP_LAYOUT) {
      const item = lane(key), cap = document.createElement('span');
      cap.className = 'key-cap'; cap.dataset.key = key; cap.textContent = item.label;
      cap.setAttribute('aria-label', `${item.label} ${item.action}`);
      cap.title = item.action;
      cap.style.gridColumn = String(column); cap.style.gridRow = String(row);
      cap.style.setProperty('--cap-color', item.color);
      this.caps.set(item, cap);
      (MODIFIERS.has(key) ? modifiers : arrows).append(cap);
    }
    this.elements.caps.replaceChildren(modifiers, arrows);
  }

  /** The panel's "키 표시 스타일" also shapes the keycaps here; the standalone viewer (served at /) has no such setting. */
  async loadStyle() {
    if (!location.pathname.startsWith('/race/')) return;
    try {
      const response = await fetch('/api/appearance', { cache: 'no-store' });
      if (response.ok) this.setStyle((await response.json())?.settings?.keyStyle);
    } catch { /* Keep the default keycaps. */ }
  }

  setStyle(value) {
    if (!STYLES.has(value)) return;
    this.style = value;
    this.elements.hud.dataset.style = value;
    this.onChange();
  }

  fit(canvas, entry) {
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const size = { width: Math.round(entry.contentRect.width * ratio), height: Math.round(entry.contentRect.height * ratio) };
    if (canvas.width !== size.width) canvas.width = size.width;
    if (canvas.height !== size.height) canvas.height = size.height;
    return size;
  }

  setVisible(enabled) {
    this.visible = enabled;
    try { localStorage.setItem(STORAGE_KEY, enabled ? '1' : '0'); } catch { /* This session still follows the choice. */ }
    this.mask = -1; this.holdIndex = -2;
    this.applyVisibility();
    this.onChange();
  }

  applyVisibility() {
    const { hud, rail, toggle } = this.elements, available = !!this.track?.available;
    hud.hidden = !this.visible;
    rail.hidden = !this.visible || !available;
    document.body.classList.toggle('has-key-rail', this.visible && available);
    toggle.setAttribute('aria-pressed', String(this.visible));
    toggle.textContent = this.embedded ? `키 표시: ${this.visible ? '켜짐' : '꺼짐'}` : this.visible ? '키 입력 숨기기' : '키 입력 표시';
    toggle.title = `K 키로 실시간 키 입력 및 조작 타임라인 ${this.visible ? '숨기기' : '표시'}`;
  }

  setSlot(slot) {
    this.slot = slot;
    const track = this.track = buildKeyTrack(this.race, slot);
    const { source, rate, live, empty, railLabels } = this.elements;
    source.textContent = this.racerName(slot);
    live.hidden = !track.available; empty.hidden = track.available;
    if (track.available) {
      const hertz = track.repeat ? 1000 / (track.repeat * track.tickMs) : undefined;
      rate.textContent = hertz ? `판단 ${Number(hertz.toFixed(2))} Hz` : '';
      rate.title = hertz ? `${track.repeat}틱(${track.repeat * track.tickMs}ms)마다 키 입력을 1회 결정` : '';
      source.dataset.provenance = '실';
      source.title = '리플레이 생성 시 틱마다 기록된 실제 키 입력';
      for (const label of railLabels.children) {
        const item = lane(label.dataset.key), total = track.stats[item.key];
        label.title = `${item.label} ${item.action}: ${total.presses}회 입력, 총 ${total.seconds.toFixed(1)}초`;
      }
    } else {
      rate.textContent = '';
      delete source.dataset.provenance;
      source.title = '';
      empty.textContent = this.race.metadata?.replay?.source === 'dual-ksv'
        ? 'KSV 리플레이에는 카트 위치와 상태만 저장되며 키 입력이 없어 조작을 표시할 수 없습니다.'
        : '이 리플레이에는 키 입력이 기록되어 있지 않습니다. 학습 패널에서 리플레이를 다시 생성하면 키 입력을 확인할 수 있습니다.';
    }
    this.mask = -1; this.holdIndex = -2;
    this.applyVisibility();
    this.drawRail();
  }

  /** Call every drawn frame with the watched racer and the replay clock (negative during the countdown). */
  update(slot, elapsed, force = false) {
    if (slot !== this.slot) { this.setSlot(slot); force = true; }
    const track = this.track;
    if (!this.visible || !track.available) return;
    const hold = holdAt(track, elapsed);
    if (force || hold.mask !== this.mask) {
      this.mask = hold.mask;
      for (const [item, cap] of this.caps) cap.classList.toggle('is-held', (hold.mask & item.bit) !== 0);
    }
    const bucket = Math.floor(elapsed * 30);
    if (force || hold.index !== this.holdIndex || bucket !== this.clock) {
      this.holdIndex = hold.index; this.clock = bucket;
      this.describe(hold, elapsed);
    }
    this.drawRoll(elapsed);
    this.elements.playhead.style.left = `${Math.max(0, Math.min(100, elapsed / Math.max(.001, track.duration) * 100))}%`;
  }

  describe(hold, elapsed) {
    const { combo, held, next, tick } = this.elements, track = this.track;
    const set = (element, text) => { if (element.textContent !== text) element.textContent = text; };
    if (elapsed < 0) {
      let first = holdAfter(track, -1);
      if (first && !first.mask) first = holdAfter(track, first.index);
      set(combo, '카운트다운'); set(held, '');
      set(next, !first ? '전체 구간 키 입력 없음'
        : `${first.start < .005 ? '출발 시' : `출발 후 ${first.start.toFixed(2)}초`} · ${changeText(0, first.mask)}`);
      set(tick, `총 ${track.ticks}틱`);
      return;
    }
    if (elapsed >= track.duration) {
      set(combo, '리플레이 종료'); set(held, '');
      set(next, `전체 키 전환 ${track.changes}회`); set(tick, `총 ${track.ticks}틱`);
      return;
    }
    const following = holdAfter(track, hold.index);
    set(combo, comboText(hold.mask));
    set(held, `${hold.mask ? '누름' : '뗌'} ${Math.max(0, elapsed - hold.start).toFixed(2)}초`);
    set(next, following ? `${Math.max(0, following.start - elapsed).toFixed(2)}초 후 · ${changeText(hold.mask, following.mask)}`
      : '이후 키 입력 변화 없음');
    set(tick, `${Math.min(track.ticks, Math.floor(elapsed * 1000 / track.tickMs + 1e-6))}틱`);
  }

  drawRoll(elapsed) {
    const { width, height } = this.rollSize;
    if (!width || !height) return;
    const context = this.elements.roll.getContext('2d'), track = this.track;
    const from = elapsed - ROLL_PAST_SECONDS, span = ROLL_PAST_SECONDS + ROLL_AHEAD_SECONDS;
    const now = Math.round(ROLL_PAST_SECONDS / span * width), row = height / KEY_LANES.length;
    const gap = Math.max(1, Math.round(row * .18));
    context.clearRect(0, 0, width, height);
    KEY_LANES.forEach((item, index) => {
      const top = Math.round(index * row), tall = Math.max(1, Math.round((index + 1) * row) - top - gap);
      context.globalAlpha = 1; context.fillStyle = '#ffffff0d';
      context.fillRect(0, top, width, tall);
      context.fillStyle = item.color;
      const segments = track.lanes[item.key];
      for (let i = firstSegmentAfter(segments, from); i < segments.length && segments[i].start < from + span; i++) {
        const left = Math.max(0, (segments[i].start - from) / span * width);
        const right = Math.min(width, Math.max(left + 1, (segments[i].end - from) / span * width));
        // Already pressed: dim. Still to come (and being held now): full colour.
        if (left < now) { context.globalAlpha = .34; context.fillRect(left, top, Math.min(right, now) - left, tall); }
        if (right > now) { context.globalAlpha = 1; context.fillRect(Math.max(left, now), top, right - Math.max(left, now), tall); }
      }
    });
    context.globalAlpha = 1; context.fillStyle = '#fff';
    context.fillRect(now - 1, 0, 2, height);
  }

  drawRail() {
    const { width, height } = this.railSize, track = this.track;
    if (!width || !height || !track?.available) return;
    const context = this.elements.railCanvas.getContext('2d');
    const row = height / KEY_LANES.length, duration = Math.max(.001, track.duration);
    context.clearRect(0, 0, width, height);
    KEY_LANES.forEach((item, index) => {
      const top = Math.round(index * row), tall = Math.max(1, Math.round((index + 1) * row) - top - 1);
      context.fillStyle = '#ffffff09';
      context.fillRect(0, top, width, tall);
      context.fillStyle = item.color;
      for (const segment of track.lanes[item.key]) {
        const left = segment.start / duration * width;
        context.fillRect(left, top, Math.max(1, (segment.end - segment.start) / duration * width), tall);
      }
    });
  }

  snapshot() {
    const mask = Math.max(0, this.mask);
    return { visible: this.visible, available: !!this.track?.available, slot: this.slot, style: this.style,
      mask, keys: KEY_LANES.filter(item => mask & item.bit).map(item => item.key),
      changes: this.track?.changes ?? 0, combo: this.elements.combo.textContent };
  }
}

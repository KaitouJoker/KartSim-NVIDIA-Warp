import { activeBrowserSession } from "../account/account-runtime";
import type { AccountSession } from "../account/account-session";
import { newRequestId } from "../account/rewards";
import { he, Q9, S9 } from "../generated/library.js";
import { _7, ny } from "../generated/ui.js";
import { trackDisplayTitle } from "../resources/track-names";
import { translateItemName } from "../i18n/item-names";
import { AIKartPicker } from "../ui/ai-kart-picker";
import { AI_RUN_RULES, aiKartAllowed, aiRunLaps, beatsAIRun, type AIKart } from "./ai-run-selection";
import { AIKeyOverlay } from "../ui/ai-key-overlay";
import { AIRankingWindow, aiTime } from "../ui/ai-ranking-window";
import { AIRunChoiceDialog, type AIRunChoice } from "../ui/ai-run-choice";
import { RankingReadyWindow, type RankingSettings } from "../ui/ranking-ready-window";
import { openMessengerMessage } from "../ui/messenger-dialogs";
import type { BmlLibrary } from "../ui/bml-kit";
import { defaultLocalProfile } from "../ui/local-profile";
import { openReadyHome, type ReadyHomeController } from "./ready-home";
import type { ReadyTrack, TrackChoice } from "./ready-flow";
import { MAX_AI_BUNDLE_BYTES, isZipBytes, parseAiBundleZip, type AIBundleAssets } from "./ai-bundle";
import { AIFrameClock, MAX_AI_FILE_BYTES, parseAIInput, type AIInputRecording } from "./ai-input-file";
import type { AIRaceRequest } from "./ai-race";
import { AI_RUN_DUPLICATE, AIRunError, deleteAIRun, downloadAIFile, listAIRuns, saveAIResult, uploadAIInput, type AISelection, type AIRunResult, type AIRunRow } from "./ai-runs-api";
import { forgetAIResult, pendingAIResults, retainAIResult, type PendingAIResult } from "./ai-result-cache";
import { startAIVersus } from "./ai-versus";
import { downloadReplayFile } from "./replay-file";
import type { RankingRow } from "./timeattack-api";
import { isXmasTrack, XMAS_BGM_THEME } from "../resources/xmas-theme";
import { decodeBgmResource, raceBgmArchiveTracks, selectRaceBgmTheme, type BgmArchiveLibrary, type BgmResource, type BgmTrackMetadata } from "./race-bgm-resources";
import {
  AI_RECORD_BITRATES,
  AI_RECORD_CAPTURE_MODES,
  AI_RECORD_CONTAINERS,
  AI_RECORD_FPS_OPTIONS,
  AI_RECORD_RESOLUTIONS,
  acquireAIRecordingTabStream,
  armAIRecording,
  disarmAIRecording,
  getAIRecorderPrefs,
  getSupportedAIRecordCodecs,
  saveAIRecorderPrefs,
  type AIRecordBitrateMbps,
  type AIRecordCaptureMode,
  type AIRecordCodecId,
  type AIRecordContainerId,
  type AIRecordFps,
  type AIRecordResolutionId,
} from "./ai-canvas-recorder";

const BGM_OVERRIDE_KEY = "kartsim.bgmOverride";
const BGM_PICKER_STYLE_ID = "ai-bgm-picker-style";
const TAB_RES_DISABLED_TOOLTIP = "탭 전체 캡처는 현재 브라우저 창 해상도로 녹화됩니다";
const REC_TOOLTIP =
  "캔버스: 고해상도(1080p/1440p/4K), 기본 게임 HUD 포함(플로팅 DOM AI 패널 제외) / " +
  "탭 전체 (HUD 포함): #app 16:9 영역 자동 크롭(CropTarget 지원 브라우저에서 공유 바·래터박스 제거) + 키 입력·메커니즘 HUD 포함. " +
  "안정적 60fps 권장: MP4 + H.264 + 50~80 Mbps (AV1은 브라우저에 따라 CPU 폴백으로 30~50fps 저하 가능). " +
  "MKV는 네이티브 Matroska 미지원 시 WebM/EBML 호환 컨테이너로 .mkv 저장됩니다.";
const BGM_PICKER_CSS = `
.ai-ready-bottom-dock{position:absolute;left:9%;bottom:1.8%;z-index:2;display:inline-flex;align-items:center;gap:6px 8px;max-width:min(1140px,84%);flex-wrap:wrap;pointer-events:none}
.ai-bgm-picker,.ai-rec-picker{display:inline-flex;align-items:center;gap:5px 6px;padding:4px 8px;border:1px solid rgba(115,152,186,.62);border-radius:7px;background:rgba(12,24,42,.9);color:#e8f1f3;box-shadow:0 4px 14px rgba(0,0,0,.45);font:12px/1.2 "KartSim Main Menu","Pretendard","Malgun Gothic",sans-serif;user-select:none;pointer-events:auto}
.ai-bgm-picker{max-width:min(540px,100%)}
.ai-rec-picker{flex-wrap:wrap;max-width:100%}
.ai-bgm-picker label,.ai-rec-picker label{display:inline-flex;align-items:center;gap:4px;white-space:nowrap}
.ai-bgm-picker .ai-bgm-label,.ai-rec-picker .ai-rec-label{font-weight:700;color:#cfe4f7;letter-spacing:.3px}
.ai-bgm-picker select,.ai-rec-picker select{font:inherit;padding:3px 6px;border:1px solid #4e6f8c;border-radius:5px;background:#12243a;color:#eef6ff;cursor:pointer}
.ai-bgm-picker select{min-width:136px;max-width:240px}
.ai-rec-picker select{min-width:60px}
.ai-rec-picker select:disabled{opacity:.45;cursor:not-allowed}
.ai-bgm-picker select:hover:not(:disabled),.ai-rec-picker select:hover:not(:disabled){border-color:#7fd4f5}
.ai-bgm-picker select:focus-visible,.ai-rec-picker select:focus-visible{outline:2px solid #8ae7ff;outline-offset:1px}
.ai-bgm-picker .ai-bgm-preview{display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;padding:0;border:1px solid #4e6f8c;border-radius:5px;background:#12243a;color:#eef6ff;font:12px/1 sans-serif;cursor:pointer;flex:0 0 auto}
.ai-bgm-picker .ai-bgm-preview:hover:not(:disabled){border-color:#7fd4f5;background:#1a3554}
.ai-bgm-picker .ai-bgm-preview:focus-visible{outline:2px solid #8ae7ff;outline-offset:1px}
.ai-bgm-picker .ai-bgm-preview[aria-pressed="true"]{border-color:#7fd4f5;background:#1b3b5c;color:#8ae7ff}
.ai-bgm-picker .ai-bgm-preview:disabled{opacity:.42;cursor:not-allowed}
.ai-bgm-picker .ai-bgm-url-note{font-size:11px;color:#ffd166;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:220px}
.ai-rec-picker .ai-rec-start{display:inline-flex;align-items:center;gap:4px;height:24px;padding:0 10px;border:1px solid #f87171;border-radius:5px;background:linear-gradient(180deg,#dc2626 0%,#991b1b 100%);color:#fff5f5;font:700 12px/1 "KartSim Main Menu","Pretendard","Malgun Gothic",sans-serif;cursor:pointer;white-space:nowrap;flex:0 0 auto}
.ai-rec-picker .ai-rec-start:hover:not(:disabled){border-color:#fca5a5;background:linear-gradient(180deg,#ef4444 0%,#b91c1c 100%)}
.ai-rec-picker .ai-rec-start:focus-visible{outline:2px solid #fca5a5;outline-offset:1px}
.ai-rec-picker .ai-rec-start:disabled{opacity:.45;cursor:not-allowed}
`;

interface Prepared { file: File; input: AIInputRecording; track: ReadyTrack; kart: AIKart; requestId: string; vizBundle?: AIBundleAssets }
interface State {
  track: ReadyTrack; kart: AIKart; laps: number; settings: RankingSettings;
  window?: RankingReadyWindow; records?: AIRankingWindow; prepared?: Prepared;
  preview?: { dispose(): void }; choice?: { dispose(): void }; opening?: Promise<void>;
  busy: boolean; generation: number; message: string; owner: string; saving: Map<string, Promise<void>>;
  /** The 对战 result box over the window; closing the window closes it. */
  popup?: AbortController;
  bottomDock?: HTMLElement;
  bgmPicker?: { dispose(restoreLobby?: boolean): void; refresh(trackId: string): Promise<void> };
  recPicker?: { dispose(): void; setDisabled(disabled: boolean): void };
  rows: Map<RankingRow, AIRunRow>;
}
const states = new WeakMap<ReadyHomeController, State>();
const openings = new WeakMap<ReadyHomeController, Promise<void>>();
function owner(session: AccountSession): string {
  return `${session.backendOrigin}\n${session.summary()?.account.username ?? ""}`;
}
function sessionFor(state: State): AccountSession {
  const session = activeBrowserSession();
  if (!session || owner(session) !== state.owner) throw new Error("登录账号已变化，请重新打开 AI 榜。");
  return session;
}
function config(state: State): AISelection {
  return { trackId: state.track.id, kartId: state.kart.itemId, laps: state.laps,
    speed: state.settings.speed, booster: state.settings.booster };
}
function notice(state: State, message: string): void {
  state.message = message; state.window?.updateAI({ message }); state.records?.notice(message);
}
async function identify(controller: ReadyHomeController, bytes: Uint8Array, selected: AISelection) {
  const input = { ...parseAIInput(bytes), ...selected }, library = controller.host.getLibrary();
  if (!library) throw new Error("游戏资源库尚未准备好。");
  const [tracks, garage] = await Promise.all([library.timeAttackTrackCatalog(), library.timeAttackGarageCatalog()]);
  const track = tracks.find(track => track.id.toLowerCase() === input.trackId.toLowerCase());
  const kart = (garage.karts as AIKart[]).find(kart => kart.itemId === input.kartId && aiKartAllowed(kart));
  if (!track || !kart) throw new Error("当前游戏无法使用所选赛道或原厂车辆。");
  return { input, track, kart };
}
function chooseFile(root: HTMLElement): Promise<File | undefined> {
  return new Promise(resolve => {
    const input = document.createElement("input"); input.type = "file"; input.accept = ".json,.zip,application/json,application/zip"; input.hidden = true;
    const done = (file?: File) => { input.remove(); resolve(file); };
    input.onchange = () => done(input.files?.[0]); input.oncancel = () => done();
    root.append(input); input.click();
  });
}
async function refreshPending(state: State): Promise<void> {
  const count = (await pendingAIResults(state.owner)).length;
  state.window?.updateAI({ pending: count }); state.records?.setPending(count);
}
async function loadRanking(state: State): Promise<void> {
  const window = state.window; if (!window) return;
  const generation = ++state.generation;
  const filter = { trackId: state.track.id, laps: state.laps, speed: state.settings.speed, booster: state.settings.booster, status: "finished" as const, page: 1 };
  window.setLoading();
  try {
    const [all, mine] = await Promise.all([listAIRuns(sessionFor(state), filter), listAIRuns(sessionFor(state), { ...filter, mine: true })]);
    if (state.window !== window || generation !== state.generation) return;
    state.rows.clear();
    const rows = all.rows.map(run => {
      const row: RankingRow = { rank: run.rank, accountId: run.accountId, nickname: run.nickname, kartName: run.kartName,
        bestMs: run.elapsedMs, updatedAt: run.createdAt, hasReplay: run.hasReplay, self: run.self };
      state.rows.set(row, run); return row;
    });
    const best = mine.rows[0];
    window.setRanking({ ...filter, rows, fee: 0, myRank: best?.rank ?? 0,
      ...(best ? { ranked: { bestMs: best.elapsedMs, kart: { itemId: best.kartId, name: best.kartName },
        crashCount: 0, boosterCount: 0, updatedAt: best.createdAt } } : {}) });
  } catch (error) {
    if (state.window === window && generation === state.generation) window.setRanking(undefined, String(error instanceof Error ? error.message : error));
  }
}
async function publish(state: State, entry: PendingAIResult): Promise<void> {
  const existing = state.saving.get(entry.key); if (existing) return existing;
  const promise = (async () => {
    await saveAIResult(sessionFor(state), entry.id, entry.result, entry.replay);
    await forgetAIResult(entry.key);
    await Promise.all([loadRanking(state), state.records?.reload()]);
    notice(state, entry.result.status === "finished" ? `跑图完成：${aiTime(entry.result.elapsedMs)}，已保存到 AI 榜。`
      : entry.result.status === "unfinished" ? "指法已执行完，本次未完赛；过程录像已保存到我的上传。" : "已取消本次跑图。");
  })().finally(() => { state.saving.delete(entry.key); void refreshPending(state); });
  state.saving.set(entry.key, promise); return promise;
}
async function execute(state: State, action: () => Promise<void>): Promise<void> {
  if (state.busy || state.choice || state.records) return;
  state.busy = true; state.window?.updateAI({ busy: true }); state.recPicker?.setDisabled(true);
  try { await action(); }
  catch (error) { notice(state, error instanceof Error ? error.message : String(error)); }
  finally { state.busy = false; state.window?.updateAI({ busy: false }); state.recPicker?.setDisabled(false); }
}
function readSavedBgmOverride(): string {
  try { return localStorage.getItem(BGM_OVERRIDE_KEY)?.trim() ?? ""; }
  catch { return ""; }
}
function writeSavedBgmOverride(value: string): void {
  try {
    if (value) localStorage.setItem(BGM_OVERRIDE_KEY, value);
    else localStorage.removeItem(BGM_OVERRIDE_KEY);
  } catch { /* Private browsing or restricted storage can disable writes. */ }
}
function readUrlBgmOverride(): string {
  try { return new URLSearchParams(globalThis.location?.search ?? "").get("bgm")?.trim() ?? ""; }
  catch { return ""; }
}
interface PreviewAudioSource {
  buffer: unknown;
  loop: boolean;
  start(): void;
  stop(): void;
  connect(destination: unknown): unknown;
  disconnect(): void;
  addEventListener?(type: string, listener: () => void, options?: { once?: boolean }): void;
}
interface PreviewAudioGain {
  gain?: { value?: number; setValueAtTime?: (value: number, time: number) => unknown };
  connect(destination: unknown): unknown;
  disconnect(): void;
}
interface PreviewAudioContext {
  state?: string;
  currentTime?: number;
  destination?: unknown;
  resume?(): Promise<unknown>;
  createBufferSource?(): PreviewAudioSource;
  createGain?(): PreviewAudioGain;
}
const previewBufferCache = new WeakMap<object, Map<string, unknown>>();
async function loadTrackBgmCatalog(controller: ReadyHomeController, trackId: string): Promise<{
  names: string[];
  resources: Map<string, BgmResource>;
}> {
  const resourcesByName = new Map<string, BgmResource>();
  const library = controller.host.getLibrary() as unknown as (BgmArchiveLibrary & {
    trackMetadata?: (id: string) => Promise<BgmTrackMetadata | undefined>;
  }) | undefined;
  if (!library) return { names: [], resources: resourcesByName };
  let metadata: BgmTrackMetadata = { id: trackId };
  try {
    const loaded = await library.trackMetadata?.(trackId);
    if (loaded) metadata = { ...loaded, id: loaded.id || trackId };
  } catch { /* Fall back to trackId-based theme resolution. */ }
  try {
    const xmas = isXmasTrack(trackId) ? raceBgmArchiveTracks(library, XMAS_BGM_THEME) : [];
    const resources = xmas.length > 0
      ? xmas
      : [selectRaceBgmTheme(metadata)].flatMap(theme => [theme, `${theme}2`].flatMap(name => raceBgmArchiveTracks(library, name)));
    const names: string[] = [];
    for (const resource of resources) {
      const name = resource.name.replace(/\.ogg$/i, "");
      if (!name || resourcesByName.has(name)) continue;
      resourcesByName.set(name, resource);
      names.push(name);
    }
    return { names, resources: resourcesByName };
  } catch { return { names: [], resources: new Map() }; }
}
function stopPreviewNodes(active: { source: PreviewAudioSource; gain: PreviewAudioGain } | undefined): void {
  if (!active) return;
  try { active.source.stop(); } catch { /* Already stopped. */ }
  try { active.source.disconnect(); } catch { /* Already disconnected. */ }
  try { active.gain.disconnect(); } catch { /* Already disconnected. */ }
}
function populateBgmSelect(select: HTMLSelectElement, names: readonly string[], saved: string): void {
  const doc = select.ownerDocument;
  select.replaceChildren();
  const add = (value: string, label: string) => {
    const option = doc.createElement("option");
    option.value = value;
    option.textContent = label;
    select.append(option);
  };
  add("", "랜덤 (기본)");
  for (const name of names) add(name, name);
  if (saved && !names.includes(saved)) {
    add(saved, names.length > 0 ? `${saved} (다른 테마 저장값)` : `${saved} (저장값)`);
  }
  select.value = saved;
}
function mountBgmPicker(controller: ReadyHomeController, hostElement: HTMLElement, trackId: string): {
  dispose(restoreLobby?: boolean): void;
  refresh(nextTrackId: string): Promise<void>;
} {
  const doc = hostElement.ownerDocument;
  if (!doc.getElementById(BGM_PICKER_STYLE_ID)) {
    const style = doc.createElement("style");
    style.id = BGM_PICKER_STYLE_ID;
    style.textContent = BGM_PICKER_CSS;
    doc.head.append(style);
  }
  const wrapper = doc.createElement("div");
  wrapper.className = "ai-bgm-picker";
  const label = doc.createElement("label");
  const title = doc.createElement("span");
  title.className = "ai-bgm-label";
  title.textContent = "BGM";
  const select = doc.createElement("select");
  select.setAttribute("aria-label", "BGM 선택");
  label.append(title, select);
  const previewButton = doc.createElement("button");
  previewButton.type = "button";
  previewButton.className = "ai-bgm-preview";
  previewButton.textContent = "▶";
  previewButton.setAttribute("aria-label", "BGM 미리듣기");
  previewButton.setAttribute("aria-pressed", "false");
  wrapper.append(label, previewButton);
  const urlOverride = readUrlBgmOverride();
  if (urlOverride) {
    const note = doc.createElement("span");
    note.className = "ai-bgm-url-note";
    note.textContent = `URL ?bgm=${urlOverride} 우선 적용`;
    note.title = `현재 URL 파라미터 ?bgm=${urlOverride} 값이 저장값보다 우선 적용됩니다.`;
    wrapper.append(note);
  }
  const stop = (event: Event) => event.stopPropagation();
  wrapper.addEventListener("pointerdown", stop);
  wrapper.addEventListener("click", stop);
  wrapper.addEventListener("keydown", stop);
  let disposed = false;
  let refreshGeneration = 0;
  let currentTrackId = trackId;
  let currentNames: string[] = [];
  let currentResources = new Map<string, BgmResource>();
  let previewToken = 0;
  let previewState: "idle" | "loading" | "playing" = "idle";
  let playingName = "";
  let activePreview: { source: PreviewAudioSource; gain: PreviewAudioGain } | undefined;
  let silencedLobby = false;
  const syncPreviewButton = (): void => {
    const selected = select.value;
    const playable = !!selected && currentResources.has(selected);
    if (previewState === "loading") {
      previewButton.textContent = "…";
      previewButton.disabled = true;
      previewButton.setAttribute("aria-pressed", "true");
      previewButton.setAttribute("aria-busy", "true");
      previewButton.setAttribute("aria-label", "BGM 불러오는 중");
      previewButton.title = "BGM 불러오는 중…";
      return;
    }
    previewButton.removeAttribute("aria-busy");
    if (previewState === "playing") {
      previewButton.textContent = "⏸";
      previewButton.disabled = false;
      previewButton.setAttribute("aria-pressed", "true");
      previewButton.setAttribute("aria-label", "BGM 미리듣기 정지");
      previewButton.title = "미리듣기 정지";
      return;
    }
    previewButton.textContent = "▶";
    previewButton.disabled = !playable;
    previewButton.setAttribute("aria-pressed", "false");
    previewButton.setAttribute("aria-label", "BGM 미리듣기");
    previewButton.title = playable
      ? "선택한 BGM 미리듣기"
      : selected ? "현재 테마에서 미리듣기를 지원하지 않는 곡입니다." : "트랙을 선택하면 미리 들을 수 있습니다.";
  };
  const stopPreview = (restoreLobby: boolean): void => {
    previewToken++;
    const active = activePreview;
    activePreview = undefined;
    playingName = "";
    previewState = "idle";
    stopPreviewNodes(active);
    if (silencedLobby) {
      silencedLobby = false;
      if (restoreLobby && !controller.disposed && !controller.host.shell.started) {
        controller.host.getBgm()?.playReady?.();
      }
    }
    syncPreviewButton();
  };
  const startPreview = async (name: string): Promise<void> => {
    const resource = currentResources.get(name);
    if (disposed || !name || !resource) {
      stopPreview(true);
      return;
    }
    const context = controller.host.getAudioContext() as PreviewAudioContext | undefined;
    if (!context || typeof context.createBufferSource !== "function" || typeof context.createGain !== "function") {
      stopPreview(true);
      return;
    }
    const token = ++previewToken;
    const previous = activePreview;
    activePreview = undefined;
    stopPreviewNodes(previous);
    playingName = name;
    previewState = "loading";
    if (!silencedLobby) {
      controller.host.getBgm()?.silence?.();
      silencedLobby = true;
    }
    syncPreviewButton();
    try {
      if (typeof context.resume === "function" && context.state !== "running") {
        await context.resume();
      }
      if (disposed || token !== previewToken || controller.disposed || controller.host.shell.started) return;
      const cacheKey = `${String(resource.containerId ?? currentTrackId.toLowerCase())}\n${name.toLowerCase()}`;
      let cache = previewBufferCache.get(context);
      if (!cache) {
        cache = new Map();
        previewBufferCache.set(context, cache);
      }
      let buffer = cache.get(cacheKey);
      if (!buffer) {
        buffer = await decodeBgmResource(resource, context, Q9);
        cache.set(cacheKey, buffer);
      }
      if (disposed || token !== previewToken || controller.disposed || controller.host.shell.started) return;
      const source = context.createBufferSource();
      const gain = context.createGain();
      source.buffer = buffer;
      source.loop = true;
      if (typeof source.addEventListener === "function" && typeof gain.gain?.setValueAtTime === "function") {
        S9(context, source, "bgm", gain);
        he(gain.gain, 1, context.currentTime ?? 0);
      } else {
        if (gain.gain && typeof gain.gain.value === "number") gain.gain.value = 0.6;
        source.connect(gain);
        gain.connect(context.destination);
      }
      activePreview = { source, gain };
      source.start();
      previewState = "playing";
      syncPreviewButton();
    } catch {
      if (disposed || token !== previewToken) return;
      stopPreview(true);
    }
  };
  populateBgmSelect(select, currentNames, readSavedBgmOverride());
  syncPreviewButton();
  previewButton.addEventListener("click", () => {
    if (previewState === "playing") {
      stopPreview(true);
      return;
    }
    if (previewState === "idle") {
      void startPreview(select.value);
    }
  });
  select.addEventListener("change", () => {
    const value = select.value;
    const wasPreviewing = previewState !== "idle";
    writeSavedBgmOverride(value);
    populateBgmSelect(select, currentNames, value);
    controller.host.getInterfaceAudio()?.playClick();
    if (wasPreviewing) {
      if (value && currentResources.has(value)) void startPreview(value);
      else stopPreview(true);
      return;
    }
    syncPreviewButton();
  });
  hostElement.append(wrapper);
  const refresh = async (nextTrackId: string): Promise<void> => {
    const generation = ++refreshGeneration;
    const catalog = await loadTrackBgmCatalog(controller, nextTrackId);
    if (disposed || generation !== refreshGeneration) return;
    currentTrackId = nextTrackId;
    currentNames = catalog.names;
    currentResources = catalog.resources;
    populateBgmSelect(select, currentNames, readSavedBgmOverride());
    if (previewState !== "idle" && (!playingName || !currentResources.has(playingName))) {
      stopPreview(true);
      return;
    }
    syncPreviewButton();
  };
  void refresh(trackId);
  return {
    refresh,
    dispose(restoreLobby = true) {
      if (disposed) return;
      disposed = true;
      refreshGeneration++;
      stopPreview(restoreLobby);
      wrapper.remove();
    },
  };
}
function mountRecorderPicker(
  controller: ReadyHomeController,
  hostElement: HTMLElement,
  onStartRecord: () => void,
  initialDisabled: boolean,
): { dispose(): void; setDisabled(disabled: boolean): void } {
  const doc = hostElement.ownerDocument;
  const wrapper = doc.createElement("div");
  wrapper.className = "ai-rec-picker";
  wrapper.title = REC_TOOLTIP;
  const label = doc.createElement("label");
  const title = doc.createElement("span");
  title.className = "ai-rec-label";
  title.textContent = "녹화";
  const prefs = getAIRecorderPrefs();
  const captureSelect = doc.createElement("select");
  captureSelect.setAttribute("aria-label", "캡처 대상");
  captureSelect.title = REC_TOOLTIP;
  for (const mode of AI_RECORD_CAPTURE_MODES) {
    const option = doc.createElement("option");
    option.value = mode.id;
    option.textContent = mode.label;
    captureSelect.append(option);
  }
  captureSelect.value = prefs.captureMode;
  label.append(title, captureSelect);
  const resSelect = doc.createElement("select");
  resSelect.setAttribute("aria-label", "녹화 해상도");
  for (const preset of AI_RECORD_RESOLUTIONS) {
    const option = doc.createElement("option");
    option.value = preset.id;
    option.textContent = preset.label;
    resSelect.append(option);
  }
  resSelect.value = prefs.resolutionId;
  const syncResolutionState = (): void => {
    const isTab = captureSelect.value === "tab";
    resSelect.disabled = isTab;
    resSelect.title = isTab ? TAB_RES_DISABLED_TOOLTIP : REC_TOOLTIP;
  };
  syncResolutionState();
  const fpsSelect = doc.createElement("select");
  fpsSelect.setAttribute("aria-label", "녹화 프레임률");
  fpsSelect.title = REC_TOOLTIP;
  for (const fps of AI_RECORD_FPS_OPTIONS) {
    const option = doc.createElement("option");
    option.value = String(fps);
    option.textContent = `${fps}fps`;
    fpsSelect.append(option);
  }
  fpsSelect.value = String(prefs.fps);
  const containerSelect = doc.createElement("select");
  containerSelect.setAttribute("aria-label", "녹화 형식");
  containerSelect.title = REC_TOOLTIP;
  for (const container of AI_RECORD_CONTAINERS) {
    const option = doc.createElement("option");
    option.value = container.id;
    option.textContent = container.label;
    containerSelect.append(option);
  }
  containerSelect.value = prefs.container;
  const codecSelect = doc.createElement("select");
  codecSelect.setAttribute("aria-label", "녹화 코덱");
  codecSelect.title = REC_TOOLTIP;
  const refreshCodecOptions = (container: AIRecordContainerId, preferred: AIRecordCodecId): void => {
    const codecOptions = getSupportedAIRecordCodecs(container);
    const supportedIds = new Set(codecOptions.map(codec => codec.id));
    codecSelect.replaceChildren();
    for (const codec of codecOptions) {
      const option = doc.createElement("option");
      option.value = codec.id;
      option.textContent = codec.label;
      codecSelect.append(option);
    }
    codecSelect.value = supportedIds.has(preferred) ? preferred : "auto";
  };
  refreshCodecOptions(prefs.container, prefs.codecId);
  const bitrateLabel = doc.createElement("label");
  const bitrateTitle = doc.createElement("span");
  bitrateTitle.className = "ai-rec-label";
  bitrateTitle.textContent = "화질";
  const bitrateSelect = doc.createElement("select");
  bitrateSelect.setAttribute("aria-label", "녹화 화질 (비트레이트)");
  bitrateSelect.title = REC_TOOLTIP;
  for (const preset of AI_RECORD_BITRATES) {
    const option = doc.createElement("option");
    option.value = String(preset.value);
    option.textContent = preset.label;
    bitrateSelect.append(option);
  }
  bitrateSelect.value = String(prefs.bitrateMbps ?? 0);
  bitrateLabel.append(bitrateTitle, bitrateSelect);
  const startButton = doc.createElement("button");
  startButton.type = "button";
  startButton.className = "ai-rec-start";
  startButton.textContent = "● 녹화 시작";
  startButton.title = REC_TOOLTIP;
  startButton.setAttribute("aria-label", "AI 주행 녹화 시작");
  startButton.disabled = initialDisabled;
  wrapper.append(label, resSelect, fpsSelect, containerSelect, codecSelect, bitrateLabel, startButton);
  const stop = (event: Event) => event.stopPropagation();
  wrapper.addEventListener("pointerdown", stop);
  wrapper.addEventListener("click", stop);
  wrapper.addEventListener("keydown", stop);
  const readCurrentPrefs = () => ({
    captureMode: (captureSelect.value || "canvas") as AIRecordCaptureMode,
    container: (containerSelect.value || "auto") as AIRecordContainerId,
    resolutionId: resSelect.value as AIRecordResolutionId,
    fps: Number(fpsSelect.value) as AIRecordFps,
    codecId: (codecSelect.value || "auto") as AIRecordCodecId,
    bitrateMbps: Number(bitrateSelect.value) as AIRecordBitrateMbps,
  });
  const persistPrefs = (): void => {
    saveAIRecorderPrefs(readCurrentPrefs());
  };
  captureSelect.addEventListener("change", () => {
    syncResolutionState();
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
  });
  resSelect.addEventListener("change", () => {
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
  });
  fpsSelect.addEventListener("change", () => {
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
  });
  containerSelect.addEventListener("change", () => {
    const nextContainer = (containerSelect.value || "auto") as AIRecordContainerId;
    const currentCodec = (codecSelect.value || "auto") as AIRecordCodecId;
    refreshCodecOptions(nextContainer, currentCodec);
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
  });
  codecSelect.addEventListener("change", () => {
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
  });
  bitrateSelect.addEventListener("change", () => {
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
  });
  startButton.addEventListener("click", () => {
    if (startButton.disabled) return;
    persistPrefs();
    controller.host.getInterfaceAudio()?.playClick();
    onStartRecord();
  });
  hostElement.append(wrapper);
  return {
    setDisabled(disabled: boolean) {
      startButton.disabled = disabled;
    },
    dispose() {
      wrapper.remove();
    },
  };
}
function close(controller: ReadyHomeController, state: State, restoreBgm = true): void {
  state.popup?.abort(); state.popup = undefined;
  state.bgmPicker?.dispose(restoreBgm); state.bgmPicker = undefined;
  state.recPicker?.dispose(); state.recPicker = undefined;
  state.bottomDock?.remove(); state.bottomDock = undefined;
  state.choice?.dispose(); state.choice = undefined;
  state.records?.dispose(); state.records = undefined;
  state.preview?.dispose(); state.preview = undefined;
  const window = state.window; state.window = undefined; state.generation++;
  if (controller.aiRankingWindow === window) controller.aiRankingWindow = undefined;
  window?.dispose();
}
/** 查看跑法: the race advances this clock once per frame, and the key display follows it. */
class ViewClock extends AIFrameClock {
  constructor(private readonly onFrame: () => void) { super(); }
  override advance(...frame: Parameters<AIFrameClock["advance"]>): void { super.advance(...frame); this.onFrame(); }
}
/** `view`: 查看跑法. The run's 指法 drives the race with its keys on screen; nothing is saved or uploaded. */
async function start(controller: ReadyHomeController, state: State, prepared: Pick<Prepared, "input" | "track" | "kart" | "vizBundle">, id: number,
  view?: AIRunRow): Promise<void> {
  sessionFor(state);
  const host = controller.host, previous = host.getSelection(), previousOptions = host.getReadyOptions();
  if (!previous || controller.disposed) throw new Error("请先完成游戏角色设置。");
  const { input, track, kart } = prepared;
  if (!aiKartAllowed(kart)) throw new Error("不能选择纸箱车，请重新选择原厂车辆。");
  let keys: AIKeyOverlay | undefined;
  const matchingRuns = [...state.rows.values()].filter(run =>
    run.status === "finished" && run.elapsedMs > 0 &&
    run.trackId.toLowerCase() === track.id.toLowerCase() &&
    run.laps === input.laps && run.speed === input.speed && run.booster === input.booster);
  const previousBestMs = view
    ? null
    : (matchingRuns.length ? Math.min(...matchingRuns.map(run => run.elapsedMs)) : null);
  const ai: AIRaceRequest = {
    id, input, cursor: 0, previousBestMs,
    ...(prepared.vizBundle ? { vizBundle: prepared.vizBundle } : {}),
    clock: view ? new ViewClock(() => keys?.update()) : new AIFrameClock(),
    restore() {
      keys?.dispose(); keys = undefined;
      host.setSelection(previous); host.setReadyOptions(previousOptions);
      controller.homeRequested = true; controller.homePage = "single";
      ai.removeVisibilityListener?.();
    },
    onReturn() {
      if (view) notice(state, viewed(view, ai.result));
      else if (ai.error) notice(state, ai.error);
      void openReadyHome(controller, "single").then(() => openReadyAIRanking(controller));
    },
    onResult(result, replay) {
      if (view) return;
      const entry: PendingAIResult = { key: `${state.owner}\n${id}`, owner: state.owner, id, result, replay };
      notice(state, "正在保存跑图结果…");
      void (async () => {
        try { await retainAIResult(entry); } catch { notice(state, "本地持久保存不可用，请保留此页面直到上传完成。"); }
        try { await publish(state, entry); }
        catch (error) {
          notice(state, `结果尚未上传：${error instanceof Error ? error.message : String(error)} 可重试保存或下载录像。`);
          await refreshPending(state);
        }
      })();
    },
  };
  // Watching leaves the player's own track, kart and chosen file as they are.
  if (!view) {
    state.track = track; state.kart = kart; state.laps = input.laps;
    state.settings = { speed: input.speed, booster: input.booster, showGhost: false }; state.prepared = undefined;
  }
  close(controller, state, false);
  try {
    await controller.startRaceFromReady({ ...previous, story: undefined, ranked: undefined, aiRace: ai,
      mapPath: track.path, trackId: track.id, vehiclePath: kart.path, vehicleItemId: kart.itemId, vehicleSystemKey: kart.systemKey },
    { ...previousOptions, speed: input.speed === 4 ? 4 : 7, settingSpeed: input.speed, version: "国服", booster: input.booster, showGhost: false });
    if (host.shell.current === "Ready") throw new Error(view ? "跑法未能开始播放，请重试。" : "跑图未能开始，文件已保留，可在我的上传中重试。");
    if (state.prepared?.vizBundle === prepared.vizBundle) state.prepared = undefined;
    if (view && !ai.result) keys = AIKeyOverlay.open(host.root, ai, `AI 指法 · ${view.nickname}`);
  } catch (error) {
    if (!controller.disposed && !host.shell.started) host.getBgm()?.playReady?.();
    ai.restore(); notice(state, error instanceof Error ? error.message : String(error));
    await openReadyAIRanking(controller); throw error;
  }
}
async function chooseTrack(controller: ReadyHomeController, state: State, selected: string): Promise<ReadyTrack | undefined> {
  const library = controller.host.getLibrary(); if (!library) return;
  const tracks = await library.timeAttackTrackCatalog();
  const window = state.window;
  return new Promise((resolve, reject) => {
    let view: { dispose(): void } | undefined;
    const done = (track?: ReadyTrack) => {
      view?.dispose(); state.choice = undefined;
      if (window) window.selectionDialog = undefined;
      if (state.records) state.records.selectionDialog = undefined;
      resolve(track);
    };
    void (_7 as unknown as { load(options: Record<string, unknown>): Promise<{ show(): void; dispose(): void }> }).load({
      library, root: controller.host.root, tracks, selectedTrackId: selected,
      randomGroups: [], randomTrackNames: new Map(), favoriteTrackIds: new Set(), getFavoriteCount: () => 0,
      onFavoriteChange: () => {}, onCancel: () => done(), onInteraction: () => controller.host.getAudioContext()?.resume(),
      onError: (error: unknown) => { done(); notice(state, String(error)); }, onNotice: () => {},
      onConfirm: (choice: TrackChoice) => done(choice.kind === "track" ? choice.track : undefined),
    }).then(next => {
      view = next;
      if (!window || window.closed) { done(); return; }
      state.choice = { dispose: () => done() }; window.selectionDialog = next;
      if (state.records) state.records.selectionDialog = next;
      next.show();
    }).catch(reject);
  });
}
async function chooseKart(controller: ReadyHomeController, state: State): Promise<AIKart | undefined> {
  const library = controller.host.getLibrary(); if (!library) return;
  const selection = controller.host.getSelection(); if (!selection?.characterItemId) return;
  const [garage, environment] = await Promise.all([library.timeAttackGarageCatalog(), controller.acquireReadyToonEnvironment(library)]);
  const window = state.window; if (!environment || !window || window.closed) return;
  return new Promise((resolve, reject) => {
    void AIKartPicker.open({ library, root: controller.host.root, catalog: garage as never, environment,
      stageBinding: controller.host.toonStageBinding, selectedKartItemId: state.kart.itemId,
      selectedCharacterItemId: selection.characterItemId!,
      onHover: () => controller.host.getInterfaceAudio()?.playHover(),
      onActivate: () => controller.host.getInterfaceAudio()?.playClick(),
      onInteraction: () => { void controller.host.getAudioContext()?.resume(); },
    }, kart => {
      state.choice = undefined; if (window) window.selectionDialog = undefined; resolve(kart);
    }).then(picker => {
      if (!window || window.closed) picker.dispose();
      else { state.choice = picker; window.selectionDialog = picker; }
    }).catch(reject);
  });
}
async function trackLaps(controller: ReadyHomeController, trackId: string): Promise<number> {
  const library = controller.host.getLibrary() as unknown as { trackMetadata(id: string): Promise<{ laps?: number } | undefined> };
  return aiRunLaps((await library.trackMetadata(trackId))?.laps);
}
/** 标准速度 and 个人赛, whatever the player's own time attack is set to. */
function ruleSettings(): RankingSettings {
  return { speed: AI_RUN_RULES.speed, booster: AI_RUN_RULES.booster, showGhost: false };
}
async function loadPreview(controller: ReadyHomeController, state: State): Promise<void> {
  const window = state.window, kart = state.kart, library = controller.host.getLibrary(), selection = controller.host.getSelection();
  if (!window || !library || !selection) return;
  state.preview?.dispose(); state.preview = undefined; window.setPreview(undefined);
  try {
    const [environment, catalog] = await Promise.all([controller.acquireReadyToonEnvironment(library), library.timeAttackGarageCatalog()]);
    const character = catalog.characters.find(entry => entry.itemId === selection.characterItemId && entry.path === selection.characterPath);
    if (!environment || !character || state.window !== window || state.kart !== kart) return;
    const profile = defaultLocalProfile();
    profile.equipment.itemIds[1] = character.itemId; profile.equipment.itemIds[3] = kart.itemId;
    const preview = await (ny as unknown as { load(...args: unknown[]): Promise<{ dispose(): void; render(context: CanvasRenderingContext2D, rect: unknown, time: number): void }> })
      .load(library, kart, character, environment, controller.host.toonStageBinding, profile);
    if (state.window !== window || state.kart !== kart) { preview.dispose(); return; }
    state.preview = preview; window.setPreview(preview);
  } catch (error) { controller.host.hud.showDebugText(`AI 原厂车辆预览：${String(error)}`, "error"); }
}
function selectionOf(row: AIRunRow): AISelection {
  return { trackId: row.trackId, kartId: row.kartId, laps: row.laps, speed: row.speed, booster: row.booster };
}
/** What to tell the player back on the AI 榜 after 查看跑法. */
function viewed(row: AIRunRow, result: AIRunResult | undefined): string {
  if (!result || result.status === "cancelled") return "";
  if (result.status !== "finished") return `${row.nickname} 的指法已执行完，这次重跑没有完赛。`;
  return row.status === "finished" && row.elapsedMs !== result.elapsedMs
    ? `${row.nickname} 的跑法播放完毕：这次重跑 ${aiTime(result.elapsedMs)}，榜上成绩 ${aiTime(row.elapsedMs)}。`
    : `${row.nickname} 的跑法播放完毕：${aiTime(result.elapsedMs)}。`;
}
/** 查看跑法: the uploaded 指法 drives the run's own track and stock kart in the ordinary race. */
async function viewRun(controller: ReadyHomeController, state: State, row: AIRunRow): Promise<void> {
  const bytes = await downloadAIFile(sessionFor(state), row.id, "source");
  await start(controller, state, await identify(controller, bytes, selectionOf(row)), row.id, row);
}
/** Who won 与 AI 对战, with both times: the verdict, the two times, the gap. */
function versusResult(row: AIRunRow, outcome: { finished: boolean; elapsedMs: number }): string[] {
  const ai = `${row.nickname} 的 AI ${aiTime(row.elapsedMs)}`;
  if (!outcome.finished) return ["没有完成比赛。", `${ai}。`];
  const won = beatsAIRun(outcome.elapsedMs, row.elapsedMs);
  const gap = (Math.abs(outcome.elapsedMs - row.elapsedMs) / 1000).toFixed(3);
  return [won ? "你赢了！" : "AI 赢了。", `你 ${aiTime(outcome.elapsedMs)}，${ai}。`,
    outcome.elapsedMs === row.elapsedMs ? "用时相同。" : `${won ? "快" : "慢"} ${gap} 秒。`];
}
/** 与 AI 对战: the run's recording is the Ghost of the player's own race (ai-versus.ts). */
async function versusRun(controller: ReadyHomeController, state: State, row: AIRunRow): Promise<void> {
  const library = controller.host.getLibrary(); if (!library) return;
  if (row.status !== "finished" || !row.hasReplay) throw new Error("这份指法没有完赛录像，不能对战。");
  const bytes = await downloadAIFile(sessionFor(state), row.id, "replay");
  const track = (await library.timeAttackTrackCatalog()).find(track => track.id.toLowerCase() === row.trackId.toLowerCase());
  if (!track) throw new Error("缺少录像对应赛道。");
  close(controller, state, false);
  try {
    await startAIVersus(controller, { ksv: bytes, trackId: track.id, trackPath: track.path, riderName: row.nickname,
      laps: row.laps, speed: row.speed, booster: row.booster,
      onReturn: outcome => {
        const result = versusResult(row, outcome);
        notice(state, result.join(""));
        void openReadyHome(controller, "single").then(() => openReadyAIRanking(controller)).then(() => {
          // A finished race is answered in a box, as a 排位计时赛 run is.
          if (!outcome.finished || !state.window || state.window.closed) return;
          const popup = new AbortController(); state.popup?.abort(); state.popup = popup;
          // "|" breaks the box's lines.
          void openMessengerMessage(library as never, controller.host.root, "与 AI 对战", result.join("|"), {}, popup.signal)
            .catch(() => {}).finally(() => { if (state.popup === popup) state.popup = undefined; });
        });
      } });
  } catch (error) {
    if (!controller.disposed && !controller.host.shell.started) controller.host.getBgm()?.playReady?.();
    await openReadyAIRanking(controller); throw error;
  }
}
/** A click on a ranking row: 查看跑法 or 与 AI 对战. */
function chooseRunAction(controller: ReadyHomeController, state: State, row: AIRunRow): Promise<AIRunChoice | undefined> {
  const library = controller.host.getLibrary(), window = state.window;
  if (!library || !window || window.closed) return Promise.resolve(undefined);
  return new Promise((resolve, reject) => {
    let dialog: AIRunChoiceDialog | undefined, settled = false;
    const settle = (choice?: AIRunChoice) => {
      if (settled) return;
      settled = true; state.choice = undefined; window.selectionDialog = undefined; resolve(choice);
    };
    // Taken at once, so a second click while the dialog loads opens nothing.
    const owner = { dispose: () => { settle(); dialog?.dispose(); } };
    state.choice = owner; window.selectionDialog = owner;
    void AIRunChoiceDialog.open({ library: library as unknown as BmlLibrary, root: controller.host.root,
      summary: `第 ${row.rank} 名 · ${row.nickname} · ${translateItemName(row.kartName)} · ${aiTime(row.elapsedMs)}`,
      versus: row.status === "finished" && row.hasReplay, onChoose: settle,
    }).then(opened => {
      dialog = opened;
      if (settled || window.closed) opened.dispose();
    }).catch(error => {
      if (settled) return;
      settled = true; state.choice = undefined; window.selectionDialog = undefined; reject(error);
    });
  });
}
async function recordAction(controller: ReadyHomeController, state: State, action: "view" | "versus" | "source" | "replay" | "run" | "delete", row: AIRunRow): Promise<void> {
  const library = controller.host.getLibrary(); if (!library) return;
  if (action === "delete") {
    const yes = await openMessengerMessage(library as never, controller.host.root, "AI 榜", `删除“${row.filename}”及其录像？`, { yes: "删除", no: "取消" });
    if (!yes) return;
    await deleteAIRun(sessionFor(state), row.id); await forgetAIResult(`${state.owner}\n${row.id}`);
    await Promise.all([state.records?.reload(), loadRanking(state), refreshPending(state)]); return;
  }
  if (action === "view") { await viewRun(controller, state, row); return; }
  if (action === "versus") { await versusRun(controller, state, row); return; }
  const bytes = await downloadAIFile(sessionFor(state), row.id, action === "replay" ? "replay" : "source");
  if (action === "source" || action === "replay") { downloadReplayFile(bytes, action === "source" ? row.filename : `AI-${row.id}-${row.status}.ksv`); return; }
  if ((await pendingAIResults(state.owner)).some(entry => entry.id === row.id)) throw new Error("这份指法已有待保存结果，请先重试保存。");
  await start(controller, state, await identify(controller, bytes, selectionOf(row)), row.id);
}
async function retry(state: State): Promise<void> { for (const entry of await pendingAIResults(state.owner)) await publish(state, entry); }
async function downloadPending(state: State): Promise<void> {
  for (const entry of await pendingAIResults(state.owner)) if (entry.replay) downloadReplayFile(entry.replay, `AI-${entry.id}-${entry.result.status}.ksv`);
}
/** The dialog stays outside `execute`, which treats an open dialog as busy; the chosen action runs inside it. */
async function openRun(controller: ReadyHomeController, state: State, row: AIRunRow): Promise<void> {
  if (state.busy || state.choice || state.records) return;
  try {
    const choice = await chooseRunAction(controller, state, row);
    if (choice) await execute(state, () => recordAction(controller, state, choice, row));
  } catch (error) { notice(state, error instanceof Error ? error.message : String(error)); }
}
async function openRecords(controller: ReadyHomeController, state: State, mine: boolean): Promise<void> {
  const library = controller.host.getLibrary(), parent = state.window; if (!library || !parent) return;
  const filter = mine ? { mine: true, page: 1 } : { trackId: state.track.id, laps: state.laps,
    speed: state.settings.speed, booster: state.settings.booster, mine: false, page: 1 };
  const window = await AIRankingWindow.open({ library: library as unknown as BmlLibrary, root: controller.host.root,
    filter, trackTitle: trackDisplayTitle(state.track.id), load: filter => listAIRuns(sessionFor(state), filter),
    onClose: () => { state.choice?.dispose(); state.choice = undefined; state.records = undefined; parent.selectionDialog = undefined; },
    onTrack: async () => {
      const track = await chooseTrack(controller, state, window.options.filter.trackId ?? state.track.id); if (!track) return;
      window.options.filter.trackId = track.id; window.options.filter.page = 1; window.options.trackTitle = trackDisplayTitle(track.id);
      // The list of one track is the list of its own lap count (我的上传 lists every upload and has no such filter).
      if (!mine) window.options.filter.laps = await trackLaps(controller, track.id);
      await window.reload();
    },
    onAction: (action, row) => recordAction(controller, state, action, row),
    onRetrySave: () => retry(state), onDownloadPending: () => downloadPending(state),
  });
  if (parent.closed || window.closed) { window.dispose(); return; }
  state.records = window;
  // Keep ownership explicit so closing Ready also disposes all nested dialogs.
  parent.selectionDialog = window;
  await refreshPending(state);
}
export function openReadyAIRanking(controller: ReadyHomeController): Promise<void> {
  const existing = openings.get(controller); if (existing) return existing;
  const promise = buildReadyAIRanking(controller).finally(() => { openings.delete(controller); });
  openings.set(controller, promise); return promise;
}
async function buildReadyAIRanking(controller: ReadyHomeController): Promise<void> {
  const session = activeBrowserSession(), library = controller.host.getLibrary();
  if (!session || !library || controller.disposed) return;
  let state = states.get(controller);
  if (state?.owner === owner(session) && (state.window || state.opening)) return state.opening;
  if (!state || state.owner !== owner(session)) {
    if (state) close(controller, state);
    const [tracks, garage] = await Promise.all([library.timeAttackTrackCatalog(), library.timeAttackGarageCatalog()]);
    const selection = controller.host.getSelection();
    const track = tracks.find(track => track.id === selection?.trackId) ?? tracks[0];
    const karts = (garage.karts as AIKart[]).filter(aiKartAllowed);
    const kart = karts.find(kart => kart.itemId === selection?.vehicleItemId) ?? karts.find(kart => kart.itemId === 1587) ?? karts[0];
    if (!track || !kart) return;
    state = { track, kart, laps: await trackLaps(controller, track.id), settings: ruleSettings(),
      owner: owner(session), saving: new Map(), rows: new Map(), busy: false, generation: 0, message: "" };
    states.set(controller, state);
  } else {
    // Back from a run: an earlier upload may have been driven with another speed, mode or lap count.
    state.settings = ruleSettings(); state.laps = await trackLaps(controller, state.track.id);
  }
  const s = state;
  const stopStream = (stream: MediaStream | null): void => {
    if (!stream) return;
    for (const track of stream.getTracks()) {
      try { track.stop(); } catch { /* Already stopped. */ }
    }
  };
  const isShareCancelledError = (error: unknown): boolean => {
    if (!error || typeof error !== "object") return false;
    const name = "name" in error ? String((error as { name?: unknown }).name ?? "") : "";
    return name === "NotAllowedError" || name === "AbortError";
  };
  const launchRun = (window: RankingReadyWindow, record: boolean): void => {
    if (s.busy || s.choice || s.records) return;
    const prefs = record ? getAIRecorderPrefs() : null;
    // Call getDisplayMedia synchronously inside the click gesture before any await.
    const tabStreamPromise: Promise<MediaStream> | null =
      record && prefs?.captureMode === "tab"
        ? acquireAIRecordingTabStream(prefs)
        : null;
    void execute(s, async () => {
      let tabStream: MediaStream | null = null;
      let armedWithStream = false;
      try {
        if (!record) {
          disarmAIRecording();
        } else if (tabStreamPromise) {
          try {
            tabStream = await tabStreamPromise;
          } catch (error) {
            if (isShareCancelledError(error)) {
              notice(s, "탭 공유가 취소되어 녹화를 시작하지 않았습니다.");
              return;
            }
            throw error;
          }
        }
        if (window.closed) return;
        if (!s.prepared) {
          const file = await chooseFile(controller.host.root); if (!file || window.closed) return;
          if (file.size > MAX_AI_BUNDLE_BYTES) throw new Error("AI 번들(.zip) 크기는 128 MB를 초과할 수 없습니다.");
          const bytes = new Uint8Array(await file.arrayBuffer());
          if (isZipBytes(bytes, file.name)) {
            const vizBundle = parseAiBundleZip(bytes);
            const jsonName = /\.zip$/i.test(file.name) ? file.name.replace(/\.zip$/i, ".json") : `${file.name}.json`;
            const uploadFile = new File([Uint8Array.from(vizBundle.keysBytes)], jsonName, { type: "application/json" });
            s.prepared = { file: uploadFile, ...await identify(controller, vizBundle.keysBytes, config(s)), requestId: newRequestId(), vizBundle };
          } else {
            if (file.size > MAX_AI_FILE_BYTES) throw new Error("指法 JSON 不能超过 8 MB。");
            s.prepared = { file, ...await identify(controller, bytes, config(s)), requestId: newRequestId() };
          }
        }
        if (window.closed) return;
        const prepared = s.prepared;
        notice(s, record ? "指法 업로드 중 · 완료되면 녹화와 함께 주행을 시작합니다…" : "正在上传指法，上传完成后自动开始跑图…");
        const row = await uploadAIInput(sessionFor(s), prepared.file, prepared.file.name, prepared.requestId, config(s)).catch(error => {
          // A 指法 the AI 榜 already has is not sent again: the next 开始 asks for another file.
          if (error instanceof AIRunError && error.code === AI_RUN_DUPLICATE && s.prepared === prepared) s.prepared = undefined;
          throw error;
        });
        if (window.closed) return;
        if (record && prefs) {
          armAIRecording(prefs, tabStream);
          armedWithStream = true;
          tabStream = null;
        }
        try {
          await start(controller, s, prepared, row.id);
        } catch (error) {
          if (record) disarmAIRecording();
          throw error;
        }
      } finally {
        if (tabStream && !armedWithStream) {
          stopStream(tabStream);
        }
      }
    });
  };
  s.opening = (async () => {
    const window = await RankingReadyWindow.open({ library: library as unknown as BmlLibrary, root: controller.host.root,
      trackId: s.track.id, trackTitle: trackDisplayTitle(s.track.id), trackPath: s.track.path, settings: s.settings, hasGhost: () => false,
      onClose: () => close(controller, s), onDispose: () => close(controller, s),
      // Speed and mode are not the player's to choose here (AI_RUN_RULES); the window offers no other.
      onSettings: () => { s.settings = ruleSettings(); },
      onTrack: () => { void execute(s, async () => {
        const track = await chooseTrack(controller, s, s.track.id); if (!track || window.closed) return;
        s.track = track; s.laps = await trackLaps(controller, track.id); s.prepared = undefined;
        close(controller, s); await openReadyAIRanking(controller);
      }); },
      onItems: () => { void execute(s, async () => {
        const kart = await chooseKart(controller, s); if (!kart || window.closed) return;
        s.kart = kart; s.prepared = undefined; window.updateAI({ kartTitle: translateItemName(kart.title) }); await loadPreview(controller, s);
      }); },
      onStart: () => { launchRun(window, false); },
      onReplay: row => { const run = s.rows.get(row); if (run) void openRun(controller, s, run); },
      ai: { kartTitle: translateItemName(s.kart.title), laps: s.laps, busy: s.busy, pending: 0, message: s.message,
        onRecords: mine => { void execute(s, () => openRecords(controller, s, mine)); },
        onRetrySave: () => { void execute(s, () => retry(s)); }, onDownloadPending: () => { void execute(s, () => downloadPending(s)); } },
      onHover: () => controller.host.getInterfaceAudio()?.playHover(), onActivate: () => controller.host.getInterfaceAudio()?.playClick(),
    });
    if (controller.disposed || !controller.activeHome || window.closed) { window.dispose(); return; }
    s.window = window; controller.aiRankingWindow = window;
    if (window.element) {
      const dock = window.element.ownerDocument.createElement("div");
      dock.className = "ai-ready-bottom-dock";
      window.element.append(dock);
      s.bottomDock = dock;
      s.bgmPicker = mountBgmPicker(controller, dock, s.track.id);
      s.recPicker = mountRecorderPicker(controller, dock, () => launchRun(window, true), s.busy);
    }
    void Promise.all([refreshPending(s), loadRanking(s), loadPreview(controller, s)]);
  })().finally(() => { s.opening = undefined; });
  return s.opening;
}

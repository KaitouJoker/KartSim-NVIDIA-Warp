/** Browser-native WebGL canvas + Web Audio recorder for AI time-attack races. */
import { setApplicationRenderResolutionOverride } from "../app/application-controls";
import { getAudioMasterTap } from "../generated/library.js";

export type AIRecordResolutionId = "native" | "1080p" | "1440p" | "4k";

export interface AIRecordResolutionPreset {
  readonly id: AIRecordResolutionId;
  readonly label: string;
  readonly width: number;
  readonly height: number;
  readonly bitrate: number;
}

export const AI_RECORD_RESOLUTIONS: readonly AIRecordResolutionPreset[] = [
  { id: "native", label: "현재 화면", width: 0, height: 0, bitrate: 20_000_000 },
  { id: "1080p", label: "1080p (FHD)", width: 1920, height: 1080, bitrate: 20_000_000 },
  { id: "1440p", label: "1440p (QHD)", width: 2560, height: 1440, bitrate: 35_000_000 },
  { id: "4k", label: "4K (UHD)", width: 3840, height: 2160, bitrate: 60_000_000 },
] as const;

export const AI_RECORD_FPS_OPTIONS = [60, 30] as const;
export type AIRecordFps = (typeof AI_RECORD_FPS_OPTIONS)[number];

export type AIRecordCodecId = "auto" | "av1" | "vp9" | "h264" | "vp8";

export interface AIRecordCodecPreset {
  readonly id: AIRecordCodecId;
  readonly label: string;
  readonly mimeCandidates: readonly string[];
}

export const AI_RECORD_CODECS: readonly AIRecordCodecPreset[] = [
  {
    id: "auto",
    label: "자동",
    mimeCandidates: [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=av01.0.08M.08,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm;codecs=vp9",
      "video/webm",
    ],
  },
  {
    id: "av1",
    label: "AV1",
    mimeCandidates: [
      "video/webm;codecs=av01.0.08M.08,opus",
      "video/webm;codecs=av01,opus",
      "video/webm;codecs=av01",
      "video/mp4;codecs=av01.0.08M.08,mp4a.40.2",
    ],
  },
  {
    id: "vp9",
    label: "VP9",
    mimeCandidates: ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp9"],
  },
  {
    id: "h264",
    label: "H.264",
    mimeCandidates: [
      "video/webm;codecs=h264,opus",
      "video/webm;codecs=h264",
      "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
      "video/mp4",
    ],
  },
  {
    id: "vp8",
    label: "VP8",
    mimeCandidates: ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp8"],
  },
] as const;

export interface AIRecorderPrefs {
  resolutionId: AIRecordResolutionId;
  fps: AIRecordFps;
  codecId?: AIRecordCodecId;
}

export interface AIRecordStartMeta {
  trackId?: string;
  label?: string;
}

export interface AIRecorderStopOptions {
  download?: boolean;
}

export interface AIRecorderHost {
  renderer?: unknown;
  audio?: unknown;
  hud?: unknown;
  root?: unknown;
  camera?: unknown;
  cameras?: unknown;
  session?: unknown;
  activeBlackBar?: unknown;
}

const PREFS_STORAGE_KEY = "kartsim.aiRecorderPrefs";
const DEFAULT_PREFS: Required<AIRecorderPrefs> = {
  resolutionId: "1080p",
  fps: 60,
  codecId: "auto",
};
const RECORDER_TIMESLICE_MS = 1_000;
const STATUS_TICK_MS = 500;
const REVOKE_URL_DELAY_MS = 30_000;
const STOP_TIMEOUT_MS = 5_000;

interface ActiveRecording {
  host: AIRecorderHost;
  recorder: MediaRecorder;
  canvasStream: MediaStream;
  combinedStream: MediaStream;
  audioMaster: GainNode | null;
  audioDest: MediaStreamAudioDestinationNode | null;
  chunks: Blob[];
  mimeType: string;
  codecTag: string;
  preset: AIRecordResolutionPreset;
  fps: AIRecordFps;
  trackId: string;
  label: string | undefined;
  startedAtMs: number;
  appliedResolutionOverride: boolean;
  suppressDownload: boolean;
  stopPromise: Promise<Blob | null> | null;
  pillEl: HTMLDivElement | null;
  timerEl: HTMLSpanElement | null;
  timerId: ReturnType<typeof setInterval> | null;
  finishTimerId: ReturnType<typeof setTimeout> | null;
  onBeforeUnload: (() => void) | null;
}

let armed = false;
let armedPrefs: AIRecorderPrefs | null = null;
let active: ActiveRecording | null = null;

function isResolutionId(value: unknown): value is AIRecordResolutionId {
  return AI_RECORD_RESOLUTIONS.some((preset) => preset.id === value);
}

function isRecordFps(value: unknown): value is AIRecordFps {
  return value === 60 || value === 30;
}

function isCodecId(value: unknown): value is AIRecordCodecId {
  return AI_RECORD_CODECS.some((codec) => codec.id === value);
}

function normalizePrefs(input?: Partial<AIRecorderPrefs> | null): Required<AIRecorderPrefs> {
  const resolutionId = isResolutionId(input?.resolutionId)
    ? input.resolutionId
    : DEFAULT_PREFS.resolutionId;
  const fps = isRecordFps(input?.fps) ? input.fps : DEFAULT_PREFS.fps;
  const codecId = isCodecId(input?.codecId) ? input.codecId : DEFAULT_PREFS.codecId;
  return { resolutionId, fps, codecId };
}

function codecPresetForId(id: AIRecordCodecId): AIRecordCodecPreset {
  return AI_RECORD_CODECS.find((codec) => codec.id === id) ?? AI_RECORD_CODECS[0]!;
}

function isMimeSupported(mime: string): boolean {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return false;
  }
  try {
    return MediaRecorder.isTypeSupported(mime);
  } catch {
    return false;
  }
}

function extensionForMime(mimeType: string): "mp4" | "webm" {
  return mimeType.toLowerCase().startsWith("video/mp4") ? "mp4" : "webm";
}

function codecTagForMime(mimeType: string, fallbackCodecId: AIRecordCodecId): string {
  const lower = mimeType.toLowerCase();
  if (lower.includes("av01")) return "AV1";
  if (lower.includes("vp9")) return "VP9";
  if (lower.includes("h264") || lower.includes("avc1")) return "H.264";
  if (lower.includes("vp8")) return "VP8";
  if (fallbackCodecId !== "auto") return codecPresetForId(fallbackCodecId).label;
  return "";
}

function formatPillStatus(state: ActiveRecording, elapsedMs: number): string {
  const codecSuffix = state.codecTag ? ` ${state.codecTag}` : "";
  return `REC ${formatDuration(elapsedMs)} · ${shortPresetLabel(state.preset)} ${state.fps}fps${codecSuffix}`;
}

function presetForId(id: AIRecordResolutionId): AIRecordResolutionPreset {
  return (
    AI_RECORD_RESOLUTIONS.find((preset) => preset.id === id) ??
    AI_RECORD_RESOLUTIONS[1]!
  );
}

function shortPresetLabel(preset: AIRecordResolutionPreset): string {
  if (preset.id === "4k") return "4K";
  if (preset.id === "native") return "현재 화면";
  return preset.id;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function formatDuration(elapsedMs: number): string {
  const totalSec = Math.max(0, Math.floor(elapsedMs / 1_000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatTimestamp(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}` +
    `-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  );
}

function sanitizeTrackId(trackId: string | undefined): string {
  const cleaned = (trackId ?? "")
    .trim()
    .replace(/[\x00-\x1f\x7f<>:"/\\|?*\u202a-\u202e\u2066-\u2069]/g, "_")
    .replace(/\s+/g, "-")
    .replace(/^[. _-]+|[. _-]+$/g, "")
    .slice(0, 60);
  return cleaned || "ai-race";
}

function formatFileSizeMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function notifyHud(host: AIRecorderHost | undefined, message: string, kind: "info" | "error"): void {
  try {
    const hud = host?.hud as { showDebugText?(message: string, kind: string): void } | null | undefined;
    hud?.showDebugText?.(message, kind);
  } catch {
    // HUD may be disposed during shutdown.
  }
}

function stopStreamTracks(stream: MediaStream | null | undefined): void {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Ignore tracks already stopped by the browser.
    }
  }
}

function disconnectAudioTap(
  audioMaster: GainNode | null,
  audioDest: MediaStreamAudioDestinationNode | null,
): void {
  if (!audioMaster || !audioDest) return;
  try {
    audioMaster.disconnect(audioDest);
  } catch {
    // Ignore if already disconnected.
  }
}

function restoreResolutionOverride(host: AIRecorderHost, applied: boolean): void {
  if (!applied) return;
  try {
    setApplicationRenderResolutionOverride(host, null);
  } catch {
    // Ignore restoration errors during teardown/unload.
  }
}

function clearTimers(state: ActiveRecording): void {
  if (state.timerId !== null) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
  if (state.finishTimerId !== null) {
    clearTimeout(state.finishTimerId);
    state.finishTimerId = null;
  }
}

function detachBeforeUnload(state: ActiveRecording): void {
  if (state.onBeforeUnload && typeof window !== "undefined") {
    window.removeEventListener("beforeunload", state.onBeforeUnload);
    state.onBeforeUnload = null;
  }
}

function removePill(state: ActiveRecording): void {
  state.pillEl?.remove();
  state.pillEl = null;
  state.timerEl = null;
}

function buildStatusPill(state: ActiveRecording): {
  pillEl: HTMLDivElement;
  timerEl: HTMLSpanElement;
} | null {
  if (typeof document === "undefined" || !document.body) return null;

  const pillEl = document.createElement("div");
  pillEl.dataset.aiRecorderPill = "true";
  Object.assign(pillEl.style, {
    position: "fixed",
    top: "12px",
    left: "12px",
    zIndex: "99999",
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    padding: "5px 10px",
    borderRadius: "999px",
    background: "rgba(14, 18, 28, 0.86)",
    color: "#f4f7fb",
    border: "1px solid rgba(255, 92, 108, 0.5)",
    boxShadow: "0 4px 14px rgba(0, 0, 0, 0.35)",
    backdropFilter: "blur(6px)",
    font: '600 12px/1.2 system-ui, -apple-system, "Segoe UI", "Malgun Gothic", sans-serif',
    fontVariantNumeric: "tabular-nums",
    userSelect: "none",
    pointerEvents: "auto",
  });

  const dotEl = document.createElement("span");
  dotEl.textContent = "●";
  Object.assign(dotEl.style, {
    color: "#ff4757",
    fontSize: "11px",
    lineHeight: "1",
  });

  const timerEl = document.createElement("span");
  timerEl.textContent = formatPillStatus(state, 0);

  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.textContent = "저장";
  saveBtn.title = "녹화를 종료하고 영상 파일로 저장합니다.";
  Object.assign(saveBtn.style, {
    marginLeft: "2px",
    padding: "2px 8px",
    borderRadius: "999px",
    border: "1px solid rgba(255, 92, 108, 0.72)",
    background: "rgba(220, 48, 72, 0.88)",
    color: "#fff",
    font: "inherit",
    fontSize: "11px",
    cursor: "pointer",
  });
  saveBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    void stopAIRecording(state.host, { download: true });
  });

  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.textContent = "취소";
  cancelBtn.title = "저장하지 않고 녹화를 취소합니다.";
  Object.assign(cancelBtn.style, {
    padding: "2px 8px",
    borderRadius: "999px",
    border: "1px solid rgba(255, 255, 255, 0.24)",
    background: "rgba(255, 255, 255, 0.1)",
    color: "#dce5f2",
    font: "inherit",
    fontSize: "11px",
    cursor: "pointer",
  });
  cancelBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    void cancelAIRecording(state.host);
  });

  pillEl.append(dotEl, timerEl, saveBtn, cancelBtn);
  document.body.append(pillEl);
  return { pillEl, timerEl };
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  if (typeof document === "undefined" || typeof URL === "undefined") return;
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.hidden = true;
  document.body.append(link);
  try {
    link.click();
  } finally {
    link.remove();
    setTimeout(() => {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // Ignore already revoked URLs.
      }
    }, REVOKE_URL_DELAY_MS);
  }
}

function waitForRecorderStop(recorder: MediaRecorder): Promise<void> {
  if (recorder.state === "inactive") return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    let timeoutId: ReturnType<typeof setTimeout> | null = null;
    const finish = () => {
      if (settled) return;
      settled = true;
      if (timeoutId !== null) clearTimeout(timeoutId);
      recorder.removeEventListener("stop", finish);
      resolve();
    };
    recorder.addEventListener("stop", finish, { once: true });
    timeoutId = setTimeout(finish, STOP_TIMEOUT_MS);
    try {
      recorder.stop();
    } catch {
      finish();
    }
  });
}

function createMediaRecorder(
  stream: MediaStream,
  mimeType: string,
  bitrate: number,
): MediaRecorder {
  if (mimeType) {
    try {
      return new MediaRecorder(stream, {
        mimeType,
        videoBitsPerSecond: bitrate,
      });
    } catch {
      // Fall back to browser default container/codec when negotiation fails.
    }
  }
  return new MediaRecorder(stream, { videoBitsPerSecond: bitrate });
}

export function getAIRecorderPrefs(): AIRecorderPrefs {
  try {
    if (typeof localStorage === "undefined") return { ...DEFAULT_PREFS };
    const raw = localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PREFS };
    const parsed = JSON.parse(raw) as Partial<AIRecorderPrefs> | null;
    return normalizePrefs(parsed);
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

export function saveAIRecorderPrefs(prefs: Partial<AIRecorderPrefs>): AIRecorderPrefs {
  const next = normalizePrefs({ ...getAIRecorderPrefs(), ...prefs });
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(next));
    }
  } catch {
    // Ignore storage quota or privacy-mode errors.
  }
  return next;
}

export function getSupportedAIRecordCodecs(): readonly AIRecordCodecPreset[] {
  return AI_RECORD_CODECS.filter(
    (codec) =>
      codec.id === "auto" || codec.mimeCandidates.some((mime) => isMimeSupported(mime)),
  );
}

export function pickSupportedMimeType(codecId: AIRecordCodecId = "auto"): string {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  const primary = codecPresetForId(isCodecId(codecId) ? codecId : "auto");
  for (const mime of primary.mimeCandidates) {
    if (isMimeSupported(mime)) return mime;
  }
  if (primary.id !== "auto") {
    for (const mime of AI_RECORD_CODECS[0]!.mimeCandidates) {
      if (isMimeSupported(mime)) return mime;
    }
  }
  return "";
}

/** Arm recording for the next AI race without capturing lobby/loading frames. */
export function armAIRecording(prefs?: Partial<AIRecorderPrefs>): AIRecorderPrefs {
  const nextPrefs = normalizePrefs(prefs ?? getAIRecorderPrefs());
  armed = true;
  armedPrefs = nextPrefs;
  return nextPrefs;
}

/** Cancel armed recording before the AI race starts. */
export function disarmAIRecording(): void {
  armed = false;
  armedPrefs = null;
}

export function isAIRecordingArmed(): boolean {
  return armed;
}

export function isAIRecording(): boolean {
  return active !== null;
}

/** Start recording if previously armed. Returns true when capture begins. */
export function startAIRecordingIfArmed(
  host: AIRecorderHost,
  meta?: AIRecordStartMeta,
): boolean {
  if (!armed || active !== null) return false;
  const prefs = armedPrefs ?? getAIRecorderPrefs();
  armed = false;
  armedPrefs = null;

  const preset = presetForId(prefs.resolutionId);
  let appliedResolutionOverride = false;
  let canvasStream: MediaStream | null = null;
  let combinedStream: MediaStream | null = null;
  let audioMaster: GainNode | null = null;
  let audioDest: MediaStreamAudioDestinationNode | null = null;

  try {
    const renderer = host.renderer as { domElement?: HTMLCanvasElement | null } | null | undefined;
    const canvas = renderer?.domElement;
    if (!canvas || typeof canvas.captureStream !== "function") {
      throw new Error("WebGL 캔버스 captureStream API를 사용할 수 없습니다.");
    }
    if (typeof MediaRecorder === "undefined") {
      throw new Error("이 브라우저에서는 MediaRecorder를 지원하지 않습니다.");
    }

    if (preset.width > 0 && preset.height > 0) {
      setApplicationRenderResolutionOverride(host, {
        width: preset.width,
        height: preset.height,
      });
      appliedResolutionOverride = true;
    }

    canvasStream = canvas.captureStream(prefs.fps);
    const videoTracks = canvasStream.getVideoTracks();
    if (videoTracks.length === 0) {
      throw new Error("캔버스 비디오 트랙을 생성하지 못했습니다.");
    }

    combinedStream = new MediaStream();
    for (const track of videoTracks) combinedStream.addTrack(track);

    const audio = host.audio as { context?: AudioContext | null } | null | undefined;
    const audioCtx = audio?.context;
    if (audioCtx && typeof audioCtx.createMediaStreamDestination === "function") {
      try {
        const master = getAudioMasterTap(audioCtx) as GainNode | null | undefined;
        if (master && typeof master.connect === "function") {
          const dest = audioCtx.createMediaStreamDestination();
          master.connect(dest);
          audioMaster = master;
          audioDest = dest;
          for (const track of dest.stream.getAudioTracks()) {
            combinedStream.addTrack(track);
          }
        } else {
          console.warn("[ai-recorder] audio master tap unavailable; recording video only.");
        }
      } catch (audioError) {
        console.warn("[ai-recorder] audio tap failed; recording video only:", audioError);
        disconnectAudioTap(audioMaster, audioDest);
        stopStreamTracks(audioDest?.stream);
        audioMaster = null;
        audioDest = null;
      }
    } else {
      console.warn("[ai-recorder] AudioContext unavailable; recording video only.");
    }

    const selectedCodecId: AIRecordCodecId = isCodecId(prefs.codecId) ? prefs.codecId : "auto";
    const negotiatedMime = pickSupportedMimeType(selectedCodecId);
    const recorder = createMediaRecorder(combinedStream, negotiatedMime, preset.bitrate);
    const effectiveMime = recorder.mimeType || negotiatedMime || "video/webm";
    const state: ActiveRecording = {
      host,
      recorder,
      canvasStream,
      combinedStream,
      audioMaster,
      audioDest,
      chunks: [],
      mimeType: effectiveMime,
      codecTag: codecTagForMime(effectiveMime, selectedCodecId),
      preset,
      fps: prefs.fps,
      trackId: sanitizeTrackId(meta?.trackId),
      label: meta?.label,
      startedAtMs: Date.now(),
      appliedResolutionOverride,
      suppressDownload: false,
      stopPromise: null,
      pillEl: null,
      timerEl: null,
      timerId: null,
      finishTimerId: null,
      onBeforeUnload: null,
    };

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) state.chunks.push(event.data);
    });
    recorder.addEventListener("error", (event) => {
      const err = (event as Event & { error?: unknown }).error ?? event;
      console.error("[ai-recorder] MediaRecorder error:", err);
      notifyHud(state.host, `녹화 오류: ${errorMessage(err)}`, "error");
    });

    const onBeforeUnload = () => {
      clearTimers(state);
      removePill(state);
      try {
        if (state.recorder.state !== "inactive") state.recorder.stop();
      } catch {
        // Best-effort shutdown on unload.
      }
      stopStreamTracks(state.combinedStream);
      stopStreamTracks(state.canvasStream);
      stopStreamTracks(state.audioDest?.stream);
      disconnectAudioTap(state.audioMaster, state.audioDest);
      restoreResolutionOverride(state.host, state.appliedResolutionOverride);
      if (active === state) active = null;
    };
    state.onBeforeUnload = onBeforeUnload;
    if (typeof window !== "undefined") {
      window.addEventListener("beforeunload", onBeforeUnload);
    }

    recorder.start(RECORDER_TIMESLICE_MS);
    active = state;

    const pill = buildStatusPill(state);
    if (pill) {
      state.pillEl = pill.pillEl;
      state.timerEl = pill.timerEl;
      state.timerId = setInterval(() => {
        if (!state.timerEl || active !== state) return;
        state.timerEl.textContent = formatPillStatus(state, Date.now() - state.startedAtMs);
      }, STATUS_TICK_MS);
    }

    return true;
  } catch (error) {
    stopStreamTracks(combinedStream);
    stopStreamTracks(canvasStream);
    stopStreamTracks(audioDest?.stream);
    disconnectAudioTap(audioMaster, audioDest);
    restoreResolutionOverride(host, appliedResolutionOverride);
    active = null;
    console.error("[ai-recorder] failed to start recording:", error);
    notifyHud(host, `녹화 시작 실패: ${errorMessage(error)}`, "error");
    return false;
  }
}

/** Schedule automatic stop + download shortly after FINISH so banners are included. */
export function scheduleAIRecordingFinishStop(delayMs = 2_500): void {
  const state = active;
  if (!state) return;
  if (state.finishTimerId !== null) {
    clearTimeout(state.finishTimerId);
    state.finishTimerId = null;
  }
  const waitMs = Number.isFinite(delayMs) ? Math.max(0, delayMs) : 2_500;
  state.finishTimerId = setTimeout(() => {
    state.finishTimerId = null;
    if (active !== state) return;
    void stopAIRecording(state.host, { download: true });
  }, waitMs);
}

/** Idempotently stop the active recording, restore resolution/audio, and optionally download. */
export function stopAIRecording(
  host?: AIRecorderHost,
  options: AIRecorderStopOptions = {},
): Promise<Blob | null> {
  const download = options.download ?? true;
  const state = active;
  if (!state) return Promise.resolve(null);

  if (!download) state.suppressDownload = true;
  if (state.stopPromise) return state.stopPromise;

  const targetHost = host ?? state.host;
  clearTimers(state);
  detachBeforeUnload(state);
  removePill(state);

  const stopPromise = (async (): Promise<Blob | null> => {
    try {
      await waitForRecorderStop(state.recorder);
    } finally {
      stopStreamTracks(state.combinedStream);
      stopStreamTracks(state.canvasStream);
      stopStreamTracks(state.audioDest?.stream);
      disconnectAudioTap(state.audioMaster, state.audioDest);
      restoreResolutionOverride(targetHost, state.appliedResolutionOverride);
      if (active === state) active = null;
    }

    if (state.suppressDownload) {
      notifyHud(targetHost, "녹화 취소됨", "info");
      return null;
    }
    if (state.chunks.length === 0) {
      notifyHud(targetHost, "녹화된 영상 데이터가 없습니다.", "error");
      return null;
    }

    try {
      const blobType = state.mimeType || "video/webm";
      const ext = extensionForMime(blobType);
      const blob = new Blob(state.chunks, { type: blobType });
      const filename =
        `${state.trackId}-${state.preset.id}-${state.fps}fps-${formatTimestamp(new Date())}.${ext}`;
      triggerBlobDownload(blob, filename);
      notifyHud(targetHost, `녹화 저장 완료 (${formatFileSizeMb(blob.size)})`, "info");
      return blob;
    } catch (error) {
      console.error("[ai-recorder] failed to save recording:", error);
      notifyHud(targetHost, `녹화 저장 실패: ${errorMessage(error)}`, "error");
      return null;
    }
  })();

  state.stopPromise = stopPromise;
  return stopPromise;
}

/** Abort any active recording without downloading and clear armed state. */
export function cancelAIRecording(host?: AIRecorderHost): Promise<Blob | null> {
  disarmAIRecording();
  return stopAIRecording(host, { download: false });
}

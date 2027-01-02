/** Browser-native WebGL canvas / tab + Web Audio recorder for AI time-attack races. */
import { setApplicationRenderResolutionOverride } from "../app/application-controls";
import { setPostRenderFrameHook } from "../app/frame-loop";
import { loadRenderFpsCap } from "../app/render-fps-cap";
import { getAudioMasterTap } from "../generated/library.js";

export type AIRecordCaptureMode = "canvas" | "tab";

export interface AIRecordCaptureModePreset {
  readonly id: AIRecordCaptureMode;
  readonly label: string;
}

export const AI_RECORD_CAPTURE_MODES: readonly AIRecordCaptureModePreset[] = [
  { id: "canvas", label: "캔버스 (고해상도·HUD 제외)" },
  { id: "tab", label: "탭 전체 (HUD 포함)" },
] as const;

export type AIRecordContainerId = "auto" | "mp4" | "webm" | "mkv";

export interface AIRecordContainerPreset {
  readonly id: AIRecordContainerId;
  readonly label: string;
}

export const AI_RECORD_CONTAINERS: readonly AIRecordContainerPreset[] = [
  { id: "auto", label: "자동" },
  { id: "mp4", label: "MP4 (.mp4)" },
  { id: "webm", label: "WebM (.webm)" },
  { id: "mkv", label: "MKV (.mkv)" },
] as const;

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
  { id: "1080p", label: "1080p (FHD)", width: 1920, height: 1080, bitrate: 30_000_000 },
  { id: "1440p", label: "1440p (QHD)", width: 2560, height: 1440, bitrate: 50_000_000 },
  { id: "4k", label: "4K (UHD)", width: 3840, height: 2160, bitrate: 80_000_000 },
] as const;

export type AIRecordBitrateMbps = 0 | 20 | 35 | 50 | 80 | 120;

export interface AIRecordBitratePreset {
  readonly value: AIRecordBitrateMbps;
  readonly label: string;
}

export const AI_RECORD_BITRATES = [
  { value: 0, label: "자동" },
  { value: 20, label: "20 Mbps" },
  { value: 35, label: "35 Mbps" },
  { value: 50, label: "50 Mbps" },
  { value: 80, label: "80 Mbps" },
  { value: 120, label: "120 Mbps" },
] as const;

export const AI_RECORD_FPS_OPTIONS = [60, 30] as const;
export type AIRecordFps = (typeof AI_RECORD_FPS_OPTIONS)[number];

export type AIRecordCodecId = "auto" | "h264" | "vp9" | "av1" | "vp8";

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
      "video/mp4;codecs=avc1.640033,mp4a.40.2",
      "video/mp4;codecs=avc1.4D4033,mp4a.40.2",
      "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
      "video/mp4;codecs=avc1.640033",
      "video/mp4;codecs=avc1.4D4033",
      "video/mp4;codecs=avc1.42E01E",
      "video/webm;codecs=h264,opus",
      "video/webm;codecs=h264",
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8,opus",
      "video/webm;codecs=vp8",
      "video/webm;codecs=av01.0.08M.08,opus",
      "video/webm;codecs=av01.0.08M.08",
      "video/mp4;codecs=av01.0.08M.08,mp4a.40.2",
      "video/mp4;codecs=av01.0.08M.08",
      "video/webm",
    ],
  },
  {
    id: "h264",
    label: "H.264",
    mimeCandidates: [
      "video/mp4;codecs=avc1.640033,mp4a.40.2",
      "video/mp4;codecs=avc1.4D4033,mp4a.40.2",
      "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
      "video/mp4;codecs=avc1.640033",
      "video/mp4;codecs=avc1.4D4033",
      "video/mp4;codecs=avc1.42E01E",
      "video/mp4",
      "video/webm;codecs=h264,opus",
      "video/webm;codecs=h264",
    ],
  },
  {
    id: "vp9",
    label: "VP9",
    mimeCandidates: [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp9",
      "video/mp4;codecs=vp09.00.51.08,mp4a.40.2",
      "video/mp4;codecs=vp09.00.51.08",
    ],
  },
  {
    id: "av1",
    label: "AV1",
    mimeCandidates: [
      "video/webm;codecs=av01.0.08M.08,opus",
      "video/webm;codecs=av01.0.08M.08",
      "video/webm;codecs=av01,opus",
      "video/webm;codecs=av01",
      "video/mp4;codecs=av01.0.08M.08,mp4a.40.2",
      "video/mp4;codecs=av01.0.08M.08",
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
  captureMode?: AIRecordCaptureMode;
  container?: AIRecordContainerId;
  bitrateMbps?: AIRecordBitrateMbps;
}

export interface AIRecordFormatRequest {
  codecId?: AIRecordCodecId;
  container?: AIRecordContainerId;
  width?: number;
  height?: number;
  fps?: number;
}

export interface AIRecordFormatResult {
  mimeType: string;
  extension: "mp4" | "webm" | "mkv";
  fallbackNote?: string;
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
  captureMode: "canvas",
  container: "auto",
  bitrateMbps: 0,
};
const RECORDER_TIMESLICE_MS = 1_000;
const STATUS_TICK_MS = 500;
const REVOKE_URL_DELAY_MS = 30_000;
const STOP_TIMEOUT_MS = 5_000;
const MKV_FALLBACK_NOTE = "WebM/EBML 호환 .mkv 저장";

type CanvasCaptureTrackWithRequestFrame = MediaStreamTrack & {
  requestFrame?: () => void;
};

interface ActiveRecording {
  host: AIRecorderHost;
  recorder: MediaRecorder;
  sourceStream: MediaStream;
  combinedStream: MediaStream;
  audioMaster: GainNode | null;
  audioDest: MediaStreamAudioDestinationNode | null;
  chunks: Blob[];
  mimeType: string;
  extension: "mp4" | "webm" | "mkv";
  codecTag: string;
  captureMode: AIRecordCaptureMode;
  preset: AIRecordResolutionPreset;
  fps: AIRecordFps;
  bitrate: number;
  trackId: string;
  label: string | undefined;
  startedAtMs: number;
  appliedResolutionOverride: boolean;
  registeredFrameHook: boolean;
  trackEndedCleanup: (() => void) | null;
  cancelled: boolean;
  cropPromise: Promise<void> | null;
  suppressDownload: boolean;
  stopPromise: Promise<Blob | null> | null;
  pillEl: HTMLDivElement | null;
  timerEl: HTMLSpanElement | null;
  timerId: ReturnType<typeof setInterval> | null;
  finishTimerId: ReturnType<typeof setTimeout> | null;
  onBeforeUnload: (() => void) | null;
}

let armed = false;
let armedPrefs: Required<AIRecorderPrefs> | null = null;
let armedStream: MediaStream | null = null;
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

function isCaptureMode(value: unknown): value is AIRecordCaptureMode {
  return AI_RECORD_CAPTURE_MODES.some((mode) => mode.id === value);
}

function isContainerId(value: unknown): value is AIRecordContainerId {
  return AI_RECORD_CONTAINERS.some((container) => container.id === value);
}

function isBitrateMbps(value: unknown): value is AIRecordBitrateMbps {
  return AI_RECORD_BITRATES.some((preset) => preset.value === value);
}

function normalizePrefs(input?: Partial<AIRecorderPrefs> | null): Required<AIRecorderPrefs> {
  const resolutionId = isResolutionId(input?.resolutionId)
    ? input.resolutionId
    : DEFAULT_PREFS.resolutionId;
  const fps = isRecordFps(input?.fps) ? input.fps : DEFAULT_PREFS.fps;
  const codecId = isCodecId(input?.codecId) ? input.codecId : DEFAULT_PREFS.codecId;
  const captureMode = isCaptureMode(input?.captureMode)
    ? input.captureMode
    : DEFAULT_PREFS.captureMode;
  const container = isContainerId(input?.container)
    ? input.container
    : DEFAULT_PREFS.container;
  const bitrateMbps = isBitrateMbps(input?.bitrateMbps)
    ? input.bitrateMbps
    : DEFAULT_PREFS.bitrateMbps;
  return { resolutionId, fps, codecId, captureMode, container, bitrateMbps };
}

/** Resolve target video bitrate (bps) from explicit preference or actual recording dimensions. */
export function resolveAIRecordBitrate(
  bitrateMbps: AIRecordBitrateMbps | undefined,
  width: number,
  height: number,
): number {
  if (isBitrateMbps(bitrateMbps) && bitrateMbps > 0) {
    return bitrateMbps * 1_000_000;
  }
  const maxDim = Math.max(Number(width) || 0, Number(height) || 0);
  if (maxDim >= 3840) return 80_000_000;
  if (maxDim >= 2560) return 50_000_000;
  if (maxDim >= 1920) return 30_000_000;
  return 20_000_000;
}

function formatBitrateLabel(bitrateBps: number): string {
  const mbps = Math.max(1, Math.round(bitrateBps / 1_000_000));
  return `${mbps}Mbps`;
}

function resolveTabCropElement(host: AIRecorderHost): HTMLElement | null {
  if (typeof HTMLElement === "undefined") return null;
  if (host.root instanceof HTMLElement) return host.root;
  const renderer = host.renderer as { domElement?: HTMLCanvasElement | null } | null | undefined;
  const parent = renderer?.domElement?.parentElement;
  if (parent instanceof HTMLElement) return parent;
  return null;
}

function codecPresetForId(id: AIRecordCodecId): AIRecordCodecPreset {
  return AI_RECORD_CODECS.find((codec) => codec.id === id) ?? AI_RECORD_CODECS[0]!;
}

/** Pick an AV1 level string large enough for the target resolution. */
function av1CodecForSize(width: number, height: number, _fps: number): string {
  const maxDim = Math.max(Number(width) || 0, Number(height) || 0);
  if (maxDim >= 3840 || maxDim > 2560) return "av01.0.13M.08"; // Level 5.1
  if (maxDim >= 2560) return "av01.0.12M.08"; // Level 5.0
  return "av01.0.08M.08"; // Level 4.0
}

function candidatesForCodecInContainer(
  codecId: AIRecordCodecId,
  container: "mp4" | "webm" | "mkv",
  av1Codec: string,
): string[] {
  if (container === "mp4") {
    switch (codecId) {
      case "h264":
        return [
          "video/mp4;codecs=avc1.640033,mp4a.40.2",
          "video/mp4;codecs=avc1.4D4033,mp4a.40.2",
          "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
          "video/mp4;codecs=avc1.640033",
          "video/mp4;codecs=avc1.4D4033",
          "video/mp4;codecs=avc1.42E01E",
          "video/mp4",
        ];
      case "vp9":
        return [
          "video/mp4;codecs=vp09.00.51.08,mp4a.40.2",
          "video/mp4;codecs=vp09.00.51.08",
          "video/mp4;codecs=vp9,mp4a.40.2",
          "video/mp4;codecs=vp9",
        ];
      case "av1":
        return [
          `video/mp4;codecs=${av1Codec},mp4a.40.2`,
          `video/mp4;codecs=${av1Codec}`,
          "video/mp4;codecs=av01,mp4a.40.2",
          "video/mp4;codecs=av01",
        ];
      case "vp8":
        return [];
      case "auto":
        return [
          ...candidatesForCodecInContainer("h264", "mp4", av1Codec).slice(0, -1),
          ...candidatesForCodecInContainer("vp9", "mp4", av1Codec),
          ...candidatesForCodecInContainer("av1", "mp4", av1Codec),
          "video/mp4",
        ];
    }
  }

  if (container === "webm") {
    switch (codecId) {
      case "h264":
        return ["video/webm;codecs=h264,opus", "video/webm;codecs=h264"];
      case "vp9":
        return ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp9"];
      case "vp8":
        return ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp8"];
      case "av1":
        return [
          `video/webm;codecs=${av1Codec},opus`,
          `video/webm;codecs=${av1Codec}`,
          "video/webm;codecs=av01,opus",
          "video/webm;codecs=av01",
        ];
      case "auto":
        return [
          ...candidatesForCodecInContainer("h264", "webm", av1Codec),
          ...candidatesForCodecInContainer("vp9", "webm", av1Codec),
          ...candidatesForCodecInContainer("vp8", "webm", av1Codec),
          ...candidatesForCodecInContainer("av1", "webm", av1Codec),
          "video/webm",
        ];
    }
  }

  // container === "mkv"
  switch (codecId) {
    case "h264":
      return [
        "video/x-matroska;codecs=avc1.640033,opus",
        "video/x-matroska;codecs=avc1.4D4033,opus",
        "video/x-matroska;codecs=avc1.42E01E,opus",
        "video/x-matroska;codecs=h264,opus",
        "video/x-matroska;codecs=avc1,opus",
        "video/x-matroska;codecs=h264",
        "video/x-matroska",
      ];
    case "vp9":
      return ["video/x-matroska;codecs=vp9,opus", "video/x-matroska;codecs=vp9"];
    case "vp8":
      return ["video/x-matroska;codecs=vp8,opus", "video/x-matroska;codecs=vp8"];
    case "av1":
      return [
        `video/x-matroska;codecs=${av1Codec},opus`,
        `video/x-matroska;codecs=${av1Codec}`,
        "video/x-matroska;codecs=av01,opus",
        "video/x-matroska;codecs=av01",
      ];
    case "auto":
      return [
        ...candidatesForCodecInContainer("h264", "mkv", av1Codec).slice(0, -1),
        ...candidatesForCodecInContainer("vp9", "mkv", av1Codec),
        ...candidatesForCodecInContainer("vp8", "mkv", av1Codec),
        ...candidatesForCodecInContainer("av1", "mkv", av1Codec),
        "video/x-matroska",
      ];
  }
}

function autoContainerCandidatesForCodec(codecId: AIRecordCodecId, av1Codec: string): string[] {
  switch (codecId) {
    case "h264":
      return [
        ...candidatesForCodecInContainer("h264", "mp4", av1Codec),
        ...candidatesForCodecInContainer("h264", "webm", av1Codec),
      ];
    case "vp9":
      return [
        ...candidatesForCodecInContainer("vp9", "webm", av1Codec),
        ...candidatesForCodecInContainer("vp9", "mp4", av1Codec),
      ];
    case "vp8":
      return candidatesForCodecInContainer("vp8", "webm", av1Codec);
    case "av1":
      return [
        ...candidatesForCodecInContainer("av1", "webm", av1Codec),
        ...candidatesForCodecInContainer("av1", "mp4", av1Codec),
      ];
    case "auto":
      // HW-friendly priority: H.264/MP4 -> H.264/WebM -> VP9/WebM -> VP8/WebM -> AV1 -> video/webm
      return [
        ...candidatesForCodecInContainer("h264", "mp4", av1Codec).slice(0, -1),
        ...candidatesForCodecInContainer("h264", "webm", av1Codec),
        ...candidatesForCodecInContainer("vp9", "webm", av1Codec),
        ...candidatesForCodecInContainer("vp8", "webm", av1Codec),
        `video/webm;codecs=${av1Codec},opus`,
        `video/webm;codecs=${av1Codec}`,
        `video/mp4;codecs=${av1Codec},mp4a.40.2`,
        `video/mp4;codecs=${av1Codec}`,
        "video/webm",
      ];
  }
}

function firstSupportedMime(candidates: readonly string[]): string {
  for (const mime of candidates) {
    if (isMimeSupported(mime)) return mime;
  }
  return "";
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
  if (lower.includes("vp9") || lower.includes("vp09")) return "VP9";
  if (lower.includes("h264") || lower.includes("avc1")) return "H.264";
  if (lower.includes("vp8")) return "VP8";
  if (fallbackCodecId !== "auto") return codecPresetForId(fallbackCodecId).label;
  return "";
}

function formatPillStatus(state: ActiveRecording, elapsedMs: number): string {
  const codecSuffix = state.codecTag ? ` ${state.codecTag}` : "";
  return `REC ${formatDuration(elapsedMs)} · ${shortPresetLabel(state.preset)} ${state.fps}fps ${formatBitrateLabel(state.bitrate)}${codecSuffix}`;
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

function clearPostRenderFrameHook(registered: boolean): void {
  if (!registered) return;
  try {
    setPostRenderFrameHook(null);
  } catch {
    // Ignore teardown errors.
  }
}

function detachTrackEndedListeners(state: ActiveRecording): void {
  if (!state.trackEndedCleanup) return;
  try {
    state.trackEndedCleanup();
  } catch {
    // Ignore listener cleanup errors.
  }
  state.trackEndedCleanup = null;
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
    const mimeAttempts: MediaRecorderOptions[] = [
      {
        mimeType,
        videoBitsPerSecond: bitrate,
        videoBitrateMode: "constant",
      } as unknown as MediaRecorderOptions,
      { mimeType, videoBitsPerSecond: bitrate },
      { mimeType },
    ];
    for (const options of mimeAttempts) {
      try {
        return new MediaRecorder(stream, options);
      } catch {
        // Retry with less strict MediaRecorder options.
      }
    }
  }
  const fallbackAttempts: MediaRecorderOptions[] = [
    {
      videoBitsPerSecond: bitrate,
      videoBitrateMode: "constant",
    } as unknown as MediaRecorderOptions,
    { videoBitsPerSecond: bitrate },
  ];
  for (const options of fallbackAttempts) {
    try {
      return new MediaRecorder(stream, options);
    } catch {
      // Retry without unsupported options.
    }
  }
  return new MediaRecorder(stream);
}

export function getAIRecorderPrefs(): Required<AIRecorderPrefs> {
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

export function saveAIRecorderPrefs(prefs: Partial<AIRecorderPrefs>): Required<AIRecorderPrefs> {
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

export function getSupportedAIRecordCodecs(
  container: AIRecordContainerId = "auto",
): readonly AIRecordCodecPreset[] {
  const normalizedContainer = isContainerId(container) ? container : "auto";
  const defaultAv1 = "av01.0.08M.08";
  return AI_RECORD_CODECS.filter((codec) => {
    if (codec.id === "auto") return true;
    const candidates =
      normalizedContainer === "auto"
        ? autoContainerCandidatesForCodec(codec.id, defaultAv1)
        : normalizedContainer === "mkv"
          ? [
              ...candidatesForCodecInContainer(codec.id, "mkv", defaultAv1),
              ...candidatesForCodecInContainer(codec.id, "webm", defaultAv1),
            ]
          : candidatesForCodecInContainer(codec.id, normalizedContainer, defaultAv1);
    return candidates.some((mime) => isMimeSupported(mime));
  });
}

/** Pick the best supported MIME type, output extension, and optional fallback note. */
export function pickSupportedFormat(request: AIRecordFormatRequest = {}): AIRecordFormatResult {
  const codecId: AIRecordCodecId = isCodecId(request.codecId) ? request.codecId : "auto";
  const container: AIRecordContainerId = isContainerId(request.container) ? request.container : "auto";
  const av1Codec = av1CodecForSize(request.width ?? 0, request.height ?? 0, request.fps ?? 60);

  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    if (container === "mkv") {
      return { mimeType: "", extension: "mkv", fallbackNote: MKV_FALLBACK_NOTE };
    }
    if (container === "mp4") {
      return { mimeType: "", extension: "mp4" };
    }
    return { mimeType: "", extension: "webm" };
  }

  if (container === "mp4") {
    const primary = firstSupportedMime(candidatesForCodecInContainer(codecId, "mp4", av1Codec));
    if (primary) return { mimeType: primary, extension: "mp4" };
    if (codecId !== "auto") {
      const anyMp4 = firstSupportedMime(candidatesForCodecInContainer("auto", "mp4", av1Codec));
      if (anyMp4) return { mimeType: anyMp4, extension: "mp4" };
    }
    const fallbackMime = firstSupportedMime(autoContainerCandidatesForCodec("auto", av1Codec));
    return {
      mimeType: fallbackMime,
      extension: extensionForMime(fallbackMime),
      fallbackNote: "MP4 미지원 — WebM 저장",
    };
  }

  if (container === "webm") {
    const primary = firstSupportedMime(candidatesForCodecInContainer(codecId, "webm", av1Codec));
    if (primary) return { mimeType: primary, extension: "webm" };
    if (codecId !== "auto") {
      const anyWebm = firstSupportedMime(candidatesForCodecInContainer("auto", "webm", av1Codec));
      if (anyWebm) return { mimeType: anyWebm, extension: "webm" };
    }
    const fallbackMime = firstSupportedMime(autoContainerCandidatesForCodec("auto", av1Codec));
    return {
      mimeType: fallbackMime,
      extension: extensionForMime(fallbackMime),
      ...(fallbackMime.toLowerCase().startsWith("video/mp4")
        ? { fallbackNote: "WebM 미지원 — MP4 저장" }
        : {}),
    };
  }

  if (container === "mkv") {
    const nativeMkv = firstSupportedMime(candidatesForCodecInContainer(codecId, "mkv", av1Codec));
    if (nativeMkv) return { mimeType: nativeMkv, extension: "mkv" };
    if (codecId !== "auto") {
      const anyMkv = firstSupportedMime(candidatesForCodecInContainer("auto", "mkv", av1Codec));
      if (anyMkv) return { mimeType: anyMkv, extension: "mkv" };
    }
    const ebmlWebm =
      firstSupportedMime(candidatesForCodecInContainer(codecId, "webm", av1Codec)) ||
      firstSupportedMime(candidatesForCodecInContainer("auto", "webm", av1Codec));
    return {
      mimeType: ebmlWebm,
      extension: "mkv",
      fallbackNote: MKV_FALLBACK_NOTE,
    };
  }

  // container === "auto"
  const primary = firstSupportedMime(autoContainerCandidatesForCodec(codecId, av1Codec));
  if (primary) return { mimeType: primary, extension: extensionForMime(primary) };
  if (codecId !== "auto") {
    const fallbackMime = firstSupportedMime(autoContainerCandidatesForCodec("auto", av1Codec));
    if (fallbackMime) return { mimeType: fallbackMime, extension: extensionForMime(fallbackMime) };
  }
  return { mimeType: "", extension: "webm" };
}

export function pickSupportedMimeType(codecId: AIRecordCodecId = "auto"): string {
  return pickSupportedFormat({ codecId, container: "auto" }).mimeType;
}

/**
 * Acquire a current-tab display stream for `"tab"` capture mode.
 * MUST be invoked directly inside the user's `녹화 시작` click gesture.
 */
export async function acquireAIRecordingTabStream(
  prefs?: Partial<AIRecorderPrefs>,
): Promise<MediaStream> {
  if (
    typeof navigator === "undefined" ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getDisplayMedia !== "function"
  ) {
    throw new Error("이 브라우저에서는 탭 전체 캡처(getDisplayMedia)를 지원하지 않습니다.");
  }
  const normalized = normalizePrefs(prefs ?? getAIRecorderPrefs());
  const constraints = {
    video: {
      displaySurface: "browser",
      frameRate: { ideal: normalized.fps, max: normalized.fps },
    },
    audio: false,
    preferCurrentTab: true,
    selfBrowserSurface: "include",
  };
  const stream = await navigator.mediaDevices.getDisplayMedia(
    constraints as DisplayMediaStreamOptions,
  );
  if (stream.getVideoTracks().length === 0) {
    stopStreamTracks(stream);
    throw new Error("공유할 탭 비디오 트랙을 가져오지 못했습니다.");
  }
  return stream;
}

/** Arm recording for the next AI race without capturing lobby/loading frames. */
export function armAIRecording(
  prefs?: Partial<AIRecorderPrefs>,
  preAcquiredStream?: MediaStream | null,
): Required<AIRecorderPrefs> {
  const nextPrefs = normalizePrefs(prefs ?? getAIRecorderPrefs());
  if (armedStream && armedStream !== preAcquiredStream) {
    stopStreamTracks(armedStream);
  }
  armed = true;
  armedPrefs = nextPrefs;
  armedStream = preAcquiredStream ?? null;
  return nextPrefs;
}

/** Cancel armed recording before the AI race starts and release any pre-acquired stream. */
export function disarmAIRecording(): void {
  armed = false;
  armedPrefs = null;
  if (armedStream) {
    stopStreamTracks(armedStream);
    armedStream = null;
  }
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
  const preAcquiredStream = armedStream;
  armed = false;
  armedPrefs = null;
  armedStream = null;

  const captureMode: AIRecordCaptureMode = prefs.captureMode;
  const requestedPreset = presetForId(prefs.resolutionId);
  const effectivePreset = captureMode === "tab" ? presetForId("native") : requestedPreset;
  let appliedResolutionOverride = false;
  let registeredFrameHook = false;
  let sourceStream: MediaStream | null = null;
  let combinedStream: MediaStream | null = null;
  let audioMaster: GainNode | null = null;
  let audioDest: MediaStreamAudioDestinationNode | null = null;

  try {
    if (typeof MediaRecorder === "undefined") {
      throw new Error("이 브라우저에서는 MediaRecorder를 지원하지 않습니다.");
    }

    let videoTracks: MediaStreamTrack[] = [];
    let targetWidth = 0;
    let targetHeight = 0;
    let cropEl: HTMLElement | null = null;

    if (captureMode === "tab") {
      if (!preAcquiredStream) {
        throw new Error("탭 공유 스트림이 준비되지 않았습니다. 다시 녹화 시작을 눌러 주세요.");
      }
      sourceStream = preAcquiredStream;
      videoTracks = sourceStream.getVideoTracks().filter((track) => track.readyState !== "ended");
      if (videoTracks.length === 0) {
        throw new Error("탭 공유가 종료되었습니다. 다시 녹화 시작을 눌러 주세요.");
      }
      cropEl = resolveTabCropElement(host);
      const settings = videoTracks[0]?.getSettings?.();
      targetWidth = Number(settings?.width) || 0;
      targetHeight = Number(settings?.height) || 0;
      if ((targetWidth === 0 || targetHeight === 0) && cropEl) {
        const dpr = (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1;
        const rect = cropEl.getBoundingClientRect?.();
        if (rect && rect.width > 0 && rect.height > 0) {
          targetWidth = Math.round(rect.width * dpr);
          targetHeight = Math.round(rect.height * dpr);
        }
      }
      if ((targetWidth === 0 || targetHeight === 0) && typeof window !== "undefined") {
        const dpr = window.devicePixelRatio || 1;
        targetWidth = Math.round(window.innerWidth * dpr);
        targetHeight = Math.round(window.innerHeight * dpr);
      }
    } else {
      if (preAcquiredStream) {
        stopStreamTracks(preAcquiredStream);
      }
      const renderer = host.renderer as { domElement?: HTMLCanvasElement | null } | null | undefined;
      const canvas = renderer?.domElement;
      if (!canvas || typeof canvas.captureStream !== "function") {
        throw new Error("WebGL 캔버스 captureStream API를 사용할 수 없습니다.");
      }

      if (requestedPreset.width > 0 && requestedPreset.height > 0) {
        setApplicationRenderResolutionOverride(host, {
          width: requestedPreset.width,
          height: requestedPreset.height,
        });
        appliedResolutionOverride = true;
        targetWidth = requestedPreset.width;
        targetHeight = requestedPreset.height;
      } else {
        targetWidth = canvas.width || 0;
        targetHeight = canvas.height || 0;
      }

      const probeStream = canvas.captureStream(0);
      const probeTracks = probeStream.getVideoTracks();
      if (probeTracks.length === 0) {
        stopStreamTracks(probeStream);
        throw new Error("캔버스 비디오 트랙을 생성하지 못했습니다.");
      }
      const primaryTrack = probeTracks[0] as CanvasCaptureTrackWithRequestFrame;
      if (typeof primaryTrack.requestFrame === "function") {
        sourceStream = probeStream;
        videoTracks = probeTracks;
        setPostRenderFrameHook(() => {
          try {
            primaryTrack.requestFrame?.();
          } catch {
            // Ignore if the track ended before teardown completed.
          }
        });
        registeredFrameHook = true;
      } else {
        stopStreamTracks(probeStream);
        sourceStream = canvas.captureStream(prefs.fps);
        videoTracks = sourceStream.getVideoTracks();
        if (videoTracks.length === 0) {
          throw new Error("캔버스 비디오 트랙을 생성하지 못했습니다.");
        }
      }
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
    const format = pickSupportedFormat({
      codecId: selectedCodecId,
      container: prefs.container,
      width: targetWidth,
      height: targetHeight,
      fps: prefs.fps,
    });
    const bitrate = resolveAIRecordBitrate(prefs.bitrateMbps, targetWidth, targetHeight);
    const recorder = createMediaRecorder(combinedStream, format.mimeType, bitrate);
    const effectiveMime = recorder.mimeType || format.mimeType || "video/webm";
    const outputExtension =
      prefs.container === "mkv"
        ? "mkv"
        : format.mimeType
          ? format.extension
          : extensionForMime(effectiveMime);

    const state: ActiveRecording = {
      host,
      recorder,
      sourceStream,
      combinedStream,
      audioMaster,
      audioDest,
      chunks: [],
      mimeType: effectiveMime,
      extension: outputExtension,
      codecTag: codecTagForMime(effectiveMime, selectedCodecId),
      captureMode,
      preset: effectivePreset,
      fps: prefs.fps,
      bitrate,
      trackId: sanitizeTrackId(meta?.trackId),
      label: meta?.label,
      startedAtMs: Date.now(),
      appliedResolutionOverride,
      registeredFrameHook,
      trackEndedCleanup: null,
      cancelled: false,
      cropPromise: null,
      suppressDownload: false,
      stopPromise: null,
      pillEl: null,
      timerEl: null,
      timerId: null,
      finishTimerId: null,
      onBeforeUnload: null,
    };

    if (captureMode === "tab") {
      const onTrackEnded = () => {
        if (active !== state) return;
        void stopAIRecording(state.host, { download: true });
      };
      for (const track of videoTracks) {
        track.addEventListener?.("ended", onTrackEnded, { once: true });
      }
      state.trackEndedCleanup = () => {
        for (const track of videoTracks) {
          track.removeEventListener?.("ended", onTrackEnded);
        }
      };
    }

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) state.chunks.push(event.data);
    });
    recorder.addEventListener("error", (event) => {
      const err = (event as Event & { error?: unknown }).error ?? event;
      console.error("[ai-recorder] MediaRecorder error:", err);
      notifyHud(state.host, `녹화 오류: ${errorMessage(err)}`, "error");
    });

    const onBeforeUnload = () => {
      state.cancelled = true;
      clearTimers(state);
      removePill(state);
      detachTrackEndedListeners(state);
      clearPostRenderFrameHook(state.registeredFrameHook);
      state.registeredFrameHook = false;
      try {
        if (state.recorder.state !== "inactive") state.recorder.stop();
      } catch {
        // Best-effort shutdown on unload.
      }
      stopStreamTracks(state.combinedStream);
      stopStreamTracks(state.sourceStream);
      stopStreamTracks(state.audioDest?.stream);
      disconnectAudioTap(state.audioMaster, state.audioDest);
      restoreResolutionOverride(state.host, state.appliedResolutionOverride);
      if (active === state) active = null;
    };
    state.onBeforeUnload = onBeforeUnload;
    if (typeof window !== "undefined") {
      window.addEventListener("beforeunload", onBeforeUnload);
    }

    const finalizeStart = () => {
      // Keep the recorded viewport spotless in tab capture mode (Chrome shows its native stop bar).
      if (captureMode === "canvas") {
        const pill = buildStatusPill(state);
        if (pill) {
          state.pillEl = pill.pillEl;
          state.timerEl = pill.timerEl;
          state.timerId = setInterval(() => {
            if (!state.timerEl || active !== state) return;
            state.timerEl.textContent = formatPillStatus(state, Date.now() - state.startedAtMs);
          }, STATUS_TICK_MS);
        }
      }

      const notices: string[] = [];
      const fpsCap = loadRenderFpsCap();
      if (fpsCap > 0 && fpsCap < prefs.fps) {
        notices.push(`렌더 주사율(${fpsCap}Hz) 제한으로 출력 FPS가 제한될 수 있습니다`);
      }
      if (format.fallbackNote) {
        notices.push(format.fallbackNote);
      }
      const streamTag = `${formatBitrateLabel(state.bitrate)}${state.codecTag ? ` ${state.codecTag}` : ""}`;
      if (captureMode === "tab") {
        notices.push(`탭 녹화 중 (${streamTag}) — 공유 중지 또는 완주 시 자동 저장`);
      } else {
        notices.push(`녹화 시작 (${shortPresetLabel(effectivePreset)} ${prefs.fps}fps · ${streamTag})`);
      }
      if (notices.length > 0) {
        notifyHud(host, notices.join(" · "), "info");
      }
    };

    const primaryVideoTrack = videoTracks[0] as
      | (MediaStreamTrack & { cropTo?: (target: unknown) => Promise<void> })
      | undefined;
    const CropTargetCtor = (globalThis as {
      CropTarget?: { fromElement?: (el: Element) => Promise<unknown> };
    }).CropTarget;
    const canRegionCapture =
      captureMode === "tab" &&
      cropEl !== null &&
      typeof CropTargetCtor?.fromElement === "function" &&
      typeof primaryVideoTrack?.cropTo === "function";

    active = state;
    if (canRegionCapture && cropEl && primaryVideoTrack && CropTargetCtor?.fromElement) {
      state.cropPromise = (async () => {
        try {
          const target = await CropTargetCtor.fromElement!(cropEl);
          if (state.cancelled || active !== state) return;
          await primaryVideoTrack.cropTo!(target);
        } catch (err) {
          console.warn("[ai-recorder] Region Capture cropTo failed:", err);
        }
        if (state.cancelled || active !== state) return;
        try {
          state.startedAtMs = Date.now();
          recorder.start(RECORDER_TIMESLICE_MS);
          finalizeStart();
        } catch (error) {
          state.cancelled = true;
          if (!state.stopPromise) {
            clearTimers(state);
            detachBeforeUnload(state);
            detachTrackEndedListeners(state);
            removePill(state);
            stopStreamTracks(state.combinedStream);
            stopStreamTracks(state.sourceStream);
            stopStreamTracks(state.audioDest?.stream);
            disconnectAudioTap(state.audioMaster, state.audioDest);
            if (active === state) active = null;
          }
          console.error("[ai-recorder] failed to start recording:", error);
          notifyHud(host, `녹화 시작 실패: ${errorMessage(error)}`, "error");
        }
      })();
    } else {
      recorder.start(RECORDER_TIMESLICE_MS);
      finalizeStart();
    }

    return true;
  } catch (error) {
    clearPostRenderFrameHook(registeredFrameHook);
    stopStreamTracks(combinedStream);
    stopStreamTracks(sourceStream ?? preAcquiredStream);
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
  state.cancelled = true;
  if (state.stopPromise) return state.stopPromise;

  const targetHost = host ?? state.host;
  clearTimers(state);
  detachBeforeUnload(state);
  detachTrackEndedListeners(state);
  clearPostRenderFrameHook(state.registeredFrameHook);
  state.registeredFrameHook = false;
  removePill(state);

  const stopPromise = (async (): Promise<Blob | null> => {
    try {
      if (state.cropPromise) {
        await state.cropPromise;
      }
      await waitForRecorderStop(state.recorder);
    } finally {
      stopStreamTracks(state.combinedStream);
      stopStreamTracks(state.sourceStream);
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
      const ext = state.extension;
      const blob = new Blob(state.chunks, { type: blobType });
      const sizeTag = state.captureMode === "tab" ? "tab" : state.preset.id;
      const filename =
        `${state.trackId}-${sizeTag}-${state.fps}fps-${formatTimestamp(new Date())}.${ext}`;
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

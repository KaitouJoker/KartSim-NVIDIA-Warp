import { unzipSync, type UnzipFileInfo } from "fflate";

export const AI_BUNDLE_FORMAT = "kart-ai-bundle-v1";
export const MAX_AI_BUNDLE_BYTES = 128 * 1024 * 1024;

export interface AIBundleManifestFiles {
  keys?: string;
  criticObs?: string;
  vizbin?: string;
}

export interface AIBundleManifest {
  format?: string;
  files?: AIBundleManifestFiles;
  [key: string]: unknown;
}

export interface AIBundleAssets {
  keysBytes: Uint8Array;
  criticObsText?: string;
  criticObsName?: string;
  vizbinBytes?: ArrayBuffer;
  vizbinName?: string;
  manifest?: Record<string, unknown>;
}

export type AIBundleHydrationPart = "critic" | "networkObs" | "networkModel";

interface AIBundleHydrationState {
  criticObsDoc?: unknown;
  criticTrace?: unknown;
  obsTrace?: unknown;
  vizModel?: unknown;
  criticHydrated?: boolean;
  networkObsHydrated?: boolean;
  networkModelHydrated?: boolean;
}

const bundleHydrationCache = new WeakMap<AIBundleAssets, AIBundleHydrationState>();

function getBundleHydrationState(bundle: AIBundleAssets): AIBundleHydrationState {
  let state = bundleHydrationCache.get(bundle);
  if (!state) {
    state = {};
    bundleHydrationCache.set(bundle, state);
  }
  return state;
}

/**
 * Parses `bundle.criticObsText` at most once per bundle and drops the raw string immediately.
 * The parsed document stays cached only until both critic and network HUDs finish hydrating.
 */
export function getOrParseCriticObsDoc(bundle: AIBundleAssets): unknown | undefined {
  const state = getBundleHydrationState(bundle);
  if (state.criticObsDoc !== undefined) return state.criticObsDoc;
  if (!bundle.criticObsText) return undefined;
  const doc = JSON.parse(bundle.criticObsText) as unknown;
  state.criticObsDoc = doc;
  bundle.criticObsText = undefined;
  return doc;
}

export function getCachedBundleValue<K extends "criticTrace" | "obsTrace" | "vizModel">(
  bundle: AIBundleAssets,
  key: K,
): unknown | undefined {
  return bundleHydrationCache.get(bundle)?.[key];
}

export function setCachedBundleValue<K extends "criticTrace" | "obsTrace" | "vizModel">(
  bundle: AIBundleAssets,
  key: K,
  value: unknown,
): void {
  getBundleHydrationState(bundle)[key] = value;
}

export function markBundlePartHydrated(bundle: AIBundleAssets, part: AIBundleHydrationPart): void {
  const state = getBundleHydrationState(bundle);
  if (part === "critic") {
    state.criticHydrated = true;
  } else if (part === "networkObs") {
    state.networkObsHydrated = true;
  } else {
    state.networkModelHydrated = true;
    bundle.vizbinBytes = undefined;
  }
  if (state.criticHydrated && state.networkObsHydrated) {
    state.criticObsDoc = undefined;
    bundle.criticObsText = undefined;
  }
}

const ZIP_LOCAL_FILE_MAGIC = [0x50, 0x4b, 0x03, 0x04] as const;

export function isZipBytes(bytes: Uint8Array, fileName?: string): boolean {
  if (
    bytes.length >= 4 &&
    bytes[0] === ZIP_LOCAL_FILE_MAGIC[0] &&
    bytes[1] === ZIP_LOCAL_FILE_MAGIC[1] &&
    bytes[2] === ZIP_LOCAL_FILE_MAGIC[2] &&
    bytes[3] === ZIP_LOCAL_FILE_MAGIC[3]
  ) {
    return true;
  }
  return Boolean(fileName && /\.zip$/i.test(fileName.trim()));
}

function normalizeEntryPath(name: string): string {
  return name.replace(/\\/g, "/").replace(/^(?:\.\/|\/)+/, "");
}

function entryBaseName(name: string): string {
  const norm = normalizeEntryPath(name);
  const idx = norm.lastIndexOf("/");
  return idx >= 0 ? norm.slice(idx + 1) : norm;
}

function isIgnoredEntry(file: UnzipFileInfo): boolean {
  const norm = normalizeEntryPath(file.name);
  return !norm || norm.endsWith("/") || norm.startsWith("__MACOSX/");
}

function toOwnedArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const buffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(buffer).set(bytes);
  return buffer;
}

function lookupEntry(
  entries: Map<string, { name: string; bytes: Uint8Array }>,
  preferred: string | undefined,
  fallback: string,
): { name: string; bytes: Uint8Array } | undefined {
  const candidates = [preferred, fallback].filter((v): v is string => typeof v === "string" && v.trim().length > 0);
  for (const rawCandidate of candidates) {
    const norm = normalizeEntryPath(rawCandidate.trim()).toLowerCase();
    const direct = entries.get(norm);
    if (direct) return direct;
    const base = entryBaseName(norm);
    if (base !== norm) {
      const byBase = entries.get(base);
      if (byBase) return byBase;
    }
  }
  return undefined;
}

export function parseAiBundleZip(bytes: Uint8Array): AIBundleAssets {
  if (!isZipBytes(bytes)) {
    throw new Error("유효한 .zip 번들 파일이 아닙니다.");
  }

  let declaredTotal = 0;
  let rawEntries: Record<string, Uint8Array>;
  try {
    rawEntries = unzipSync(bytes, {
      filter(file) {
        if (isIgnoredEntry(file)) return false;
        const size = Number.isFinite(file.originalSize) ? file.originalSize : 0;
        if (size < 0 || declaredTotal + size > MAX_AI_BUNDLE_BYTES) {
          throw new Error("번들(.zip) 압축 해제 크기가 제한(128 MB)을 초과했습니다.");
        }
        declaredTotal += size;
        return true;
      },
    });
  } catch (err) {
    if (err instanceof Error && err.message.includes("128 MB")) throw err;
    throw new Error(`번들(.zip) 압축 해제 실패: ${err instanceof Error ? err.message : String(err)}`);
  }

  const entries = new Map<string, { name: string; bytes: Uint8Array }>();
  let actualTotal = 0;
  for (const [rawName, entryBytes] of Object.entries(rawEntries)) {
    actualTotal += entryBytes.byteLength;
    if (actualTotal > MAX_AI_BUNDLE_BYTES) {
      throw new Error("번들(.zip) 압축 해제 크기가 제한(128 MB)을 초과했습니다.");
    }
    const norm = normalizeEntryPath(rawName);
    const key = norm.toLowerCase();
    const record = { name: entryBaseName(norm), bytes: entryBytes };
    if (!entries.has(key)) entries.set(key, record);
    const baseKey = record.name.toLowerCase();
    if (!entries.has(baseKey)) entries.set(baseKey, record);
  }

  let manifest: AIBundleManifest | undefined;
  const manifestEntry = entries.get("manifest.json");
  if (manifestEntry) {
    try {
      const parsed = JSON.parse(new TextDecoder("utf-8").decode(manifestEntry.bytes)) as unknown;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("JSON 객체가 아닙니다.");
      }
      manifest = parsed as AIBundleManifest;
    } catch (err) {
      throw new Error(`manifest.json 파싱 실패: ${err instanceof Error ? err.message : String(err)}`);
    }
    if (manifest.format !== undefined && manifest.format !== AI_BUNDLE_FORMAT) {
      throw new Error(`지원하지 않는 AI 번들 형식입니다: ${String(manifest.format)}`);
    }
  }

  const filesMap = manifest?.files && typeof manifest.files === "object"
    ? manifest.files
    : undefined;

  const keysEntry = lookupEntry(entries, filesMap?.keys, "keys.json");
  if (!keysEntry || keysEntry.bytes.byteLength === 0) {
    throw new Error("번들(.zip)에 필수 keys.json 파일이 없습니다.");
  }

  const criticObsEntry = lookupEntry(entries, filesMap?.criticObs, "critic-obs.json");
  const vizbinEntry = lookupEntry(entries, filesMap?.vizbin, "model.vizbin");

  const result: AIBundleAssets = {
    keysBytes: keysEntry.bytes,
    ...(manifest ? { manifest } : {}),
  };

  if (criticObsEntry && criticObsEntry.bytes.byteLength > 0) {
    result.criticObsText = new TextDecoder("utf-8").decode(criticObsEntry.bytes);
    result.criticObsName = criticObsEntry.name;
  }

  if (vizbinEntry && vizbinEntry.bytes.byteLength > 0) {
    result.vizbinBytes = toOwnedArrayBuffer(vizbinEntry.bytes);
    result.vizbinName = vizbinEntry.name;
  }

  return result;
}

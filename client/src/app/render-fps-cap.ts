export const RENDER_FPS_CAP_STORAGE_KEY = "kartsim.renderFpsCap";

export const RENDER_FPS_CAP_OPTIONS = [60, 120, 144, 165, 240, 0] as const;

export type RenderFpsCap = (typeof RENDER_FPS_CAP_OPTIONS)[number];

export const DEFAULT_RENDER_FPS_CAP: RenderFpsCap = 60;

type RenderFpsCapListener = (cap: RenderFpsCap) => void;

const listeners = new Set<RenderFpsCapListener>();

const VALID_CAPS = new Set<number>(RENDER_FPS_CAP_OPTIONS);

/** Normalize a stored or user-supplied value; unset or invalid entries fall back to 60 Hz. */
export function parseRenderFpsCap(raw: unknown): RenderFpsCap {
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (trimmed === "") return DEFAULT_RENDER_FPS_CAP;
    const parsed = Number(trimmed);
    return VALID_CAPS.has(parsed) ? (parsed as RenderFpsCap) : DEFAULT_RENDER_FPS_CAP;
  }
  if (typeof raw === "number" && VALID_CAPS.has(raw)) {
    return raw as RenderFpsCap;
  }
  return DEFAULT_RENDER_FPS_CAP;
}

/** Read the persisted render FPS cap safely (never throws when localStorage is unavailable). */
export function loadRenderFpsCap(): RenderFpsCap {
  try {
    if (typeof localStorage === "undefined") return DEFAULT_RENDER_FPS_CAP;
    return parseRenderFpsCap(localStorage.getItem(RENDER_FPS_CAP_STORAGE_KEY));
  } catch {
    return DEFAULT_RENDER_FPS_CAP;
  }
}

/** Persist the render FPS cap safely and notify live subscribers immediately. */
export function saveRenderFpsCap(cap: number): RenderFpsCap {
  const normalized = parseRenderFpsCap(cap);
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(RENDER_FPS_CAP_STORAGE_KEY, String(normalized));
    }
  } catch {
    // Ignore storage failures (private mode, quota, or Node test environments).
  }
  for (const listener of listeners) {
    listener(normalized);
  }
  return normalized;
}

/** Subscribe to live render FPS cap changes; returns an unsubscribe callback. */
export function subscribeRenderFpsCap(listener: RenderFpsCapListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Display label for the Settings dropdown. */
export function formatRenderFpsCapLabel(cap: RenderFpsCap): string {
  if (cap === 0) return "무제한";
  if (cap === DEFAULT_RENDER_FPS_CAP) return `${cap} Hz (기본)`;
  return `${cap} Hz`;
}

export type HudCorner = "top-left" | "top-right" | "bottom-left" | "bottom-right";

export interface FloatingHudOptions {
  id: string;
  title: string;
  storageKey: string;
  defaultCorner: HudCorner;
  defaultOffsetX: number;
  defaultOffsetY: number;
  defaultWidth: number;
  showButtonLabel: string;
  showButtonIndex: number;
  defaultHidden?: boolean;
}

export interface FloatingHudPanel {
  root: HTMLDivElement;
  body: HTMLDivElement;
  setHidden(hidden: boolean): void;
  isHidden(): boolean;
  hasSavedHidden(): boolean;
  getScale(): number;
  reset(): void;
  dispose(): void;
}

export interface HudHotkeyCallbacks {
  isAnyVisible(): boolean;
  setAllHidden(hidden: boolean): void;
  resetAll(): void;
}

interface StoredHudState {
  left?: number;
  top?: number;
  scale?: number;
  pinned?: boolean;
  hidden?: boolean;
}

const STYLE_ID = "ai-extra-hud-style";
const SCALE_MIN = 0.6;
const SCALE_MAX = 1.8;
const SCALE_STEP = 0.1;

const EXTRA_HUD_STORAGE_KEYS = [
  "kart.aiLidarHud.v1",
  "kart.aiCriticLongHud.v1",
  "kart.aiCriticShortHud.v1",
  "kart.aiCriticSummaryHud.v1",
  "kart.aiActionHud.v1",
  "kart.aiNetworkFlowHud.v1",
] as const;

let topZIndex = 42;
const activePanels = new Set<FloatingHudPanel>();
const activePanelKeys = new Map<FloatingHudPanel, string>();
const knownStorageKeys = new Set<string>(EXTRA_HUD_STORAGE_KEYS);
const restoreHandlers = new Set<() => boolean>();
const hotkeyHooks = new Set<HudHotkeyCallbacks>();
let hotkeyListenerAttached = false;

function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== "object") return false;
  const el = target as { tagName?: unknown; isContentEditable?: unknown; closest?: (sel: string) => unknown };
  if (el.isContentEditable === true) return true;
  const tag = typeof el.tagName === "string" ? el.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (typeof el.closest === "function") {
    try {
      if (el.closest('input, textarea, select, [contenteditable=""], [contenteditable="true"]')) {
        return true;
      }
    } catch { /* ignore */ }
  }
  return false;
}

function setSavedHidden(storageKey: string, hidden: boolean): void {
  try {
    const raw = localStorage.getItem(storageKey);
    if (!hidden) {
      if (!raw) return;
      const parsed = JSON.parse(raw) as StoredHudState | null;
      if (!parsed || typeof parsed !== "object" || parsed.hidden !== true) return;
      delete parsed.hidden;
      localStorage.setItem(storageKey, JSON.stringify(parsed));
      return;
    }
    let next: StoredHudState = { hidden: true };
    if (raw) {
      const parsed = JSON.parse(raw) as StoredHudState | null;
      if (parsed && typeof parsed === "object") {
        next = { ...parsed, hidden: true };
      }
    }
    localStorage.setItem(storageKey, JSON.stringify(next));
  } catch { /* ignore storage errors */ }
}

function removeSavedState(storageKey: string): void {
  try {
    localStorage.removeItem(storageKey);
  } catch { /* ignore storage errors */ }
}

function onKeyDown(e: KeyboardEvent): void {
  if (e.repeat || e.ctrlKey || e.altKey || e.metaKey) return;
  const isReset = e.code === "Backquote" || e.key === "`" || e.key === "~";
  const isToggle = e.code === "Backslash" || e.key === "\\" || e.key === "₩";
  if (!isReset && !isToggle) return;
  if (isEditableTarget(e.target)) return;

  const handledKeys = new Set<string>();
  if (isReset) {
    for (const panel of activePanels) {
      const key = activePanelKeys.get(panel);
      if (key) handledKeys.add(key);
      try { panel.reset(); } catch { /* continue resetting other HUDs */ }
    }
    for (const storageKey of knownStorageKeys) {
      if (handledKeys.has(storageKey)) continue;
      removeSavedState(storageKey);
    }
    for (const hook of hotkeyHooks) {
      try { hook.resetAll(); } catch { /* continue resetting other HUDs */ }
    }
    for (const handler of restoreHandlers) {
      try { handler(); } catch { /* continue restoring other HUDs */ }
    }
    e.preventDefault();
    return;
  }

  let anyVisible = false;
  for (const panel of activePanels) {
    if (!panel.isHidden()) {
      anyVisible = true;
      break;
    }
  }
  if (!anyVisible) {
    for (const hook of hotkeyHooks) {
      try {
        if (hook.isAnyVisible()) {
          anyVisible = true;
          break;
        }
      } catch { /* ignore faulty hook */ }
    }
  }
  const targetHidden = anyVisible;
  for (const panel of activePanels) {
    const key = activePanelKeys.get(panel);
    if (key) handledKeys.add(key);
    try { panel.setHidden(targetHidden); } catch { /* continue toggling other HUDs */ }
  }
  for (const storageKey of knownStorageKeys) {
    if (handledKeys.has(storageKey)) continue;
    setSavedHidden(storageKey, targetHidden);
  }
  for (const hook of hotkeyHooks) {
    try { hook.setAllHidden(targetHidden); } catch { /* continue toggling other HUDs */ }
  }
  e.preventDefault();
}

function syncBackquoteListener(): void {
  if (typeof window === "undefined") return;
  const shouldAttach = activePanels.size + restoreHandlers.size + hotkeyHooks.size > 0;
  if (shouldAttach && !hotkeyListenerAttached) {
    window.addEventListener("keydown", onKeyDown);
    hotkeyListenerAttached = true;
  } else if (!shouldAttach && hotkeyListenerAttached) {
    window.removeEventListener("keydown", onKeyDown);
    hotkeyListenerAttached = false;
  }
}

export function registerHudHotkeys(callbacks: HudHotkeyCallbacks): () => void {
  hotkeyHooks.add(callbacks);
  syncBackquoteListener();
  return () => {
    hotkeyHooks.delete(callbacks);
    syncBackquoteListener();
  };
}

export function registerBackquoteRestore(handler: () => boolean): () => void {
  restoreHandlers.add(handler);
  syncBackquoteListener();
  return () => {
    restoreHandlers.delete(handler);
    syncBackquoteListener();
  };
}

function registerActivePanel(panel: FloatingHudPanel, storageKey: string): void {
  activePanels.add(panel);
  activePanelKeys.set(panel, storageKey);
  knownStorageKeys.add(storageKey);
  syncBackquoteListener();
}

function unregisterActivePanel(panel: FloatingHudPanel): void {
  activePanels.delete(panel);
  activePanelKeys.delete(panel);
  syncBackquoteListener();
}

const XHUD_CSS = `
.ai-xhud {
  font-family: Inter, "Pretendard", "Malgun Gothic", system-ui, sans-serif;
  box-sizing: border-box;
  user-select: none;
}
.ai-xhud *, .ai-xhud *::before, .ai-xhud *::after {
  box-sizing: border-box;
}
.ai-xhud[hidden] {
  display: none !important;
}

.ai-xhud {
  --xhud-scale: 1;
  position: fixed;
  z-index: 42;
  color: #e8f1f3;
  background: #0a1218e8;
  border: 1px solid #ffffff24;
  border-radius: 9px;
  box-shadow: 0 8px 28px #0006;
  backdrop-filter: blur(5px);
  font-size: 11px;
  pointer-events: auto;
  transform: scale(var(--xhud-scale));
  max-width: calc(100vw - 16px);
}
.ai-xhud.is-pinned {
  border-color: #ffd16655;
}
.ai-xhud.is-dragging {
  border-color: #7fc8ff88;
  box-shadow: 0 12px 34px #0009;
}

.ai-xhud-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 8px;
  border-bottom: 1px solid #ffffff16;
  cursor: grab;
  touch-action: none;
  white-space: nowrap;
}
.ai-xhud.is-pinned .ai-xhud-head {
  cursor: default;
}
.ai-xhud.is-dragging .ai-xhud-head {
  cursor: grabbing;
}
.ai-xhud-title {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.2px;
  color: #e8f1f3;
}

.ai-xhud-controls {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  flex: none;
  pointer-events: auto;
}
.ai-xhud-btn {
  pointer-events: auto;
  cursor: pointer;
  flex: none;
  min-height: 19px;
  padding: 1px 5px;
  font-size: 10px;
  line-height: 1.2;
  color: #cfe0e3;
  background: #17252b;
  border: 1px solid #40545a;
  border-radius: 4px;
  font-variant-numeric: tabular-nums;
  font-family: inherit;
}
.ai-xhud-btn:hover {
  background: #22353d;
  border-color: #637e86;
  color: #ffffff;
}
.ai-xhud-btn.is-pinned {
  color: #101619;
  background: #ffd166;
  border-color: #fff0b3;
  font-weight: 700;
}
.ai-xhud-btn.is-pinned:hover {
  background: #ffdc85;
  border-color: #ffffff;
  color: #101619;
}
.ai-xhud-scale-val {
  min-width: 36px;
  text-align: center;
  padding: 1px 3px;
  font-size: 9px;
}

.ai-xhud-body {
  padding: 7px 8px 8px;
}
`;

function ensureStyles(): void {
  if (typeof document === "undefined") return;
  const existing = document.getElementById(STYLE_ID);
  if (existing) {
    if (existing.textContent !== XHUD_CSS) existing.textContent = XHUD_CSS;
    return;
  }
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = XHUD_CSS;
  document.head.appendChild(style);
}

function clampScale(value: number): number {
  const rounded = Math.round(value * 10) / 10;
  return Math.max(SCALE_MIN, Math.min(SCALE_MAX, rounded));
}

function finiteOrUndefined(val: unknown): number | undefined {
  return typeof val === "number" && Number.isFinite(val) ? Math.round(val) : undefined;
}

interface LoadedHudState extends Required<Pick<StoredHudState, "scale" | "pinned" | "hidden">>, Pick<StoredHudState, "left" | "top"> {
  hasSavedHidden: boolean;
}

function loadState(storageKey: string, defaultHidden: boolean): LoadedHudState {
  try {
    const raw = localStorage.getItem(storageKey);
    if (raw) {
      const parsed = JSON.parse(raw) as StoredHudState | null;
      if (parsed && typeof parsed === "object") {
        const left = finiteOrUndefined(parsed.left);
        const top = finiteOrUndefined(parsed.top);
        const hasSavedHidden = typeof parsed.hidden === "boolean";
        return {
          left: left !== undefined && top !== undefined ? left : undefined,
          top: left !== undefined && top !== undefined ? top : undefined,
          scale: typeof parsed.scale === "number" && Number.isFinite(parsed.scale) ? clampScale(parsed.scale) : 1,
          pinned: parsed.pinned === true,
          hidden: hasSavedHidden ? parsed.hidden! : defaultHidden,
          hasSavedHidden,
        };
      }
    }
  } catch { /* ignore storage errors */ }
  return { scale: 1, pinned: false, hidden: defaultHidden, hasSavedHidden: false };
}

function saveState(storageKey: string, state: StoredHudState): void {
  try {
    localStorage.setItem(storageKey, JSON.stringify(state));
  } catch { /* ignore storage errors */ }
}

function cornerOrigin(corner: HudCorner): string {
  switch (corner) {
    case "top-left": return "top left";
    case "top-right": return "top right";
    case "bottom-left": return "bottom left";
    case "bottom-right": return "bottom right";
  }
}

export function createFloatingHudPanel(opts: FloatingHudOptions): FloatingHudPanel {
  ensureStyles();
  const state = loadState(opts.storageKey, opts.defaultHidden ?? false);
  let disposed = false;

  const root = document.createElement("div");
  root.id = `ai-xhud-${opts.id}`;
  root.className = "ai-xhud";
  root.dataset.hudId = opts.id;
  root.style.width = `${opts.defaultWidth}px`;
  root.setAttribute("aria-label", opts.title);

  const head = document.createElement("div");
  head.className = "ai-xhud-head";
  head.title = "드래그하여 이동 · 더블클릭으로 기본 위치 복원";

  const titleEl = document.createElement("span");
  titleEl.className = "ai-xhud-title";
  titleEl.textContent = opts.title;

  const controls = document.createElement("div");
  controls.className = "ai-xhud-controls";

  const pinBtn = document.createElement("button");
  pinBtn.type = "button";
  pinBtn.className = "ai-xhud-btn";
  pinBtn.title = "위치 고정/해제 (고정 시 드래그 방지)";

  const minusBtn = document.createElement("button");
  minusBtn.type = "button";
  minusBtn.className = "ai-xhud-btn";
  minusBtn.textContent = "−";
  minusBtn.title = `HUD 축소 (최소 ${Math.round(SCALE_MIN * 100)}%)`;

  const scaleBtn = document.createElement("button");
  scaleBtn.type = "button";
  scaleBtn.className = "ai-xhud-btn ai-xhud-scale-val";
  scaleBtn.title = "클릭 시 배율 100% 초기화";

  const plusBtn = document.createElement("button");
  plusBtn.type = "button";
  plusBtn.className = "ai-xhud-btn";
  plusBtn.textContent = "+";
  plusBtn.title = `HUD 확대 (최대 ${Math.round(SCALE_MAX * 100)}%)`;

  const hideBtn = document.createElement("button");
  hideBtn.type = "button";
  hideBtn.className = "ai-xhud-btn";
  hideBtn.textContent = "숨기기";
  hideBtn.title = "HUD 숨기기 (\\: 전체 ON/OFF, `: 전체 초기화)";

  controls.append(pinBtn, minusBtn, scaleBtn, plusBtn, hideBtn);
  head.append(titleEl, controls);

  const body = document.createElement("div");
  body.className = "ai-xhud-body";
  root.append(head, body);
  document.body.appendChild(root);

  const persist = () => {
    saveState(opts.storageKey, {
      left: state.left,
      top: state.top,
      scale: state.scale,
      pinned: state.pinned,
      hidden: state.hidden,
    });
  };

  const clampPos = (left: number, top: number, cachedW?: number, cachedH?: number): { left: number; top: number } => {
    const rectW = cachedW ?? root.getBoundingClientRect().width;
    const rectH = cachedH ?? root.getBoundingClientRect().height;
    const visibleW = Math.min(rectW || opts.defaultWidth * state.scale, Math.max(80, window.innerWidth - 40));
    const visibleH = Math.min(rectH || 60, Math.max(40, window.innerHeight - 40));
    const maxLeft = Math.max(0, window.innerWidth - visibleW);
    const maxTop = Math.max(0, window.innerHeight - visibleH);
    return {
      left: Math.round(Math.max(0, Math.min(maxLeft, left))),
      top: Math.round(Math.max(0, Math.min(maxTop, top))),
    };
  };

  const applyDefaultCorner = () => {
    root.style.left = opts.defaultCorner.includes("left") ? `${opts.defaultOffsetX}px` : "auto";
    root.style.right = opts.defaultCorner.includes("right") ? `${opts.defaultOffsetX}px` : "auto";
    root.style.top = opts.defaultCorner.includes("top") ? `${opts.defaultOffsetY}px` : "auto";
    root.style.bottom = opts.defaultCorner.includes("bottom") ? `${opts.defaultOffsetY}px` : "auto";
    root.style.transformOrigin = cornerOrigin(opts.defaultCorner);
  };

  const applyState = () => {
    root.hidden = state.hidden;
    root.style.setProperty("--xhud-scale", String(state.scale));
    scaleBtn.textContent = `${Math.round(state.scale * 100)}%`;

    root.classList.toggle("is-pinned", state.pinned);
    pinBtn.classList.toggle("is-pinned", state.pinned);
    pinBtn.textContent = state.pinned ? "고정됨" : "고정";
    pinBtn.setAttribute("aria-pressed", String(state.pinned));

    if (state.left !== undefined && state.top !== undefined) {
      root.style.right = "auto";
      root.style.bottom = "auto";
      root.style.transformOrigin = "top left";
      root.style.left = `${state.left}px`;
      root.style.top = `${state.top}px`;
      if (!state.hidden) {
        const clamped = clampPos(state.left, state.top);
        state.left = clamped.left;
        state.top = clamped.top;
        root.style.left = `${clamped.left}px`;
        root.style.top = `${clamped.top}px`;
      }
    } else {
      applyDefaultCorner();
    }
  };

  const raise = () => {
    topZIndex += 1;
    root.style.zIndex = String(topZIndex);
  };

  const setHidden = (hidden: boolean) => {
    state.hidden = hidden;
    state.hasSavedHidden = true;
    persist();
    applyState();
    if (!hidden) raise();
  };

  const setScale = (next: number) => {
    state.scale = clampScale(next);
    persist();
    applyState();
  };

  pinBtn.addEventListener("click", () => {
    state.pinned = !state.pinned;
    if (state.pinned && (state.left === undefined || state.top === undefined) && !state.hidden) {
      const rect = root.getBoundingClientRect();
      const clamped = clampPos(rect.left, rect.top);
      state.left = clamped.left;
      state.top = clamped.top;
    }
    persist();
    applyState();
  });
  minusBtn.addEventListener("click", () => setScale(state.scale - SCALE_STEP));
  scaleBtn.addEventListener("click", () => setScale(1));
  plusBtn.addEventListener("click", () => setScale(state.scale + SCALE_STEP));
  hideBtn.addEventListener("click", () => setHidden(true));

  root.addEventListener("pointerdown", () => raise());

  let dragging = false;
  let pointerId = -1;
  let startX = 0;
  let startY = 0;
  let originLeft = 0;
  let originTop = 0;
  let dragRectW = 0;
  let dragRectH = 0;

  head.addEventListener("pointerdown", (event) => {
    if (state.pinned || event.button !== 0) return;
    if ((event.target as HTMLElement | null)?.closest("button")) return;
    event.preventDefault();
    raise();
    const rect = root.getBoundingClientRect();
    dragging = true;
    pointerId = event.pointerId;
    startX = event.clientX;
    startY = event.clientY;
    originLeft = rect.left;
    originTop = rect.top;
    dragRectW = rect.width;
    dragRectH = rect.height;

    const clamped = clampPos(originLeft, originTop, dragRectW, dragRectH);
    state.left = clamped.left;
    state.top = clamped.top;
    root.style.right = "auto";
    root.style.bottom = "auto";
    root.style.transformOrigin = "top left";
    root.style.left = `${clamped.left}px`;
    root.style.top = `${clamped.top}px`;
    root.classList.add("is-dragging");
    try { head.setPointerCapture(pointerId); } catch { /* ignore */ }
  });

  head.addEventListener("pointermove", (event) => {
    if (!dragging || event.pointerId !== pointerId) return;
    if (state.pinned) {
      dragging = false;
      root.classList.remove("is-dragging");
      return;
    }
    const clamped = clampPos(originLeft + (event.clientX - startX), originTop + (event.clientY - startY), dragRectW, dragRectH);
    state.left = clamped.left;
    state.top = clamped.top;
    root.style.left = `${clamped.left}px`;
    root.style.top = `${clamped.top}px`;
  });

  const endDrag = (event: PointerEvent) => {
    if (!dragging || event.pointerId !== pointerId) return;
    dragging = false;
    root.classList.remove("is-dragging");
    try { head.releasePointerCapture(pointerId); } catch { /* ignore */ }
    persist();
  };
  head.addEventListener("pointerup", endDrag);
  head.addEventListener("pointercancel", endDrag);

  head.addEventListener("dblclick", (event) => {
    if (state.pinned) return;
    if ((event.target as HTMLElement | null)?.closest("button")) return;
    state.left = undefined;
    state.top = undefined;
    persist();
    applyState();
  });

  const onResize = () => {
    if (!disposed) applyState();
  };
  window.addEventListener("resize", onResize);

  applyState();

  const reset = () => {
    state.hidden = false;
    state.left = undefined;
    state.top = undefined;
    state.scale = 1;
    state.pinned = false;
    state.hasSavedHidden = false;
    removeSavedState(opts.storageKey);
    applyState();
    raise();
  };

  const panel: FloatingHudPanel = {
    root,
    body,
    setHidden,
    isHidden: () => state.hidden,
    hasSavedHidden: () => state.hasSavedHidden,
    getScale: () => state.scale,
    reset,
    dispose() {
      if (disposed) return;
      disposed = true;
      unregisterActivePanel(panel);
      window.removeEventListener("resize", onResize);
      root.remove();
    },
  };
  registerActivePanel(panel, opts.storageKey);
  return panel;
}

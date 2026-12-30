import assert from "node:assert/strict";
import test from "node:test";

import type { AIRaceRequest } from "./ai-race";
import { isAiHudMasterHidden, registerHudHotkeys } from "./ai-hud-chrome";
import { disposeAICriticHud, updateAICriticHud } from "./ai-critic-hud";
import { disposeAILidarHud, updateAILidarHud } from "./ai-lidar-hud";
import { disposeAINetworkHud, updateAINetworkHud } from "./ai-network-hud";
import { disposeAITelemetryHud, updateAITelemetryHud } from "./ai-telemetry-hud";

type Listener = (event: any) => void;

class FakeClassList {
  private readonly items = new Set<string>();
  add(...tokens: string[]): void { for (const t of tokens) if (t) this.items.add(t); }
  remove(...tokens: string[]): void { for (const t of tokens) this.items.delete(t); }
  contains(token: string): boolean { return this.items.has(token); }
  toggle(token: string, force?: boolean): boolean {
    const next = force ?? !this.items.has(token);
    if (next) this.items.add(token);
    else this.items.delete(token);
    return next;
  }
}

class FakeStyle {
  private readonly props = new Map<string, string>();
  [key: string]: any;
  setProperty(name: string, value: string): void { this.props.set(name, String(value)); }
  getPropertyValue(name: string): string { return this.props.get(name) ?? ""; }
}

class FakeTextNode {
  readonly nodeType = 3;
  nextSibling = null;
  nodeValueReads = 0;
  nodeValueWrites = 0;
  private value: string;
  constructor(initial: string) {
    this.value = initial;
  }
  get nodeValue(): string {
    this.nodeValueReads += 1;
    return this.value;
  }
  set nodeValue(next: string) {
    this.nodeValueWrites += 1;
    this.value = next;
  }
}

class FakeElement {
  tagName: string;
  id = "";
  className = "";
  hidden = false;
  type = "";
  title = "";
  accept = "";
  width = 0;
  height = 0;
  clientWidth = 240;
  clientHeight = 120;
  parentNode: FakeElement | null = null;
  children: FakeElement[] = [];
  dataset: Record<string, string> = {};
  style = new FakeStyle();
  classList = new FakeClassList();
  textSetterCalls = 0;
  private textNode: FakeTextNode | null = null;
  private readonly attrs = new Map<string, string>();
  private readonly listeners = new Map<string, Listener[]>();
  private inner = "";

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  get firstChild(): FakeTextNode | FakeElement | null {
    return this.children[0] ?? this.textNode;
  }

  get textContent(): string { return this.textNode ? this.textNode.nodeValue : ""; }
  set textContent(val: string) {
    this.textSetterCalls += 1;
    this.textNode = new FakeTextNode(String(val));
  }

  get innerHTML(): string { return this.inner; }
  set innerHTML(val: string) { this.inner = val; }

  appendChild<T extends FakeElement>(child: T): T {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  append(...nodes: (FakeElement | string)[]): void {
    for (const node of nodes) {
      if (typeof node === "string") this.textContent += node;
      else this.appendChild(node);
    }
  }

  removeChild<T extends FakeElement>(child: T): T {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    child.parentNode = null;
    return child;
  }

  remove(): void {
    if (this.parentNode) this.parentNode.removeChild(this);
  }

  setAttribute(name: string, value: string): void {
    this.attrs.set(name, String(value));
    if (name === "id") this.id = String(value);
  }

  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  addEventListener(type: string, listener: Listener): void {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, listener: Listener): void {
    const list = this.listeners.get(type);
    if (!list) return;
    const idx = list.indexOf(listener);
    if (idx >= 0) list.splice(idx, 1);
  }

  dispatchEvent(event: any): boolean {
    const list = this.listeners.get(event.type) ?? [];
    for (const listener of [...list]) listener(event);
    return !event.defaultPrevented;
  }

  click(): void {
    this.dispatchEvent({ type: "click", target: this, preventDefault() {} });
  }

  getBoundingClientRect(): { left: number; top: number; width: number; height: number } {
    return { left: 20, top: 20, width: this.clientWidth, height: this.clientHeight };
  }

  getContext(): null { return null; }
  closest(): null { return null; }
  setPointerCapture(): void {}
  releasePointerCapture(): void {}

  findAll(predicate: (el: FakeElement) => boolean, out: FakeElement[] = []): FakeElement[] {
    for (const child of this.children) {
      if (predicate(child)) out.push(child);
      child.findAll(predicate, out);
    }
    return out;
  }

  getElementById(id: string): FakeElement | null {
    for (const child of this.children) {
      if (child.id === id) return child;
      const found = child.getElementById(id);
      if (found) return found;
    }
    return null;
  }
}

class FakeStorage {
  private readonly data = new Map<string, string>();
  getItem(key: string): string | null { return this.data.has(key) ? this.data.get(key)! : null; }
  setItem(key: string, value: string): void { this.data.set(key, String(value)); }
  removeItem(key: string): void { this.data.delete(key); }
  clear(): void { this.data.clear(); }
  snapshot(): Record<string, string> { return Object.fromEntries(this.data.entries()); }
}

interface Env {
  window: any;
  document: any;
  storage: FakeStorage;
  pressKey(init: { code?: string; key?: string; target?: any }): void;
  getHudRoot(kind: "key" | "mech" | "lidar" | "criticLong" | "criticShort" | "criticSummary" | "action" | "flow"): FakeElement;
  clickHide(el: FakeElement): void;
  clickPlus(el: FakeElement): void;
  restore(): void;
}

const HUD_KEYS = [
  "key",
  "mech",
  "lidar",
  "criticLong",
  "criticShort",
  "criticSummary",
  "action",
  "flow",
] as const;

type HudKind = (typeof HUD_KEYS)[number];

const EXTRA_STORAGE_BY_KIND: Partial<Record<HudKind, string>> = {
  lidar: "kart.aiLidarHud.v1",
  criticLong: "kart.aiCriticLongHud.v1",
  criticShort: "kart.aiCriticShortHud.v1",
  criticSummary: "kart.aiCriticSummaryHud.v1",
  action: "kart.aiActionHud.v1",
  flow: "kart.aiNetworkFlowHud.v1",
};

const TELEMETRY_STORAGE_KEY = "kartsim.ai.telemetryHudPrefs.v1";

function installFakeDom(): Env {
  const savedWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const savedDocument = Object.getOwnPropertyDescriptor(globalThis, "document");
  const savedStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const savedHTMLElement = Object.getOwnPropertyDescriptor(globalThis, "HTMLElement");

  const storage = new FakeStorage();
  const windowListeners = new Map<string, Listener[]>();
  const head = new FakeElement("head");
  const body = new FakeElement("body");
  let cookieStore = "";

  const document = {
    head,
    body,
    get cookie(): string { return cookieStore; },
    set cookie(val: string) {
      const pair = String(val).split(";")[0]?.trim();
      if (!pair) return;
      const eq = pair.indexOf("=");
      if (eq < 0) return;
      const name = pair.slice(0, eq);
      const rest = cookieStore
        .split(";")
        .map(p => p.trim())
        .filter(p => p && !p.startsWith(`${name}=`));
      if (!/max-age=0\b/i.test(val)) rest.push(pair);
      cookieStore = rest.join("; ");
    },
    createElement(tag: string): FakeElement { return new FakeElement(tag); },
    getElementById(id: string): FakeElement | null {
      if (head.id === id) return head;
      if (body.id === id) return body;
      return head.getElementById(id) ?? body.getElementById(id);
    },
  };

  const window = {
    innerWidth: 1280,
    innerHeight: 720,
    devicePixelRatio: 1,
    addEventListener(type: string, listener: Listener): void {
      const list = windowListeners.get(type) ?? [];
      list.push(listener);
      windowListeners.set(type, list);
    },
    removeEventListener(type: string, listener: Listener): void {
      const list = windowListeners.get(type);
      if (!list) return;
      const idx = list.indexOf(listener);
      if (idx >= 0) list.splice(idx, 1);
    },
    dispatchEvent(event: { type: string }): void {
      const list = windowListeners.get(event.type) ?? [];
      for (const listener of [...list]) listener(event);
    },
  };

  Object.defineProperty(globalThis, "window", { value: window, configurable: true, writable: true });
  Object.defineProperty(globalThis, "document", { value: document, configurable: true, writable: true });
  Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLElement", { value: FakeElement, configurable: true, writable: true });

  const pressKey = (init: { code?: string; key?: string; target?: any }) => {
    const event = {
      type: "keydown",
      code: init.code ?? "",
      key: init.key ?? "",
      repeat: false,
      ctrlKey: false,
      altKey: false,
      metaKey: false,
      target: init.target ?? body,
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
    };
    const list = windowListeners.get("keydown") ?? [];
    for (const listener of [...list]) listener(event);
  };

  const getHudRoot = (kind: HudKind): FakeElement => {
    const match = (el: FakeElement): boolean => {
      switch (kind) {
        case "key": return el.className === "ai-key-hud";
        case "mech": return el.className === "ai-mechanic-hud";
        case "lidar": return el.dataset.hudId === "ai-lidar";
        case "criticLong": return el.dataset.hudId === "ai-critic-long";
        case "criticShort": return el.dataset.hudId === "ai-critic-short";
        case "criticSummary": return el.dataset.hudId === "ai-critic-summary";
        case "action": return el.dataset.hudId === "ai-action-probs";
        case "flow": return el.dataset.hudId === "ai-network-flow";
      }
    };
    const found = body.findAll(match);
    assert.equal(found.length, 1, `expected exactly 1 HUD element for ${kind}, got ${found.length}`);
    return found[0]!;
  };

  const clickHide = (el: FakeElement): void => {
    const btns = el.findAll(child => child.tagName === "BUTTON" && (child.textContent === "숨기기" || child.textContent === "숨김"));
    assert.equal(btns.length, 1, "expected 1 hide button");
    btns[0]!.click();
  };

  const clickPlus = (el: FakeElement): void => {
    const btns = el.findAll(child => child.tagName === "BUTTON" && child.textContent === "+");
    assert.equal(btns.length, 1, "expected 1 + scale button");
    btns[0]!.click();
  };

  const restore = () => {
    disposeAITelemetryHud();
    disposeAILidarHud();
    disposeAICriticHud();
    disposeAINetworkHud();
    if (savedWindow) Object.defineProperty(globalThis, "window", savedWindow);
    else delete (globalThis as any).window;
    if (savedDocument) Object.defineProperty(globalThis, "document", savedDocument);
    else delete (globalThis as any).document;
    if (savedStorage) Object.defineProperty(globalThis, "localStorage", savedStorage);
    else delete (globalThis as any).localStorage;
    if (savedHTMLElement) Object.defineProperty(globalThis, "HTMLElement", savedHTMLElement);
    else delete (globalThis as any).HTMLElement;
  };

  return { window, document, storage, pressKey, getHudRoot, clickHide, clickPlus, restore };
}

function makeFakeAI(): AIRaceRequest {
  return {
    input: {
      tickMs: 50,
      ticks: [[{ action: 2, down: true }], [], [{ action: 2, down: false }]],
    },
    restore() {},
  } as unknown as AIRaceRequest;
}

function makeFakeHost(document: any): any {
  return {
    root: document.body,
    session: { lifecycle: { phase: 1, startAtMs: 0 } },
    getPhysics: () => ({ state: {}, displaySpeedKmh: () => 0, dualBoosterState: () => 0, dualBoosterMode: () => 0 }),
    drivingInput: { snapshot: () => ({ rawSteer: 0 }) },
  };
}

function mountAllHuds(env: Env, ai = makeFakeAI()): AIRaceRequest {
  const host = makeFakeHost(env.document);
  // No vizBundle: verifies all 6 extra HUDs (including their "No Data" cards) obey the same toggle rules.
  updateAITelemetryHud(ai, host, {}, 100);
  updateAILidarHud(ai, host, {}, 100);
  updateAICriticHud(ai, host, {}, 100);
  updateAINetworkHud(ai, host, {}, 100);
  return ai;
}

function disposeAllHuds(): void {
  disposeAITelemetryHud();
  disposeAILidarHud();
  disposeAICriticHud();
  disposeAINetworkHud();
}

function resetMasterViaBackquote(env: Env): void {
  // Always ensure masterHidden is cleared between tests using the real hotkey handler.
  const unregister = registerHudHotkeys({
    isAnyVisible: () => false,
    setAllHidden: () => {},
    resetAll: () => {},
  });
  env.pressKey({ code: "Backquote", key: "`" });
  unregister();
}

function hiddenState(env: Env): Record<HudKind, boolean> {
  const out = {} as Record<HudKind, boolean>;
  for (const kind of HUD_KEYS) {
    out[kind] = env.getHudRoot(kind).hidden;
  }
  return out;
}

function assertAllVisible(env: Env, msg: string): void {
  for (const kind of HUD_KEYS) {
    assert.equal(env.getHudRoot(kind).hidden, false, `${msg}: ${kind} should be visible`);
  }
}

function assertAllHidden(env: Env, msg: string): void {
  for (const kind of HUD_KEYS) {
    assert.equal(env.getHudRoot(kind).hidden, true, `${msg}: ${kind} should be hidden`);
  }
}

test("AI HUD Backslash toggles only non-user-hidden HUDs and Backquote restores all across all 8 HUD types", () => {
  const env = installFakeDom();
  try {
    resetMasterViaBackquote(env);
    env.storage.clear();
    mountAllHuds(env);

    // Confirm No Data cards are mounted inside extra HUDs and all 8 start visible.
    assert.equal(isAiHudMasterHidden(), false);
    assertAllVisible(env, "initial mount");
    for (const kind of ["lidar", "criticLong", "criticShort", "criticSummary", "action", "flow"] as const) {
      const noDataNodes = env.getHudRoot(kind).findAll(el => el.textContent.includes("No Data"));
      assert.ok(noDataNodes.length >= 1, `${kind} should contain a No Data card`);
    }

    // Scale up mech to verify Backslash preserves scale while Backquote resets it.
    env.clickPlus(env.getHudRoot("mech"));
    const mechScaleAfterPlus = env.getHudRoot("mech").style.getPropertyValue("--hud-scale");
    assert.notEqual(mechScaleAfterPlus, "1");

    // Step 1: Hide A subset via their own hide buttons (숨김 / 숨기기).
    const userHidden: HudKind[] = ["key", "lidar", "criticLong", "action"];
    for (const kind of userHidden) env.clickHide(env.getHudRoot(kind));
    const afterHide = hiddenState(env);
    for (const kind of HUD_KEYS) {
      assert.equal(afterHide[kind], userHidden.includes(kind), `after user hide: ${kind}`);
    }
    const storageBeforeToggle = env.storage.snapshot();

    // Step 2: Press \ (OFF) -> all 8 hidden, master OFF, storage completely untouched.
    env.pressKey({ code: "Backslash", key: "\\" });
    assert.equal(isAiHudMasterHidden(), true);
    assertAllHidden(env, "after first Backslash (OFF)");
    assert.deepEqual(env.storage.snapshot(), storageBeforeToggle, "Backslash OFF must not modify saved hidden flags");

    // Step 3: Press \ (ON) -> ONLY non-user-hidden HUDs reappear; user-hidden HUDs stay hidden!
    env.pressKey({ code: "Backslash", key: "\\" });
    assert.equal(isAiHudMasterHidden(), false);
    for (const kind of HUD_KEYS) {
      assert.equal(
        env.getHudRoot(kind).hidden,
        userHidden.includes(kind),
        `after second Backslash (ON): ${kind} should ${userHidden.includes(kind) ? "stay hidden" : "be visible"}`,
      );
    }
    assert.equal(env.getHudRoot("mech").style.getPropertyValue("--hud-scale"), mechScaleAfterPlus);
    assert.deepEqual(env.storage.snapshot(), storageBeforeToggle, "Backslash ON must not modify saved hidden flags");

    // Step 4: Press ` (Backquote) -> master ON, all 8 visible, scale reset to 1.
    env.pressKey({ code: "Backquote", key: "`" });
    assert.equal(isAiHudMasterHidden(), false);
    assertAllVisible(env, "after Backquote reset");
    assert.equal(env.getHudRoot("mech").style.getPropertyValue("--hud-scale"), "1");
    for (const storageKey of Object.values(EXTRA_STORAGE_BY_KIND)) {
      assert.equal(env.storage.getItem(storageKey!), null, `Backquote should clear ${storageKey}`);
    }
    const resetTelemetryPrefs = JSON.parse(env.storage.getItem(TELEMETRY_STORAGE_KEY)!);
    assert.equal(resetTelemetryPrefs.key.visible, true);
    assert.equal(resetTelemetryPrefs.mech.visible, true);
    assert.equal(resetTelemetryPrefs.mech.scale, 1);

    // Step 5: Press \ (OFF) -> all 8 hidden.
    env.pressKey({ code: "Backslash", key: "\\" });
    assert.equal(isAiHudMasterHidden(), true);
    assertAllHidden(env, "after Backslash (OFF) before Backquote");

    // Step 6: Press ` (Backquote) while master is OFF -> master ON and all 8 visible.
    env.pressKey({ code: "Backquote", key: "`" });
    assert.equal(isAiHudMasterHidden(), false);
    assertAllVisible(env, "after Backquote while master OFF");
  } finally {
    resetMasterViaBackquote(env);
    env.restore();
  }
});

test("AI HUD Backslash never unhides HUDs when all 8 are user-hidden, and supports Korean ₩ / ~ keys", () => {
  const env = installFakeDom();
  try {
    resetMasterViaBackquote(env);
    env.storage.clear();
    mountAllHuds(env);

    for (const kind of HUD_KEYS) env.clickHide(env.getHudRoot(kind));
    assertAllHidden(env, "all 8 user-hidden");

    // Pressing \ (including Korean ₩) must NEVER un-hide any user-hidden HUD.
    env.pressKey({ code: "Backslash", key: "\\" });
    assertAllHidden(env, "after Backslash when all user-hidden");
    env.pressKey({ key: "₩" });
    assertAllHidden(env, "after Korean ₩ when all user-hidden");

    // Only ` / ~ restores them all.
    env.pressKey({ key: "~" });
    assert.equal(isAiHudMasterHidden(), false);
    assertAllVisible(env, "after ~ reset");
  } finally {
    resetMasterViaBackquote(env);
    env.restore();
  }
});

test("AI HUD user-hidden state and master toggle stay consistent across race restart and unmounted panels", () => {
  const env = installFakeDom();
  try {
    resetMasterViaBackquote(env);
    env.storage.clear();
    mountAllHuds(env);

    // Hide mech + criticShort + criticSummary + flow, then toggle master OFF.
    const userHidden: HudKind[] = ["mech", "criticShort", "criticSummary", "flow"];
    for (const kind of userHidden) env.clickHide(env.getHudRoot(kind));
    env.pressKey({ code: "Backslash", key: "\\" });
    assert.equal(isAiHudMasterHidden(), true);
    assertAllHidden(env, "run 1 master OFF");

    // Simulate race restart: dispose all panels while master is OFF.
    disposeAllHuds();

    // While unmounted, pressing Backslash twice must not erase saved hidden state for lidar/criticShort/etc.
    const unregister = registerHudHotkeys({
      isAnyVisible: () => false,
      setAllHidden: () => {},
      resetAll: () => {},
    });
    env.pressKey({ code: "Backslash", key: "\\" });
    env.pressKey({ code: "Backslash", key: "\\" });
    unregister();
    assert.equal(JSON.parse(env.storage.getItem(EXTRA_STORAGE_BY_KIND.criticShort!)!).hidden, true);
    assert.equal(JSON.parse(env.storage.getItem(EXTRA_STORAGE_BY_KIND.criticSummary!)!).hidden, true);
    assert.equal(JSON.parse(env.storage.getItem(EXTRA_STORAGE_BY_KIND.flow!)!).hidden, true);

    // Mount run 2 while master is still OFF: all 8 stay visually hidden.
    mountAllHuds(env);
    assert.equal(isAiHudMasterHidden(), true);
    assertAllHidden(env, "run 2 mounted while master OFF");

    // Turn master ON: user-hidden HUDs stay hidden, others reappear.
    env.pressKey({ code: "Backslash", key: "\\" });
    assert.equal(isAiHudMasterHidden(), false);
    for (const kind of HUD_KEYS) {
      assert.equal(env.getHudRoot(kind).hidden, userHidden.includes(kind), `run 2 master ON: ${kind}`);
    }

    // Editable target ignores hotkeys.
    const input = new FakeElement("input");
    env.pressKey({ code: "Backslash", key: "\\", target: input });
    assert.equal(isAiHudMasterHidden(), false);
    env.pressKey({ code: "Backquote", key: "`", target: input });
    assert.equal(env.getHudRoot("criticShort").hidden, true);
  } finally {
    resetMasterViaBackquote(env);
    env.restore();
  }
});

test("AI telemetry HUD reuses Text nodes in place, throttles continuous text to >=33ms, and keeps discrete states instant", () => {
  const env = installFakeDom();
  try {
    resetMasterViaBackquote(env);
    env.storage.clear();

    const ai = {
      input: {
        tickMs: 50,
        ticks: [
          [{ action: 2, down: true }],
          [],
          [{ action: 4, down: true }],
          [],
          [],
        ],
      },
      restore() {},
    } as unknown as AIRaceRequest;

    let kmh = 100;
    let drifting = false;
    const host = {
      root: env.document.body,
      session: { lifecycle: { phase: 2, startAtMs: 1000 } },
      getPhysics: () => ({
        state: { drifting },
        displaySpeedKmh: () => kmh,
        dualBoosterState: () => 0,
        dualBoosterMode: () => 0,
      }),
      drivingInput: { snapshot: () => ({ rawSteer: 0 }) },
    };

    // Initial frame populates immediately and allocates a single Text node per leaf.
    updateAITelemetryHud(ai, host, {}, 1000);
    const keyRoot = env.getHudRoot("key");
    const mechRoot = env.getHudRoot("mech");
    const keyHeldEl = keyRoot.findAll(el => el.tagName === "SPAN" && el.textContent.startsWith("유지 "))[0]!;
    const keyTickEl = keyRoot.findAll(el => el.tagName === "EM" && el.textContent.endsWith("틱"))[0]!;
    const mechSpeedEl = mechRoot.findAll(el => el.tagName === "STRONG")[0]!;
    const mechNextEl = mechRoot.findAll(el => el.className === "ai-mechanic-next-line")[0]!;
    const driftChip = mechRoot.findAll(el => el.dataset.kind === "drift")[0]!;
    const shiftCap = keyRoot.findAll(el => el.dataset.key === "drift")[0]!;

    assert.ok(keyHeldEl && keyTickEl && mechSpeedEl && mechNextEl);
    const heldNode = keyHeldEl.firstChild as FakeTextNode;
    const speedNode = mechSpeedEl.firstChild as FakeTextNode;
    const nextNode = mechNextEl.firstChild as FakeTextNode;
    const initialHeldSetterCalls = keyHeldEl.textSetterCalls;
    const initialSpeedSetterCalls = mechSpeedEl.textSetterCalls;
    const initialNextSetterCalls = mechNextEl.textSetterCalls;

    assert.equal(heldNode.nodeType, 3);
    assert.equal(mechSpeedEl.textContent, "100");
    assert.equal(keyHeldEl.textContent, "유지 0.00초");

    // Verify setText pure-JS WeakMap cache: repeated same-value calls (via resize -> applyPanelState)
    // perform 0 nodeValue reads and 0 nodeValue writes after the first write.
    const keyScaleBtn = keyRoot.findAll(el => el.tagName === "BUTTON" && el.className.includes("ai-hud-scale-val"))[0]!;
    const keyPinBtn = keyRoot.findAll(el => el.tagName === "BUTTON" && el.title.includes("위치 고정"))[0]!;
    const keyPlusBtn = keyRoot.findAll(el => el.tagName === "BUTTON" && el.textContent === "+")[0]!;
    const scaleNode = keyScaleBtn.firstChild as FakeTextNode;
    const pinNode = keyPinBtn.firstChild as FakeTextNode;
    const scaleReads0 = scaleNode.nodeValueReads;
    const scaleWrites0 = scaleNode.nodeValueWrites;
    const scaleSetters0 = keyScaleBtn.textSetterCalls;
    const pinReads0 = pinNode.nodeValueReads;
    const pinWrites0 = pinNode.nodeValueWrites;
    for (let i = 0; i < 5; i += 1) {
      env.window.dispatchEvent({ type: "resize" });
    }
    assert.equal(scaleNode.nodeValueReads, scaleReads0, "repeated setText(same) must do 0 nodeValue reads");
    assert.equal(scaleNode.nodeValueWrites, scaleWrites0, "repeated setText(same) must do 0 nodeValue writes");
    assert.equal(keyScaleBtn.textSetterCalls, scaleSetters0);
    assert.equal(pinNode.nodeValueReads, pinReads0, "repeated setText(same) must do 0 nodeValue reads");
    assert.equal(pinNode.nodeValueWrites, pinWrites0, "repeated setText(same) must do 0 nodeValue writes");

    // Changing scale updates the same Text node in place with 0 nodeValue reads and 1 write.
    keyPlusBtn.click();
    assert.equal(keyScaleBtn.firstChild, scaleNode);
    assert.equal(keyScaleBtn.textSetterCalls, scaleSetters0);
    assert.equal(scaleNode.nodeValueReads, scaleReads0, "changing setText must do 0 nodeValue reads");
    assert.equal(scaleNode.nodeValueWrites, scaleWrites0 + 1, "changing setText must do 1 nodeValue write");
    assert.equal(keyScaleBtn.textContent, "110%");
    const scaleReadsAfterChange = scaleNode.nodeValueReads;
    const scaleWritesAfterChange = scaleNode.nodeValueWrites;
    for (let i = 0; i < 3; i += 1) {
      env.window.dispatchEvent({ type: "resize" });
    }
    assert.equal(scaleNode.nodeValueReads, scaleReadsAfterChange);
    assert.equal(scaleNode.nodeValueWrites, scaleWritesAfterChange);

    // Snapshot nodeValue counters for hot-path leaves before testing throttled & discrete updates.
    const heldReads0 = heldNode.nodeValueReads;
    const heldWrites0 = heldNode.nodeValueWrites;
    const speedReads0 = speedNode.nodeValueReads;
    const speedWrites0 = speedNode.nodeValueWrites;
    const nextReads0 = nextNode.nodeValueReads;
    const nextWrites0 = nextNode.nodeValueWrites;

    // +10ms (< 33ms) with no discrete state change: continuous text/speed stay throttled.
    kmh = 115;
    updateAITelemetryHud(ai, host, {}, 1010);
    assert.equal(heldNode.nodeValueReads, heldReads0);
    assert.equal(heldNode.nodeValueWrites, heldWrites0);
    assert.equal(speedNode.nodeValueReads, speedReads0);
    assert.equal(speedNode.nodeValueWrites, speedWrites0);
    assert.equal(nextNode.nodeValueReads, nextReads0);
    assert.equal(nextNode.nodeValueWrites, nextWrites0);

    // +40ms (>= 33ms): continuous values update by mutating nodeValue in place (0 reads, 1 write, same Text node).
    updateAITelemetryHud(ai, host, {}, 1040);
    assert.equal(heldNode.nodeValueReads, heldReads0);
    assert.equal(heldNode.nodeValueWrites, heldWrites0 + 1);
    assert.equal(speedNode.nodeValueReads, speedReads0);
    assert.equal(speedNode.nodeValueWrites, speedWrites0 + 1);
    assert.equal(nextNode.nodeValueReads, nextReads0);
    assert.equal(nextNode.nodeValueWrites, nextWrites0 + 1);
    assert.equal(mechSpeedEl.textContent, "115");
    assert.equal(keyHeldEl.textContent, "유지 0.04초");
    assert.equal(mechNextEl.textContent, "주행 경과 0.04초");
    assert.equal(keyHeldEl.firstChild, heldNode);
    assert.equal(mechSpeedEl.firstChild, speedNode);
    assert.equal(mechNextEl.firstChild, nextNode);
    assert.equal(keyHeldEl.textSetterCalls, initialHeldSetterCalls);
    assert.equal(mechSpeedEl.textSetterCalls, initialSpeedSetterCalls);
    assert.equal(mechNextEl.textSetterCalls, initialNextSetterCalls);

    // Next discrete key/chip flip fires immediately even only +10ms after the prior update.
    updateAITelemetryHud(ai, host, {}, 1090);
    const heldReads1 = heldNode.nodeValueReads;
    const heldWrites1 = heldNode.nodeValueWrites;
    const speedReads1 = speedNode.nodeValueReads;
    const speedWrites1 = speedNode.nodeValueWrites;
    drifting = true;
    kmh = 123;
    updateAITelemetryHud(ai, host, {}, 1100);
    assert.equal(shiftCap.classList.contains("is-held"), true);
    assert.equal(driftChip.classList.contains("is-active"), true);
    assert.equal(heldNode.nodeValueReads, heldReads1);
    assert.equal(heldNode.nodeValueWrites, heldWrites1 + 1);
    assert.equal(speedNode.nodeValueReads, speedReads1);
    assert.equal(speedNode.nodeValueWrites, speedWrites1 + 1);
    assert.equal(keyHeldEl.textContent, "유지 0.00초");
    assert.equal(mechSpeedEl.textContent, "123");
    assert.equal(keyHeldEl.firstChild, heldNode);
    assert.equal(mechSpeedEl.firstChild, speedNode);
    assert.equal(mechNextEl.firstChild, nextNode);
    assert.equal(keyHeldEl.textSetterCalls, initialHeldSetterCalls);
    assert.equal(mechSpeedEl.textSetterCalls, initialSpeedSetterCalls);
    assert.equal(mechNextEl.textSetterCalls, initialNextSetterCalls);
  } finally {
    resetMasterViaBackquote(env);
    env.restore();
  }
});

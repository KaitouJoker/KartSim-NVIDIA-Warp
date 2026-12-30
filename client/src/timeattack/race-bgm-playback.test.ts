import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";

import {
  BGM_OVERRIDE_STORAGE_KEY,
  advanceRaceBgmTransition, clearRaceBgmTransition, currentRaceBgmName,
  disposeRaceBgm, playGarageBgm, playMultiplayerBgm,
  playMultiplayerFinishBgm, playMultiplayerPodiumBgm, playMyItemsBgm,
  playReadyBgm, playResultBgm, resolveRaceBgmIndex, restartRaceBgm, silenceRaceBgm,
  startRaceBgm, stopRaceBgmOwner,
  type RaceBgmHost, type RaceBgmPlaybackDependencies,
} from "./race-bgm-playback";

const releaseUrl = new URL("../../../recovered/formatted/index.js", import.meta.url);
const originalClass = existsSync(releaseUrl)
  ? (() => {
      const release = readFileSync(releaseUrl, "utf8");
      const start = release.indexOf("class P7 {");
      const end = release.indexOf("\nfunction Zd0", start);
      assert.ok(start >= 0 && end > start);
      return release.slice(start, end);
    })()
  : undefined;

type Bgm = RaceBgmHost & {
  playMultiplayer(kind: "lobby" | "room"): void;
  playMultiplayerPodium(): void;
  playMultiplayerFinish(won: boolean): void;
  restart(): void;
  readonly currentRaceName: unknown;
  playGarage(): void;
  playMyItems(): void;
  silence(): void;
};

function makeBgm(rewritten: boolean, mode: "normal" | "stop-error" = "normal") {
  const events: unknown[][] = [];
  let sourceId = 0;
  let timerId = 0;
  const callbacks = new Map<number, () => void>();
  const dependencies: RaceBgmPlaybackDependencies = {
    setLoop(source, loop) { events.push(["loop", source.buffer, loop]); },
    setGain(gain, value, time) { events.push(["gain", gain, value, time]); },
    connect(_context, source, channel, gain) {
      events.push(["connect", source.buffer, channel, gain.gain]);
    },
    setDucking(_context, fading) { events.push(["ducking", fading]); },
    fadeCurve(step) { events.push(["curve", step]);
      return { incoming: step / 16, outgoing: 1 - step / 16 }; },
    schedule(callback, intervalMs) {
      const id = ++timerId;
      callbacks.set(id, callback);
      events.push(["schedule", id, intervalMs]);
      return id as unknown as ReturnType<typeof setInterval>;
    },
    cancel(timer) {
      const id = timer as unknown as number;
      events.push(["cancel", id]);
      callbacks.delete(id);
    },
  };
  let bgm: Bgm;
  if (rewritten) {
    bgm = {} as Bgm;
  } else {
    assert.ok(originalClass, "recovered/formatted/index.js is required for release comparison");
    const Original = new Function("w4", "he", "S9", "qM", "Qd0",
      "setInterval", "clearInterval",
      `${originalClass}\nreturn P7;`)(
        dependencies.setLoop, dependencies.setGain, dependencies.connect,
        dependencies.setDucking, dependencies.fadeCurve,
        dependencies.schedule, dependencies.cancel,
      ) as new () => Bgm;
    bgm = Object.create(Original.prototype) as Bgm;
  }
  bgm.context = {
    currentTime: 12,
    createBufferSource() {
      const id = ++sourceId;
      events.push(["create-source", id]);
      return {
        buffer: undefined as unknown,
        start() { events.push(["source-start", id]); },
        stop() { events.push(["source-stop", id]);
          if (mode === "stop-error") throw new Error("already stopped"); },
        disconnect() { events.push(["source-disconnect", id]); },
      };
    },
    createGain() {
      const id = sourceId;
      events.push(["create-gain", id]);
      return { gain: `gain-${id}`,
        disconnect() { events.push(["gain-disconnect", id]); } };
    },
  };
  bgm.readyBuffer = "ready";
  bgm.garageBuffer = "garage";
  bgm.winBuffer = "win";
  bgm.loseBuffer = "lose";
  bgm.random = { next() { events.push(["random"]); return 3; } };
  bgm.raceBuffers = ["race-1", "race-2"];
  bgm.raceNames = ["Forest", "Desert"];
  bgm.transitionStep = 0;
  bgm.multiplayerBuffers = {
    lobby: "multi-lobby", room: "multi-room",
    finish: "multi-finish", podium: "multi-podium",
  };
  if (rewritten) {
    Object.assign(bgm, {
      playMultiplayer(kind: "lobby" | "room") { return playMultiplayerBgm(bgm, kind); },
      playMultiplayerPodium() { return playMultiplayerPodiumBgm(bgm); },
      playMultiplayerFinish(won: boolean) { return playMultiplayerFinishBgm(bgm, won); },
      restart() { return restartRaceBgm(bgm); },
      playReady() { return playReadyBgm(bgm); },
      playGarage() { return playGarageBgm(bgm); },
      playMyItems() { return playMyItemsBgm(bgm); },
      playResult(won: boolean) { return playResultBgm(bgm, won); },
      dispose() { return disposeRaceBgm(bgm); },
      silence() { return silenceRaceBgm(bgm); },
      start(buffer: unknown, loop: boolean, fade: boolean) {
        return startRaceBgm(bgm, buffer, loop, fade, dependencies);
      },
      advanceTransition() { return advanceRaceBgmTransition(bgm, dependencies); },
      clearTransition() { return clearRaceBgmTransition(bgm, dependencies); },
      stop(owner: RaceBgmHost["current"]) { return stopRaceBgmOwner(owner); },
    });
    Object.defineProperty(bgm, "currentRaceName", {
      get: () => currentRaceBgmName(bgm), configurable: true,
    });
  }
  return { bgm, events, callbacks };
}

function withBgmGlobals(
  options: {
    search?: string;
    locationThrows?: boolean;
    stored?: string | null;
    storageThrows?: boolean;
  },
  run: () => void,
): void {
  const originalLocation = Object.getOwnPropertyDescriptor(globalThis, "location");
  const originalLocalStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "location", {
    configurable: true,
    get() {
      if (options.locationThrows) throw new Error("location blocked");
      return options.search === undefined ? undefined : { search: options.search };
    },
  });
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    get() {
      if (options.storageThrows) throw new Error("localStorage blocked");
      return {
        getItem(key: string) {
          return key === BGM_OVERRIDE_STORAGE_KEY ? (options.stored ?? null) : null;
        },
      };
    },
  });
  try {
    run();
  } finally {
    if (originalLocation) Object.defineProperty(globalThis, "location", originalLocation);
    else delete (globalThis as { location?: unknown }).location;
    if (originalLocalStorage) Object.defineProperty(globalThis, "localStorage", originalLocalStorage);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
}

test("race and multiplayer BGM selection, deduplication and missing buffers match release", (t) => {
  if (!originalClass) {
    t.skip("recovered/formatted/index.js not present");
    return;
  }
  const inspect = (rewritten: boolean) => {
    const { bgm, events } = makeBgm(rewritten);
    const outcomes: unknown[] = [];
    const capture = (action: () => unknown) => {
      try { outcomes.push(action()); }
      catch (error) { outcomes.push({ error: (error as Error).message }); }
    };
    capture(() => bgm.playReady());
    capture(() => bgm.playReady());
    capture(() => bgm.playGarage());
    capture(() => bgm.playMyItems());
    capture(() => bgm.playMultiplayer("lobby"));
    capture(() => bgm.playMultiplayer("lobby"));
    capture(() => bgm.playMultiplayer("room"));
    capture(() => bgm.playMultiplayerPodium());
    capture(() => bgm.playMultiplayerFinish(false));
    capture(() => bgm.playMultiplayerFinish(true));
    bgm.multiplayerBuffers = undefined;
    capture(() => bgm.playMultiplayer("room"));
    capture(() => bgm.playMultiplayerPodium());
    capture(() => bgm.playMultiplayerFinish(false));
    return { outcomes, events, raceName: bgm.currentRaceName,
      current: bgm.current?.source.buffer,
      retiring: bgm.retiring?.source.buffer,
      timer: bgm.transitionTimer !== undefined };
  };
  assert.deepEqual(inspect(true), inspect(false));
});

test("restartRaceBgm hard-cuts globally with fade=false and no retiring crossfade", () => {
  const { bgm, events, callbacks } = makeBgm(true);
  withBgmGlobals({ search: "", stored: null }, () => {
    bgm.playReady();
    events.length = 0;
    bgm.restart();
    assert.equal(bgm.currentRaceName, "Desert");
    assert.equal(bgm.current?.source.buffer, "race-2");
    assert.equal(bgm.retiring, undefined);
    assert.equal(bgm.transitionTimer, undefined);
    assert.equal(callbacks.size, 0);
    // Outgoing lobby BGM is stopped immediately, incoming starts at full gain with no schedule.
    assert.deepEqual(events, [
      ["random"],
      ["cancel", 1],
      ["ducking", false],
      ["source-stop", 1],
      ["source-disconnect", 1],
      ["gain-disconnect", 1],
      ["create-source", 2],
      ["create-gain", 2],
      ["loop", "race-2", true],
      ["gain", "gain-2", 1, 12],
      ["connect", "race-2", "bgm", "gain-2"],
      ["source-start", 2],
    ]);
  });
});

test("resolveRaceBgmIndex handles index, exact, unique substring and ambiguous fallback", () => {
  const names = ["village_01", "village_02", "desert_wind"];
  assert.equal(resolveRaceBgmIndex(names, "0"), 0);
  assert.equal(resolveRaceBgmIndex(names, "2"), 2);
  assert.equal(resolveRaceBgmIndex(names, "3"), undefined);
  assert.equal(resolveRaceBgmIndex(names, "-1"), undefined);
  assert.equal(resolveRaceBgmIndex(names, "VILLAGE_02"), 1);
  assert.equal(resolveRaceBgmIndex(names, "village_01.ogg"), 0);
  assert.equal(resolveRaceBgmIndex(names, "DESERT"), 2);
  assert.equal(resolveRaceBgmIndex(names, "village"), undefined);
  assert.equal(resolveRaceBgmIndex(names, ""), undefined);
  assert.equal(resolveRaceBgmIndex(names, ".ogg"), undefined);
  assert.equal(resolveRaceBgmIndex(names, "missing"), undefined);
});

test("restartRaceBgm applies ?bgm= and localStorage overrides with URL precedence", () => {
  const names = ["village_01", "village_02", "desert_wind"];
  const buffers = ["buf-0", "buf-1", "buf-2"];

  const runCase = (globals: Parameters<typeof withBgmGlobals>[0]) => {
    const { bgm } = makeBgm(true);
    bgm.raceNames = names;
    bgm.raceBuffers = buffers;
    let randomCalls = 0;
    bgm.random = { next() { randomCalls++; return 1; } };
    withBgmGlobals(globals, () => bgm.restart());
    return { name: bgm.currentRaceName, buffer: bgm.current?.source.buffer, randomCalls };
  };

  assert.deepEqual(runCase({ search: "?bgm=2", stored: "0" }), {
    name: "desert_wind", buffer: "buf-2", randomCalls: 0,
  });
  assert.deepEqual(runCase({ search: "?bgm=VILLAGE_01.ogg", stored: "2" }), {
    name: "village_01", buffer: "buf-0", randomCalls: 0,
  });
  assert.deepEqual(runCase({ search: "?bgm=wind", stored: "0" }), {
    name: "desert_wind", buffer: "buf-2", randomCalls: 0,
  });
  assert.deepEqual(runCase({ search: "?bgm=village", stored: "2" }), {
    name: "village_02", buffer: "buf-1", randomCalls: 1,
  });
  assert.deepEqual(runCase({ search: "", stored: "desert_wind" }), {
    name: "desert_wind", buffer: "buf-2", randomCalls: 0,
  });
  assert.deepEqual(runCase({ search: "?bgm=", stored: "0" }), {
    name: "village_01", buffer: "buf-0", randomCalls: 0,
  });
  assert.deepEqual(runCase({ search: "", stored: "" }), {
    name: "village_02", buffer: "buf-1", randomCalls: 1,
  });
  assert.deepEqual(runCase({ locationThrows: true, stored: "2" }), {
    name: "desert_wind", buffer: "buf-2", randomCalls: 0,
  });
  assert.deepEqual(runCase({ locationThrows: true, storageThrows: true }), {
    name: "village_02", buffer: "buf-1", randomCalls: 1,
  });
});

test("crossfade envelopes, source stop failures, silence and disposal match release", (t) => {
  if (!originalClass) {
    t.skip("recovered/formatted/index.js not present");
    return;
  }
  const inspect = (rewritten: boolean, mode: "normal" | "stop-error") => {
    const { bgm, events, callbacks } = makeBgm(rewritten, mode);
    bgm.start("first", true, true);
    bgm.start("second", false, true);
    for (let index = 0; index < 17; index++) bgm.advanceTransition();
    bgm.start("third", false, false);
    bgm.silence();
    bgm.advanceTransition();
    return { events, hasCurrent: !!bgm.current,
      hasRetiring: !!bgm.retiring, hasTimer: !!bgm.transitionTimer,
      transitionStep: bgm.transitionStep, scheduledCount: callbacks.size };
  };
  for (const mode of ["normal", "stop-error"] as const) {
    assert.deepEqual(inspect(true, mode), inspect(false, mode), mode);
  }
});

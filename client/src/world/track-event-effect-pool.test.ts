import assert from "node:assert/strict";
import test from "node:test";
import {
  TrackEventEffectPool,
  type EventAssetLibrary,
  type EventAudioContext,
  type EventEffectScene,
  type TrackEventEffect,
  type TrackEventEffectDependencies,
} from "./track-event-effect-pool";

function makeFixture() {
  const events: string[] = [];
  let buildCount = 0;
  const makeScene = (id: number): EventEffectScene & { id: number } => ({
    id,
    object: {
      removeFromParent() { events.push(`remove:${id}`); },
    },
    reset(time: number) { events.push(`reset:${id}:${time}`); },
    update() {},
    dispose() { events.push(`dispose:${id}`); },
  });
  const library: EventAssetLibrary = {
    exactCanonicalCandidates(path: string) {
      return path === "item/eventObject/spark.1s"
        ? [{ bytes: async () => new Uint8Array([1]) }]
        : [];
    },
  };
  const mount = {
    add(object: EventEffectScene["object"]) {
      events.push("mount:add");
      assert.ok(object);
    },
  };
  const audioContext: EventAudioContext = {
    createBufferSource() {
      return { buffer: null, onended: null, start() {}, stop() {}, disconnect() {} };
    },
  };
  const deps: TrackEventEffectDependencies = {
    parseScene: () => ({}),
    buildScene: async () => {
      buildCount += 1;
      events.push(`build:${buildCount}`);
      return makeScene(buildCount);
    },
    resolveTextureSource: () => ({ status: "unresolved" }),
    decodeSound: async () => ({}),
    connectSound: () => {},
  };
  const effect: TrackEventEffect = {
    model: "spark", soundName: "", soundType: -1, distance: 0,
  };
  const pool = new TrackEventEffectPool(library, mount, {}, {}, audioContext, deps);
  return { pool, effect, events, getBuildCount: () => buildCount };
}

test("event effect pool recycles scenes on remove without dispose or mid-race rebuild", async () => {
  const { pool, effect, events, getBuildCount } = makeFixture();
  await pool.loadEvents([{ effect }]);
  assert.equal(getBuildCount(), 1);

  const sparesBefore = pool.warmTargets();
  assert.equal(sparesBefore.length, 1);

  pool.trigger(effect, 1200);
  assert.equal(pool.activeScenes.length, 1);
  assert.equal(pool.warmTargets().length, 0);
  // Normal trigger does NOT kick off an async replenish rebuild.
  assert.equal(pool.pendingBuilds, 0);
  assert.equal(getBuildCount(), 1);

  pool.remove(effect);
  assert.equal(pool.activeScenes.length, 0);
  assert.equal(pool.warmTargets().length, 1);
  assert.deepEqual(events, [
    "build:1",
    "reset:1:1200",
    "mount:add",
    "remove:1",
    "reset:1:0",
  ]);
  assert.ok(!events.some(entry => entry.startsWith("dispose:")));

  // Re-trigger reuses the exact same recycled scene with zero extra builds.
  pool.trigger(effect, 2400);
  assert.equal(getBuildCount(), 1);
  assert.equal(pool.activeScenes.length, 1);

  // Triggering while spare is truly empty triggers fallback replenish and throws.
  assert.throws(() => pool.trigger(effect, 2500), /event effect clone pool/);
  assert.equal(pool.pendingBuilds, 1);
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(pool.pendingBuilds, 0);
  assert.equal(getBuildCount(), 2);
  assert.equal(pool.warmTargets().length, 1);

  pool.dispose();
  assert.equal(pool.warmTargets().length, 0);
});

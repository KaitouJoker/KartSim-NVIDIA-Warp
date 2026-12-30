import assert from "node:assert/strict";
import test from "node:test";

import { updateTimeAttackStage, type TimeAttackUpdateDependencies, type TimeAttackUpdateStage } from "./stage-update";

function createHarness() {
  const characterCalls: unknown[] = [];
  const linkedCalls: unknown[] = [];
  let forwardSpeed = 12.5;
  let rawSteer = -0.25;
  let stateCode = 3;
  let action8 = true;
  let linkedMotion: number | undefined = 7;
  let pendingFinish = 4;

  const noop = () => {};
  const physics = {
    state: {
      get forwardSpeed() { return forwardSpeed; },
      vx: 0, vy: 0, vz: 0, drifting: false,
    },
    body: { linearVelocity: { x: 0, y: 0, z: 0 }, position: { x: 0, y: 0, z: 0 } },
    wheels: { roadDescriptor: undefined },
    tuning: { dualBoosterEnabled: true },
    synchronizeClock: noop,
    consumeKartAnimationInput: () => undefined,
    setAnimationSlot: noop,
    driveCameraRuntime: () => ({
      stateCode,
      visualScaleMode: 1,
      motionMode: 0,
      tireTransient: 2,
      action8,
      motorcycleType: false,
      landingMotionTrigger: true,
      collisionMotionHit: false,
      collisionMotionStrength: 0,
      landingShockAudioStrength: 0,
    }),
    consumeTrackEventEffectRequests: () => [],
    displaySpeedKmh: () => 100,
    consumeShockWaveRequest: () => undefined,
    audioState: () => 0,
    dualBoosterState: () => 0,
    dualBoosterMode: () => 0,
    consumeCrashEffectRequest: () => undefined,
    timeAttackTachometerCharger: () => ({ active: false, durationMs: 0 }),
    driftVisualRuntime: () => undefined,
    consumeCollisionAudioStrength: () => 0,
    consumeSteeringCollisionAudioGain: () => 0,
  };

  const track = {
    expireEventEffects: noop,
    updateMovingRoads: noop,
    consumeExpiredEventEffects: () => [],
    updateRender: noop,
  };

  const host = {
    paused: false,
    resourceVersion: "p3553",
    frameTimeSeconds: 1 / 60,
    presentationClockMs: 0,
    shell: { started: true, halted: false },
    camera: {},
    gameOptions: { boostBlur: false, inGameFlyingPetVisible: false },
    drainDrivingInput: noop,
    clientFramerate: { sample: noop },
    nitroSeamless: { update: noop },
    touchControls: { setAutoForwardActive: noop },
    autoForward: { isActive: () => false },
    drivingInput: { snapshot: () => ({ rawSteer }) },
    lightFactor: { update: noop },
    kartView: { update: () => undefined, root: { visible: true, updateMatrixWorld: noop, matrixWorld: {} } },
    toonStageBinding: { beginFrame: noop },
    updateKartBoosterState: (_t: number, _a: unknown, s: unknown) => s,
    updateDevToolsTrackObjects: noop,
    updateHud: noop,
    audio: {},
    session: {
      selection: {},
      lifecycle: { effectiveTime: (nowMs: number) => nowMs, startAtMs: 0, phase: 2 },
      ghosts: [],
      rankColors: [],
      characterDecorations: [],
      get pendingCharacterFinishMotion() { return pendingFinish; },
      set pendingCharacterFinishMotion(value: number) { pendingFinish = value; },
      linkedCharacterPresentation: { update: () => linkedMotion, simpleShadowEnabled: () => true },
      characterRender: { update: (_t: number, _c: unknown, _w: unknown, _d: unknown, motion: unknown) => {
        characterCalls.push(motion);
      } },
      linkedCharacterRender: { update: (_t: number, _c: unknown, _w: unknown, _d: unknown, motion: unknown) => {
        linkedCalls.push(motion);
      } },
    },
    getPhysics: () => physics,
    getTrack: () => track,
  };

  const stage: TimeAttackUpdateStage = {
    host,
    milliseconds: 0,
    effectiveNowMs: 0,
    released: false,
    ghostPoseBuffer: [],
    ghostPoses: [],
    ghostRouteProgress: { update: noop, distance: () => 0 },
    updateDriving: noop,
  };

  const deps: TimeAttackUpdateDependencies = {
    nowMs: () => 0,
    relativeGhostTime: (now, start) => now - start,
    newGhostPoseBuffer: () => ({}),
    decodeGhostPose: (_s, b) => ({ position: b }),
    setVisualScaleMode: noop,
    isExhaustActive: () => false,
    particleRatio: () => 0,
    roadDescriptorName: () => undefined,
    countdownPhase: 1,
    racingPhase: 2,
    worldAxis: 0,
    depthAxis: 1,
  };

  return {
    stage, deps, host, characterCalls, linkedCalls,
    setFrame(next: { forwardSpeed: number; rawSteer: number; stateCode: number; action8: boolean; linkedMotion?: number; pendingFinish: number }) {
      forwardSpeed = next.forwardSpeed;
      rawSteer = next.rawSteer;
      stateCode = next.stateCode;
      action8 = next.action8;
      linkedMotion = next.linkedMotion;
      pendingFinish = next.pendingFinish;
    },
  };
}

test("updateTimeAttackStage reuses scratch motion objects without leaking linkedPresentationMotion", () => {
  const h = createHarness();

  updateTimeAttackStage(h.stage, { nowMs: 100 }, h.deps);
  const firstChar = h.characterCalls[0] as Record<string, unknown>;
  const firstLinked = h.linkedCalls[0] as Record<string, unknown>;
  assert.ok(firstChar);
  assert.ok(firstLinked);
  assert.equal("linkedPresentationMotion" in firstChar, false);
  assert.equal(firstChar.forwardSpeed, 12.5);
  assert.equal(firstChar.rawSteer, -0.25);
  assert.equal(firstChar.boosterState, 3);
  assert.equal(firstChar.instantAccelerationActive, true);
  assert.equal(firstChar.finishMotion, 4);
  assert.equal(firstLinked.linkedPresentationMotion, 7);
  assert.equal(firstLinked.forwardSpeed, 12.5);

  h.setFrame({ forwardSpeed: 28, rawSteer: 0.75, stateCode: 18, action8: false, linkedMotion: 14, pendingFinish: 0 });
  updateTimeAttackStage(h.stage, { nowMs: 116 }, h.deps);
  assert.equal(h.characterCalls[1], firstChar, "characterMotion scratch object reused");
  assert.equal(h.linkedCalls[1], firstLinked, "linkedCharacterMotion scratch object reused");
  assert.equal(firstChar.forwardSpeed, 28);
  assert.equal(firstChar.rawSteer, 0.75);
  assert.equal(firstChar.boosterState, 18);
  assert.equal(firstChar.instantAccelerationActive, false);
  assert.equal(firstChar.finishMotion, 0);
  assert.equal(firstLinked.forwardSpeed, 28);
  assert.equal(firstLinked.linkedPresentationMotion, 14);

  h.host.paused = true;
  updateTimeAttackStage(h.stage, { nowMs: 132 }, h.deps);
  assert.equal(h.characterCalls[2], undefined);
  assert.equal(h.linkedCalls[2], undefined);
});

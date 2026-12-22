import assert from "node:assert/strict";
import test from "node:test";
import { headBandModelForBoosterState } from "./head-band-state";

const DRIVING_MODEL = 1;
const LIGHTNING_MODEL = 2;
const BOUNCE_MODEL = 3;

test("부스터 사용 시 헤어 밴드 번개(_2)와 바운스(_3) 이펙트가 재생되지 않는다", () => {
  for (const state of [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]) {
    assert.equal(headBandModelForBoosterState(state), DRIVING_MODEL, `state ${state}`);
  }
  for (const state of [13, 14, 18]) {
    assert.equal(headBandModelForBoosterState(state), undefined, `state ${state}`);
  }
  for (let state = 0; state <= 40; state += 1) {
    const model = headBandModelForBoosterState(state);
    assert.notEqual(model, LIGHTNING_MODEL, `state ${state}`);
    assert.notEqual(model, BOUNCE_MODEL, `state ${state}`);
  }
});

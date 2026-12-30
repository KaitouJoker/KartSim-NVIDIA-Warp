import assert from "node:assert/strict";
import test from "node:test";
import { queryTrackObb, type TrackCollisionHost } from "./collision-routing";

function makeHost(movingHits: string[] | undefined, staticHits: string[]): TrackCollisionHost<unknown, string> {
  return {
    surface: {
      queryBest: () => Number.POSITIVE_INFINITY,
      buildHit: () => undefined,
      queryObb: () => staticHits,
    },
    ...(movingHits === undefined ? {} : {
      movingSurface: {
        queryBest: () => Number.POSITIVE_INFINITY,
        buildHit: () => undefined,
        queryObb: () => movingHits,
      },
    }),
  };
}

test("queryTrackObb avoids allocating when moving hits are empty and reuses scratch array otherwise", () => {
  const staticOnly = ["s1", "s2"];
  const hostNoMoving = makeHost(undefined, staticOnly);
  assert.equal(queryTrackObb(hostNoMoving, {}), staticOnly);

  const hostEmptyMoving = makeHost([], staticOnly);
  assert.equal(queryTrackObb(hostEmptyMoving, {}), staticOnly);

  const hostBoth1 = makeHost(["m1", "m2"], ["s1"]);
  const first = queryTrackObb(hostBoth1, {});
  assert.deepEqual(first, ["m1", "m2", "s1"]);

  const hostBoth2 = makeHost(["m3"], ["s2", "s3"]);
  const second = queryTrackObb(hostBoth2, {});
  assert.equal(second, first, "scratch array should be reused across calls");
  assert.deepEqual(second, ["m3", "s2", "s3"]);
});

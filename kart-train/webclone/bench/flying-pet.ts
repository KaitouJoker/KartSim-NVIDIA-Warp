// Authoritative flying-pet (category 52) loader and vehicle spec tuner.
// Matches client/src/timeattack/race-asset-builder.ts (applyFlyingPetSpec / LI) bit-for-bit.
import { readFileSync } from "node:fs";
import { LI as applyFlyingPetSpec } from "./src/generated/library.js";
import { decodeKartBuild, garageRecord } from "./kart-build";

export interface FlyingPetStats {
  dragFactor: number;
  forwardAccel: number;
  driftEscapeForce: number;
  cornerDrawFactor: number;
  normalBoosterTime: number;
  itemBoosterTime: number;
  teamBoosterTime: number;
  startForwardAccelItem: number;
  startForwardAccelSpeed: number;
}

export interface FlyingPetEntry {
  itemId: number;
  internalId: string;
  name: string;
  stats: FlyingPetStats;
  summary: string;
}

let loaded: { version: number; pets: Record<string, FlyingPetEntry>; errors: Record<string, string> } | undefined;

/** Read one flying pet's exported ability stats; itemId 0 means no flying pet and never reads the file. */
export function flyingPet(itemId: number): FlyingPetEntry {
  loaded ??= JSON.parse(readFileSync(new URL("./flying-pets.json", import.meta.url), "utf8"));
  if (loaded!.version !== 1) throw new Error("플라잉 펫 리소스 설정 버전이 올바르지 않습니다. 훈련 환경을 다시 패키징해 주세요");
  const entry = loaded!.pets[String(itemId)];
  if (!entry) throw new Error(`플라잉 펫 ${itemId}의 물리 속성 설정을 확인할 수 없습니다: ${loaded!.errors?.[String(itemId)] ?? "게임 카탈로그에 없는 플라잉 펫입니다"}`);
  if (entry.itemId !== itemId || !entry.stats) throw new Error(`플라잉 펫 ${itemId}의 속성 설정이 유효하지 않습니다`);
  return entry;
}

/** Apply garage build + flying pet stats + speed tier finalization using the game's exact `LI` helper. */
export function applyFlyingPetAndFinalize<T extends { defaultExceedType: number }>(
  rawSpec: T,
  engineGrade: number | undefined,
  kartBuildCode: string | undefined,
  speedGrade: number,
  body: Record<string, string>,
  flyingPetId: number,
  finalize: (spec: T) => T,
  kartItemId = 0,
): T {
  if (kartBuildCode && kartItemId === 0) throw new Error("연습 카트는 튜닝할 수 없습니다");
  const pet = flyingPet(flyingPetId);
  const garage = kartBuildCode ? garageRecord(decodeKartBuild(kartBuildCode), rawSpec, engineGrade) : {};
  const bodyDoc = {
    body: {
      attributes: Object.entries(body).map(([name, value]) => ({ name: String(name), value: String(value) })),
    },
  };
  return applyFlyingPetSpec(
    rawSpec,
    engineGrade ?? 0,
    garage,
    speedGrade,
    bodyDoc,
    { stats: pet.stats },
    finalize,
  ) as T;
}

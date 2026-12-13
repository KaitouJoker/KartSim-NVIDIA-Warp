import assert from "node:assert/strict";
import test from "node:test";

import {
  loadKoreaTrackBannerBytes,
  resolveKoreaTrackBanner,
  type BannerSlot,
  type BannerTheme,
} from "./korea-track-banners";

const ALL_SLOTS: BannerSlot[] = [
  "ad_board_a",
  "ad_board_b",
  "ad_board_c",
  "ad_fence_a",
  "ad_fence_b",
  "ad_fence_c",
  "ad_start",
];

const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

test("resolves theme-specific Korea banners for desert, mine, northeu, tomb, and village", () => {
  const cases: Array<[string, BannerTheme, BannerTheme, BannerSlot]> = [
    ["theme_/desert/ad_board_a.png", "desert", "desert", "ad_board_a"],
    ["track_/desert_R01/ad_fence_c.dds", "desert", "desert", "ad_fence_c"],
    ["theme_/mine/ad_start.png", "mine", "mine", "ad_start"],
    ["zeta_/cn/ppl/ingame/2023/mine/ad_fence_b.png", "mine", "mine", "ad_fence_b"],
    ["track_/northeu_R01/ad_board_b.png", "northeu", "northeu", "ad_board_b"],
    ["track_/northeu_R01/ad_fence_a.png", "northeu", "village", "ad_fence_a"],
    ["theme_/tomb/ad_start@cn.png", "tomb", "tomb", "ad_start"],
    ["theme_/tomb/ad_fence_b.dds", "tomb", "village", "ad_fence_b"],
    ["theme_/village/ad_board_c.png", "village", "village", "ad_board_c"],
  ];
  for (const [path, requestedTheme, resolvedTheme, slot] of cases) {
    const match = resolveKoreaTrackBanner(path);
    assert.ok(match, `expected banner match for ${path}`);
    assert.equal(match.requestedTheme, requestedTheme);
    assert.equal(match.resolvedTheme, resolvedTheme);
    assert.equal(match.slot, slot);
    assert.ok(match.url.endsWith(`/korea-banners/${resolvedTheme}/${slot}.png`), match.url);
  }
});

test("falls back to village Korea banners for all other themes and tracks", () => {
  for (const path of [
    "track_/tw_korea_01/ad_board_a.png",
    "theme_/ice/ad_start.dds",
    "theme_/forest/ad_fence_a.tga",
    "track_/factory_R01/ad_board_b@zz.png",
    "zeta_/cn/ppl/ingame/xyy/ad_board_c.png",
  ]) {
    const match = resolveKoreaTrackBanner(path);
    assert.ok(match, `expected fallback match for ${path}`);
    assert.equal(match.resolvedTheme, "village");
  }
});

test("ignores non-banner textures", () => {
  for (const path of [
    "theme_/village/road_01.png",
    "gui_/window/menu/btn_mainSingle_1.png",
    "track_/village_R01/ad_board_d.png",
    "track_/village_R01/start_line.dds",
  ]) {
    assert.equal(resolveKoreaTrackBanner(path), undefined);
  }
});

test("all 29 Korea banner PNG assets exist on disk with valid PNG headers", async () => {
  const themes: BannerTheme[] = ["desert", "mine", "northeu", "tomb", "village"];
  for (const theme of themes) {
    for (const slot of ALL_SLOTS) {
      const match = resolveKoreaTrackBanner(`theme_/${theme}/${slot}.png`);
      assert.ok(match);
      const bytes = await loadKoreaTrackBannerBytes(match.url);
      assert.ok(bytes.length > 1000, `${match.url} should be non-empty`);
      assert.deepEqual([...bytes.subarray(0, 8)], PNG_SIG, `${match.url} must be valid PNG`);
    }
  }
});

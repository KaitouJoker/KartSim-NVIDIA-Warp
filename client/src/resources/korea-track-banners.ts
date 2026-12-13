/**
 * Global Korea PPL banner texture overrides for all tracks.
 *
 * Replaces track advertisement banners (`ad_board_a`–`c`, `ad_fence_a`–`c`,
 * `ad_start`) across every map with the original Korean client PPL artwork,
 * selecting theme-specific sets (`desert`, `mine`, `northeu`, `tomb`,
 * `village`) when the texture path matches a known theme and falling back to
 * the complete `village` set for all other maps and missing slots.
 */

export type BannerTheme = "desert" | "mine" | "northeu" | "tomb" | "village";

export type BannerSlot =
  | "ad_board_a"
  | "ad_board_b"
  | "ad_board_c"
  | "ad_fence_a"
  | "ad_fence_b"
  | "ad_fence_c"
  | "ad_start";

export interface KoreaTrackBannerMatch {
  requestedTheme: BannerTheme;
  resolvedTheme: BannerTheme;
  slot: BannerSlot;
  url: string;
}

const BANNER_SLOT_RE =
  /(?:^|\/)(ad_(?:board_[abc]|fence_[abc]|start))(?:@[a-z0-9_]+)?\.(?:png|dds|tga|jpg)$/i;

const BANNER_THEME_RE =
  /(?:^|\/)(?:theme_?|track_\/)?(desert|mine|northeu|tomb|village)(?:[_/]|$)/i;

// Static URL expressions so Vite bundles every PNG asset automatically in dev and build.
const BANNER_URLS: Readonly<Record<BannerTheme, Partial<Readonly<Record<BannerSlot, string>>>>> = {
  desert: {
    ad_board_a: new URL("../../assets/korea-banners/desert/ad_board_a.png", import.meta.url).href,
    ad_board_b: new URL("../../assets/korea-banners/desert/ad_board_b.png", import.meta.url).href,
    ad_board_c: new URL("../../assets/korea-banners/desert/ad_board_c.png", import.meta.url).href,
    ad_fence_a: new URL("../../assets/korea-banners/desert/ad_fence_a.png", import.meta.url).href,
    ad_fence_b: new URL("../../assets/korea-banners/desert/ad_fence_b.png", import.meta.url).href,
    ad_fence_c: new URL("../../assets/korea-banners/desert/ad_fence_c.png", import.meta.url).href,
    ad_start: new URL("../../assets/korea-banners/desert/ad_start.png", import.meta.url).href,
  },
  mine: {
    ad_board_a: new URL("../../assets/korea-banners/mine/ad_board_a.png", import.meta.url).href,
    ad_board_b: new URL("../../assets/korea-banners/mine/ad_board_b.png", import.meta.url).href,
    ad_board_c: new URL("../../assets/korea-banners/mine/ad_board_c.png", import.meta.url).href,
    ad_fence_a: new URL("../../assets/korea-banners/mine/ad_fence_a.png", import.meta.url).href,
    ad_fence_b: new URL("../../assets/korea-banners/mine/ad_fence_b.png", import.meta.url).href,
    ad_fence_c: new URL("../../assets/korea-banners/mine/ad_fence_c.png", import.meta.url).href,
    ad_start: new URL("../../assets/korea-banners/mine/ad_start.png", import.meta.url).href,
  },
  northeu: {
    ad_board_a: new URL("../../assets/korea-banners/northeu/ad_board_a.png", import.meta.url).href,
    ad_board_b: new URL("../../assets/korea-banners/northeu/ad_board_b.png", import.meta.url).href,
    ad_board_c: new URL("../../assets/korea-banners/northeu/ad_board_c.png", import.meta.url).href,
    ad_start: new URL("../../assets/korea-banners/northeu/ad_start.png", import.meta.url).href,
  },
  tomb: {
    ad_board_a: new URL("../../assets/korea-banners/tomb/ad_board_a.png", import.meta.url).href,
    ad_board_b: new URL("../../assets/korea-banners/tomb/ad_board_b.png", import.meta.url).href,
    ad_board_c: new URL("../../assets/korea-banners/tomb/ad_board_c.png", import.meta.url).href,
    ad_start: new URL("../../assets/korea-banners/tomb/ad_start.png", import.meta.url).href,
  },
  village: {
    ad_board_a: new URL("../../assets/korea-banners/village/ad_board_a.png", import.meta.url).href,
    ad_board_b: new URL("../../assets/korea-banners/village/ad_board_b.png", import.meta.url).href,
    ad_board_c: new URL("../../assets/korea-banners/village/ad_board_c.png", import.meta.url).href,
    ad_fence_a: new URL("../../assets/korea-banners/village/ad_fence_a.png", import.meta.url).href,
    ad_fence_b: new URL("../../assets/korea-banners/village/ad_fence_b.png", import.meta.url).href,
    ad_fence_c: new URL("../../assets/korea-banners/village/ad_fence_c.png", import.meta.url).href,
    ad_start: new URL("../../assets/korea-banners/village/ad_start.png", import.meta.url).href,
  },
};

const bytesCache = new Map<string, Promise<Uint8Array>>();

/**
 * Matches any track banner texture path (`ad_board_a`–`c`, `ad_fence_a`–`c`,
 * `ad_start`) and returns the corresponding Korean PPL PNG asset URL.
 */
export function resolveKoreaTrackBanner(texturePath: string): KoreaTrackBannerMatch | undefined {
  const normalized = texturePath.replaceAll("\\", "/");
  const slotMatch = BANNER_SLOT_RE.exec(normalized);
  if (!slotMatch) return undefined;
  const slot = slotMatch[1]!.toLowerCase() as BannerSlot;
  const themeMatch = BANNER_THEME_RE.exec(normalized);
  const requestedTheme = (themeMatch ? themeMatch[1]!.toLowerCase() : "village") as BannerTheme;
  const themeUrl = BANNER_URLS[requestedTheme][slot];
  if (themeUrl) {
    return { requestedTheme, resolvedTheme: requestedTheme, slot, url: themeUrl };
  }
  const fallbackUrl = BANNER_URLS.village[slot];
  if (!fallbackUrl) return undefined;
  return { requestedTheme, resolvedTheme: "village", slot, url: fallbackUrl };
}

/** Loads and caches the raw PNG bytes for a resolved Korean PPL banner URL. */
export function loadKoreaTrackBannerBytes(url: string): Promise<Uint8Array> {
  const cached = bytesCache.get(url);
  if (cached) return cached;
  const pending = (async (): Promise<Uint8Array> => {
    if (url.startsWith("file:")) {
      const fsSpecifier = "node:fs/promises";
      const fsMod = (await import(/* @vite-ignore */ fsSpecifier)) as {
        readFile(path: URL): Promise<Uint8Array>;
      };
      return new Uint8Array(await fsMod.readFile(new URL(url)));
    }
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Korea banner fetch failed (${response.status}): ${url}`);
    }
    return new Uint8Array(await response.arrayBuffer());
  })();
  bytesCache.set(url, pending);
  pending.catch(() => bytesCache.delete(url));
  return pending;
}

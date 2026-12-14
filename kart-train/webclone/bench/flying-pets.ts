// Export all real-physics flying pets (category 52, kind === "flyingPet") from the game's resource mirror.
// Runs next to webclone/KartSim-src/client via esbuild-bench.mjs; no browser or WebGL needed.
import { closeSync, existsSync, openSync, readFileSync, readSync, writeFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import path from "node:path";

(globalThis as any).document ??= { createElement: () => ({ relList: { supports: () => true } }) };
const { Sw, x4 } = await import("./src/generated/library.js") as any;

const mirror = fileURLToPath(new URL("../../site/", import.meta.url));
const apiCatalogPath = fileURLToPath(new URL("../../api/api_shop_catalog.json", import.meta.url));
const shopNames = new Map<number, string>();
if (existsSync(apiCatalogPath)) {
  try {
    const shop = JSON.parse(readFileSync(apiCatalogPath, "utf8"));
    for (const item of shop?.items ?? []) {
      if (item?.kind === "flyingPet" && Number.isInteger(item.itemId) && typeof item.name === "string") {
        shopNames.set(item.itemId, item.name);
      }
    }
  } catch { /* ignore fallback catalog read errors */ }
}

const koItemNames = new Map<string, string>();
for (const rel of ["./src/i18n/catalogs/item-names.ts", "../../../../client/src/i18n/catalogs/item-names.ts"]) {
  const catalogPath = fileURLToPath(new URL(rel, import.meta.url));
  if (!existsSync(catalogPath)) continue;
  try {
    const text = readFileSync(catalogPath, "utf8");
    const marker = text.match(/export\s+const\s+itemNameTranslations\b[^=]*=\s*/);
    if (!marker || marker.index === undefined) continue;
    const start = marker.index + marker[0].length;
    const end = text.indexOf("\n};", start);
    if (end === -1) continue;
    const parsed = JSON.parse(text.slice(start, end + 2));
    for (const [source, labels] of Object.entries(parsed)) {
      if (Array.isArray(labels) && typeof labels[1] === "string" && labels[1].trim()) {
        koItemNames.set(source.trim(), labels[1].trim());
      }
    }
    if (koItemNames.size) break;
  } catch { /* ignore translation catalog read errors */ }
}

function translateName(raw: string): string {
  const key = raw.trim();
  return koItemNames.get(key) ?? raw;
}

const index = JSON.parse(inflateSync(readFileSync(path.join(mirror, "__p3553/archive-index"))).toString("utf8"),
  (_key, value) => value?.$u8 ? Uint8Array.from(Buffer.from(value.$u8, "base64")) : value);
const manifest = JSON.parse(readFileSync(path.join(mirror, "__p3553/resources"), "utf8"));
function source(name: string, size: number) {
  const read = (start: number, end: number) => {
    const bytes = new Uint8Array(end - start), fd = openSync(path.join(mirror, "p3553", name), "r");
    try {
      for (let cursor = 0; cursor < bytes.length;) {
        const count = readSync(fd, bytes, cursor, bytes.length - cursor, start + cursor);
        if (!count) throw new Error(`${name}: incomplete read`);
        cursor += count;
      }
    } finally { closeSync(fd); }
    return bytes.buffer;
  };
  return { name, size, arrayBuffer: async () => read(0, size),
    slice: (start = 0, end = size) => ({ arrayBuffer: async () => read(start, end) }) };
}

const STAT_LABELS: [string, string][] = [
  ["forwardAccel", "전진 가속"],
  ["dragFactor", "공기 저항 계수"],
  ["driftEscapeForce", "드리프트 탈출력"],
  ["cornerDrawFactor", "코너 가속"],
  ["normalBoosterTime", "개인 부스터 시간"],
  ["teamBoosterTime", "팀 부스터 시간"],
  ["itemBoosterTime", "아이템 부스터 시간"],
  ["startForwardAccelSpeed", "스피드전 스타트 부스터"],
  ["startForwardAccelItem", "아이템전 스타트 부스터"],
];

function formatNum(value: number): string {
  const rounded = Math.round(value * 10000) / 10000;
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

function summarizeStats(stats: Record<string, number>): string {
  const parts: string[] = [];
  for (const [key, label] of STAT_LABELS) {
    const value = Number(stats[key] ?? 0);
    if (Number.isFinite(value) && Math.abs(value) > 1e-7) {
      parts.push(`${label} ${formatNum(value)}`);
    }
  }
  return parts.length ? parts.join(" · ") : "추가 스피드전 능력치 없음";
}

const library = await Sw.load(manifest.files.map((file: any) => source(file.name, file.size)), undefined, index);
if (library.errors.length) throw new Error(library.errors.join("\n"));

const definitions = (await library.itemTableGarageDefinitions())
  .filter((item: any) => item?.kind === "flyingPet" && Number.isInteger(item.itemId) && item.itemId > 0)
  .sort((a: any, b: any) => a.itemId - b.itemId);

const pets: Record<string, any> = {};
const errors: Record<string, string> = {};
for (const item of definitions) {
  const id = String(item.itemId);
  try {
    const ability = await x4.load(library, item.internalId);
    const stats = ability?.stats ?? {};
    const rawName = String(shopNames.get(item.itemId) || item.name || item.title || `플라잉 펫 #${item.itemId}`);
    const name = translateName(rawName);
    pets[id] = {
      itemId: item.itemId,
      internalId: String(item.internalId),
      name,
      stats,
      summary: summarizeStats(stats),
    };
  } catch (error) {
    errors[id] = error instanceof Error ? error.message : String(error);
  }
}

const output = process.argv[2] ?? "flying-pets.json";
writeFileSync(output, JSON.stringify({ version: 1, revision: manifest.revision, pets, errors }));
console.log(`RESULT flying pets: ${Object.keys(pets).length} loaded; ${Object.keys(errors).length} unavailable`);
if (!Object.keys(pets).length) process.exitCode = 1;

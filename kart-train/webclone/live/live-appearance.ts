/** Session equipment follows the panel in Ready and every driving mode; the account defaults stay intact. */
const fields = [["character", 1], ["paint", 2], ["dye", 70]] as const;
type Field = typeof fields[number][0];
interface Applied { base: Partial<Record<Field, number>>; values: Partial<Record<Field, number>> }
const applied = new WeakMap<object, Applied>();

export async function applyGlobalAppearance(host: any, selection: any): Promise<{ selection: any; profile: any }> {
  const response = await fetch("/ai/appearance", { cache: "no-store", signal: AbortSignal.timeout(5000) });
  if (!response.ok) throw new Error("전역 외형 설정을 불러올 수 없습니다. 오프라인 주행 서비스가 업데이트되고 재시작되었는지 확인해 주세요.");
  const { settings } = await response.json().catch(() => {
    throw new Error("오프라인 주행 서비스가 아직 업데이트되지 않았습니다. 오프라인 주행 창을 닫고 다시 열어 주세요.");
  });
  if (!settings || !["character", "paint", "dye"].every(key =>
    settings[key] === null || (Number.isInteger(settings[key]) && settings[key] > 0)))
    throw new Error("전역 외형 설정이 올바르지 않습니다. 제어판에서 다시 저장해 주세요.");
  const previous = host.getProfile(), previousApplied = applied.get(host);
  if (fields.every(([key]) => settings[key] === null) && !previousApplied)
    return { selection, profile: previous };
  const catalog = await host.getLibrary().timeAttackGarageCatalog();
  const character = settings.character === null ? undefined :
    catalog.characters.find((row: any) => row.itemId === settings.character);
  if (settings.character !== null && !character) throw new Error("현재 게임 리소스에 선택한 캐릭터가 없습니다. 패널에서 다시 선택해 주세요.");
  for (const [key, category] of [["paint", 2], ["dye", 70]] as const)
    if (settings[key] !== null && !catalog.equipment.some((row: any) => row.category === category && row.itemId === settings[key]))
      throw new Error("현재 게임 리소스에 선택한 페인트 또는 색상이 없습니다. 패널에서 다시 선택해 주세요.");
  const itemIds = { ...previous.equipment.itemIds };
  const nextApplied: Applied = { base: {}, values: {} };
  for (const [key, category] of fields) {
    const current = itemIds[category];
    const base = previousApplied && Object.hasOwn(previousApplied.values, key) && current === previousApplied.values[key]
      ? previousApplied.base[key] : current;
    itemIds[category] = settings[key] ?? base;
    if (settings[key] !== null) {
      nextApplied.base[key] = base;
      nextApplied.values[key] = settings[key];
    }
  }
  const targetCharacter = character ?? (itemIds[1] !== selection.characterItemId
    ? catalog.characters.find((row: any) => row.itemId === itemIds[1]) : undefined);
  if (itemIds[1] !== selection.characterItemId && !targetCharacter)
    throw new Error("기존 캐릭터 리소스를 사용할 수 없습니다. 먼저 게임 차고에서 캐릭터를 선택해 주세요.");
  const next = targetCharacter ? { ...selection, characterPath: targetCharacter.path, characterItemId: targetCharacter.itemId } : selection;
  const profile = { ...previous, equipment: { ...previous.equipment, itemIds } };
  host.setProfile(profile);
  host.setSelection(next);
  if (Object.keys(nextApplied.values).length) applied.set(host, nextApplied);
  else applied.delete(host);
  return { selection: next, profile };
}

/** Run inside Ready's opening lock, before its avatar/paint assets are loaded. */
export async function prepareReadyAppearance(host: any, selection: any): Promise<{ selection: any; profile: any }> {
  try {
    return await applyGlobalAppearance(host, selection);
  } catch (error) {
    // A failed preferences read must not prevent login or opening the garage to repair a choice.
    host.hud.showDebugText(`외형 설정이 아직 적용되지 않았습니다: ${error instanceof Error ? error.message : String(error)}`, "error");
    return { selection, profile: host.getProfile() };
  }
}

export async function startWithAppearance(host: any, selection: any): Promise<void> {
  const previousSelection = host.getSelection(), previousProfile = host.getProfile(), previousApplied = applied.get(host);
  const prepared = await applyGlobalAppearance(host, selection);
  try {
    await host.startRace(prepared.selection);
  } finally {
    if (!host.shell.started) {
      host.setProfile(previousProfile); host.setSelection(previousSelection);
      if (previousApplied) applied.set(host, previousApplied); else applied.delete(host);
    }
  }
}

// Validate the native game's discovery results, retaining exact reverse/alias paths.
export const validTrackId = id => typeof id === 'string' && /^[a-z0-9][a-z0-9_-]{0,95}$/i.test(id);

export function createViewerCatalog(choices, hasAsset) {
  const grouped = new Map(), issues = [];
  for (const choice of choices) {
    if (!validTrackId(choice.id) || typeof choice.path !== 'string' ||
        choice.path.split(/[\\/]/).includes('..') || !hasAsset(choice.path)) {
      issues.push({ code: 'CATALOG_ASSET_INVALID', severity: 'skip',
        message: `유효한 모델 리소스가 없는 항목을 건너뛰었습니다: ${choice.id ?? '알 수 없는 ID'}` });
      continue;
    }
    const key = choice.id.toLowerCase();
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(choice);
  }
  const tracks = [];
  for (const group of grouped.values()) {
    const paths = new Set(group.map(c => c.path.toLowerCase()));
    if (paths.size > 1) {
      issues.push({ code: 'CATALOG_ID_CONFLICT', severity: 'skip',
        message: `동일한 맵 ID가 여러 모델을 가리켜 자동 선택을 건너뛰었습니다: ${group[0].id} (${group.map(c => c.path).join(' / ')})` });
      continue;
    }
    const c = group[0];
    tracks.push({ id: c.id, path: c.path, title: c.title || c.id,
      reverse: !!c.reverse, gameType: c.gameType, theme: c.theme });
  }
  tracks.sort((a, b) => a.id.localeCompare(b.id, 'en', { numeric: true }));
  return { tracks, issues };
}

export function resolveViewerTrack(catalog, id) {
  const choice = catalog.tracks.find(t => t.id.toLowerCase() === String(id).toLowerCase());
  if (!choice) throw new Error(`CATALOG_TRACK_NOT_FOUND: 리소스 목록에서 선택 가능한 맵 ${id}을(를) 찾을 수 없습니다. 우측 상단에서 다른 트랙을 선택하세요.`);
  return choice;
}

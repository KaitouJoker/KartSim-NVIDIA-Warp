/** Resolve a replay track id, including a virtual-wall suffix, to its native model. */
export function replayTrackBase(trackId) {
  return String(trackId ?? '').split('-vw-')[0];
}

export function conventionalTrackAsset(trackId) {
  const id = replayTrackBase(trackId);
  const reverse = /_rvs$/i.test(id);
  const folder = reverse ? id.slice(0, -4) : id;
  return {
    trackId: id,
    reverse,
    path: `track_/${folder}/${reverse ? 'track_rvs.1s' : 'track.1s'}`,
  };
}

function normAssetPath(value) {
  return String(value ?? '').replaceAll('\\', '/').toLowerCase();
}

export async function resolveTrackAsset(library, trackId) {
  const fallback = conventionalTrackAsset(trackId);
  const targetId = fallback.trackId.toLowerCase();
  const targetPath = normAssetPath(fallback.path);
  let catalog = [];
  try {
    catalog = await library?.timeAttackTrackCatalog?.() ?? [];
  } catch {
    // Replay data must remain viewable even when the optional picker catalog cannot be read.
  }
  let match = catalog.find(row => String(row?.id ?? '').toLowerCase() === targetId);
  if (!match) {
    match = catalog.find(row => normAssetPath(row?.path) === targetPath);
  }
  const strippedTw = /^tw_/i.test(fallback.trackId)
    ? fallback.trackId.replace(/^tw_(?:facelift_)?/i, '')
    : '';
  if (!match && strippedTw) {
    match = catalog.find(row => String(row?.id ?? '').toLowerCase() === strippedTw.toLowerCase());
  }
  if (match?.path) {
    return {
      trackId: String(match.id || fallback.trackId),
      reverse: Boolean(match.reverse) || fallback.reverse,
      path: match.path,
    };
  }
  if (strippedTw && typeof library?.trackMetadata === 'function') {
    try {
      const directMeta = await library.trackMetadata(fallback.trackId);
      if (!directMeta) {
        const strippedMeta = await library.trackMetadata(strippedTw);
        if (strippedMeta) {
          return {
            trackId: strippedTw,
            reverse: fallback.reverse,
            path: fallback.path,
          };
        }
      }
    } catch {
      // Keep fallback if metadata lookup fails.
    }
  }
  return fallback;
}

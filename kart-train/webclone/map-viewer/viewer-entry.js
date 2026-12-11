// Small page shell. Shared discovery starts at idle; scene code starts on selection.
import { mountTrackPicker, mapResources, createMapViewer } from './map-viewer.mjs';

const $ = id => document.getElementById(id);
const requestedTrack = new URLSearchParams(location.search).get('track') || '';
// An explicit trial link can opt in; ordinary entry retains the original mode.
$('walls').checked = new URLSearchParams(location.search).get('walls') === '1';
$('walls').addEventListener('change', () => {
  const url = new URL(location.href);
  if ($('walls').checked) url.searchParams.set('walls', '1'); else url.searchParams.delete('walls');
  history.replaceState(null, '', url);
});
let sharedPromise, shared, picker, controller, request = 0, viewerStarted = false;
let phase = 'waiting', resourceState = 'idle', selectedTrack = null, startupError = null;
window.__sectionViewerStartup = () => ({ phase, resources: resourceState, track: selectedTrack,
  catalogReady: !!shared, catalogCount: shared?.catalog.tracks.length ?? 0, viewerStarted, error: startupError });

function prepareShared() {
  if (sharedPromise) return sharedPromise;
  resourceState = 'loading'; startupError = null;
  $('load-detail').textContent = '공용 리소스와 맵 목록을 준비 중입니다. 아직 맵은 불러오지 않았습니다…';
  $('diagnostics-summary').textContent = '공용 리소스 · 맵 목록 준비 중…';
  sharedPromise = mapResources.prepare({ onProgress: event => {
    if (!event.background && !viewerStarted)
      $('load-detail').textContent = `공용 리소스 준비 중: ${event.file} · ${(event.loadedBytes / 1048576).toFixed(1)} MB`;
  } }).then(result => {
    shared = result; resourceState = 'ready';
    picker = mountTrackPicker({ document, tracks: shared.catalog.tracks, currentTrack: requestedTrack,
      bindOpener: false, onConfirm: selectTrack });
    $('diagnostics-summary').textContent = `맵 목록 · 선택 가능 ID ${shared.catalog.tracks.length}개 · 맵 미로드`;
    if (!viewerStarted) {
      phase = 'waiting';
      $('load-title').textContent = '확인할 트랙을 선택하세요';
      $('load-detail').textContent = '맵 목록이 준비되었습니다. 트랙을 선택하면 3D 씬, 경로 구간 및 토폴로지를 불러옵니다.';
      $('choose-map').textContent = '트랙 선택';
    }
    return shared;
  }).catch(error => {
    sharedPromise = null; resourceState = 'error'; startupError = error.message;
    if (!viewerStarted) {
      $('load-title').textContent = '맵 목록 준비 실패';
      $('load-detail').textContent = `${error.message} · '트랙 선택'을 눌러 다시 시도할 수 있습니다.`;
      $('diagnostics-summary').textContent = '공용 리소스 준비 실패 · 재시도 가능';
      $('choose-map').textContent = '다시 시도 및 트랙 선택';
    }
    throw error;
  });
  return sharedPromise;
}

async function openPicker() {
  try { await prepareShared(); picker.open(); }
  catch { /* The page already displays the preparation error and retry action. */ }
}

async function selectTrack(id) {
  if (controller?.state().phase === 'ready' && controller.state().track === id) return;
  const own = ++request;
  viewerStarted = true; selectedTrack = id; phase = 'loading'; startupError = null;
  delete window.__sectionViewer;
  delete window.__sectionViewerError;
  picker.setCurrent(id);
  const url = new URL(location.href);
  url.searchParams.set('track', id);
  history.replaceState(null, '', url);
  $('loading').classList.remove('waiting', 'error');
  $('choose-map').hidden = true;
  $('load-title').textContent = `${id} 준비 중`;
  $('load-detail').textContent = '3D 뷰어 코드와 선택한 맵을 불러오는 중…';
  try {
    if (!controller) {
      controller = createMapViewer();
      window.__sectionViewerReport = () => controller.report();
      controller.on('loadstart', event => {
        $('loading').hidden = false;
        $('loading').classList.remove('waiting', 'error');
        $('choose-map').hidden = true;
        $('load-title').textContent = `${event.track} 준비 중`;
      });
    }
    await controller.load(id);
    if (own !== request) return;
    phase = 'ready';
    document.title = `${id} · 3D 구간 뷰어`;
    window.__sectionViewer = Object.freeze({
      state: () => controller.state(), snapshot: options => controller.snapshot(options),
      report: () => controller.report(), collisionSource: index => controller.collisionSource(index),
      catalog: () => structuredClone(shared.catalog),
    });
  } catch (error) {
    if (own !== request || error.name === 'AbortError') return;
    phase = 'error'; startupError = error.message;
    window.__sectionViewerError = error.message;
    $('loading').hidden = false;
    $('loading').classList.add('error');
    $('load-title').textContent = '3D 트랙 불러오기 실패';
    $('load-detail').textContent = error.message;
    $('choose-map').hidden = false;
    $('choose-map').textContent = '다른 트랙 선택';
    const report = controller?.report();
    $('diagnostics-summary').textContent = '로딩 진단 · 불러오기 오류';
    $('diagnostics-list').replaceChildren(...(report?.issues ?? []).map(issue => {
      const item = document.createElement('li'); item.textContent = `[${issue.code}] ${issue.message}`; return item;
    }));
  }
}

window.addEventListener('pagehide', event => {
  if (event.persisted) return; // A back/forward-cache entry resumes this same host.
  ++request; picker?.dispose(); controller?.dispose();
});

$('mapPickerOpen').disabled = false;
$('mapPickerOpen').addEventListener('click', openPicker);
$('choose-map').addEventListener('click', openPicker);
if (requestedTrack) {
  // A URL naming a track is an explicit selection; bare / never uses the API default.
  phase = 'preparing';
  $('loading').classList.remove('waiting');
  $('load-title').textContent = `${requestedTrack} 준비 중`;
  prepareShared().then(() => selectTrack(requestedTrack)).catch(() => {
    phase = 'error'; $('loading').classList.add('waiting');
  });
} else if ('requestIdleCallback' in window) {
  window.requestIdleCallback(() => { prepareShared().catch(() => {}); }, { timeout: 2000 });
} else {
  // Fallback for browsers without requestIdleCallback, after the shell can paint.
  setTimeout(() => { prepareShared().catch(() => {}); }, 250);
}

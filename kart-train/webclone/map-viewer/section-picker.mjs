// Adapted from the read-only rl/panel.html map picker: themed cards, draft
// selection, filters and one viewport per page. No training actions or state.
const TRACK_NAME_ALIASES = {
  xyy_i01: '시양양 푸른 초원', xyy_r01: '시양양 늑대 성', xyy_r02: '시양양 양 마을',
  transformer_i01: '트랜스포머 오토봇 기지', transformer_r01: '트랜스포머 갈바트론의 역습',
  transformer_r02: '트랜스포머 사이버트론의 비밀',
};
const TRACK_THEME_LABELS = {
  forest: '포레스트', desert: '사막', village: '빌리지', ice: '아이스', tomb: '공동묘지', mine: '광산', northeu: '노르테유',
  factory: '팩토리', pirate: '해적', fairy: '동화', moonhill: '문힐시티', gold: '황금문명', china: '차이나',
  castle: '캐슬', nymph: '요정', mechanic: '메카닉', wkc: 'WKC', brodi: '브로디', park: '테마파크',
  beach: '비치', steam: '1920', jurassic: '쥐라기', world: '월드', nemo: '네모', sword: '도검',
  god: '신화', abyss: '어비스', camelot: '카멜롯', olympos: '올림포스', mabi: '마비노기', maple: '메이플스토리',
  fengshen: '봉신연의', transformer: '트랜스포머', xyy: '시양양', korea: '코리아',
};
const baseId = track => track.id.toLowerCase().replace(/_rvs$/, '');
const isReverse = track => track.reverse || /_rvs$/i.test(track.id);
function trackName(track) {
  const title = track.title?.trim();
  return (!title || title.toLowerCase() === track.id.toLowerCase())
    ? TRACK_NAME_ALIASES[baseId(track)] || track.id : title;
}
export function trackDisplayName(track) {
  const name = trackName(track);
  return isReverse(track) ? `[R]${name.replace(/^\[(?:\u53cd|R)\]\s*|[\s·]*\u53cd\u5411\s*$/g, '').trim()}` : name;
}
export function trackCategory(track) {
  const key = baseId(track);
  const theme = /^tw_(?:facelift_)?([a-z]+)_/.exec(key)?.[1] || key.split('_')[0];
  return TRACK_THEME_LABELS[theme] || TRACK_THEME_LABELS[track.theme?.toLowerCase()] ||
    trackName(track).split(/[\s·]+/)[0] || '기타';
}
export function filterPickerTracks(tracks, { category = '전체 트랙', query = '', item = true, speed = true } = {}) {
  const text = query.trim().toLowerCase();
  return tracks.filter(track => (category === '전체 트랙' || trackCategory(track) === category) &&
    (track.gameType !== 'item' || item) && (track.gameType !== 'speed' || speed) &&
    (!text || `${trackName(track)} ${trackDisplayName(track)} ${track.id}`.toLowerCase().includes(text)));
}
export function pickerPageMetrics({ width, height, count, page = 0 }) {
  const mobile = width <= 700, pad = mobile ? 8 : 12, gap = mobile ? 6 : 9;
  const columns = mobile ? 2 : 4, chrome = 43, minImage = 112;
  const pageHeight = Math.max(1, height);
  const rows = Math.max(1, Math.floor((pageHeight - pad * 2 + gap) / (minImage + chrome + gap)));
  // Short windows may need smaller images so every card on the page stays reachable.
  const imageHeight = Math.max(24, Math.min(168,
    Math.floor((pageHeight - pad * 2 - (rows - 1) * gap) / rows) - chrome));
  const perPage = rows * columns, pages = Math.max(1, Math.ceil(count / perPage));
  return { page: Math.max(0, Math.min(pages - 1, page)), pages, perPage, pageHeight, imageHeight };
}

export function mountTrackPicker({ document = globalThis.document, root = document, tracks, currentTrack = '', onConfirm, bindOpener = true }) {
  document = root.ownerDocument ?? root;
  const $ = id => root.querySelector(`#${id}`);
  const cleanups = [];
  let disposed = false;
  const listen = (target, type, listener, options) => {
    target.addEventListener(type, listener, options);
    cleanups.push(() => target.removeEventListener(type, listener, options));
  };
  const dialog = $('mapPickerDialog'), list = $('mapPickerList'), opener = $('mapPickerOpen');
  const all = [...tracks].sort((a, b) => Number(isReverse(a)) - Number(isReverse(b)));
  const categories = ['전체 트랙', ...new Set(all.map(trackCategory))];
  let category = '전체 트랙', draft = currentTrack, page = 0, metrics;
  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  for (const name of categories) {
    const label = name === '전체 트랙' ? '전체 트랙' : name;
    const button = element('button', '', undefined);
    button.type = 'button'; button.dataset.mapCategory = name;
    button.append(element('i', '', name === '전체 트랙' ? '전' : label.slice(0, 1)), label);
    button.addEventListener('click', () => { category = name; page = 0; render(); });
    $('mapPickerCategories').append(button);
  }
  let current;
  function setCurrent(id = '') {
    if (disposed) return;
    currentTrack = id;
    current = tracks.find(t => t.id.toLowerCase() === id.toLowerCase());
    $('mapCurrentName').textContent = current ? trackDisplayName(current) : id || '트랙 선택';
    $('mapCurrentMeta').textContent = id ? `${current?.id || id} · 트랙 선택 ▾` : '맵 미로드 · 클릭해 선택 ▾';
    opener.dataset.track = current?.id || id;
    opener.title = `목록 ID ${tracks.length}개 발견 (선택 시 로드되며 전체 검증을 의미하지는 않습니다).`;
    $('mapCurrentImage').hidden = !current;
    if (current) $('mapCurrentImage').src = `img/${encodeURIComponent(current.id)}`;
  }
  setCurrent(currentTrack);
  opener.disabled = !tracks.length;

  function render() {
    if (!dialog.open) return;
    const focusedTrack = list.contains(document.activeElement) ? document.activeElement.dataset.pickerTrack : null;
    const rows = filterPickerTracks(all, { category, query: $('mapPickerSearch').value,
      item: $('mapPickerItem').checked, speed: $('mapPickerSpeed').checked });
    metrics = pickerPageMetrics({ width: document.defaultView.innerWidth, height: list.clientHeight,
      count: rows.length, page });
    page = metrics.page;
    for (const button of $('mapPickerCategories').children)
      button.setAttribute('aria-pressed', String(button.dataset.mapCategory === category));
    $('mapPickerPage').textContent = `${page + 1} / ${metrics.pages} 페이지 · ${rows.length}개`;
    $('mapPickerConfirm').disabled = !tracks.some(t => t.id === draft);
    list.style.setProperty('--map-image-height', `${metrics.imageHeight}px`);
    const pages = element('div', 'pickerPages'), grid = element('div', 'pickerPageGrid');
    pages.style.height = `${metrics.pages * metrics.pageHeight}px`;
    grid.style.top = `${page * metrics.pageHeight}px`;
    for (const track of rows.slice(page * metrics.perPage, (page + 1) * metrics.perPage)) {
      const button = element('button', 'mapTile');
      button.type = 'button'; button.dataset.pickerTrack = track.id;
      button.setAttribute('aria-pressed', String(track.id === draft));
      button.title = `${trackDisplayName(track)}\n${track.id}\n${track.path}`;
      const art = element('span', 'mapTileImage'), image = element('img');
      image.src = `img/${encodeURIComponent(track.id)}`;
      image.alt = ''; image.loading = 'lazy'; image.draggable = false;
      image.addEventListener('error', () => { image.hidden = true; });
      art.append(image, element('span', 'mapTileKind',
        track.gameType === 'item' ? '아이템' : track.gameType === 'speed' ? '스피드' : '트랙'));
      if (isReverse(track)) {
        const reverse = element('i', 'reverseMark'); reverse.setAttribute('aria-label', '리버스 맵'); art.append(reverse);
      }
      if (track.id === draft) {
        const check = element('span', 'mapTileSelected', '✓'); check.setAttribute('aria-hidden', 'true'); art.append(check);
      }
      const caption = element('span', 'mapTileCaption');
      caption.append(element('span', 'mapTileCode', track.id), element('span', 'mapTileName', trackDisplayName(track)));
      button.append(art, caption);
      button.addEventListener('click', () => { draft = track.id; render(); });
      grid.append(button);
    }
    if (!rows.length) grid.append(element('p', 'pickerEmpty', '조건에 맞는 트랙이 없습니다. 다른 카테고리나 검색어를 입력해 보세요.'));
    pages.append(grid); list.replaceChildren(pages);
    const top = page * metrics.pageHeight;
    if (Math.abs(list.scrollTop - top) > .5) list.scrollTop = top;
    if (focusedTrack) {
      const target = [...grid.children].find(n => n.dataset.pickerTrack === focusedTrack);
      (target || list).focus({ preventScroll: true });
    }
  }
  function close() { dialog.close(); opener.focus({ preventScroll: true }); }
  function setPage(value) {
    if (!metrics) return;
    const next = Math.max(0, Math.min(metrics.pages - 1, value));
    if (next !== page) { page = next; render(); }
  }
  function open() {
    if (disposed || dialog.open) return;
    category = '전체 트랙'; draft = current?.id || currentTrack; page = 0;
    $('mapPickerSearch').value = '';
    $('mapPickerItem').checked = $('mapPickerSpeed').checked = true;
    dialog.showModal(); render(); $('mapPickerSearch').focus({ preventScroll: true });
  }
  if (bindOpener) listen(opener, 'click', open);
  for (const id of ['mapPickerClose', 'mapPickerCancel']) listen($(id), 'click', close);
  listen(dialog, 'cancel', event => { event.preventDefault(); close(); });
  listen($('mapPickerConfirm'), 'click', () => {
    const choice = tracks.find(t => t.id === draft);
    if (!choice) return;
    close();
    onConfirm(choice.id);
  });
  listen($('mapPickerSearch'), 'input', () => { page = 0; render(); });
  for (const id of ['mapPickerItem', 'mapPickerSpeed'])
    listen($(id), 'change', () => { page = 0; render(); });
  listen(list, 'wheel', event => {
    if (event.ctrlKey || !event.deltaY) return;
    event.preventDefault(); setPage(page + Math.sign(event.deltaY));
  }, { passive: false });
  listen(list, 'keydown', event => {
    if (!['PageDown', 'PageUp', 'Home', 'End'].includes(event.key) || !metrics) return;
    event.preventDefault();
    setPage(event.key === 'Home' ? 0 : event.key === 'End' ? metrics.pages - 1 :
      page + (event.key === 'PageDown' ? 1 : -1));
  });
  listen(list, 'scroll', () => {
    if (dialog.open && metrics) setPage(Math.round(list.scrollTop / metrics.pageHeight));
  });
  const observer = new document.defaultView.ResizeObserver(() => { if (dialog.open) render(); });
  observer.observe(list);
  return { open, setCurrent, dispose() {
    if (disposed) return;
    disposed = true;
    if (dialog.open) dialog.close();
    for (const cleanup of cleanups.splice(0)) cleanup();
    observer.disconnect();
    list.replaceChildren(); $('mapPickerCategories').replaceChildren(); opener.disabled = true;
  } };
}

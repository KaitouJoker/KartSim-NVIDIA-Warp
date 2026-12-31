// Task selection: picker paging, map/kart dialogs and the new-task dialog.
const flyingPetsCatalog = () => S.staticCatalog?.flyingPets || [];
const rememberedTaskFrequency = () => {
  const saved = localStorage.getItem("panel.taskFreq");
  return saved ? taskFrequency(saved).value : TASK_DEFAULTS.freq;
};
const TASK_CRITIC_LOSSES = [
  { value: "mse", label: "MSE (스칼라 회귀)", shortLabel: "MSE (스칼라 회귀)" },
  { value: "hl_gauss", label: "HL-Gauss (분포형)", shortLabel: "HL-Gauss (분포형)" },
  { value: "hl_gauss_popart", label: "적응형 HL-Gauss (PopArt)", shortLabel: "적응형 HL-Gauss (PopArt)" },
];
const normalizeTaskCriticLoss = value => {
  const s = String(value || "").trim();
  return TASK_CRITIC_LOSSES.some(row => row.value === s) ? s : "mse";
};
const rememberedTaskCriticLoss = () => normalizeTaskCriticLoss(localStorage.getItem("panel.taskCriticLoss"));
const TASK_MIN_REPRESS_OPTIONS = [
  { value: "auto", label: "백본 기본값 (Pro 160ms)", shortLabel: "백본 기본값" },
  { value: "0", label: "제한 없음 (0ms · MLP 동일)", shortLabel: "제한 없음 (0ms)" },
  { value: "5", label: "80ms (5틱)", shortLabel: "80ms (5틱)" },
  { value: "10", label: "160ms (10틱 · 인간 지법)", shortLabel: "160ms (10틱)" },
];
const normalizeTaskMinRepress = value => {
  const s = String(value ?? "").trim();
  return TASK_MIN_REPRESS_OPTIONS.some(row => row.value === s) ? s : "auto";
};
const rememberedTaskMinRepress = () => normalizeTaskMinRepress(localStorage.getItem("panel.taskMinRepress"));
const rememberedTaskPet = () => {
  const parsed = Number.parseInt(String(localStorage.getItem("panel.taskPet") || "0"), 10);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : 0;
};
function restoredTaskDraft(track = S.track, kart = S.kart) {
  const draft = {
    ...defaultTaskDraft(track, kart),
    freq: rememberedTaskFrequency(),
    criticLoss: rememberedTaskCriticLoss(),
    minRepress: rememberedTaskMinRepress(),
  };
  const pet = rememberedTaskPet();
  if (pet > 0) draft.pet = pet;
  return draft;
}
if (!S.taskDraft) S.taskDraft = restoredTaskDraft(S.track, S.kart);
const taskPetNow = () => {
  const value = Number((S.taskDraft || {}).pet || 0);
  return Number.isInteger(value) && value > 0 ? value : 0;
};
const petShortName = id => {
  const n = Number(id || 0);
  if (!n) return "";
  const row = flyingPetsCatalog().find(item => item.id === n);
  return row ? row.name : `플라잉 펫 #${n}`;
};
const petSummaryText = id => {
  const n = Number(id || 0);
  if (!n) return "플라잉 펫 없음 (기본)";
  const row = flyingPetsCatalog().find(item => item.id === n);
  if (!row) return `플라잉 펫 #${n}`;
  return row.summary ? `${row.name} (${row.summary})` : row.name;
};
const taskCriticLossNow = () => normalizeTaskCriticLoss((S.taskDraft || {}).criticLoss || rememberedTaskCriticLoss());
const taskCriticLossLabel = () => {
  const loss = taskCriticLossNow();
  if (loss === "hl_gauss_popart" && typeof popartSigmaNow === "function") return `적응형 HL-Gauss (±${popartSigmaNow()}σ)`;
  return (TASK_CRITIC_LOSSES.find(item => item.value === loss) || TASK_CRITIC_LOSSES[0]).shortLabel;
};
const taskMinRepressNow = () => normalizeTaskMinRepress((S.taskDraft || {}).minRepress ?? rememberedTaskMinRepress());
const taskMinRepressTicks = () => {
  const v = taskMinRepressNow();
  return v === "auto" ? null : Number.parseInt(v, 10);
};
const taskMinRepressLabel = () => (TASK_MIN_REPRESS_OPTIONS.find(item => item.value === taskMinRepressNow()) || TASK_MIN_REPRESS_OPTIONS[0]).shortLabel;
const taskFrequencyNow = () => taskFrequency((S.taskDraft || TASK_DEFAULTS).freq).value;
const taskRepeatNow = () => taskRepeat(taskFrequencyNow());
const taskRaceNow = () => {
  const draft = S.taskDraft || TASK_DEFAULTS;
  const race = { mode: draft.mode || TASK_DEFAULTS.mode,
    speedVersion: SPEED_TIERS[draft.speedVersion] ? draft.speedVersion : TASK_DEFAULTS.speedVersion,
    speedTier: draft.speedTier || TASK_DEFAULTS.speedTier };
  // The selected kart's garage build and flying pet ride along only when non-default, preserving legacy default queries.
  const build = taskBuildNow();
  const pet = taskPetNow();
  if (build) race.build = build;
  if (pet > 0) race.pet = pet;
  return race;
};
function setTaskPet(value) {
  const parsed = Number.parseInt(String(value || "0"), 10);
  const pet = Number.isInteger(parsed) && parsed > 0 ? parsed : 0;
  localStorage.setItem("panel.taskPet", String(pet));
  S.taskDraft = { ...defaultTaskDraft(S.track, S.kart), ...(S.taskDraft || {}), track: S.track, kart: S.kart, pet };
  if (!pet) delete S.taskDraft.pet;
  renderTaskPickers();
  syncTaskPrimary();
  if (typeof renderStorageHint === "function") renderStorageHint();
}
function setTaskCriticLoss(value) {
  const criticLoss = normalizeTaskCriticLoss(value);
  localStorage.setItem("panel.taskCriticLoss", criticLoss);
  S.taskDraft = { ...defaultTaskDraft(S.track, S.kart), ...(S.taskDraft || {}), track: S.track, kart: S.kart, criticLoss };
  renderTaskPickers();
  syncTaskPrimary();
  if (typeof renderCustom === "function" && S.d && $("#custom")) renderCustom();
  if (typeof updateHlGaussRatioHint === "function") updateHlGaussRatioHint();
}
function setTaskMinRepress(value) {
  const minRepress = normalizeTaskMinRepress(value);
  localStorage.setItem("panel.taskMinRepress", minRepress);
  S.taskDraft = { ...defaultTaskDraft(S.track, S.kart), ...(S.taskDraft || {}), track: S.track, kart: S.kart, minRepress };
  renderTaskPickers();
  syncTaskPrimary();
}
function setTaskFrequency(value) {
  const freq = taskFrequency(value).value;
  localStorage.setItem("panel.taskFreq", freq);
  S.taskDraft = { ...defaultTaskDraft(S.track, S.kart), ...(S.taskDraft || {}), track: S.track, kart: S.kart, freq };
  renderTaskPickers();
  syncTaskPrimary();
}
function setTaskRace(mode, speed) {
  const [version, tier] = String(speed || "").split(":");
  const nextVersion = SPEED_TIERS[version] ? version : TASK_DEFAULTS.speedVersion;
  const tiers = speedTierValues(nextVersion);
  S.taskDraft = { ...defaultTaskDraft(S.track, S.kart), ...(S.taskDraft || {}), track: S.track, kart: S.kart,
    mode: mode === "组队" ? "组队" : TASK_DEFAULTS.mode,
    speedVersion: nextVersion,
    speedTier: tiers.includes(tier) ? tier : tiers[0] };
  renderTaskPickers();
  syncTaskPrimary();
}
function renderTaskPickers() {
  if (!S.o) return;
  const track = S.o.maps.find(row => row.track === S.track), kart = S.o.karts.find(row => row.id === S.kart);
  $("#taskMapName").textContent = track ? trackDisplayName(track) : S.track;
  $("#taskMapTrack").textContent = track
    ? `${S.track} · ${track.kind === "道具" ? "아이템" : track.kind === "竞速" ? "스피드" : (track.kind || "트랙")}${track.laps ? ` · ${track.laps}랩` : ""}`
    : S.track;
  const kartName = $("#taskKartName");
  kartName.textContent = kart?.name || `카트 ${S.kart}`;
  const kartLevel = kart ? kartRarityLevel(kart.rarity) : null;
  kartName.style.color = kartLevel === null ? "" : (KART_RARITY_TEXT[kartLevel] || "");
  const build = taskBuildNow();
  $("#taskKartId").innerHTML = (kart
    ? `<span class="kartPickId">#${S.kart}</span>${kartGenerationBadge(kart)}<span>${esc(kartTypeLabel(kart.type))}</span>`
    : `<span class="kartPickId">#${S.kart}</span>`)
    + (build ? `<span class="kartBuildChip" title="튜닝: ${esc(buildLabel(build))}">튜닝 ${esc(buildShort(build))}</span>` : "");
  const draft = S.taskDraft || TASK_DEFAULTS;
  const version = SPEED_TIERS[draft.speedVersion] ? draft.speedVersion : TASK_DEFAULTS.speedVersion;
  const tiers = speedTierValues(version);
  const tier = speedTierEntry(version, tiers.includes(draft.speedTier) ? draft.speedTier : tiers[0]);
  const freq = taskFrequency(draft.freq || TASK_DEFAULTS.freq).value;
  function syncSelectOptions(select, optionsKey, buildHtml, value) {
    if (!select) return;
    // Never rebuild <option> DOM while the user is actively scrolling/selecting inside the dropdown.
    if (document.activeElement === select && select.dataset.optionsKey) return;
    if (select.dataset.optionsKey !== optionsKey) {
      select.innerHTML = buildHtml();
      select.dataset.optionsKey = optionsKey;
    }
    const targetValue = String(value);
    if (select.value !== targetValue) select.value = targetValue;
  }
  const modeValue = draft.mode || TASK_DEFAULTS.mode;
  syncSelectOptions(
    $("#taskModeSelect"),
    "mode:v1",
    () => ["个人", "组队"].map(value =>
      `<option value="${value}">${value === "组队" ? "팀전 (팀 부스터)" : "개인전"}</option>`).join(""),
    modeValue,
  );
  const speedValue = `${version}:${tier?.value || draft.speedTier}`;
  syncSelectOptions(
    $("#taskSpeedSelect"),
    `speed:${Object.keys(SPEED_TIERS).join(",")}`,
    () => Object.entries(SPEED_TIERS).map(([name, groups]) =>
      `<optgroup label="${esc(name)}">${groups.flatMap(group => group.tiers.map(([value, label]) =>
        `<option value="${esc(`${name}:${value}`)}">${esc(group.label)} · ${esc(label)}</option>`)).join("")}</optgroup>`).join(""),
    speedValue,
  );
  const freqSelect = $("#taskFreqSelect");
  if (freqSelect) {
    const entry = taskFrequency(freq);
    const period = 16 * taskRepeat(freq);
    freqSelect.title = `결정 1회당 물리 시간. 낮을수록 연산이 줄지만 정밀 주행이 어려워집니다 (${freq === TASK_DEFAULTS.freq ? "기본" : "사용자 지정"} · ${period}ms · repeat=${taskRepeat(freq)})`;
    syncSelectOptions(
      freqSelect,
      `freq:${TASK_FREQUENCIES.map(row => row.value).join(",")}`,
      () => TASK_FREQUENCIES.map(row =>
        `<option value="${row.value}">${esc(taskFrequencyLabel(row))}</option>`).join(""),
      entry.value,
    );
  }
  const petSelect = $("#taskPetSelect");
  if (petSelect) {
    const pet = taskPetNow();
    const pets = flyingPetsCatalog();
    const rows = pets.length ? pets : [
      { id: 0, name: "플라잉 펫 없음 (기본)", summary: "" },
      ...(pet > 0 ? [{ id: pet, name: petShortName(pet), summary: "" }] : []),
    ];
    petSelect.title = pet > 0 ? `현재 플라잉 펫: ${petSummaryText(pet)}` : "플라잉 펫 물리 보너스 선택 (없음 선택 시 기본 카트/튜닝 물리 유지)";
    const petOptionsKey = pets.length ? `pets:${pets.length}:${pets[pets.length - 1]?.id ?? 0}` : `pets:fallback:${pet}`;
    syncSelectOptions(
      petSelect,
      petOptionsKey,
      () => rows.map(row => {
        const label = row.id === 0 ? "플라잉 펫 없음 (기본)" : `#${row.id} ${row.name}${row.summary ? ` · ${row.summary}` : ""}`;
        return `<option value="${row.id}">${esc(label)}</option>`;
      }).join(""),
      pet,
    );
  }
  const criticLossSelect = $("#taskCriticLossSelect");
  if (criticLossSelect) {
    const criticLoss = taskCriticLossNow();
    const sigma = typeof popartSigmaNow === "function" ? popartSigmaNow() : 5;
    criticLossSelect.title = criticLoss === "hl_gauss_popart"
      ? `적응형 HL-Gauss (PopArt 결합, 현재 ±${sigma}σ 범위): 실제 리턴 평균·표준편차에 맞춰 지지 구간을 자동 추적 (고급 설정에서 ±3σ/±4σ/±5σ 선택 가능)`
      : criticLoss === "hl_gauss"
        ? "HL-Gauss 분포형 크리틱 ([-10, 10] 기본, σ=0.75·Δz): 이상치에 강건하고 다봉 가치 분포 표현 가능"
        : "MSE 스칼라 회귀 크리틱 (기본): 기존 PPO 가치 함수 손실";
    syncSelectOptions(
      criticLossSelect,
      "criticLoss:v3",
      () => TASK_CRITIC_LOSSES.map(row => `<option value="${row.value}">${esc(row.label)}</option>`).join(""),
      criticLoss,
    );
  }
  const minRepressSelect = $("#taskMinRepressSelect");
  if (minRepressSelect) {
    const minRepress = taskMinRepressNow();
    minRepressSelect.title = minRepress === "0"
      ? "키 재입력 쿨다운 해제(0ms): pro_137에서도 MLP와 동일하게 초당 입력수 제한 없이 학습"
      : "pro_137 등 백본의 키 재입력 제한(1틱=16ms). 0 선택 시 MLP와 동일하게 입력 제한 해제";
    syncSelectOptions(
      minRepressSelect,
      "minRepress:v1",
      () => TASK_MIN_REPRESS_OPTIONS.map(row => `<option value="${row.value}">${esc(row.label)}</option>`).join(""),
      minRepress,
    );
  }
  const mapPreview = $("#taskMapPreview"), kartPreview = $("#taskKartPreview");
  mapPreview.className = `taskSelectionPreview${track ? "" : " empty"}`;
  mapPreview.innerHTML = track
    ? `<img src="/img/${encodeURIComponent(S.track)}" alt="" loading="eager" draggable="false" onerror="this.style.display='none'">${/_rvs$/i.test(S.track) ? '<b class="previewReverse">R</b>' : ""}`
    : '<span class="previewGlyph">맵</span><span class="previewHint">미선택</span>';
  kartPreview.className = `taskSelectionPreview kartPreview${kart ? "" : " empty"}`;
  kartPreview.innerHTML = kart
    ? `<img class="kartArt" src="/kart-img/${kart.id}.webp" alt="" loading="eager" draggable="false" onerror="this.hidden=true;this.nextElementSibling.hidden=false">${TASK_KART_PREVIEW.replace('<svg class="kartGlyph"', '<svg class="kartGlyph" hidden')}`
    : '<span class="previewGlyph">차</span><span class="previewHint">미선택</span>';
  renderMapPicker();
  renderKartPicker();
}
const PICKER_RENDER_KEYS = { map: "", kart: "" };
function bindPickerPageNavigation() {
  // Map and kart pickers now use native vertical scrolling instead of page jumping.
}
function pickerScrollMarkup(rows, card, empty) {
  const cards = rows.map(card).join("") || `<p class="dim pickerEmpty">${empty}</p>`;
  return `<div class="pickerScrollGrid">${cards}</div>`;
}
function renderKartPicker(resetScroll = false) {
  if (!S.o) return;
  const selected = S.kartPickerDraft ?? S.kart;
  const categories = ["全部车型", ...KART_GENERATION_ORDER, "기타"];
  if (!categories.includes(S.kartPickerCategory)) S.kartPickerCategory = "全部车型";
  const catHtml = categories.map(category => {
    const badge = KART_CATEGORY_BADGES[category] || category.split(" ")[0].replace(".5세대", "+").replace("세대", "");
    return `<button type="button" data-kart-category="${esc(category)}" aria-pressed="${category === S.kartPickerCategory}"><i>${esc(badge)}</i>${esc(category === "全部车型" ? "전체 카트" : category)}</button>`;
  }).join("");
  const catEl = $("#kartPickerCategories");
  if (catEl && catEl.dataset.catKey !== S.kartPickerCategory) {
    put("kartPickerCategories", catHtml);
    catEl.dataset.catKey = S.kartPickerCategory;
  }
  const query = ($("#kartPickerSearch")?.value || "").trim().toLowerCase();
  const rows = S.o.karts.filter(row => (S.kartPickerCategory === "全部车型" || kartGeneration(row) === S.kartPickerCategory)
    && (!query || `${row.name || ""} ${row.id}`.toLowerCase().includes(query)));
  if ($("#kartPickerCount")) $("#kartPickerCount").textContent = `${rows.length}대`;
  put("kartPickerPage", "");
  const list = $("#kartPickerList");
  const mobile = typeof window !== "undefined" && window.innerWidth <= 768;
  list?.style?.setProperty?.("--kart-art-height", mobile ? "72px" : "86px");
  const renderKey = `${S.kartPickerCategory}|${query}|${rows.length}|${rows[0]?.id ?? ""}|${rows[rows.length - 1]?.id ?? ""}|${selected}`;
  if (PICKER_RENDER_KEYS.kart !== renderKey || resetScroll) {
    const prevScroll = resetScroll ? 0 : (Number(list?.scrollTop) || 0);
    put("kartPickerList", pickerScrollMarkup(rows, row => {
      const [bar, ink] = kartRarityStyle(row.rarity);
      return `<button type="button" class="kartPickButton${row.id === selected ? " on" : ""}" data-picker-kart="${row.id}" aria-pressed="${row.id === selected}" style="--kart-bar:${bar};--kart-ink:${ink}"><span class="kartPickName">${esc(row.name || `카트 ${row.id}`)}</span><span class="kartPickArt"><img src="/kart-img/${row.id}.webp" alt="" loading="lazy" draggable="false" onload="this.parentElement.classList.add('loaded')" onerror="this.style.visibility='hidden';this.parentElement.classList.add('loaded')">${row.id === selected ? '<span class="kartPickCheck" aria-hidden="true">✓</span>' : ""}</span><span class="kartPickMeta"><span class="kartPickIdentity"><span class="kartPickId">#${row.id}</span>${kartGenerationBadge(row)}</span><span class="kartPickType">${esc(kartTypeLabel(row.type))}</span></span></button>`;
    }, "조건에 맞는 카트가 없습니다."));
    if (list) list.scrollTop = prevScroll;
    PICKER_RENDER_KEYS.kart = renderKey;
  }
  renderKartBuild();
}
const TRACK_NAME_ALIASES = {
  xyy_i01: "시양양 푸른 초원", xyy_r01: "시양양 늑대 성", xyy_r02: "시양양 양 마을",
  transformer_i01: "트랜스포머 오토봇 기지", transformer_r01: "트랜스포머 갈바트론의 역습", transformer_r02: "트랜스포머 사이버트론의 비밀",
};
const TRACK_THEME_LABELS = {
  forest: "포레스트", desert: "사막", village: "빌리지", ice: "아이스", tomb: "공동묘지", mine: "광산", northeu: "노르테유",
  factory: "팩토리", pirate: "해적", fairy: "동화", moonhill: "문힐시티", gold: "황금문명", china: "차이나",
  castle: "대저택", nymph: "님프", mechanic: "메카닉", wkc: "WKC", brodi: "브로디", park: "놀이동산",
  beach: "비치", steam: "1920", jurassic: "쥐라기", world: "월드", nemo: "네모", sword: "도검",
  god: "신화", abyss: "어비스", camelot: "카멜롯", olympos: "올림포스", mabi: "마비노기", maple: "메이플스토리",
  fengshen: "봉신전설", transformer: "트랜스포머", xyy: "시양양", korea: "코리아",
};
function trackName(row) {
  return (row.name || TRACK_NAME_ALIASES[row.track.toLowerCase().replace(/_rvs$/, "")] || row.track).trim();
}
function trackTheme(track) {
  const key = track.toLowerCase().replace(/_rvs$/, "");
  return /^tw_(?:facelift_)?([a-z]+)_/.exec(key)?.[1] || key.split("_")[0];
}
function mapCategory(row) {
  return TRACK_THEME_LABELS[trackTheme(row.track)] || trackName(row).split(/[\s·]+/)[0] || "기타";
}
function trackDisplayName(row) {
  const name = trackName(row);
  if (!/_rvs$/i.test(row.track)) return name;
  return `[R]${name.replace(/[\s·]*反向\s*$/, "").trim() || row.track.replace(/_rvs$/i, "")}`;
}
function mapSortRank(row) {
  if (!row.trainable) return 2;
  return /_rvs$/i.test(row.track) ? 1 : 0;
}
function mapReasons(row) {
  return [...new Set((row.why || "현재 훈련 환경에서 지원하지 않음").split("、").map(reason => reason.trim()).filter(Boolean))];
}
function renderMapPicker(resetScroll = false) {
  if (!S.o) return;
  S.mapPickerDraft ??= S.track;
  const all = [...S.o.maps].sort((a, b) => mapSortRank(a) - mapSortRank(b));
  const categories = ["全部赛道", ...new Set(all.map(mapCategory))];
  if (!categories.includes(S.mapPickerCategory)) S.mapPickerCategory = "全部赛道";
  const catEl = $("#mapPickerCategories");
  const catKey = `${S.mapPickerCategory}:${categories.length}`;
  if (catEl && catEl.dataset.catKey !== catKey) {
    put("mapPickerCategories", categories.map(category => `<button type="button" data-map-category="${esc(category)}" aria-pressed="${category === S.mapPickerCategory}"><i>${category === "全部赛道" ? "전" : esc(category.slice(0, 1))}</i>${esc(category === "全部赛道" ? "전체 트랙" : category)}</button>`).join(""));
    catEl.dataset.catKey = catKey;
  }
  const query = ($("#mapPickerSearch")?.value || "").trim().toLowerCase();
  const item = $("#mapPickerItem")?.checked !== false;
  const speed = $("#mapPickerSpeed")?.checked !== false;
  const rows = all.filter(row => (S.mapPickerCategory === "全部赛道" || mapCategory(row) === S.mapPickerCategory)
    && (row.kind !== "道具" || item) && (row.kind !== "竞速" || speed)
    && (!query || `${trackName(row)} ${row.track}`.toLowerCase().includes(query)));
  const list = $("#mapPickerList");
  const mobile = typeof window !== "undefined" && window.innerWidth <= 768;
  list?.style?.setProperty?.("--map-image-height", mobile ? "96px" : "126px");
  put("mapPickerPage", `총 ${rows.length}개`);
  const vwDigest = rows.map(r => r.virtualVersion ? `${r.track}:${r.virtualVersion}` : "").filter(Boolean).join(",");
  const renderKey = `${S.mapPickerCategory}|${query}|${item ? 1 : 0}|${speed ? 1 : 0}|${rows.length}|${S.mapPickerDraft}|${vwDigest}`;
  if (PICKER_RENDER_KEYS.map !== renderKey || resetScroll) {
    const prevScroll = resetScroll ? 0 : (Number(list?.scrollTop) || 0);
    put("mapPickerList", pickerScrollMarkup(rows, row => {
      const reasons = row.trainable ? [] : mapReasons(row);
      const notes = row.trainable ? [...new Set(row.notes || [])].filter(Boolean) : [];
      const vwTag = row.virtualVersion ? ` · #${row.virtualVersion}` : "";
      const vwTitle = row.virtualVersion ? `가상 벽 버전 #${row.virtualVersion}${Number.isFinite(row.wallCount) ? ` (${row.wallCount}개)` : ""}` : "";
      const title = [reasons.length ? `훈련 불가: ${reasons.join(", ")}` : notes.length ? `실험 지원: ${notes.join(", ")}` : "", vwTitle].filter(Boolean).join(" · ");
      return `<button type="button" class="mapTile${row.trainable ? "" : " unavailable"}" data-picker-track="${esc(row.track)}" aria-pressed="${row.track === S.mapPickerDraft}"${row.trainable ? "" : ' aria-disabled="true" tabindex="-1"'}${title ? ` title="${esc(title)}"` : ""}><span class="mapTileImage"><img src="/img/${encodeURIComponent(row.track)}" alt="" loading="lazy" draggable="false" onload="this.parentElement.classList.add('loaded')" onerror="this.style.display='none';this.parentElement.classList.add('loaded')"><span class="mapTileKind">${esc(row.kind === "道具" ? "아이템" : row.kind === "竞速" ? "스피드" : (row.kind || "트랙"))}${row.laps ? ` · ${row.laps}랩` : ""}</span>${/_rvs$/i.test(row.track) ? '<i class="reverseMark" aria-label="리버스 트랙"></i>' : ""}${row.track === S.mapPickerDraft ? `<span class="mapTileSelected" aria-hidden="true">✓</span>` : ""}${reasons.length ? `<span class="mapTileReasons${/_rvs$/i.test(row.track) ? " hasReverse" : ""}" aria-label="훈련 불가 사유">${reasons.map(reason => `<span class="mapTileReason">${esc(reason)}</span>`).join("")}</span>` : ""}${notes.length ? `<span class="mapTileReasons${/_rvs$/i.test(row.track) ? " hasReverse" : ""}" aria-label="신규 지원 안내">${notes.map(note => `<span class="mapTileReason admitted">${esc(note)}</span>`).join("")}</span>` : ""}</span><span class="mapTileCaption"><span class="mapTileCode">${esc(row.track)}${esc(vwTag)}</span><span class="mapTileName">${esc(trackDisplayName(row))}</span></span></button>`;
    }, "조건에 맞는 트랙이 없습니다."));
    if (list) list.scrollTop = prevScroll;
    PICKER_RENDER_KEYS.map = renderKey;
  }
}
function focusWithoutScroll(target) {
  if (!target?.focus) return;
  try { target.focus({ preventScroll: true }); }
  catch { target.focus(); }
}
function selectTaskContext(track, kart, rebuilt = false) {
  // A different build of the same kart is another kart to train: its own jobs, models and replays.
  const changed = track !== S.track || kart !== S.kart || rebuilt;
  S.taskDraft = { ...defaultTaskDraft(track, kart), ...S.taskDraft, track, kart };
  S.track = track; S.kart = kart;
  // The next visit opens on the same map and kart instead of falling back to the first one.
  localStorage.setItem("panel.track", track);
  localStorage.setItem("panel.kart", String(kart));
  if (changed) { S.d = null; S.course = null; S.custom = freshCustom(); }
  if (rebuilt) { S.borrow = null; S.fromFirst = false; }  // those pointed at models of the other build
  renderTaskPickers();
  if (isTaskSetupView()) refresh();
}
function returnToTaskSetup() {
  if (!S.pickerReturn) {
    S.pickerReturnScroll = 0;
    S.pickerReturnFocus = null;
    return;
  }
  const scrollTop = S.pickerReturnScroll;
  const focus = S.pickerReturnFocus;
  S.pickerReturn = false;
  S.pickerReturnScroll = 0;
  S.pickerReturnFocus = null;
  window.scrollTo({ top: scrollTop, behavior: "instant" });
  focusWithoutScroll(focus);
}
function closePicker() {
  $("#mapPickerDialog").close();
  $("#kartPickerDialog").close();
  S.mapPickerDraft = null;
  S.kartPickerDraft = null;
  S.kartBuildDrafts = null; S.kartBuildNote = "";  // 取消 keeps every kart's saved build as it was
  returnToTaskSetup();
}
function openPicker(id) {
  S.pickerReturn = isTaskSetupView();
  const taskSetup = $("#newTaskPage");
  S.pickerReturnScroll = S.pickerReturn ? (window.scrollY || 0) : 0;
  const active = document.activeElement;
  S.pickerReturnFocus = S.pickerReturn && taskSetup.contains(active) ? active : null;
  if (id === "#mapPickerDialog") { S.mapPickerDraft = S.track; S.mapPickerCategory = "全部赛道"; S.mapPickerPage = 0; $("#mapPickerSearch").value = ""; $("#mapPickerItem").checked = true; $("#mapPickerSpeed").checked = true; }
  if (id === "#kartPickerDialog") { S.kartPickerDraft = S.kart; S.kartPickerCategory = "全部车型"; S.kartPickerPage = 0; $("#kartPickerSearch").value = ""; S.kartBuildDrafts = null; S.kartBuildNote = ""; }
  $(id).showModal();
  renderTaskPickers();
  if (id === "#mapPickerDialog") renderMapPicker(true);
  if (id === "#kartPickerDialog") { setKartMobileTab("list"); renderKartPicker(true); }
}
function confirmMapPicker() {
  const draft = S.o?.maps.find(row => row.track === S.mapPickerDraft);
  if (draft?.trainable) selectTaskContext(S.mapPickerDraft, S.kart);
  $("#mapPickerDialog").close();
  S.mapPickerDraft = null;
  returnToTaskSetup();
}
function confirmKartPicker() {
  const draft = S.o?.karts.find(row => row.id === S.kartPickerDraft);
  if (draft) {
    // The build edited beside the grid belongs to the kart that is confirmed; other karts looked at keep theirs.
    const before = `${S.kart}:${taskBuildNow()}`;
    if (S.kartBuildDrafts?.[draft.id]) setKartBuild(draft.id, buildCode(S.kartBuildDrafts[draft.id]));
    selectTaskContext(S.track, draft.id, before !== `${draft.id}:${kartBuildOf(draft.id)}`);
  }
  $("#kartPickerDialog").close();
  S.kartPickerDraft = null;
  S.kartBuildDrafts = null; S.kartBuildNote = "";
  returnToTaskSetup();
}

// ---- 车辆改装 (the garage build of a kart): parts, strengthening points and the cube, edited beside the kart grid ----
// A build is one short code with the grammar of rl/kart_build.py (e1080h1080w1180b1080 x3 paaa5 s153575 c132393);
// the empty code is the stock kart. It travels with the race settings as `build`, so a built kart gets its own
// models, drivers and replays. What a kart may change is `kart.build` from /api/static, exported from the game's
// own garage rules; the option tables are `builds` of the same response. A panel program from before builds
// sends neither, and every kart then simply shows as stock-only.
const BUILD_SLOTS = ["engine", "handle", "wheel", "booster"];
const BUILD_SLOT_NAMES = { engine: "엔진", handle: "핸들", wheel: "바퀴", booster: "부스터" };
const BUILD_CLASSIC_STATS = ["속도", "코너링", "드리프트", "부스터"];
const BUILD_CLASSIC_BUDGET = 35, BUILD_XUN_BUDGET = 15;  // points of strengthening level 5
const BUILD_GRADE_NAMES = { 1: "레전드", 2: "레어", 3: "고급", 4: "일반" };
const BUILD_CUBE_NAMES = { 1: "최고 속도", 2: "가속도", 3: "코너 가속", 4: "팀 부스터 시간", 5: "개인 부스터 시간",
  6: "출발 부스터 시간", 7: "변신 가속도", 8: "게이지 충전", 9: "드리프트 최적화" };
const BUILD_SKILL_NAMES = { 1: "일반 주행 가속", 2: "코너 가속", 3: "최고 속도", 4: "부스터 시간", 5: "팀 부스터 시간",
  6: "출발 부스터 시간", 7: "변신 가속도", 8: "드리프트 최적화", 9: "게이지 충전" };
const BUILD_CODE = /^(?:e(\d{1,4}))?(?:h(\d{1,4}))?(?:w(\d{1,4}))?(?:b(\d{1,4}))?(?:x(\d{1,2}))?(?:p([0-9a]{4})|s((?:[1-9][0-5]){3}))?(?:c((?:[1-9][1-3]){3}))?$/;
const buildTables = () => S.staticCatalog?.builds || {};
const buildPairs = text => Array.from({ length: text.length / 2 }, (_, index) => [Number(text[index * 2]), Number(text[index * 2 + 1])]);

// The editor's state: every slot present, 0 meaning "as the kart leaves the shop".
function buildBlank() {
  return { parts: { engine: 0, handle: 0, wheel: 0, booster: 0 }, exceed: 0, points: [0, 0, 0, 0],
    skills: [[1, 0], [4, 0], [7, 0]], cube: [[0, 3], [0, 3], [0, 3]] };
}
function buildParse(code) {
  const match = BUILD_CODE.exec(String(code || ""));
  if (!match || !code) return null;
  const [, engine, handle, wheel, booster, exceed, points, skills, cube] = match, state = buildBlank();
  for (const [slot, value] of [["engine", engine], ["handle", handle], ["wheel", wheel], ["booster", booster]])
    if (value !== undefined) state.parts[slot] = Number(value);
  if (exceed !== undefined) state.exceed = Number(exceed);
  if (points) state.points = [...points].map(digit => parseInt(digit, 11));
  if (skills) state.skills = buildPairs(skills);
  if (cube) state.cube = buildPairs(cube);
  return state;
}
// The canonical code of an editor state: nothing that changes nothing, pairs in a fixed order.
function buildCode(state) {
  if (!state) return "";
  let text = BUILD_SLOTS.map(slot => state.parts[slot] > 0 ? `${slot[0]}${state.parts[slot]}` : "").join("");
  if (state.exceed > 0) text += `x${state.exceed}`;
  if (state.points.some(Boolean)) text += "p" + state.points.map(value => "0123456789a"[value]).join("");
  const used = state.skills.filter(([, points]) => points > 0).sort((a, b) => a[0] - b[0]);
  if (used.length) {
    // A slot without points changes nothing: it is written as the lowest skill not otherwise chosen.
    const spare = [1, 2, 3, 4, 5, 6, 7, 8, 9].filter(skill => !used.some(([id]) => id === skill));
    const all = [...used, ...spare.slice(0, 3 - used.length).map(skill => [skill, 0])].sort((a, b) => a[0] - b[0]);
    text += "s" + all.map(([skill, points]) => `${skill}${points}`).join("");
  }
  // The cube works only with all three functions set.
  if (state.cube.every(([group]) => group > 0))
    text += "c" + [...state.cube].sort((a, b) => a[0] - b[0]).map(([group, level]) => `${group}${level}`).join("");
  return text;
}
const buildPartValues = (family, slot) => (buildTables().parts?.[family]?.[slot] || []);
// The canonical code when this kart's garage allows the build, "" otherwise (the server checks again).
function buildCheck(code, able) {
  const state = buildParse(code);
  if (!state || !able) return "";
  const distinct = rows => new Set(rows.map(([id]) => id)).size === rows.length;
  for (const [index, slot] of BUILD_SLOTS.entries()) {
    const value = state.parts[slot];
    if (!value) continue;
    if (!able.parts || able.locks?.[index]) return "";
    if (able.parts === "xun" ? value > 30 : !buildPartValues(able.parts, slot).some(([listed]) => listed === value)) return "";
  }
  if (state.exceed && (able.parts !== "xun" || state.exceed > 10)) return "";
  const points = state.points.reduce((sum, value) => sum + value, 0);
  if (points && (able.progression !== "classic" || points > BUILD_CLASSIC_BUDGET || state.points.some(value => value > 10))) return "";
  const skilled = state.skills.reduce((sum, [, value]) => sum + value, 0);
  if (skilled && (able.progression !== "xun" || !distinct(state.skills))) return "";
  const cube = state.cube.filter(([group]) => group > 0);
  if (cube.length && (!able.cube || cube.length !== 3 || !distinct(cube))) return "";
  return buildCode(state);
}
const buildCubeName = group => buildTables().cube?.find(row => row.function === group)?.label || BUILD_CUBE_NAMES[group] || `옵션 ${group}`;
const buildSkillName = id => buildTables().skills?.find(row => row.id === id)?.label || BUILD_SKILL_NAMES[id] || `스킬 ${id}`;
// 引擎 1080 · 强化 10/10/10/5 · 魔方 最高速度3 加速度3 漂移最佳化3
function buildLabel(code) {
  const state = buildParse(code);
  if (!state) return "순정";
  const text = BUILD_SLOTS.filter(slot => state.parts[slot]).map(slot => `${BUILD_SLOT_NAMES[slot]} ${state.parts[slot]}`);
  if (state.exceed) text.push(`익시드 ${state.exceed}`);
  if (state.points.some(Boolean)) text.push(`강화 ${state.points.join("/")}`);
  if (state.skills.some(([, points]) => points)) text.push("강화 " + state.skills.filter(([, points]) => points)
    .map(([skill, points]) => `${buildSkillName(skill)}${points}`).join(" "));
  if (state.cube.every(([group]) => group)) text.push("큐브 " + state.cube.map(([group, level]) => `${buildCubeName(group)}${level}`).join(" "));
  return text.join(" · ") || "순정";
}
// 部件×4 强化35 魔方
function buildShort(code) {
  const state = buildParse(code);
  if (!state) return "순정";
  const parts = BUILD_SLOTS.filter(slot => state.parts[slot]).length, text = [];
  const used = state.points.reduce((sum, value) => sum + value, 0) + state.skills.reduce((sum, [, value]) => sum + value, 0);
  if (parts) text.push(`파츠×${parts}`);
  if (state.exceed) text.push(`익시드${state.exceed}`);
  if (used) text.push(`강화${used}`);
  if (state.cube.every(([group]) => group)) text.push("큐브");
  return text.join(" ") || "순정";
}

// ---- what the page remembers: one build per kart, kept across visits like the selected map and kart ----
function kartBuilds() {
  if (!S.kartBuilds) {
    try { S.kartBuilds = JSON.parse(localStorage.getItem("panel.kartBuilds") || "{}") || {}; }
    catch { S.kartBuilds = {}; }
  }
  return S.kartBuilds;
}
const kartBuildAble = id => (S.o?.karts?.length ? S.o.karts : S.staticCatalog?.karts || []).find(row => row.id === id)?.build || null;
const kartBuildOf = id => id ? buildCheck(kartBuilds()[id], kartBuildAble(id)) : "";
// The build of the selected kart: the fourth race setting of every request ("" for the stock kart).
const taskBuildNow = () => kartBuildOf(S.kart);
function setKartBuild(id, code) {
  const builds = kartBuilds(), next = buildCheck(code, kartBuildAble(id));
  if (next) builds[id] = next;
  else delete builds[id];
  localStorage.setItem("panel.kartBuilds", JSON.stringify(builds));
}

// ---- the editor beside the kart grid ----
// One draft per kart looked at while the picker is open; 确认 keeps the draft of the chosen kart, 取消 drops them all.
function kartBuildDraft(id) {
  S.kartBuildDrafts ||= {};
  return S.kartBuildDrafts[id] ||= buildParse(kartBuildOf(id)) || buildBlank();
}
const buildOption = (value, label, selected, disabled = false) =>
  `<option value="${esc(value)}"${String(value) === String(selected) ? " selected" : ""}${disabled ? " disabled" : ""}>${esc(label)}</option>`;
const buildDelta = value => `${value > 0 ? "+" : ""}${Number(Number(value).toPrecision(6))}`;
function buildPartSelect(able, state, slot, index) {
  if (able.locks?.[index]) return `<select disabled title="이 카트의 ${BUILD_SLOT_NAMES[slot]} 슬롯은 잠겨 있습니다"><option>잠김</option></select>`;
  const chosen = state.parts[slot];
  if (able.parts === "xun") {
    const original = able.defaults?.[slot] || 1, values = buildTables().xunParts || [];
    const levels = Array.from({ length: 30 }, (_, at) => 30 - at).filter(level => level > 1 && level !== original);
    return `<select data-build="part:${slot}" aria-label="${BUILD_SLOT_NAMES[slot]}">${buildOption(0, `순정 (Lv.${original})`, chosen)}${levels.map(level =>
      buildOption(level, `Lv.${level}${values[level - 1] ? ` · 수치 ${values[level - 1]}` : ""}`, chosen)).join("")}</select>`;
  }
  const listed = buildPartValues(able.parts, slot);
  return `<select data-build="part:${slot}" aria-label="${BUILD_SLOT_NAMES[slot]}">${buildOption(0, "순정", chosen)}${[1, 2, 3, 4].map(grade => {
    const values = listed.filter(([, quality]) => quality === grade).map(([value]) => value).sort((a, b) => b - a);
    return values.length ? `<optgroup label="${BUILD_GRADE_NAMES[grade]}">${values.map(value => buildOption(value, value, chosen)).join("")}</optgroup>` : "";
  }).join("")}</select>`;
}
function kartBuildHTML(kart) {
  if (!kart) return '<p class="kartBuildEmpty">먼저 왼쪽에서 카트를 선택하세요.</p>';
  const able = kart.build, head = `<div class="kartBuildHead"><b>튜닝 상태</b><span title="${esc(kart.name || "")}">${esc(kart.name || `카트 ${kart.id}`)}</span></div>`;
  if (!able) return `${head}<p class="kartBuildEmpty">${kart.id === 0 ? "연습 카트는 튜닝할 수 없으며 순정 상태로만 훈련합니다." : "이 카트는 튜닝 가능 항목이 없어 순정 상태로 훈련합니다."}</p>`;
  const state = kartBuildDraft(kart.id), code = buildCode(state), sections = [];
  if (able.parts) {
    sections.push(`<section class="kartBuildSection"><h3>파츠<small>${able.parts === "xun" ? "XUN 파츠 Lv.2–30" : `${able.parts === "v1" ? "V1" : "X"} 파츠 (수치가 높을수록 좋음)`}</small></h3>
      <div class="kartBuildGrid">${BUILD_SLOTS.map((slot, index) => `<label><span>${BUILD_SLOT_NAMES[slot]}</span>${buildPartSelect(able, state, slot, index)}</label>`).join("")}
      ${able.parts === "xun" ? `<label><span>익시드 타입</span><select data-build="exceed" aria-label="익시드 타입">${buildOption(0, `순정 (타입 ${able.exceed || "?"})`, state.exceed)}${Array.from({ length: 10 }, (_, at) => at + 1).filter(type => type !== able.exceed).map(type => buildOption(type, `타입 ${type}`, state.exceed)).join("")}</select></label>` : ""}</div>
      ${able.parts === "xun" ? "" : '<button type="button" class="small" data-act="build-parts-best" title="잠긴 슬롯을 제외한 모든 파츠를 최고 수치로 장착합니다">전체 최고 파츠</button>'}</section>`);
  }
  if (able.progression === "classic") {
    const used = state.points.reduce((sum, value) => sum + value, 0);
    sections.push(`<section class="kartBuildSection"><h3>강화<small>사용 ${used} / ${BUILD_CLASSIC_BUDGET}pt</small></h3>
      <div class="kartBuildGrid">${BUILD_CLASSIC_STATS.map((name, index) => `<label><span>${name}</span><select data-build="point:${index}" aria-label="강화 ${name}">${Array.from({ length: 11 }, (_, value) =>
        buildOption(value, `${value}pt`, state.points[index], value > state.points[index] && used - state.points[index] + value > BUILD_CLASSIC_BUDGET)).join("")}</select></label>`).join("")}</div></section>`);
  }
  if (able.progression === "xun") {
    const used = state.skills.reduce((sum, [, value]) => sum + value, 0), table = buildTables().skills || [];
    sections.push(`<section class="kartBuildSection"><h3>강화<small>사용 ${used} / ${BUILD_XUN_BUDGET}pt</small></h3>
      <div class="kartBuildRows">${state.skills.map(([skill, points], index) => {
        const values = table.find(row => row.id === skill)?.values || [];
        return `<div class="kartBuildRow"><select data-build="skill:${index}" aria-label="성능 슬롯 ${index + 1}">${[1, 2, 3, 4, 5, 6, 7, 8, 9].map(id =>
          buildOption(id, buildSkillName(id), skill, id !== skill && state.skills.some(([other]) => other === id))).join("")}</select><select data-build="skillPoints:${index}" aria-label="성능 슬롯 ${index + 1} 포인트">${[0, 1, 2, 3, 4, 5].map(value =>
          buildOption(value, value && values[value] !== undefined ? `${value}pt (${buildDelta(values[value])})` : `${value}pt`, points)).join("")}</select></div>`;
      }).join("")}</div></section>`);
  }
  if (able.cube) {
    const chosen = state.cube.filter(([group]) => group > 0).length, table = buildTables().cube || [];
    sections.push(`<section class="kartBuildSection"><h3>튜닝 큐브<small class="${chosen === 3 ? "on" : chosen ? "warn" : ""}">${chosen === 3 ? "적용됨" : chosen ? `${3 - chosen}개 더 필요 (미적용)` : "미장착"}</small></h3>
      <div class="kartBuildRows">${state.cube.map(([group, level], index) => `<div class="kartBuildRow"><select data-build="cubeFn:${index}" aria-label="큐브 옵션 ${index + 1}">${buildOption(0, "미장착", group)}${[1, 2, 3, 4, 5, 6, 7, 8, 9].map(id =>
        buildOption(id, buildCubeName(id), group, id !== group && state.cube.some(([other]) => other === id))).join("")}</select><select data-build="cubeLevel:${index}" aria-label="큐브 옵션 ${index + 1} 레벨"${group ? "" : " disabled"}>${[1, 2, 3].map(value => {
          const delta = table.find(row => row.function === group && row.level === value)?.delta;
          return buildOption(value, delta === undefined ? `${value}레벨` : `${value}레벨 (${buildDelta(delta)})`, level);
        }).join("")}</select></div>`).join("")}</div><p class="kartBuildHint">3개 항목을 모두 선택해야 적용되며 중복 선택할 수 없습니다.</p></section>`);
  }
  if (kart.grade != null && kart.grade <= 6)
    sections.push('<p class="kartBuildHint">1~9세대 카트의 구형 파츠는 아직 미지원이며, 해당 파츠가 장착된 카트는 게임 내 AI 주행이 인계되지 않습니다.</p>');
  return `${head}<div class="kartBuildSummary ${code ? "on" : ""}"><span>${code ? "튜닝됨" : "순정"}</span><b title="${esc(buildLabel(code))}">${esc(code ? buildShort(code) : "튜닝 없음")}</b>
    <button type="button" class="small" data-act="build-reset"${code || state.cube.some(([group]) => group) ? "" : " disabled"}>순정으로 초기화</button></div>
    ${sections.join("")}
    <label class="kartBuildCode"><span>튜닝 코드</span><input type="text" data-build="code" value="${esc(code)}" placeholder="순정은 비워둠 (다른 튜닝 코드 붙여넣기 가능)" spellcheck="false" autocomplete="off" aria-label="튜닝 코드"></label>
    ${S.kartBuildNote ? `<p class="kartBuildHint warn" role="alert">${esc(S.kartBuildNote)}</p>` : ""}
    <p class="kartBuildHint">튜닝은 차량 물리를 변경하므로 순정과 별도로 모델·기록이 저장됩니다. '확인'을 눌러야 적용됩니다.</p>`;
}
function renderKartBuild() {
  if (!S.o) return;
  const id = S.kartPickerDraft ?? S.kart;
  put("kartBuildPanel", kartBuildHTML((S.o.karts || []).find(row => row.id === id)));
}
// One menu of the editor changed: keep the state inside what the garage allows, then redraw.
function changeKartBuild(field, raw) {
  const id = S.kartPickerDraft ?? S.kart, kart = (S.o?.karts || []).find(row => row.id === id);
  if (!kart?.build) return;
  const state = kartBuildDraft(id), [name, key] = String(field).split(":"), value = Number(raw), index = Number(key);
  let note = "";
  if (name === "code") {
    const typed = String(raw || "").trim(), parsed = typed ? buildParse(buildCheck(typed, kart.build)) : buildBlank();
    if (parsed) S.kartBuildDrafts[id] = parsed;
    note = parsed ? "" : `이 카트에서 사용할 수 없는 튜닝 코드입니다: ${typed}`;
  } else if (name === "part" && BUILD_SLOTS.includes(key)) state.parts[key] = value;
  else if (name === "exceed") state.exceed = value;
  else if (name === "point") {
    const others = state.points.reduce((sum, points, at) => sum + (at === index ? 0 : points), 0);
    state.points[index] = Math.max(0, Math.min(10, value, BUILD_CLASSIC_BUDGET - others));
  } else if (name === "skill") {
    const other = state.skills.findIndex(([skill], at) => at !== index && skill === value);
    if (other >= 0) state.skills[other][0] = state.skills[index][0];  // picking a taken skill swaps the two slots
    state.skills[index][0] = value;
  } else if (name === "skillPoints") state.skills[index][1] = Math.max(0, Math.min(5, value));
  else if (name === "cubeFn") {
    const other = state.cube.findIndex(([group], at) => at !== index && value && group === value);
    if (other >= 0) state.cube[other][0] = state.cube[index][0];
    state.cube[index][0] = value;
  } else if (name === "cubeLevel") state.cube[index][1] = Math.max(1, Math.min(3, value));
  S.kartBuildNote = note;
  renderKartBuild();
}
function resetKartBuild() {
  const id = S.kartPickerDraft ?? S.kart;
  (S.kartBuildDrafts ||= {})[id] = buildBlank();
  S.kartBuildNote = "";
  renderKartBuild();
}
function bestKartBuildParts() {
  const id = S.kartPickerDraft ?? S.kart, able = kartBuildAble(id);
  if (!able?.parts || able.parts === "xun") return;
  const state = kartBuildDraft(id);
  BUILD_SLOTS.forEach((slot, index) => {
    const values = buildPartValues(able.parts, slot).map(([value]) => value);
    if (!able.locks?.[index] && values.length) state.parts[slot] = Math.max(...values);
  });
  renderKartBuild();
}

function setKartMobileTab(tab) {
  const next = tab === "build" ? "build" : "list";
  const layout = $("#kartPickerLayout");
  if (layout) layout.dataset.mobileTab = next;
  for (const btn of document.querySelectorAll("[data-act='kart-mobile-tab']")) {
    const active = btn.dataset.tab === next;
    btn.classList.toggle("on", active);
    btn.setAttribute("aria-selected", String(active));
  }
}

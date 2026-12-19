// Three-mode training studios (Single / Base Model / LoRA), storage path hints,
// batch matrix picker (tracks / karts / build presets / 126 flying pets), and CLI generator.

const DEFAULT_BACKBONES = [
  { id: "mlp_82", label: "클래식 경량 MLP (82차원)", obsDim: 82, description: "기본 256×2 Tanh 네트워크, 오프라인 AI 드라이버 기본 호환." },
  { id: "mlp_82_wide", label: "대용량 MLP (82차원 · 512×3)", obsDim: 82, description: "512×3 대용량 82차원 정책 네트워크, 베이스 모델 및 LoRA 지원." },
  { id: "pro_137", label: "Pro 시공간 슬라이딩 아키텍처 (137차원)", obsDim: 137, description: "16프레임 인과 Conv1d + 듀얼 Gamma ResMLP, 높은 일반화 성능." },
  { id: "pro_137_xl", label: "Pro XL 대용량 베이스 모델 (137차원)", obsDim: 137, description: "768/1024 초대형 잔차 백본, 다중 조합 사전학습용." },
  { id: "foundation_base", label: "Foundation 멀티모달 베이스 (18.1M · 권장)", obsDim: 9464, description: "이중 BEV + 64-Token 멀티모달 FiLM-SwiGLU + 32프레임 이력 + PopArt 듀얼 Critic." },
  { id: "foundation_xl", label: "Foundation XL 플래그십 베이스 (56.6M)", obsDim: 9464, description: "이중 BEV + 8×512 Actor (25.0M) + 1024 Critic (31.6M), 대규모 통합 사전학습용." },
];

const DEFAULT_BUILD_PRESETS = [
  { id: "stock", label: "순정 카트", description: "튜닝 없이 기본 출고 물리 유지" },
  { id: "max_parts", label: "최고급 파츠", description: "세대별 최고 수치 엔진/핸들/바퀴/부스터 자동 장착" },
  { id: "max_strengthen", label: "풀 강화", description: "1~9세대 10/10/10/5, XUN 15pt 핵심 스킬" },
  { id: "cube_speed", label: "스피드 큐브", description: "최고속도3 + 가속도3 + 드리프트 최적화3 (c132393)" },
  { id: "cube_boost", label: "게이지 큐브", description: "최고속도3 + 개인 부스터3 + 게이지 충전3 (c135383)" },
  { id: "full_max", label: "풀 튜닝 세트", description: "최고급 파츠 + 풀 강화 + 스피드 큐브 자동 적용" },
];

const LORA_SCOPES = [
  { id: "foundation_track", label: "Foundation 단일 트랙 기록 단축 (foundation_track)", desc: "전층 QKVO + 후반 SwiGLU + 액션 헤드 (r=16), Foundation 단일 트랙 전용" },
  { id: "foundation_full_adapt", label: "Foundation 신규 카트/플라잉 펫 전체 적응 (foundation_full_adapt)", desc: "트랙 프리셋 + 전층 FiLM + 물리 인코더 말단 (r=8), 신규 카트/플라잉 펫용" },
  { id: "actor_only", label: "범용 정책 네트워크 전용 (actor_only · 권장)", desc: "액션·특징 분기만 미세조정, 모든 아키텍처 호환" },
  { id: "actor_and_heads", label: "범용 정책 + 액션 헤드 (actor_and_heads)", desc: "정책 백본과 액션 출력 헤드 동시 미세조정" },
  { id: "all", label: "범용 전체 네트워크 (all)", desc: "모든 Linear / Conv1d 층에 LoRA 주입" },
];

const backbonesCatalog = () => {
  const ko = Object.fromEntries(DEFAULT_BACKBONES.map(b => [b.id, b]));
  return S.staticCatalog?.backbones?.length ? S.staticCatalog.backbones.map(b => ko[b.id] ? { ...b, label: ko[b.id].label, description: ko[b.id].description } : b) : DEFAULT_BACKBONES;
};
const buildPresetsCatalog = () => {
  const ko = Object.fromEntries(DEFAULT_BUILD_PRESETS.map(p => [p.id, p]));
  return S.staticCatalog?.buildPresets?.length ? S.staticCatalog.buildPresets.map(p => ko[p.id] ? { ...p, label: ko[p.id].label, description: ko[p.id].description } : p) : DEFAULT_BUILD_PRESETS;
};
const baseModelsList = () => Array.isArray(S.o?.baseModels) ? S.o.baseModels : [];
const safeSlug = (raw, fallback = "model") => String(raw || "").trim()
  .replace(/[^A-Za-z0-9_.-]+/g, "-").replace(/-{2,}/g, "-").replace(/^[.-]+|[.-]+$/g, "").slice(0, 60) || fallback;

function ensureBaseDraft() {
  if (!S.baseDraft) {
    S.baseDraft = {
      name: "",
      arch: "pro_137",
      tracks: [S.track || "village_R01"],
      karts: [Number(S.kart || 0)],
      buildPresets: ["stock"],
      flyingPets: [0],
      customLoadouts: [],
      excludedKeys: [],
      mode: TASK_DEFAULTS.mode,
      speedVersion: TASK_DEFAULTS.speedVersion,
      speedTier: TASK_DEFAULTS.speedTier,
      freq: TASK_DEFAULTS.freq,
      hours: 4,
      maxActiveSlots: 4,
      rotateEvery: 5,
      lr: 0.0003,
      machine: null,
      customTrack: S.track || "village_R01",
      customKart: Number(S.kart || 0),
      customBuild: "",
      customPet: 0,
      customWeight: 1,
    };
  }
  return S.baseDraft;
}

function ensureLoraDraft() {
  if (!S.loraDraft) {
    const firstBase = baseModelsList()[0]?.name || "";
    S.loraDraft = {
      baseModel: firstBase,
      name: "",
      multiTarget: false,
      track: S.track || "village_R01",
      kart: Number(S.kart || 0),
      build: taskBuildNow() || "",
      pet: taskPetNow() || 0,
      tracks: [S.track || "village_R01"],
      karts: [Number(S.kart || 0)],
      buildPresets: ["stock"],
      flyingPets: [taskPetNow() || 0],
      mode: TASK_DEFAULTS.mode,
      speedVersion: TASK_DEFAULTS.speedVersion,
      speedTier: TASK_DEFAULTS.speedTier,
      freq: TASK_DEFAULTS.freq,
      loraRank: 16,
      loraAlpha: 32,
      loraScope: "actor_only",
      lr: 0.0005,
      hours: 1.5,
      machine: null,
    };
  }
  const bases = baseModelsList();
  if (bases.length && (!S.loraDraft.baseModel || !bases.some(b => b.name === S.loraDraft.baseModel))) {
    S.loraDraft.baseModel = bases[0].name;
  }
  return S.loraDraft;
}

function storagePathsPreview(mode = S.trainMode) {
  if (mode === "base") {
    const b = ensureBaseDraft();
    const slug = safeSlug(b.name || `base-${b.arch}-${Math.max(1, b.tracks.length)}m-${Math.max(1, b.karts.length)}k`, "base-model");
    return { kindLabel: "베이스 모델 경로", modelDir: `models/${slug}`, outputDir: `models/${slug}/output` };
  }
  if (mode === "lora") {
    const l = ensureLoraDraft();
    const baseSlug = safeSlug(l.baseModel || "<base_model>", "base");
    const petTag = l.pet > 0 ? `-fp${l.pet}` : "";
    const loraSlug = safeSlug(l.name || `lora-${l.track}-k${l.kart}${petTag}-r${l.loraRank}`, "lora");
    return {
      kindLabel: "하위 LoRA 경로",
      modelDir: `models/${baseSlug}/loras/${loraSlug}`,
      outputDir: `models/${baseSlug}/loras/${loraSlug}/output`,
    };
  }
  const pet = taskPetNow();
  const build = taskBuildNow();
  const suffix = [
    S.singleArch && S.singleArch !== "mlp_82" ? S.singleArch : "",
    S.kart ? `k${S.kart}` : "k0",
    build ? "mod" : "",
    pet > 0 ? `fp${pet}` : "",
  ].filter(Boolean).join("-");
  const slug = safeSlug(`${S.track || "village_R01"}-${suffix}`, "single-model");
  return { kindLabel: "단일 모델 경로", modelDir: `models/${slug}`, outputDir: `models/${slug}/output` };
}

function renderStorageHint() {
  const host = $("#modelStorageHint");
  if (!host) return;
  const info = storagePathsPreview(S.trainMode);
  host.innerHTML = `<span class="storageTag">${esc(info.kindLabel)}</span><code>${esc(info.modelDir)}/</code><span class="dim">출력</span><code>${esc(info.outputDir)}/</code>`;
}

function buildCliCommand(mode = S.trainMode, extra = "") {
  const q = value => /\s/.test(String(value)) ? `"${value}"` : String(value);
  const parts = ["python", "kart_train.py"];
  if (mode === "base") {
    const b = ensureBaseDraft();
    const slug = safeSlug(b.name || `base-${b.arch}-${Math.max(1, b.tracks.length)}m-${Math.max(1, b.karts.length)}k`, "base-model");
    parts.push("base", "--name", q(slug), "--arch", q(b.arch));
    if (b.tracks.length) parts.push("--tracks", q(b.tracks.join(",")));
    if (b.karts.length) parts.push("--karts", q(b.karts.join(",")));
    if (b.buildPresets.length) parts.push("--build-presets", q(b.buildPresets.join(",")));
    if (b.flyingPets.length) parts.push("--pets", q(b.flyingPets.join(",")));
    for (const item of b.customLoadouts || []) {
      const spec = [`${item.track}`, `kart=${item.kart}`];
      if (item.build) spec.push(`build=${item.build}`);
      if (item.pet) spec.push(`pet=${item.pet}`);
      if (item.weight && Number(item.weight) !== 1) spec.push(`weight=${item.weight}`);
      parts.push("--add-target", q(spec.join(":")));
    }
    if (b.mode !== TASK_DEFAULTS.mode) parts.push("--mode", q(b.mode));
    if (b.speedVersion !== TASK_DEFAULTS.speedVersion) parts.push("--speed-version", q(b.speedVersion));
    if (b.speedTier !== TASK_DEFAULTS.speedTier) parts.push("--speed-tier", q(b.speedTier));
    const rep = taskRepeat(b.freq || TASK_DEFAULTS.freq);
    if (rep !== 2) parts.push("--repeat", String(rep));
    parts.push("--max-active-slots", String(b.maxActiveSlots || 4), "--rotate-every", String(b.rotateEvery || 5), "--hours", String(b.hours || 4));
  } else if (mode === "lora") {
    const l = ensureLoraDraft();
    const baseName = l.baseModel || "<base_model>";
    const petTag = l.pet > 0 ? `-fp${l.pet}` : "";
    const loraName = safeSlug(l.name || `lora-${l.track}-k${l.kart}${petTag}-r${l.loraRank}`, "lora");
    parts.push("lora", "--base", q(baseName), "--name", q(loraName));
    if (l.multiTarget) {
      if (l.tracks.length) parts.push("--tracks", q(l.tracks.join(",")));
      if (l.karts.length) parts.push("--karts", q(l.karts.join(",")));
      if (l.buildPresets.length) parts.push("--build-presets", q(l.buildPresets.join(",")));
      if (l.flyingPets.length) parts.push("--pets", q(l.flyingPets.join(",")));
    } else {
      parts.push("--track", q(l.track), "--kart", String(l.kart));
      if (l.build) parts.push("--build", q(l.build));
      if (l.pet > 0) parts.push("--pet", String(l.pet));
    }
    parts.push("--rank", String(l.loraRank || 16), "--alpha", String(l.loraAlpha || 32), "--scope", q(l.loraScope || "actor_only"), "--lr", String(l.lr || 0.0005), "--hours", String(l.hours || 1.5));
  } else {
    const race = taskRaceNow();
    const rep = taskRepeatNow();
    const hours = S.taskLevel === "advanced" ? (S.custom.hours || 1) : (S.hours.start || 1);
    parts.push("single", "--track", q(S.track), "--kart", String(S.kart));
    if (S.singleArch && S.singleArch !== "mlp_82") parts.push("--arch", q(S.singleArch));
    if (race.build) parts.push("--build", q(race.build));
    if (race.pet > 0) parts.push("--pet", String(race.pet));
    if (race.mode !== TASK_DEFAULTS.mode) parts.push("--mode", q(race.mode));
    if (race.speedVersion !== TASK_DEFAULTS.speedVersion) parts.push("--speed-version", q(race.speedVersion));
    if (race.speedTier !== TASK_DEFAULTS.speedTier) parts.push("--speed-tier", q(race.speedTier));
    if (rep !== 2) parts.push("--repeat", String(rep));
    parts.push("--hours", String(hours));
  }
  if (extra) parts.push(extra);
  return parts.join(" ");
}

function openCliPreview() {
  const cmd = buildCliCommand(S.trainMode);
  const dryCmd = buildCliCommand(S.trainMode, "--dry-run");
  const dispatchCmd = buildCliCommand(S.trainMode, "--dispatch");
  const info = storagePathsPreview(S.trainMode);
  put("cliPreviewBody", `
    <div class="cliBlock">
      <div class="cliBlockHead"><b>1. 터미널 직접 실행 (패널/farm 없이 독립 실행, 저장 경로: <code>${esc(info.modelDir)}/</code>)</b><button type="button" class="small primary" data-act="cli-copy-text" data-cli="${esc(cmd)}">명령어 복사</button></div>
      <pre class="cliCode">${esc(cmd)}</pre>
    </div>
    <div class="cliBlock">
      <div class="cliBlockHead"><b>2. 설정 및 경로 검증만 실행 (Dry-Run, 훈련 미시작)</b><button type="button" class="small" data-act="cli-copy-text" data-cli="${esc(dryCmd)}">명령어 복사</button></div>
      <pre class="cliCode">${esc(dryCmd)}</pre>
    </div>
    <div class="cliBlock">
      <div class="cliBlockHead"><b>3. 로컬 백그라운드 Farm으로 전송 (웹 작업 목록 동기화)</b><button type="button" class="small" data-act="cli-copy-text" data-cli="${esc(dispatchCmd)}">명령어 복사</button></div>
      <pre class="cliCode">${esc(dispatchCmd)}</pre>
    </div>
    <p class="dim" style="margin-top:10px"><code>kart-train/</code> 폴더에서 실행하세요. <code>python kart_train.py guide</code>로 전략 가이드를 볼 수 있으며 <code>catalog</code>, <code>models list</code>, <code>merge-lora</code>, <code>eval</code> 명령어도 지원합니다.</p>
  `, true);
  const dialog = $("#cliPreviewDialog");
  if (dialog && !dialog.open) dialog.showModal();
}

function copyCliText(text) {
  if (!text) return;
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).then(
      () => note(true, "CLI 훈련 명령어를 클립보드에 복사했습니다."),
      () => note(true, "위 코드 블록을 직접 선택해 복사하세요."),
    );
  } else {
    note(true, "CLI 훈련 명령어가 생성되었습니다.");
  }
}

function setTrainMode(mode, remember = false) {
  S.trainMode = ["single", "base", "lora"].includes(mode) ? mode : "single";
  if (remember) localStorage.setItem("panel.trainMode", S.trainMode);
  if (document.body) document.body.dataset.trainMode = S.trainMode;
  for (const button of document.querySelectorAll("button[data-train-mode]")) {
    const on = button.dataset.trainMode === S.trainMode;
    button.setAttribute("aria-pressed", String(on));
    button.classList.toggle("on", on);
  }
  const isSingle = S.trainMode === "single";
  const isBase = S.trainMode === "base";
  const isLora = S.trainMode === "lora";
  if ($("#baseModePanel")) $("#baseModePanel").hidden = !isBase;
  if ($("#loraModePanel")) $("#loraModePanel").hidden = !isLora;
  if ($("#importBaseModelButton")) $("#importBaseModelButton").hidden = !isLora;
  if ($("#importModelButton")) $("#importModelButton").hidden = !isSingle;
  if ($("#taskLevelBar")) $("#taskLevelBar").hidden = !isSingle;
  if ($("#newTaskTitle")) {
    $("#newTaskTitle").textContent = isBase ? "베이스 모델 훈련 (다중 조합)" : isLora ? "LoRA 경량 미세조정" : "새 훈련 작업";
  }
  if ($("#newTaskLead")) {
    $("#newTaskLead").textContent = isBase
      ? "다중 트랙, 카트, 튜닝 프리셋, 플라잉 펫을 묶어 범용 베이스 모델을 사전학습하고 models/<이름>/에 저장합니다."
      : isLora
        ? "베이스 모델에서 특정 트랙/카트/튜닝/플라잉 펫으로 미세조정하며 *_lora.pt와 병합된 best.pt를 함께 저장합니다."
        : (S.taskLevel === "novice"
            ? "3단계로 바로 시작: 트랙 선택 → 카트 선택 → 훈련 시작."
            : "트랙과 카트를 선택한 뒤 바로 훈련을 시작하세요.");
  }
  renderStorageHint();
  renderModeStudio();
  if (isBase) void requestCohortPreview();
}

function localCohortSummary(draft) {
  const t = Math.max(0, (draft.tracks || []).length);
  const k = Math.max(0, (draft.karts || []).length);
  const b = Math.max(1, (draft.buildPresets || []).length);
  const p = Math.max(1, (draft.flyingPets || []).length);
  const custom = (draft.customLoadouts || []).length;
  const ex = (draft.excludedKeys || []).length;
  return {
    totalEntries: Math.max(0, t * k * b * p + custom - ex),
    tracksCount: t,
    kartsCount: k,
    buildsCount: b,
    petsCount: p,
    entries: [],
    warnings: [],
    localEstimate: true,
  };
}

async function requestCohortPreview() {
  const b = ensureBaseDraft();
  const payload = {
    mode: b.mode,
    speedVersion: b.speedVersion,
    speedTier: b.speedTier,
    tracks: b.tracks,
    karts: b.karts,
    buildPresets: b.buildPresets,
    flyingPets: b.flyingPets,
    customLoadouts: b.customLoadouts,
    excludedKeys: b.excludedKeys,
  };
  const key = JSON.stringify(payload);
  if (S.cohortPreviewKey === key && S.cohortPreview && !S.cohortPreview.localEstimate) return;
  S.cohortPreviewKey = key;
  S.cohortPreviewBusy = true;
  if (typeof fetch !== "function") {
    S.cohortPreview = localCohortSummary(b);
    S.cohortPreviewBusy = false;
    renderBaseStudio();
    return;
  }
  try {
    const resp = await fetch("/api/cohort-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await resp.json().catch(() => ({}));
    if (S.cohortPreviewKey !== key) return;
    S.cohortPreview = (resp.ok && result.ok && result.cohort) ? result.cohort : localCohortSummary(b);
  } catch {
    if (S.cohortPreviewKey === key) S.cohortPreview = localCohortSummary(b);
  } finally {
    if (S.cohortPreviewKey === key) {
      S.cohortPreviewBusy = false;
      renderBaseStudio();
    }
  }
}

function modeWorkerSelectHTML(id, currentMachine) {
  const machines = panelMachines(S.o || { machines: [] }).filter(m => m.approved && m.online);
  const picked = machines.some(m => m.name === currentMachine) ? currentMachine : (machines.find(m => freeSlots(m) > 0) || machines[0])?.name || "";
  const opts = machines.map(m => `<option value="${esc(m.name)}"${m.name === picked ? " selected" : ""}>${esc(workerAddress(m) || "로컬")} · ${esc(m.name)} (${freeSlots(m) > 0 ? `${freeSlots(m)} 슬롯 여유` : "대기열"})</option>`).join("")
    || '<option value="">로컬 워커 오프라인 (우측 상단 CLI로 터미널 실행 가능)</option>';
  return { picked, html: `<select id="${id}">${opts}</select>` };
}

function speedOptionsHTML(version, tier) {
  return Object.entries(SPEED_TIERS).map(([ver, groups]) =>
    `<optgroup label="${esc(speedVersionLabel(ver))}">${groups.flatMap(g => g.tiers.map(([val, lbl]) =>
      `<option value="${esc(`${ver}:${val}`)}"${ver === version && val === tier ? " selected" : ""}>${esc(g.label)} · ${esc(lbl)}</option>`
    )).join("")}</optgroup>`).join("");
}

function baseStrategyAdviceHTML(b, preview) {
  const isFoundation = String(b.arch || "").startsWith("foundation_");
  const distinctVeh = Math.max(1, (b.karts || []).length) * Math.max(1, (b.buildPresets || []).length) * Math.max(1, (b.flyingPets || []).length) + (b.customLoadouts || []).length;
  const tips = [];
  let warn = false;
  if (b.arch === "mlp_82") {
    warn = true;
    tips.push("현재 경량 <code>mlp_82</code>(0.18M)는 용량이 작아 다중 트랙 사전학습 시 과소적합될 수 있습니다. <b>foundation_base</b>(일반화 최고) 또는 <b>mlp_82_wide</b>(오프라인 웹 AI 드라이버용)를 권장합니다.");
  } else if (isFoundation && distinctVeh < 2) {
    warn = true;
    tips.push("현재 Foundation 베이스 모델에 <b>1가지 차량/튜닝/펫 조합</b>만 포함되어 있습니다. 84차원 물리 정규화(<code>VehPhysNormalizer</code>)를 위해 <code>순정 카트 + 풀 튜닝 세트</code> 또는 2대 이상의 카트를 선택하는 것을 권장합니다.");
  } else if (isFoundation) {
    tips.push(`<b>${esc(b.arch)}</b> 선택됨(9464차원 이중 BEV + 84차원 차량 물리 + PopArt 듀얼 Critic): 트랙 ${preview.tracksCount}개 × 차량/펫 ${distinctVeh}종 조합으로 자동 정규화 후 학습합니다.`);
  } else {
    tips.push(`<b>${esc(b.arch)}</b> 선택됨: 처리 속도가 빠르고 VRAM을 절약합니다. 복층/점프 트랙 BEV 인식과 신규 카트/플라잉 펫 물리 적응이 필요하면 <b>foundation_base</b>를 권장합니다.`);
  }
  if (preview.totalEntries > 64) {
    tips.push(`총 <b>${preview.totalEntries}개 조합</b>이 전개됩니다. 모든 조합을 충분히 학습하려면 훈련 시간 8~16시간 이상, 로테이션 주기 <code>4~6</code>라운드를 권장합니다.`);
  }
  const quickBtns = [
    !isFoundation ? '<button type="button" class="small primary" data-act="base-apply-recipe" data-recipe="foundation_recommended">Foundation 권장 레시피 원클릭 적용</button>' : '<button type="button" class="small" data-act="base-apply-recipe" data-recipe="foundation_recommended">권장 멀티 트랙/카트 레시피로 초기화</button>',
  ].join("");
  return `
    <details class="strategyGuide" open>
      <summary><span><b>베이스 모델 및 매트릭스 구성 전략</b> · 백본, 트랙 구성 및 카트/펫 선택 가이드</span><small>클릭하여 접기 / 펼치기</small></summary>
      <div class="strategyBody">
        <div class="strategyAdvice${warn ? " warn" : ""}">
          <span><b>현재 설정 진단: </b>${tips.join(" ")}</span>
          <span class="strategyActions">${quickBtns}</span>
        </div>
        <div class="strategyGrid">
          <div class="strategyCard">
            <div class="strategyHead"><b>1. 백본 아키텍처 선택 (하드웨어·용도별)</b></div>
            <ul>
              <li><b>foundation_base (18.1M · 9464차원 · 권장)</b>: 이중 24×13 BEV + 84차원 차량/펫 물리 조건 + 32프레임 이력. <b>8 GB VRAM에서 원활하게 훈련 가능</b>.</li>
              <li><b>foundation_xl (56.6M · 9464차원 플래그십)</b>: 8×512 Actor + 1024 Critic. <b>16 GB 이상 VRAM</b>, 20개 이상 트랙 장시간(12~48시간) 대규모 사전학습용.</li>
              <li><b>pro_137 / pro_137_xl (137차원)</b>: BEV 연산 부담이 없어 샘플링 속도가 가장 빠름. 일반 평면 스피드 트랙 고속 사전학습에 적합.</li>
              <li><b>mlp_82_wide (82차원 대용량 MLP)</b>: 모델을 웹 오프라인 게임 AI 드라이버로 직접 내보내 실시간 주행시킬 때 사용.</li>
            </ul>
          </div>
          <div class="strategyCard">
            <div class="strategyHead"><b>2. 조합 매트릭스 권장 배합 (핵심 위주)</b></div>
            <ul>
              <li><b>트랙 다양성 (6~16개 권장)</b>: 고속 코너(<code>village_R01</code>), 분기 지름길(<code>forest_I02</code>), 복층/레일(<code>mine_R01</code>), 기믹(<code>factory_I07</code>)을 고루 포함.</li>
              <li><b>카트 + 튜닝 양극단 구성</b>: 세대별 대표 카트 3~8대와 <b>순정 카트 + 풀 튜닝 세트</b> 2가지만 선택해도 물리 인코더가 중간 수치를 자연스럽게 학습합니다.</li>
              <li><b>플라잉 펫 대표 샘플링</b>: <b>없음(#0) + 인기 플라잉 펫 3~5종</b>만 포함하고 세부 펫 적응은 LoRA에 맡기는 것이 효율적입니다.</li>
              <li><b>슬롯 및 로테이션</b>: 8 GB VRAM은 <code>슬롯 4 / 로테이션 5</code>, 16 GB 이상은 <code>슬롯 6~8</code> 권장.</li>
            </ul>
          </div>
        </div>
      </div>
    </details>
  `;
}

function loraStrategyAdviceHTML(l, chosenBase) {
  const baseArch = chosenBase?.arch || "";
  const isFoundationBase = baseArch.startsWith("foundation_");
  const isFoundationScope = String(l.loraScope || "").startsWith("foundation_");
  let warn = false;
  let msg = "";
  if (!chosenBase) {
    warn = true;
    msg = "먼저 아래에서 베이스 모델을 선택하거나 가져오세요. <b>베이스 모델과 미세조정 대상은 같은 경기 모드(개인전/팀전)와 속도 채널을 유지</b>해야 합니다.";
  } else if (!isFoundationBase && isFoundationScope) {
    warn = true;
    msg = `현재 베이스 모델(<b>${esc(baseArch)}</b>)은 Foundation 전용 <code>${esc(l.loraScope)}</code>을 지원하지 않습니다. <b>actor_only(권장)</b>, <code>actor_and_heads</code> 또는 <code>all</code>을 선택하세요.`;
  } else if (isFoundationBase && !isFoundationScope) {
    msg = `<b>${esc(baseArch)}</b> 베이스 모델입니다. 단일 트랙 기록 단축은 <b>foundation_track</b>, 신규 카트/튜닝/플라잉 펫 적응은 <b>foundation_full_adapt</b>를 권장합니다.`;
  } else if (isFoundationBase && l.loraScope === "foundation_track") {
    msg = `<b>Foundation 단일 트랙 기록 단축 프리셋</b>(<code>foundation_track</code>, r=${l.loraRank}, α=${l.loraAlpha}): 초반 2라운드 Critic 워밍업 후 어텐션/FFN을 미세조정합니다. 새로운 카트/펫은 <code>foundation_full_adapt</code>를 사용하세요.`;
  } else if (isFoundationBase && l.loraScope === "foundation_full_adapt") {
    msg = `<b>Foundation 신규 카트/플라잉 펫 전체 적응 프리셋</b>(<code>foundation_full_adapt</code>, r=${l.loraRank}): 전층 FiLM 및 물리 인코더 말단(r=8)까지 미세조정합니다.`;
  } else {
    msg = `베이스 모델 <b>${esc(baseArch)}</b> + <code>${esc(l.loraScope)}</code>(r=${l.loraRank}, α=${l.loraAlpha}): 단일 트랙은 0.5~2시간 권장. 다중 목표 미세조정 시 <code>r = 32</code>, 학습률 <code>0.0003</code>을 권장합니다.`;
  }
  const quickBtns = isFoundationBase
    ? `<button type="button" class="small${l.loraScope === "foundation_track" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="fnd_track">단일 트랙 기록 단축 (foundation_track)</button><button type="button" class="small${l.loraScope === "foundation_full_adapt" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="fnd_full">신규 카트/플라잉 펫 (foundation_full_adapt)</button>`
    : `<button type="button" class="small${l.loraScope === "actor_only" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="pro_track">안정형 (actor_only · r=16)</button><button type="button" class="small${l.loraScope === "all" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="pro_full">대규모 전이형 (all · r=16)</button>`;

  return `
    <details class="strategyGuide" open>
      <summary><span><b>LoRA 미세조정 전략 가이드</b> · 적용 범위(Scope), Rank 및 학습률 선택 기준</span><small>클릭하여 접기 / 펼치기</small></summary>
      <div class="strategyBody">
        <div class="strategyAdvice${warn ? " warn" : ""}">
          <span><b>현재 미세조정 진단: </b>${msg}</span>
          <span class="strategyActions">${quickBtns}</span>
        </div>
        <div class="strategyGrid">
          <div class="strategyCard">
            <div class="strategyHead"><b>1. 적용 범위 (Scope) 선택 기준</b></div>
            <ul>
              <li><b>foundation_track (Foundation 단일 트랙 권장)</b>: 카트/펫이 베이스와 비슷할 때 사용. 전층 <code>QKVO</code> + 후반 <code>SwiGLU</code> + 액션 헤드만 미세조정하며 2라운드 Critic 워밍업을 포함합니다.</li>
              <li><b>foundation_full_adapt (신규 카트/튜닝/플라잉 펫)</b>: 베이스에 없던 새 카트나 펫으로 전이할 때 사용. 전층 <code>FiLM</code>과 물리 인코더 말단(r=8)까지 함께 적응합니다.</li>
              <li><b>actor_only (Pro / 대용량 MLP 기본 권장)</b>: 정책 분기만 조정해 과적합에 가장 안정적입니다. 큰 폭의 카트 변경 시 <code>actor_and_heads</code> 또는 <code>all</code>을 선택하세요.</li>
            </ul>
          </div>
          <div class="strategyCard">
            <div class="strategyHead"><b>2. Rank, 학습률 및 이중 출력 활용</b></div>
            <ul>
              <li><b>단일 트랙/카트 기록 단축</b>: <code>r = 16, α = 32, lr = 0.0005</code>, <b>0.5~2시간</b> 내 수렴.</li>
              <li><b>세밀한 조정 / 다중 목표</b>: 미세 라인 단축은 <code>r = 8, lr = 0.0003</code>, 3~5개 다중 트랙 미세조정은 <code>r = 32, α = 64, lr = 0.0003</code> 권장.</li>
              <li><b>규칙 일치 및 이중 출력</b>: 속도 버전과 개인/팀전 모드를 베이스와 맞추세요. 완료 시 경량 <code>best_lora.pt</code>와 병합된 <code>best.pt</code>(KSV/키입력 바로 출력)가 함께 저장됩니다.</li>
            </ul>
          </div>
        </div>
      </div>
    </details>
  `;
}

function renderBaseStudio() {
  const host = $("#baseModePanel");
  if (!host || S.trainMode !== "base") return;
  const b = ensureBaseDraft();
  const backbones = backbonesCatalog();
  const presets = buildPresetsCatalog();
  const preview = S.cohortPreview || localCohortSummary(b);
  const { picked, html: machineSelect } = modeWorkerSelectHTML("baseMachineSelect", b.machine);
  b.machine = picked || null;
  const storage = storagePathsPreview("base");

  const trackNameOf = tid => {
    const row = (S.o?.maps || S.staticCatalog?.maps || []).find(m => m.track === tid);
    return row ? trackDisplayName(row) : tid;
  };
  const kartNameOf = kid => {
    const row = (S.o?.karts || S.staticCatalog?.karts || []).find(k => k.id === Number(kid));
    return row ? `${row.name} (#${kid})` : `#${kid}`;
  };

  const trackChips = b.tracks.slice(0, 12).map(t => `<span class="matrixChip">${esc(trackNameOf(t))} <button type="button" data-act="base-remove-track" data-val="${esc(t)}" aria-label="${esc(t)} 제거">×</button></span>`).join("")
    + (b.tracks.length > 12 ? `<span class="matrixChip dim">+${b.tracks.length - 12}개 트랙</span>` : "");
  const kartChips = b.karts.slice(0, 12).map(k => `<span class="matrixChip">${esc(kartNameOf(k))} <button type="button" data-act="base-remove-kart" data-val="${k}" aria-label="카트 ${k} 제거">×</button></span>`).join("")
    + (b.karts.length > 12 ? `<span class="matrixChip dim">+${b.karts.length - 12}대 카트</span>` : "");
  const petChips = b.flyingPets.slice(0, 12).map(p => `<span class="matrixChip">${esc(p === 0 ? "플라잉 펫 없음 (#0)" : `#${p} ${petShortName(p)}`)} <button type="button" data-act="base-remove-pet" data-val="${p}" aria-label="플라잉 펫 ${p} 제거">×</button></span>`).join("")
    + (b.flyingPets.length > 12 ? `<span class="matrixChip dim">+${b.flyingPets.length - 12}종 펫</span>` : "");

  const presetChecks = presets.map(p => `<label class="presetPill" title="${esc(p.description)}"><input type="checkbox" data-base-preset="${esc(p.id)}"${b.buildPresets.includes(p.id) ? " checked" : ""}><span><b>${esc(p.label)}</b><small>${esc(p.description)}</small></span></label>`).join("");

  const customRows = (b.customLoadouts || []).map((item, idx) =>
    `<div class="customLoadoutRow"><span><b>${esc(trackNameOf(item.track))}</b> · ${esc(kartNameOf(item.kart))} · 튜닝=${esc(item.build || "순정")} · 펫=${esc(item.pet ? petShortName(item.pet) : "없음")} · 가중치 ${item.weight || 1}</span><button type="button" class="small danger" data-act="base-custom-del" data-idx="${idx}">삭제</button></div>`
  ).join("");

  const sampleRows = (preview.entries || []).slice(0, 16).map(e =>
    `<tr><td>${esc(e.trackName || e.track)}</td><td>${esc(e.kartName || `#${e.kart}`)}</td><td>${esc(e.buildLabel === "原装" || !e.buildLabel ? "순정" : e.buildLabel)}</td><td>${esc(e.petName === "플라잉 펫 없음" || !e.petName ? "플라잉 펫 없음" : e.petName)}</td><td class="num">${(Number(e.prob || 0) * 100).toFixed(1)}%</td><td><button type="button" class="small" data-act="base-exclude-key" data-key="${esc(e.key)}">제외</button></td></tr>`
  ).join("");

  put("baseModePanel", `
    ${baseStrategyAdviceHTML(b, preview)}
    <div class="modeSection">
      <div class="modeSectionHead"><h3>1. 베이스 모델 이름 및 백본 아키텍처</h3><span class="dim">다중 베이스 모델 확장을 지원하며 하위 LoRA는 <code>${esc(storage.modelDir)}/loras/</code>에 자동 저장됩니다</span></div>
      <div class="modeFields">
        <label class="field"><b>베이스 모델 이름 (비워두면 자동 생성)</b><input id="baseNameInput" maxlength="60" value="${esc(b.name)}" placeholder="예: pro_speed_v1"><span>저장 경로: ${esc(storage.modelDir)}/</span></label>
        <label class="field"><b>백본 아키텍처</b><select id="baseArchSelect">${backbones.map(row => `<option value="${esc(row.id)}"${row.id === b.arch ? " selected" : ""}>${esc(row.label)}  · ${row.obsDim}차원</option>`).join("")}</select><span>${esc(backbones.find(r => r.id === b.arch)?.description || "")}</span></label>
        <label class="field"><b>훈련 시간 (시간)</b><input type="number" id="baseHoursInput" min="0.05" max="72" step="0.5" value="${esc(b.hours)}"><span>4~24시간 권장 (언제든 이어서 훈련 가능)</span></label>
        <label class="field"><b>로컬 실행 위치</b>${machineSelect}<span>온라인 워커가 자동으로 패키징해 models/에 동기화합니다</span></label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead"><h3>2. 배치 조합 매트릭스 (트랙 × 카트 × 튜닝 × 플라잉 펫)</h3><span class="dim">모든 조합을 자동 전개하며 카트 세대에 맞춰 파츠·큐브를 자동 적용합니다</span></div>
      <div class="matrixGrid">
        <div class="matrixCard">
          <div class="matrixCardHead"><b>트랙 (${b.tracks.length}개 선택)</b><div class="matrixQuick"><button type="button" class="small" data-act="base-quick-tracks" data-preset="popular">인기 8트랙</button><button type="button" class="small" data-act="base-quick-tracks" data-preset="speed">전체 스피드</button><button type="button" class="small primary" data-act="batch-open" data-target="base" data-kind="tracks">트랙 다중 선택…</button></div></div>
          <div class="matrixChips">${trackChips || '<span class="dim">선택된 트랙 없음</span>'}</div>
        </div>
        <div class="matrixCard">
          <div class="matrixCardHead"><b>카트 (${b.karts.length}대 선택)</b><div class="matrixQuick"><button type="button" class="small" data-act="base-quick-karts" data-preset="stock0">연습 카트</button><button type="button" class="small" data-act="base-quick-karts" data-preset="generations">세대별 대표</button><button type="button" class="small primary" data-act="batch-open" data-target="base" data-kind="karts">카트 다중 선택…</button></div></div>
          <div class="matrixChips">${kartChips || '<span class="dim">선택된 카트 없음</span>'}</div>
        </div>
        <div class="matrixCard wide">
          <div class="matrixCardHead"><b>튜닝 프리셋 (${b.buildPresets.length}개 선택)</b><span class="dim">해당 튜닝을 지원하지 않는 구세대 카트는 자동 건너뜁니다</span></div>
          <div class="presetGrid">${presetChecks}</div>
        </div>
        <div class="matrixCard wide">
          <div class="matrixCardHead"><b>플라잉 펫 (${b.flyingPets.length}종 선택 · 126종 물리 구현)</b><div class="matrixQuick"><button type="button" class="small" data-act="base-quick-pets" data-preset="none">플라잉 펫 없음만</button><button type="button" class="small" data-act="base-quick-pets" data-preset="top">인기 플라잉 펫</button><button type="button" class="small primary" data-act="batch-open" data-target="base" data-kind="pets">플라잉 펫 다중 선택…</button></div></div>
          <div class="matrixChips">${petChips || '<span class="dim">기본 (없음)</span>'}</div>
        </div>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead"><h3>3. 커스텀 조합 및 스케줄 파라미터</h3><span class="dim">매트릭스 외에 특정 조합(커스텀 튜닝 코드/샘플링 가중치)을 직접 추가하거나 아래 미리보기에서 개별 제외할 수 있습니다</span></div>
      <div class="customAddBar">
        <input id="baseCustomTrack" value="${esc(b.customTrack)}" placeholder="트랙 ID (예: village_R01)" aria-label="커스텀 트랙">
        <input type="number" id="baseCustomKart" value="${esc(b.customKart)}" min="0" placeholder="카트 ID" aria-label="커스텀 카트">
        <input id="baseCustomBuild" value="${esc(b.customBuild)}" placeholder="튜닝 코드 (비워두면 순정)" aria-label="커스텀 튜닝 코드">
        <input type="number" id="baseCustomPet" value="${esc(b.customPet)}" min="0" placeholder="플라잉 펫 ID (0=없음)" aria-label="커스텀 플라잉 펫">
        <input type="number" id="baseCustomWeight" value="${esc(b.customWeight)}" min="0.1" max="10" step="0.5" placeholder="가중치" aria-label="샘플링 가중치">
        <button type="button" class="small" data-act="base-custom-add">조합 추가</button>
      </div>
      ${customRows ? `<div class="customLoadoutList">${customRows}</div>` : ""}
      <div class="modeFields compact" style="margin-top:10px">
        <label class="field"><b>경기 모드</b><select id="baseModeSelect"><option value="个人"${b.mode === "个人" ? " selected" : ""}>개인전</option><option value="组队"${b.mode === "组队" ? " selected" : ""}>팀전 (팀 부스터)</option></select></label>
        <label class="field"><b>속도 버전</b><select id="baseSpeedSelect">${speedOptionsHTML(b.speedVersion, b.speedTier)}</select></label>
        <label class="field"><b>조작 빈도</b><select id="baseFreqSelect">${TASK_FREQUENCIES.map(r => `<option value="${r.value}"${r.value === b.freq ? " selected" : ""}>${esc(taskFrequencyLabel(r))}</option>`).join("")}</select></label>
        <label class="field"><b>동시 활성 슬롯 / 로테이션 주기</b><div class="inlinePair"><input type="number" id="baseSlotsInput" min="1" max="16" value="${esc(b.maxActiveSlots)}" title="동시에 활성화되는 물리 환경 슬롯 수"><input type="number" id="baseRotateInput" min="1" max="100" value="${esc(b.rotateEvery)}" title="트랙/카트 조합을 교체하는 라운드 주기"></div></label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead">
        <h3>4. 조합 매트릭스 실시간 미리보기 (총 ${preview.totalEntries}조합: 트랙 ${preview.tracksCount} × 카트 ${preview.kartsCount} × 튜닝 ${preview.buildsCount} × 펫 ${preview.petsCount})</h3>
        <div class="row">
          ${(b.excludedKeys || []).length ? `<button type="button" class="small" data-act="base-clear-excludes">제외 항목 복원 (${b.excludedKeys.length})</button>` : ""}
          <button type="button" class="small" data-act="base-preview-refresh" ${S.cohortPreviewBusy ? "disabled" : ""}>${S.cohortPreviewBusy ? "계산 중…" : "미리보기 새로고침"}</button>
        </div>
      </div>
      ${(preview.warnings || []).length ? `<p class="warnText" style="margin:0 0 8px">${esc(preview.warnings.join("; "))}</p>` : ""}
      ${sampleRows ? `<div class="cohortTableWrap"><table class="cohortTable"><thead><tr><th>트랙</th><th>카트</th><th>튜닝</th><th>플라잉 펫</th><th class="num">샘플링 비중</th><th>작업</th></tr></thead><tbody>${sampleRows}</tbody></table></div>` : '<p class="dim">"미리보기 새로고침"을 누르거나 트랙/카트를 선택하면 전체 목록이 표시됩니다.</p>'}
      <div class="modeSubmitBar">
        <div class="dim">출력 경로: <code>${esc(storage.modelDir)}/</code> (가중치) · <code>${esc(storage.outputDir)}/</code> (로그/곡선/매트릭스)</div>
        <div class="row">
          <button type="button" data-act="cli-open">명령줄 · CLI</button>
          <button type="button" class="primary modeSubmitBtn" id="baseStartButton" data-act="base-submit" ${!b.machine || preview.totalEntries <= 0 ? "disabled" : ""}>베이스 모델 훈련 시작 (${preview.totalEntries}조합)</button>
        </div>
      </div>
    </div>
  `);
}

function renderLoraStudio() {
  const host = $("#loraModePanel");
  if (!host || S.trainMode !== "lora") return;
  const l = ensureLoraDraft();
  const bases = baseModelsList();
  const chosenBase = bases.find(row => row.name === l.baseModel) || null;
  const { picked, html: machineSelect } = modeWorkerSelectHTML("loraMachineSelect", l.machine);
  l.machine = picked || null;
  const storage = storagePathsPreview("lora");
  const maps = (S.o?.maps || S.staticCatalog?.maps || []).filter(m => m.trainable);
  const karts = S.o?.karts || S.staticCatalog?.karts || [];
  const pets = flyingPetsCatalog().length ? flyingPetsCatalog() : [{ id: 0, name: "플라잉 펫 없음 (기본)", summary: "" }];

  const baseOptions = bases.map(row => {
    const tag = row.kind === "base" ? "베이스" : "단일 모델";
    const info = row.cohortSummary ? ` · ${row.cohortSummary.totalEntries}조합` : "";
    return `<option value="${esc(row.name)}"${row.name === l.baseModel ? " selected" : ""}>[${tag}] ${esc(row.name)} · ${esc(row.arch)}${info}</option>`;
  }).join("") || '<option value="">사용 가능한 베이스 모델이 없습니다 (먼저 훈련하거나 우측 상단에서 PT를 가져오세요)</option>';

  const targetSection = l.multiTarget ? `
    <div class="matrixGrid">
      <div class="matrixCard">
        <div class="matrixCardHead"><b>다중 대상 트랙 (${l.tracks.length}개 선택)</b><button type="button" class="small primary" data-act="batch-open" data-target="lora" data-kind="tracks">트랙 선택…</button></div>
        <div class="matrixChips">${l.tracks.map(t => `<span class="matrixChip">${esc(t)}</span>`).join("") || '<span class="dim">미선택</span>'}</div>
      </div>
      <div class="matrixCard">
        <div class="matrixCardHead"><b>다중 대상 카트 (${l.karts.length}대 선택)</b><button type="button" class="small primary" data-act="batch-open" data-target="lora" data-kind="karts">카트 선택…</button></div>
        <div class="matrixChips">${l.karts.map(k => `<span class="matrixChip">#${k}</span>`).join("") || '<span class="dim">미선택</span>'}</div>
      </div>
      <div class="matrixCard wide">
        <div class="matrixCardHead"><b>다중 대상 플라잉 펫 (${l.flyingPets.length}종 선택)</b><button type="button" class="small primary" data-act="batch-open" data-target="lora" data-kind="pets">플라잉 펫 선택…</button></div>
        <div class="matrixChips">${l.flyingPets.map(p => `<span class="matrixChip">${esc(p ? `#${p} ${petShortName(p)}` : "플라잉 펫 없음")}</span>`).join("")}</div>
      </div>
    </div>
  ` : `
    <div class="modeFields">
      <label class="field"><b>대상 트랙</b><select id="loraTrackSelect">${maps.map(m => `<option value="${esc(m.track)}"${m.track === l.track ? " selected" : ""}>${esc(trackDisplayName(m))} (${esc(m.track)})</option>`).join("") || `<option value="${esc(l.track)}">${esc(l.track)}</option>`}</select></label>
      <label class="field"><b>대상 카트</b><select id="loraKartSelect">${karts.slice(0, 400).map(k => `<option value="${k.id}"${k.id === Number(l.kart) ? " selected" : ""}>#${k.id} ${esc(k.name)}</option>`).join("") || `<option value="${l.kart}">#${l.kart}</option>`}</select></label>
      <label class="field"><b>대상 튜닝 코드 (비워두면 순정)</b><input id="loraBuildInput" value="${esc(l.build)}" placeholder="비워두면 순정 (튜닝 코드 입력 또는 아래 동기화 클릭)"><span><button type="button" class="small" data-act="lora-sync-single" style="margin-top:4px">단일 트랙에서 선택한 트랙/카트/튜닝/플라잉 펫 동기화</button></span></label>
      <label class="field"><b>대상 플라잉 펫</b><select id="loraPetSelect">${pets.map(p => `<option value="${p.id}"${p.id === Number(l.pet) ? " selected" : ""}>${p.id === 0 ? "플라잉 펫 없음 (기본)" : `#${p.id} ${esc(p.name)}${p.summary ? ` · ${esc(p.summary)}` : ""}`}</option>`).join("")}</select></label>
    </div>
  `;

  const isFoundationBase = Boolean(chosenBase?.arch?.startsWith("foundation_"));
  if (chosenBase && !isFoundationBase && String(l.loraScope || "").startsWith("foundation_")) {
    l.loraScope = "actor_only";
  }

  put("loraModePanel", `
    ${loraStrategyAdviceHTML(l, chosenBase)}
    <div class="modeSection">
      <div class="modeSectionHead">
        <h3>1. 베이스 모델 선택</h3>
        <div class="row">
          <button type="button" class="small" data-act="lora-refresh-bases">목록 새로고침</button>
          <button type="button" class="small" data-act="import-base-model">외부 베이스 모델 가져오기 · PT</button>
        </div>
      </div>
      <div class="modeFields">
        <label class="field wide"><b>베이스 모델 선택 (아키텍처 자동 인식)</b><select id="loraBaseSelect">${baseOptions}</select>
          <span>${chosenBase ? `아키텍처: <b>${esc(chosenBase.arch)}</b> · 경로: <code>${esc(chosenBase.modelDir)}/</code> · 하위 LoRA ${chosenBase.lorasCount || 0}개` : "베이스 모델이 선택되지 않았습니다. 훈련된 베이스 모델이나 단일 모델을 시작점으로 사용할 수 있습니다."}</span>
        </label>
        <label class="field"><b>LoRA 이름 (비워두면 자동 생성)</b><input id="loraNameInput" maxlength="60" value="${esc(l.name)}" placeholder="예: r01_pet1_r16"><span>하위 저장 경로: <code>${esc(storage.modelDir)}/</code></span></label>
        <label class="field"><b>로컬 실행 위치</b>${machineSelect}</label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead">
        <h3>2. 미세조정 대상 (기본 단일 목표 / 소규모 다중 목표)</h3>
        <label class="row" style="font-size:12.5px;cursor:pointer"><input type="checkbox" id="loraMultiToggle"${l.multiTarget ? " checked" : ""}><span>소규모 다중 목표 미세조정 사용</span></label>
      </div>
      ${targetSection}
      <div class="modeFields compact" style="margin-top:10px">
        <label class="field"><b>경기 모드</b><select id="loraModeSelect"><option value="个人"${l.mode === "个人" ? " selected" : ""}>개인전</option><option value="组队"${l.mode === "组队" ? " selected" : ""}>팀전 (팀 부스터)</option></select></label>
        <label class="field"><b>속도 버전</b><select id="loraSpeedSelect">${speedOptionsHTML(l.speedVersion, l.speedTier)}</select></label>
        <label class="field"><b>조작 빈도</b><select id="loraFreqSelect">${TASK_FREQUENCIES.map(r => `<option value="${r.value}"${r.value === l.freq ? " selected" : ""}>${esc(taskFrequencyLabel(r))}</option>`).join("")}</select></label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead"><h3>3. LoRA Rank, 적용 범위 및 출력 설정</h3><span class="dim">경량 <code>best_lora.pt</code>와 병합된 <code>best.pt</code>(KSV / 키입력 / AI 드라이버 바로 사용)를 함께 저장</span></div>
      <div class="modeFields">
        <label class="field"><b>LoRA Rank (r)</b><select id="loraRankSelect">${[4, 8, 16, 32, 64].map(r => `<option value="${r}"${r === Number(l.loraRank) ? " selected" : ""}>r = ${r}${r === 16 ? " (권장)" : ""}</option>`).join("")}</select></label>
        <label class="field"><b>스케일링 계수 (Alpha α)</b><input type="number" id="loraAlphaInput" min="1" max="256" step="1" value="${esc(l.loraAlpha)}"><span>기본값: 2 × rank</span></label>
        <label class="field"><b>적용 범위 (Scope)</b><select id="loraScopeSelect">${LORA_SCOPES.map(s => {
          const incompatible = Boolean(chosenBase && !isFoundationBase && s.id.startsWith("foundation_"));
          return `<option value="${esc(s.id)}"${s.id === l.loraScope ? " selected" : ""}${incompatible ? " disabled" : ""}>${esc(s.label)}${incompatible ? " (Foundation 베이스 전용)" : ""}</option>`;
        }).join("")}</select><span>${esc(LORA_SCOPES.find(s => s.id === l.loraScope)?.desc || "")}</span></label>
        <label class="field"><b>학습률 / 시간 (시간)</b><div class="inlinePair"><input type="number" id="loraLrInput" min="0.00001" max="0.01" step="0.0001" value="${esc(l.lr)}" title="LoRA 학습률"><input type="number" id="loraHoursInput" min="0.05" max="24" step="0.25" value="${esc(l.hours)}" title="훈련 시간 (시간)"></div></label>
      </div>
      <div class="modeSubmitBar">
        <div class="dim">하위 경로: <code>${esc(storage.modelDir)}/</code> · 출력: <code>${esc(storage.outputDir)}/</code></div>
        <div class="row">
          <button type="button" data-act="cli-open">명령줄 · CLI</button>
          <button type="button" class="primary modeSubmitBtn" id="loraStartButton" data-act="lora-submit" ${!l.machine || !l.baseModel ? "disabled" : ""}>LoRA 미세조정 시작</button>
        </div>
      </div>
    </div>
  `);
}

function renderModeStudio() {
  renderStorageHint();
  if (S.trainMode === "base") renderBaseStudio();
  else if (S.trainMode === "lora") renderLoraStudio();
}

async function refreshBaseModels() {
  try {
    const data = await get("/api/base-models");
    if (S.o && Array.isArray(data.baseModels)) S.o.baseModels = data.baseModels;
    renderLoraStudio();
    note(true, `베이스 모델 목록을 새로고침했습니다 (사용 가능 ${(data.baseModels || []).length}개).`);
  } catch (error) {
    note(false, "베이스 모델 목록 새로고침 실패: " + (error.message || error));
  }
}

async function importBaseModel(file) {
  if (!file) return;
  const btn = $("#importBaseModelButton");
  if (btn) { btn.disabled = true; btn.textContent = "베이스 모델 가져오는 중…"; }
  try {
    if (!file.size || file.size > 256 * 1024 * 1024) throw new Error("베이스 모델 PT 파일이 비어 있거나 256 MB를 초과합니다.");
    const response = await fetch("/api/model-import", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Model-Kind": "base",
        "X-Model-Filename": encodeURIComponent(file.name),
      },
      body: file,
    });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || result.text || "베이스 모델 가져오기 실패");
    await refreshBaseModels();
    const l = ensureLoraDraft();
    l.baseModel = result.name || result.job || l.baseModel;
    setTrainMode("lora");
    note(true, result.text || `베이스 모델 가져오기 완료: ${result.name || result.job}`);
  } catch (error) {
    note(false, error.message || String(error));
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "베이스 모델 가져오기 · PT"; }
    if ($("#importBaseModelFile")) $("#importBaseModelFile").value = "";
  }
}

function openBatchPicker(target, kind) {
  const draft = target === "lora" ? ensureLoraDraft() : ensureBaseDraft();
  const source = kind === "tracks" ? draft.tracks : kind === "karts" ? draft.karts : draft.flyingPets;
  S.batchPicker = { target, kind, selected: new Set(source.map(v => String(v))) };
  if ($("#batchPickerSearch")) $("#batchPickerSearch").value = "";
  const titles = { tracks: "트랙 일괄 선택", karts: "카트 일괄 선택", pets: "플라잉 펫 일괄 선택" };
  if ($("#batchPickerTitle")) $("#batchPickerTitle").textContent = titles[kind] || "일괄 선택";
  renderBatchPicker();
  const dialog = $("#batchPickerDialog");
  if (dialog && !dialog.open) dialog.showModal();
}

function batchPickerItems(kind, query) {
  const q = String(query || "").trim().toLowerCase();
  if (kind === "tracks") {
    return (S.o?.maps || S.staticCatalog?.maps || [])
      .filter(m => m.trainable && (!q || `${m.track} ${trackDisplayName(m)}`.toLowerCase().includes(q)))
      .map(m => ({ id: m.track, title: trackDisplayName(m), sub: `${m.track} · ${m.kind === "道具" ? "아이템" : m.kind === "竞速" ? "스피드" : (m.kind || "트랙")} · ${m.laps || 2}랩` }));
  }
  if (kind === "karts") {
    return (S.o?.karts || S.staticCatalog?.karts || [])
      .filter(k => !q || `${k.id} ${k.name || ""}`.toLowerCase().includes(q))
      .map(k => ({ id: String(k.id), title: `${k.name || `카트 ${k.id}`}`, sub: `#${k.id} · ${kartGeneration(k)}` }));
  }
  const pets = flyingPetsCatalog().length ? flyingPetsCatalog() : [{ id: 0, name: "플라잉 펫 없음 (기본)", summary: "플라잉 펫 미장착" }];
  return pets
    .filter(p => !q || `${p.id} ${p.name || ""} ${p.summary || ""}`.toLowerCase().includes(q))
    .map(p => ({ id: String(p.id), title: p.id === 0 ? "플라잉 펫 없음 (기본)" : `#${p.id} ${p.name}`, sub: p.summary || "" }));
}

function renderBatchPicker() {
  const state = S.batchPicker;
  if (!state) return;
  const query = $("#batchPickerSearch")?.value || "";
  const items = batchPickerItems(state.kind, query);
  if ($("#batchPickerCount")) $("#batchPickerCount").textContent = `${state.selected.size}개 선택됨 · 현재 필터 ${items.length}개`;
  put("batchPickerList", items.slice(0, 300).map(item => {
    const on = state.selected.has(item.id);
    return `<label class="batchItem${on ? " on" : ""}"><input type="checkbox" data-batch-id="${esc(item.id)}"${on ? " checked" : ""}><span><b>${esc(item.title)}</b><small>${esc(item.sub)}</small></span></label>`;
  }).join("") || '<p class="dim">조건에 맞는 항목이 없습니다.</p>', true);
}

function confirmBatchPicker() {
  const state = S.batchPicker;
  if (!state) return;
  const draft = state.target === "lora" ? ensureLoraDraft() : ensureBaseDraft();
  const vals = [...state.selected];
  if (state.kind === "tracks") draft.tracks = vals;
  else if (state.kind === "karts") draft.karts = vals.map(Number);
  else if (state.kind === "pets") draft.flyingPets = vals.map(Number);
  closeBatchPicker();
  renderModeStudio();
  if (state.target === "base") void requestCohortPreview();
}

function closeBatchPicker() {
  S.batchPicker = null;
  if ($("#batchPickerDialog")?.open) $("#batchPickerDialog").close();
}

function submitBaseTraining(button) {
  const b = ensureBaseDraft();
  if (!b.tracks.length && !(b.customLoadouts || []).length) return note(false, "최소 1개 이상의 트랙을 선택하거나 커스텀 조합을 추가하세요.");
  if (!b.karts.length && !(b.customLoadouts || []).length) return note(false, "최소 1대 이상의 카트를 선택하거나 커스텀 조합을 추가하세요.");
  const payload = {
    action: "train-base",
    name: b.name,
    arch: b.arch,
    machine: b.machine,
    hours: Number(b.hours) || 4,
    repeat: taskRepeat(b.freq || TASK_DEFAULTS.freq),
    mode: b.mode,
    speedVersion: b.speedVersion,
    speedTier: b.speedTier,
    tracks: b.tracks,
    karts: b.karts,
    buildPresets: b.buildPresets,
    flyingPets: b.flyingPets,
    customLoadouts: b.customLoadouts,
    excludedKeys: b.excludedKeys,
    maxActiveSlots: Number(b.maxActiveSlots) || 4,
    rotateEvery: Number(b.rotateEvery) || 5,
    lr: Number(b.lr) || 0.0003,
  };
  const info = storagePathsPreview("base");
  act(button, payload, `베이스 모델 훈련을 시작할까요?\n아키텍처: ${b.arch} · 시간: ${payload.hours}시간\n저장 경로: ${info.modelDir}/ (출력: ${info.outputDir}/)`);
}

function submitLoraTraining(button) {
  const l = ensureLoraDraft();
  if (!l.baseModel) return note(false, "먼저 사용 가능한 베이스 모델을 선택하세요.");
  const payload = {
    action: "train-lora",
    baseModel: l.baseModel,
    name: l.name,
    machine: l.machine,
    hours: Number(l.hours) || 1.5,
    repeat: taskRepeat(l.freq || TASK_DEFAULTS.freq),
    mode: l.mode,
    speedVersion: l.speedVersion,
    speedTier: l.speedTier,
    loraRank: Number(l.loraRank) || 16,
    loraAlpha: Number(l.loraAlpha) || 32,
    loraScope: l.loraScope || "actor_only",
    lr: Number(l.lr) || 0.0005,
    multiTarget: Boolean(l.multiTarget),
    ...(l.multiTarget
      ? { tracks: l.tracks, karts: l.karts, buildPresets: l.buildPresets, flyingPets: l.flyingPets }
      : { track: l.track, kart: Number(l.kart || 0), build: l.build || "", pet: Number(l.pet || 0) }),
  };
  const info = storagePathsPreview("lora");
  act(button, payload, `LoRA 미세조정을 시작할까요?\n베이스 모델: ${l.baseModel} · r=${payload.loraRank} (${payload.loraScope}) · ${payload.hours}시간\n하위 경로: ${info.modelDir}/ (경량 LoRA + 병합 PT 동시 저장)`);
}

function handleModeClick(event) {
  const modeBtn = event.target.closest?.("button[data-train-mode]");
  if (modeBtn) { setTrainMode(modeBtn.dataset.trainMode, true); return true; }
  const btn = event.target.closest?.("button[data-act]");
  if (!btn) return false;
  const d = btn.dataset;
  const actName = d.act;
  if (actName === "cli-open") { openCliPreview(); return true; }
  if (actName === "cli-close") { $("#cliPreviewDialog")?.close(); return true; }
  if (actName === "cli-copy-text") { copyCliText(d.cli); return true; }
  if (actName === "import-base-model") { $("#importBaseModelFile")?.click(); return true; }
  if (actName === "batch-open") { openBatchPicker(d.target || "base", d.kind || "tracks"); return true; }
  if (actName === "batch-picker-close") { closeBatchPicker(); return true; }
  if (actName === "batch-picker-confirm") { confirmBatchPicker(); return true; }
  if (actName === "batch-picker-all" && S.batchPicker) {
    for (const item of batchPickerItems(S.batchPicker.kind, $("#batchPickerSearch")?.value || "")) S.batchPicker.selected.add(item.id);
    renderBatchPicker(); return true;
  }
  if (actName === "batch-picker-clear" && S.batchPicker) { S.batchPicker.selected.clear(); renderBatchPicker(); return true; }
  if (actName === "base-preview-refresh") { S.cohortPreviewKey = ""; void requestCohortPreview(); return true; }
  if (actName === "base-submit") { submitBaseTraining(btn); return true; }
  if (actName === "lora-submit") { submitLoraTraining(btn); return true; }
  if (actName === "lora-refresh-bases") { void refreshBaseModels(); return true; }
  if (actName === "lora-sync-single") {
    const l = ensureLoraDraft();
    l.track = S.track; l.kart = S.kart; l.build = taskBuildNow() || ""; l.pet = taskPetNow() || 0;
    renderLoraStudio(); renderStorageHint(); return true;
  }
  if (actName === "base-remove-track") {
    const b = ensureBaseDraft(); b.tracks = b.tracks.filter(t => t !== d.val); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-remove-kart") {
    const b = ensureBaseDraft(); b.karts = b.karts.filter(k => String(k) !== String(d.val)); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-remove-pet") {
    const b = ensureBaseDraft(); b.flyingPets = b.flyingPets.filter(p => String(p) !== String(d.val)); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-quick-tracks") {
    const b = ensureBaseDraft();
    const trainable = (S.o?.maps || S.staticCatalog?.maps || []).filter(m => m.trainable);
    if (d.preset === "popular") {
      const wanted = ["village_R01", "village_R02", "forest_R01", "forest_I02", "desert_R01", "ice_R01", "mine_R01", "northeu_R01"];
      const matched = wanted.filter(t => trainable.some(m => m.track === t));
      b.tracks = matched.length ? matched : trainable.slice(0, 8).map(m => m.track);
    } else if (d.preset === "speed") {
      b.tracks = trainable.filter(m => m.kind === "竞速" || /_r\d/i.test(m.track)).slice(0, 24).map(m => m.track);
    }
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-quick-karts") {
    const b = ensureBaseDraft();
    const karts = S.o?.karts || S.staticCatalog?.karts || [];
    if (d.preset === "stock0") b.karts = [0];
    else if (d.preset === "generations") {
      const seen = new Set();
      const picks = [0];
      for (const k of karts) {
        if (k.id === 0) continue;
        const g = kartGeneration(k);
        if (!seen.has(g) && picks.length < 8) { seen.add(g); picks.push(k.id); }
      }
      b.karts = picks;
    }
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-quick-pets") {
    const b = ensureBaseDraft();
    const pets = flyingPetsCatalog();
    if (d.preset === "none") b.flyingPets = [0];
    else if (d.preset === "top") b.flyingPets = [0, ...pets.filter(p => p.id > 0).slice(0, 4).map(p => p.id)];
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-custom-add") {
    const b = ensureBaseDraft();
    const track = ($("#baseCustomTrack")?.value || "").trim();
    if (!track) return note(false, "커스텀 트랙 ID를 입력하세요."), true;
    b.customLoadouts.push({
      track,
      kart: Number($("#baseCustomKart")?.value || 0),
      build: ($("#baseCustomBuild")?.value || "").trim(),
      pet: Number($("#baseCustomPet")?.value || 0),
      weight: Math.max(0.1, Number($("#baseCustomWeight")?.value || 1)),
    });
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-custom-del") {
    const b = ensureBaseDraft(); b.customLoadouts.splice(Number(d.idx), 1); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-exclude-key") {
    const b = ensureBaseDraft();
    if (d.key && !b.excludedKeys.includes(d.key)) b.excludedKeys.push(d.key);
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-clear-excludes") {
    const b = ensureBaseDraft(); b.excludedKeys = []; renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-apply-recipe") {
    const b = ensureBaseDraft();
    b.arch = "foundation_base";
    const trainable = (S.o?.maps || S.staticCatalog?.maps || []).filter(m => m.trainable);
    const wanted = ["village_R01", "village_R02", "forest_R01", "forest_I02", "desert_R01", "ice_R01", "mine_R01", "factory_I07"];
    const matched = wanted.filter(t => trainable.some(m => m.track === t));
    b.tracks = matched.length >= 2 ? matched : (b.tracks.length ? b.tracks : ["village_R01", "forest_I02", "mine_R01"]);
    const karts = S.o?.karts || S.staticCatalog?.karts || [];
    const seen = new Set();
    const picks = [0];
    for (const k of karts) {
      if (k.id === 0) continue;
      const g = kartGeneration(k);
      if (!seen.has(g) && picks.length < 6) { seen.add(g); picks.push(k.id); }
    }
    b.karts = picks;
    b.buildPresets = ["stock", "full_max"];
    const pets = flyingPetsCatalog();
    b.flyingPets = [0, ...pets.filter(p => p.id > 0).slice(0, 3).map(p => p.id)];
    b.maxActiveSlots = 4;
    b.rotateEvery = 5;
    b.hours = 8;
    renderBaseStudio(); renderStorageHint(); void requestCohortPreview();
    note(true, "Foundation Base 권장 베이스 모델 레시피를 적용했습니다.");
    return true;
  }
  if (actName === "lora-apply-preset") {
    const l = ensureLoraDraft();
    if (d.preset === "fnd_track") { l.loraScope = "foundation_track"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0005; }
    else if (d.preset === "fnd_full") { l.loraScope = "foundation_full_adapt"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0005; }
    else if (d.preset === "pro_track") { l.loraScope = "actor_only"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0005; }
    else if (d.preset === "pro_full") { l.loraScope = "all"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0004; }
    renderLoraStudio(); renderStorageHint();
    return true;
  }
  return false;
}

function handleModeInput(event) {
  const el = event.target;
  if (!el) return false;
  if (el.id === "batchPickerSearch") { renderBatchPicker(); return true; }
  if (el.id === "baseNameInput") { ensureBaseDraft().name = el.value.trim(); renderStorageHint(); return true; }
  if (el.id === "baseHoursInput") { ensureBaseDraft().hours = parseFloat(el.value) || 4; return true; }
  if (el.id === "baseSlotsInput") { ensureBaseDraft().maxActiveSlots = parseInt(el.value, 10) || 4; return true; }
  if (el.id === "baseRotateInput") { ensureBaseDraft().rotateEvery = parseInt(el.value, 10) || 5; return true; }
  if (el.id === "baseCustomTrack") { ensureBaseDraft().customTrack = el.value.trim(); return true; }
  if (el.id === "baseCustomKart") { ensureBaseDraft().customKart = parseInt(el.value, 10) || 0; return true; }
  if (el.id === "baseCustomBuild") { ensureBaseDraft().customBuild = el.value.trim(); return true; }
  if (el.id === "baseCustomPet") { ensureBaseDraft().customPet = parseInt(el.value, 10) || 0; return true; }
  if (el.id === "baseCustomWeight") { ensureBaseDraft().customWeight = parseFloat(el.value) || 1; return true; }
  if (el.id === "loraNameInput") { ensureLoraDraft().name = el.value.trim(); renderStorageHint(); return true; }
  if (el.id === "loraBuildInput") { ensureLoraDraft().build = el.value.trim(); return true; }
  if (el.id === "loraAlphaInput") { ensureLoraDraft().loraAlpha = parseFloat(el.value) || 32; return true; }
  if (el.id === "loraLrInput") { ensureLoraDraft().lr = parseFloat(el.value) || 0.0005; return true; }
  if (el.id === "loraHoursInput") { ensureLoraDraft().hours = parseFloat(el.value) || 1.5; return true; }
  return false;
}

function handleModeChange(event) {
  const el = event.target;
  if (!el) return false;
  if (el.dataset?.batchId != null && S.batchPicker) {
    if (el.checked) S.batchPicker.selected.add(el.dataset.batchId);
    else S.batchPicker.selected.delete(el.dataset.batchId);
    if ($("#batchPickerCount")) $("#batchPickerCount").textContent = `${S.batchPicker.selected.size}개 선택됨`;
    return true;
  }
  if (el.dataset?.basePreset) {
    const b = ensureBaseDraft();
    const pid = el.dataset.basePreset;
    if (el.checked && !b.buildPresets.includes(pid)) b.buildPresets.push(pid);
    else if (!el.checked) b.buildPresets = b.buildPresets.filter(x => x !== pid);
    if (!b.buildPresets.length) b.buildPresets = ["stock"];
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (el.id === "baseArchSelect") { ensureBaseDraft().arch = el.value; renderBaseStudio(); renderStorageHint(); return true; }
  if (el.id === "baseMachineSelect") { ensureBaseDraft().machine = el.value || null; renderBaseStudio(); return true; }
  if (el.id === "baseModeSelect") { ensureBaseDraft().mode = el.value; void requestCohortPreview(); return true; }
  if (el.id === "baseSpeedSelect") {
    const [ver, tier] = String(el.value).split(":");
    const b = ensureBaseDraft(); b.speedVersion = ver; b.speedTier = tier; void requestCohortPreview(); return true;
  }
  if (el.id === "baseFreqSelect") { ensureBaseDraft().freq = el.value; return true; }
  if (el.id === "loraBaseSelect") {
    const l = ensureLoraDraft();
    l.baseModel = el.value;
    const chosen = baseModelsList().find(r => r.name === l.baseModel);
    if (chosen?.arch?.startsWith("foundation_") && l.loraScope === "actor_only") {
      l.loraScope = "foundation_track";
    } else if (chosen && !chosen.arch?.startsWith("foundation_") && String(l.loraScope || "").startsWith("foundation_")) {
      l.loraScope = "actor_only";
    }
    renderLoraStudio(); renderStorageHint(); return true;
  }
  if (el.id === "loraMachineSelect") { ensureLoraDraft().machine = el.value || null; renderLoraStudio(); return true; }
  if (el.id === "loraMultiToggle") { ensureLoraDraft().multiTarget = el.checked; renderLoraStudio(); return true; }
  if (el.id === "loraTrackSelect") { ensureLoraDraft().track = el.value; renderStorageHint(); return true; }
  if (el.id === "loraKartSelect") { ensureLoraDraft().kart = Number(el.value || 0); renderStorageHint(); return true; }
  if (el.id === "loraPetSelect") { ensureLoraDraft().pet = Number(el.value || 0); renderStorageHint(); return true; }
  if (el.id === "loraModeSelect") { ensureLoraDraft().mode = el.value; return true; }
  if (el.id === "loraSpeedSelect") {
    const [ver, tier] = String(el.value).split(":");
    const l = ensureLoraDraft(); l.speedVersion = ver; l.speedTier = tier; return true;
  }
  if (el.id === "loraFreqSelect") { ensureLoraDraft().freq = el.value; return true; }
  if (el.id === "loraRankSelect") {
    const l = ensureLoraDraft();
    l.loraRank = Number(el.value || 16);
    l.loraAlpha = l.loraRank * 2;
    renderLoraStudio(); renderStorageHint(); return true;
  }
  if (el.id === "loraScopeSelect") { ensureLoraDraft().loraScope = el.value; renderLoraStudio(); return true; }
  if (el.id === "customArchSelect") {
    S.singleArch = el.value || "mlp_82";
    localStorage.setItem("panel.singleArch", S.singleArch);
    if (S.custom && S.custom.phase && S.custom.phase !== "manual" && typeof applyCustomPhase === "function") {
      applyCustomPhase(S.custom.phase);
    }
    if (typeof renderCustom === "function") renderCustom();
    if (typeof renderTrain === "function") renderTrain();
    renderStorageHint();
    return true;
  }
  return false;
}
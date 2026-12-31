const kartName = () => S.o ? ((S.o.karts || []).find(k => k.id === S.kart) || {}).name || `카트 ${S.kart}` : `카트 ${S.kart}`;
const COLORS = ["#4c9aff", "#ff9a2e", "#3fb950", "#d58cff", "#ffd84d", "#ff6f91", "#4fd6c8", "#aab4c0"];
const KIND = ["가속 없음", "부스터", "순간 부스터", "출발 부스터"];
const KIND_LINE = ["#e8eef5", "#ff9a2e", "#ffd84d", "#ff6fb1"], KIND_STRIP = ["#27313d", "#ff9a2e", "#ffd84d", "#ff6fb1"];


const EXTEND_DEFAULT_HOURS = "1.00";
function extendHoursStore() {
  if (!S.extendHours) S.extendHours = {};
  return S.extendHours;
}
function extendHoursValue(jobName) {
  const saved = extendHoursStore()[jobName];
  return saved == null || saved === "" ? EXTEND_DEFAULT_HOURS : saved;
}
function normalizeExtendHours(raw) {
  const num = Number.parseFloat(String(raw ?? "").replace(",", "."));
  if (!Number.isFinite(num) || num <= 0) return null;
  return Math.min(Math.max(Math.round(num * 100) / 100, 0.01), 1000);
}
function formatExtendDateTime(ms) {
  return new Date(ms).toLocaleString("ko-KR", {
    year: "numeric", month: "2-digit", day: "2-digit",
    weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false,
  });
}
function findJobInfo(jobName) {
  return (S.o?.activeJobs || []).find(j => j.name === jobName)
    || (S.o?.jobs || []).find(j => j.name === jobName)
    || (S.d?.jobs || []).find(j => j.name === jobName)
    || null;
}
function extendControlHtml(job) {
  if (!job || !job.active || job.status === "stopping") return "";
  const val = extendHoursValue(job.name);
  return `<span class="extendBox"><input type="number" class="extendHours" min="0.01" max="1000" step="0.25" value="${esc(val)}" data-extend-job="${esc(job.name)}" aria-label="${esc(job.name)} 연장 시간(시간)" title="연장할 시간 입력 (소수 둘째 자리, 예: 1.00)"><button class="small extendBtn" data-act="extend" data-job="${esc(job.name)}" aria-label="작업 연장 ${esc(job.name)}">연장</button></span>`;
}
function ensureExtendDialog() {
  let dialog = $("#extendDialog");
  if (dialog) return dialog;
  dialog = document.createElement("dialog");
  dialog.id = "extendDialog";
  dialog.className = "extendDialog";
  dialog.innerHTML = `<div class="extendDialogBody">
    <h3 class="extendDialogTitle">학습 시간 연장</h3>
    <p class="extendDialogJob" id="extendDialogJob"></p>
    <div class="extendDialogGrid">
      <div class="extendDialogRow"><span>연장 시간</span><b id="extendDialogDelta"></b></div>
      <div class="extendDialogRow"><span>총 목표 시간</span><b id="extendDialogTotal"></b></div>
      <div class="extendDialogRow"><span>기존 종료 예정</span><span id="extendDialogOldEnd"></span></div>
      <div class="extendDialogRow highlight"><span>연장 후 종료 예정</span><b id="extendDialogNewEnd"></b></div>
    </div>
    <p class="dim extendDialogHint" id="extendDialogHint"></p>
    <div class="extendDialogActions">
      <button type="button" class="small" id="extendDialogCancel">취소</button>
      <button type="button" class="small primary" id="extendDialogConfirm">연장</button>
    </div>
  </div>`;
  document.body.appendChild(dialog);
  dialog.querySelector("#extendDialogCancel").addEventListener("click", () => {
    S.extendPending = null;
    dialog.close();
  });
  dialog.querySelector("#extendDialogConfirm").addEventListener("click", async () => {
    const pending = S.extendPending;
    S.extendPending = null;
    dialog.close();
    if (!pending) return;
    await act(pending.button, { action: "extend", job: pending.job, hours: pending.addHours });
  });
  dialog.addEventListener("cancel", () => { S.extendPending = null; });
  return dialog;
}
function openExtendDialog(button, jobName) {
  const input = button?.closest(".extendBox")?.querySelector("input.extendHours");
  const raw = input ? input.value : extendHoursValue(jobName);
  const addHours = normalizeExtendHours(raw);
  if (addHours == null) {
    note(false, "연장 시간은 0.01시간 이상의 숫자로 입력해 주세요.");
    if (input) input.focus();
    return;
  }
  const formatted = addHours.toFixed(2);
  extendHoursStore()[jobName] = formatted;
  if (input) input.value = formatted;
  const job = findJobInfo(jobName);
  const currentPlanned = Number(job?.planned) || 0;
  const newPlanned = Math.round((currentPlanned + addHours) * 100) / 100;
  const startedSec = Number(job?.started) || 0;
  const elapsedHours = Number(job?.hours) || 0;
  const isQueued = job?.status === "queued" || (!startedSec && elapsedHours <= 0);
  const baseMs = isQueued
    ? Date.now()
    : (startedSec > 0 ? startedSec * 1000 : Date.now() - elapsedHours * 3600 * 1000);
  const oldEndMs = baseMs + currentPlanned * 3600 * 1000;
  const newEndMs = baseMs + newPlanned * 3600 * 1000;
  const dialog = ensureExtendDialog();
  dialog.querySelector("#extendDialogJob").textContent = jobName;
  dialog.querySelector("#extendDialogDelta").textContent = `+${formatted}시간`;
  dialog.querySelector("#extendDialogTotal").textContent = `${currentPlanned.toFixed(2)}시간 → ${newPlanned.toFixed(2)}시간`;
  dialog.querySelector("#extendDialogOldEnd").textContent = isQueued ? `시작 후 ${currentPlanned.toFixed(2)}시간` : formatExtendDateTime(oldEndMs);
  dialog.querySelector("#extendDialogNewEnd").textContent = isQueued
    ? `${formatExtendDateTime(newEndMs)} (지금 시작 기준)`
    : formatExtendDateTime(newEndMs);
  dialog.querySelector("#extendDialogHint").textContent = isQueued
    ? "대기 중인 작업의 목표 시간이 늘어나며, 워커가 시작할 때 연장된 시간으로 실행됩니다."
    : "실행 중인 학습을 중단하거나 Adam을 초기화하지 않고 다음 라운드부터 연장된 종료 시각이 적용됩니다.";
  S.extendPending = { button, job: jobName, addHours };
  if (!dialog.open) dialog.showModal();
}

async function act(button, body, question) {
  if (question && !confirm(question)) return;
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "처리 중…";
  try {
    const result = await postJsonResult("/api/do", body);
    // A command that sends a job out first lists every file of the training package: left out, it buries the answer.
    const text = (result.text || result.error || "").split("\n").filter(line => !line.startsWith("RESULT packed ")).join("\n").trim();
    note(Boolean(result.ok), text || "응답 내용이 없습니다");
  } catch (error) {
    note(false, "패널 프로그램 응답 없음 (콘솔 창이 닫혔는지 확인하세요): " + error.message);
  }
  button.textContent = label;
  button.disabled = false;
  await refresh();
  if (["stop", "start", "next", "custom", "drill", "extend"].includes(body?.action)) {
    scheduleFastRefresh(12, 800);
  }
}

let fastRefreshTimer = null;
function scheduleFastRefresh(times = 6, delayMs = 1000) {
  if (fastRefreshTimer) { clearTimeout(fastRefreshTimer); fastRefreshTimer = null; }
  if (times <= 0) return;
  fastRefreshTimer = setTimeout(async () => {
    fastRefreshTimer = null;
    await refresh();
    const transitional = (S.o?.activeJobs || []).some(j => j.status === "stopping" || j.status === "queued");
    if (times > 1 && (transitional || times > 4)) {
      scheduleFastRefresh(times - 1, delayMs);
    }
  }, delayMs);
}

async function updateDriver() {
  if (S.driverSubmitting || (S.o?.driverUpdates || []).some(task => task.state === "running")) return;
  S.driverSubmitting = true;
  renderActiveJobs();
  try {
    const result = await postJsonResult("/api/do", { action: "driver-update-all" });
    if (result.ok && result.task) {
      // Keep the button busy until the first overview containing this task arrives.
      S.o.driverUpdates = [{ id: result.task, key: ["driver-update-all"], state: "running" }, ...(S.o.driverUpdates || [])];
    }
    note(Boolean(result.ok), result.text || result.error || "응답 없음");
  } catch (error) {
    note(false, "업데이트 요청에 응답이 없습니다. 패널 새로고침 후 다시 시도하세요: " + error.message);
  } finally {
    S.driverSubmitting = false;
    renderActiveJobs();
    await refresh();
  }
}

async function downloadModel(button) {
  const { job, which } = button.dataset, label = button.textContent;
  if (S.transferBusy) return;
  S.transferBusy = true;
  button.disabled = true;
  button.textContent = "내보내는 중…";
  try {
    const response = await fetch("/api/model-export?" + new URLSearchParams({ job, which }));
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `내보내기 실패 (${response.status})`);
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || `${job}-${which}.pt`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    const whichLabels = { best: "최고 모델", last: "마지막 모델", best_lora: "최고 경량 LoRA", last_lora: "마지막 경량 LoRA" };
    note(true, `${whichLabels[which] || "모델"} 다운로드 시작: ${link.download}`);
  } catch (error) {
    note(false, "모델 내보내기 실패: " + error.message);
  } finally {
    S.transferBusy = false;
    button.textContent = label;
    button.disabled = false;
  }
}

/** The best model's race as the per-tick key file: the panel drives it once (a few seconds) and sends the JSON. */
async function downloadKeys(button) {
  const { job } = button.dataset, label = button.textContent;
  if (S.transferBusy) return;
  S.transferBusy = true;
  button.disabled = true;
  button.textContent = "키입력 생성 중…";
  try {
    const response = await fetch("/api/keys-export?" + new URLSearchParams({ job }));
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `내보내기 실패 (${response.status})`);
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || `${job}-keys.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    note(true, `최고 모델 키입력 다운로드를 시작했습니다: ${link.download}`);
  } catch (error) {
    note(false, "키 입력 내보내기 실패: " + error.message);
  } finally {
    S.transferBusy = false;
    button.textContent = label;
    button.disabled = false;
  }
}

function localTimestamp() {
  const d = new Date();
  const p = n => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}-${p(d.getMinutes())}-${p(d.getSeconds())}`;
}

const VIZBIN_ARCHS = new Set(["resmlp_82_silu", "resmlp_82_twin", "resmlp_obs_twin", "resmlp_96_link"]);

/** Export a supported ResMlpPolicy checkpoint (.pt) as a single-file `.vizbin` bundle. */
async function downloadVizbin(button, jobOverride = "", whichOverride = "") {
  const job = jobOverride || button?.dataset?.job || "";
  const which = whichOverride || button?.dataset?.which || "best";
  if (!job) return;
  const label = button ? button.textContent : "";
  if (button) {
    if (button.disabled) return;
    button.disabled = true;
    button.textContent = "변환 중…";
  }
  try {
    const response = await fetch("/api/vizbin-export?" + new URLSearchParams({ job, which, dtype: "f16" }));
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `내보내기 실패 (${response.status})`);
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || `${job}-${which}-${localTimestamp()}.vizbin`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    note(true, `신경망(.vizbin) 다운로드를 시작했습니다: ${link.download}`);
  } catch (error) {
    note(false, "신경망(.vizbin) 내보내기 실패: " + error.message);
  } finally {
    if (button) {
      button.textContent = label;
      button.disabled = false;
    }
  }
}

/** Export a plain critic trace JSON including per-step `obs` (reuses cached trace or runs 1 eval). */
async function downloadCriticObs(button, jobOverride = "", whichOverride = "") {
  const job = jobOverride || button?.dataset?.job || button?.dataset?.jobHmExportObs || "";
  const which = whichOverride || button?.dataset?.which || "best";
  if (!job) return;
  const label = button ? button.textContent : "";
  if (button) {
    if (button.disabled) return;
    button.disabled = true;
    button.textContent = "생성 중…";
  }
  try {
    const response = await fetch("/api/critic-obs-export?" + new URLSearchParams({ job, which }));
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `내보내기 실패 (${response.status})`);
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || `${job}-critic-obs-${localTimestamp()}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    note(true, `obs 크리틱 JSON 다운로드를 시작했습니다: ${link.download}`);
  } catch (error) {
    note(false, "obs 크리틱 JSON 내보내기 실패: " + error.message);
  } finally {
    if (button) {
      button.textContent = label;
      button.disabled = false;
    }
  }
}

/** Export a single tick-synchronized `.zip` bundle (manifest.json, keys.json, critic-obs.json, optional model.vizbin). */
async function downloadAiBundle(button, jobOverride = "", whichOverride = "") {
  const job = jobOverride || button?.dataset?.job || "";
  const which = whichOverride || button?.dataset?.which || "best";
  const dtype = button?.dataset?.dtype || "f16";
  if (!job) return;
  const label = button ? button.textContent : "";
  if (button) {
    if (button.disabled) return;
    button.disabled = true;
    button.textContent = "패키지 중…";
  }
  try {
    const response = await fetch("/api/ai-bundle-export?" + new URLSearchParams({ job, which, dtype }));
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `내보내기 실패 (${response.status})`);
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || `${job}-ai-bundle-${which}-${localTimestamp()}.zip`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    note(true, `AI 패키지(.zip) 다운로드를 시작했습니다: ${link.download}`);
  } catch (error) {
    note(false, "AI 패키지(.zip) 내보내기 실패: " + error.message);
  } finally {
    if (button) {
      button.textContent = label;
      button.disabled = false;
    }
  }
}

/** Export the latest critic heatmap summary + full per-tick trace JSON for a job in one click. */
async function downloadCriticData(button, jobOverride = "") {
  const job = jobOverride || button?.dataset?.job || button?.dataset?.jobHmExport || "";
  if (!job) return;
  const label = button ? button.textContent : "";
  if (button) {
    if (button.disabled) return;
    button.disabled = true;
    button.textContent = "내보내는 중…";
  }
  try {
    const response = await fetch("/api/critic-export?" + new URLSearchParams({ job }));
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `내보내기 실패 (${response.status})`);
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || `${job}-critic-data-${localTimestamp()}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    note(true, `크리틱 데이터 다운로드를 시작했습니다: ${link.download}`);
  } catch (error) {
    note(false, "크리틱 데이터 내보내기 실패: " + error.message);
  } finally {
    if (button) {
      button.textContent = label;
      button.disabled = false;
    }
  }
}

const jobAtFrequency = job => (job.repeat ?? 2) === taskRepeatNow();
const jobAtRace = job => {
  const race = taskRaceNow();
  return (job.mode || "个人") === race.mode
    && (job.speedVersion || "国服") === race.speedVersion
    && (job.speedTier || "标准") === race.speedTier
    && (job.build || "") === (race.build || "")  // a built kart's jobs are not the stock kart's
    && Number(job.pet || 0) === Number(race.pet || 0);  // flying-pet runs are isolated from no-pet runs
};
const raceModeLabel = mode => mode === "组队" ? "팀전" : mode === "个人" ? "개인전" : mode;
const speedTierLabel = (version, tier) => (SPEED_TIERS[version] ? speedTierEntry(version, tier)?.label : null)
  || ({ "标准": "표준", "无限": "무한부스터", "真无限": "진 무한부스터", "新手": "루키", "初级": "초보" }[tier] || tier);
const taskRaceLabel = () => {
  const race = taskRaceNow();
  const tierText = speedTierLabel(race.speedVersion, race.speedTier);
  return `${raceModeLabel(race.mode)} · ` + (race.speedVersion === "国服"
    ? tierText : `${speedVersionLabel(race.speedVersion)} · ${tierText}`)
    + (race.build ? ` · 튜닝 ${buildShort(race.build)}` : "")
    + (race.pet ? ` · 플라잉 펫 ${petShortName(race.pet)}` : "");
};
const jobAtSelection = job => jobAtFrequency(job) && jobAtRace(job);
const replayAtFrequency = replay => (replay.repeat ?? 2) === taskRepeatNow();
const currentBestOf = d => Math.min(...d.jobs.filter(job => jobAtSelection(job) && job.best != null && !job.oldRules).map(job => job.best),
  ...d.replays.filter(replay => replayAtFrequency(replay) && !replay.diagnostic && !replay.oldRules).map(replay => replay.seconds), d.verified?.seconds ?? Infinity);
const historicalBestOf = d => Math.min(...d.jobs.filter(job => jobAtSelection(job) && job.best != null).map(job => job.best),
  ...d.replays.filter(replay => replayAtFrequency(replay) && !replay.diagnostic).map(replay => replay.seconds), Infinity);
const mapJobsBest = d => Math.min(...(d?.allJobs || []).filter(jobAtSelection).map(job => job.best).filter(Number.isFinite), Infinity);
const bestOf = d => Math.min(Number.isFinite(d?.mapBest) ? d.mapBest : Infinity, mapJobsBest(d),
  currentBestOf(d) < Infinity ? currentBestOf(d) : historicalBestOf(d));
const freeSlots = machine => machine.available ?? (machine.job ? 0 : 1);
const panelMachines = o => (o?.machines || []).filter(m => !o?.localOnly || workerIsLocal(m));
const usable = machine => machine.approved && machine.online && freeSlots(machine) > 0;

function renderChecks() {
  const o = S.o || {machines: [], serviceStartup: {state: "idle"}, hub: false, live: false, join: "",
    panelPort: 8890, livePort: 8895, workerPort: 8892};
  const online = panelMachines(o).filter(m => m.approved && m.online);
  const env = S.environment || {state: "checking", items: []};
  const envBad = (env.items || []).filter(row => row.status === "bad").length;
  const envWarn = (env.items || []).filter(row => row.status === "warn").length;
  const envState = env.state === "checking" ? "검사 중…" : envBad ? `${envBad}개 조치 필요` : envWarn ? `${envWarn}개 주의 필요` : "정상";
  const envClass = env.state === "checking" ? "warn" : envBad ? "bad" : envWarn ? "warn" : "ok";
  const envItems = env.state === "checking" ? `<div class="dim">백그라운드에서 검사 중입니다. 페이지를 계속 사용할 수 있습니다.</div>` : (env.items || []).map(row => `<div class="environmentRow ${row.status}"><span>${esc(row.name)}</span><span><span class="envState">${row.status === "ok" ? "정상" : row.status === "warn" ? "경고" : "누락"}</span> · ${esc(row.detail)}</span>${row.fix ? `<button class="small environmentRepair" data-act="environment-repair">복구</button>` : ""}</div>`).join("") + (env.setup ? `<details><summary class="dim">setup 전체 검사 출력</summary><div class="environmentSetup">${esc(env.setup)}</div></details>` : "");
  const starting = o.serviceStartup?.state === "starting", stopping = o.serviceStartup?.state === "stopping", startError = o.serviceStartup?.state === "failed";
  const busy = starting || stopping;
  put("checks", `<details class="check environmentCheck ${envClass}"><summary><i></i><div><b>환경 검사</b><span role="status">${envState}</span></div></summary><div class="environmentDetails">${envItems}</div></details>
    <div class="check ${busy ? "warn" : o.hub ? "ok" : "bad"}" title="${esc(o.serviceStartup?.text || "작업 분배기와 로컬 워커 제어")}"><i></i><div><b>작업 분배기</b><span role="status">${stopping ? "저장 후 서비스 중지 중…" : starting ? "서비스 시작 중…" : startError ? esc(o.serviceStartup.text) : o.hub ? "실행 중" : "중지됨"}</span></div><button class="small ${o.hub ? "" : "primary"}" data-act="${o.hub ? "services-stop" : "services-start"}" ${busy ? "disabled" : ""}>${stopping ? "중지 중…" : starting ? "시작 중…" : o.hub ? "백그라운드 서비스 중지" : "백그라운드 서비스 시작"}</button></div>
    <div class="check ${startError ? "bad" : online.length ? "ok" : "warn"}" title="${esc(o.serviceStartup?.text || "")}"><i></i><div><b>로컬 워커</b><span>${starting ? "연결 중…" : startError ? "자동 연결 실패 (마우스 올려 확인)" : online.length ? "온라인" : "오프라인"}</span></div></div>`);
}

function renderLiveControl() {
  const live = Boolean(S.o?.live);
  const liveHelp = "로컬 게임 페이지와 AI 드라이버 서비스를 시작합니다. 시작 후 '게임 열기'는 일반 게임 화면이며, 'AI 주행'은 주행 모드 패널이 포함된 화면으로 AI 주행, 직접 주행, 키 입력 리플레이를 선택할 수 있습니다.";
  put("liveTop", `<div class="liveTopControls ${live ? "on" : "off"}">
    <span class="liveTopState" role="status" title="${liveHelp}"><i></i><b>게임 본체 / AI 드라이버</b><span>${live ? "실행 중" : "미실행"}</span></span>
    ${live
      ? `<button type="button" class="liveTopButton" data-open="live" title="로컬 게임을 엽니다. 일반 게임과 동일한 화면에서 직접 주행할 수 있습니다">게임 열기</button><button type="button" class="liveTopButton" data-open="live-ai" title="주행 모드 패널과 AI 드라이버 목록이 있는 게임 페이지를 엽니다 (AI 주행 관전, 키 입력 리플레이, 직전 경기 키 입력 내보내기)">AI 주행</button><button type="button" class="liveTopButton" data-act="live-restart" title="최신 AI 드라이버를 다시 패키징하여 불러옵니다 (게임 페이지 연결이 잠시 끊깁니다)">재시작</button><button type="button" class="liveTopButton danger" data-act="live-stop" title="게임 본체와 AI 드라이버 서비스를 종료합니다">종료</button>`
      : `<button type="button" class="liveTopButton primary" data-act="launch" data-what="live" title="${liveHelp}">시작</button>`}
  </div>`);
}

function driverUpdateControls() {
  if (!S.o) return "";
  const working = (S.o.driverUpdates || []).find(task => task.state === "running");
  const busy = S.driverSubmitting || Boolean(working);
  const pending = (S.o.driverInventory || []).filter(row => ["missing", "outdated", "failed", "waiting", "updating"].includes(row.state)).length;
  const hint = !S.o.canUpdateDrivers ? "훈련 패널 프로그램을 재시작하면 이 기능을 사용할 수 있습니다 (진행 중인 훈련에는 영향 없음)."
    : working?.title || "종료된 훈련을 포함해 모든 트랙과 카트에 적용됩니다. 실패 시 기존 드라이버를 유지하며, 완료 후 게임 페이지를 새로고침하세요.";
  const progress = working?.total ? `${working.completed || 0}/${working.total}` : "";
  return `<div class="driverSummary"><span class="dim" role="status">${busy ? `준비 중 ${progress}` : S.o.canUpdateDrivers ? `업데이트 대기 ${pending}개 조합` : "드라이버 상태 로딩 대기"}</span><button class="small" data-act="driver-update-all" ${busy || !S.o.canUpdateDrivers || !pending ? "disabled" : ""} title="${esc(hint)}">${busy ? "준비 중…" : "미갱신 드라이버 전체 업데이트"}</button></div>`;
}

function transferTab(tab, focus = false) {
  S.transferTab = tab === "keys" ? "keys" : "model";
  for (const key of ["model", "keys"]) {
    const selected = key === S.transferTab, button = $("#" + key + "Tab");
    button.setAttribute("aria-selected", String(selected)); button.tabIndex = selected ? 0 : -1;
    $("#" + key + "Panel").hidden = !selected;
    if (selected && focus) button.focus();
  }
}
function ksvJobs() {
  return (S.o?.jobs || []).filter(job => job.model)
    .sort((a, b) => (a.best ?? Infinity) - (b.best ?? Infinity) || a.name.localeCompare(b.name));
}
function openTransfer(job = null) {
  if (job) S.transferJob = job;
  transferTab("model"); renderKsvTools(); renderKsvFile();
  $("#transferDialog").showModal();
}
function renderKsvTools() {
  const jobs = ksvJobs();
  if (!jobs.some(job => job.name === S.transferJob)) S.transferJob = jobs[0]?.name || null;
  renderBestKsv(jobs.find(job => job.name === S.transferJob) || null, jobs);
}
function renderBestKsv(job, jobs = ksvJobs()) {
  const tasks = (S.o?.tasks || []).filter(task => task.key[0] === "ksv-best" && task.key[1] === job?.name);
  const task = tasks[0], busy = S.bestKsvSubmitting || (S.o?.tasks || []).some(task => task.key[0] === "ksv-best" && task.state === "running");
  const ready = task?.state === "done" && task.download;
  const select = jobs.length ? `<label class="field"><b>훈련 작업</b><select id="bestKsvJob">${jobs.map(row => `<option value="${esc(row.name)}" ${row.name === job?.name ? "selected" : ""}>${esc(row.name)} · ${esc(jobKartName(row))}${row.best != null ? ` · ${sec(row.best)}초` : ""}</option>`).join("")}</select></label>` : "";
  put("bestKsvExport", job
    ? `${select}<p>출처: ${esc(job.name)} · ${esc(jobKartName(job))}${job.frequency ? ` · ${esc(job.frequency)}` : ""}${job.best != null ? ` · 훈련 최고 ${sec(job.best)}초` : ""}</p><div class="row"><button data-act="ksv-best" data-job="${esc(job.name)}" ${busy ? "disabled" : ""}>${busy ? "KSV 생성 중…" : "최고 모델 KSV 내보내기"}</button>${ready ? `<a href="${esc(task.download)}" download>생성된 KSV 다운로드</a>` : ""}</div>${task ? `<p role="status">${esc(task.state === "running" ? "백그라운드에서 생성 중입니다. 완료 후 다운로드하세요." : task.text)}</p>` : ""}`
    : `<div class="transferEmpty">best.pt가 있는 훈련 작업이 없습니다. 훈련을 완료하거나 새 작업에서 PT를 가져오세요.</div>`);
}
async function exportBestKsv(button) {
  if (S.bestKsvSubmitting) return;
  S.bestKsvSubmitting = true; button.disabled = true;
  try { await act(button, {action: "ksv-best", job: button.dataset.job}); }
  finally { S.bestKsvSubmitting = false; renderKsvTools(); }
}
function renderKsvFile() {
  const file = $("#importTrajectoryFile")?.files?.[0];
  const selected = Boolean(file) && !S.ksvBusy;
  if ($("#trajectoryFilename")) $("#trajectoryFilename").textContent = file ? `${file.name} · ${(file.size / 1024).toFixed(0)} KB` : "선택된 파일 없음";
  for (const id of ["downloadKsvButton", "installKsvButton"]) if ($("#" + id)) $("#" + id).disabled = !selected;
  renderFingering();
}

// 指法표준 (FINGERING_STANDARD.md): what the chosen file is, and the standard / slimmed file made from it.
function fingeringText(report) {
  if (!report) return "";
  if (report.error) return report.error;
  if (!report.fingering) return "올바른 키입력 JSON이 아닙니다.";
  const size = report.coreBytes ? `; 경량판 약 ${(report.coreBytes / 1024).toFixed(0)} KB` : "";
  const caveats = (report.caveats || []).map(note => ` 참고: ${note}.`).join("");
  // Recorded with 自动双喷: the AI 榜 turns it off. The two download buttons write the booster-key taps into the file.
  if (report.dualBoostAuto && (report.standard || report.upgradable))
    return `이 키 입력은 "자동 더블 부스터"가 켜진 상태로 녹화되었습니다. AI 랭킹에서는 자동 더블 부스터가 꺼지므로 그대로 업로드하면 더블 부스터가 누락되어 경로가 이탈하거나 벽에 충돌할 수 있습니다. "표준 키 입력 다운로드" 또는 "경량판 다운로드"를 누르면 더블 부스터를 키 입력으로 보완해 저장합니다 (${report.ticks}틱, 키 이벤트 ${report.events}건${size}).${(report.caveats || []).slice(1).map(note => ` 참고: ${note}.`).join("")}`;
  if (report.ranked) return `키 입력 표준을 충족하므로 AI 랭킹에 바로 업로드할 수 있습니다 (${report.ticks}틱, 키 이벤트 ${report.events}건${size}).${caveats}`;
  if (report.standard) return `키 입력 표준은 충족하지만 현재 AI 랭킹에는 등록할 수 없습니다: ${report.ranking.join("; ")}.${caveats}`;
  return report.upgradable ? `키 입력 표준 도입 전에 내보낸 구형 파일입니다 (${report.problems[0]}). "표준 키 입력 다운로드"로 보완하면 AI 랭킹에 업로드할 수 있습니다.`
    : `키 입력 표준에 맞지 않으며 누락된 항목을 복구할 수 없습니다: ${report.problems.join("; ")}.`;
}
function renderFingering() {
  const report = S.fingering?.report, busy = Boolean(S.fingeringBusy);
  if ($("#fingeringStatus")) $("#fingeringStatus").textContent = S.fingering?.message ?? fingeringText(report);
  if ($("#fingeringStandardButton")) $("#fingeringStandardButton").disabled = busy || !report || !report.fingering || (report.standard && !report.dualBoostAuto) || !report.upgradable;
  if ($("#fingeringCoreButton")) $("#fingeringCoreButton").disabled = busy || !report || !report.fingering || !(report.standard || report.upgradable);
}
async function checkFingering() {
  const file = $("#importTrajectoryFile")?.files?.[0];
  S.fingering = file ? { file, report: null } : null; renderFingering();
  if (!file) return;
  let report;
  try {
    const response = await fetch("/api/fingering", { method: "POST", headers: { "Content-Type": "application/json", "X-Fingering-Mode": "check" }, body: file });
    report = await response.json();
  } catch (error) { report = { error: "키 입력 파일을 검사하지 못했습니다: " + (error.message || error) }; }
  if (S.fingering?.file === file) { S.fingering.report = report; renderFingering(); }
}
async function downloadFingering(mode) {
  const chosen = S.fingering;
  if (!chosen || S.fingeringBusy) return;
  S.fingeringBusy = true; chosen.message = "생성 중…"; renderFingering();
  try {
    const response = await fetch("/api/fingering", { method: "POST", headers: { "Content-Type": "application/json", "X-Fingering-Mode": mode }, body: chosen.file });
    if (!response.ok) { const result = await response.json(); throw new Error(result.error || "생성 실패"); }
    const blob = await response.blob(), encoded = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1];
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url; link.download = encoded ? decodeURIComponent(encoded) : "fingering.json"; link.click(); URL.revokeObjectURL(url);
    const note = decodeURIComponent(response.headers.get("X-Fingering-Note") || "");
    chosen.message = `${link.download} 다운로드 완료. ${note}`;
  } catch (error) { chosen.message = error.message || String(error); }
  finally { S.fingeringBusy = false; renderFingering(); }
}

async function convertTrajectory(mode) {
  const file = $("#importTrajectoryFile").files[0];
  if (!file || S.ksvBusy) return;
  const status = $("#ksvConvertStatus"), buttons = [$("#downloadKsvButton"), $("#installKsvButton")];
  S.ksvBusy = true; renderKsvFile(); status.textContent = "키입력을 재생해 KSV를 생성하는 중…";
  try {
    if (!file.size || file.size > 32 * 1024 * 1024) throw new Error("키 입력 파일이 비어 있거나 32 MB를 초과합니다.");
    const response = await fetch("/api/ksv-convert", { method: "POST", headers: { "Content-Type": "application/json", "X-KSV-Mode": mode }, body: file });
    if (!response.ok) { const result = await response.json(); throw new Error(result.error || "변환 실패"); }
    const blob = await response.blob(), name = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || "record.ksv";
    if (mode === "download") {
      const url = URL.createObjectURL(blob), link = document.createElement("a");
      link.href = url; link.download = name; link.click(); URL.revokeObjectURL(url);
      status.textContent = `${name} 생성 및 다운로드 완료.`;
    } else status.textContent = `설치 완료: ${name} (기존 기록은 백업됨).`;
    const result = decodeURIComponent(response.headers.get("X-KSV-Result") || "");
    if (result) status.textContent += ` ${result}`;
  } catch (error) { status.textContent = error.message || String(error); }
  finally { S.ksvBusy = false; renderKsvFile(); }
}

const PAGE_VIEWS = ["new", "current", "history", "spectate", "dimensions", "heatmap"];
const isTaskSetupView = () => S.view === "new";
function setView(view, focus = false) {
  S.view = PAGE_VIEWS.includes(view) ? view : "new";
  if (document.body) document.body.dataset.view = S.view;
  localStorage.setItem("panel.view", S.view);
  for (const tab of document.querySelectorAll("[data-view][role=tab]")) {
    const selected = tab.dataset.view === S.view;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    if (selected && focus) tab.focus();
  }
  const modulePages = { new: "newTaskPage", current: "activeJobs", history: "globalTasks",
    spectate: "spectatePage", dimensions: "dimensionsPage", heatmap: "heatmapPage" };
  for (const [moduleView, id] of Object.entries(modulePages)) {
    const page = $("#" + id);
    if (page) page.hidden = S.view !== moduleView;
  }
  if (S.view === "history" || S.view === "current") {
    S.jobFilter = S.view === "history" ? "history" : "running";
    localStorage.setItem("panel.jobFilter", S.jobFilter);
    if (S.view === "current") renderActiveJobs();
    renderGlobalTasks();
    if (S.view === "current" && S.o) scheduleTaskCurves("activeJobs", S.o.activeJobs || []);
    if (S.d) { renderTaskFilters(); renderJobs(); if (S.d.game) drawProgress(); }
    void refresh();
  }
  if (S.view === "dimensions") renderDimensionsPage();
  if (S.view === "heatmap") {
    const frame = $("#heatmapFrame");
    const mode = S.heatmapViewMode === "2d" ? "2d" : "3d";
    syncPanelHeatmapModeUi(mode);
    if (frame && !frame.getAttribute("src")) {
      frame.setAttribute("src", `/heatmap/?mode=${mode}&t=${Date.now()}`);
    }
  }
  if (S.view === "spectate") {
    renderSpectatePage();
    void loadSpectateReplays();
    if (typeof loadKsvLibrary === "function") void loadKsvLibrary();
  }
  if (S.view === "new") refresh();
}

function setDimensionsArch(archKey) {
  const next = archKey === "137" ? "137" : "82";
  S.dimensionsArch = next;
  try { localStorage.setItem("panel.dimensionsArch", next); } catch {}
  renderDimensionsPage();
}

function renderDimensionsPage() {
  if (S.dimensionsArch !== "82" && S.dimensionsArch !== "137") {
    let saved = "82";
    try { saved = localStorage.getItem("panel.dimensionsArch") === "137" ? "137" : "82"; } catch {}
    S.dimensionsArch = saved;
  }
  const is137 = S.dimensionsArch === "137";
  const activeGroups = is137 && typeof OBSERVATION_GROUPS_137 !== "undefined" ? OBSERVATION_GROUPS_137 : OBSERVATION_GROUPS;
  const totalDims = is137 && typeof OBSERVATION_DIM_COUNT_137 !== "undefined" ? OBSERVATION_DIM_COUNT_137 : OBSERVATION_DIM_COUNT;
  let index = 0;
  const groups = activeGroups.map(group => {
    const start = index;
    const proBadge = group.proOnly ? ' <span class="obsProTag">137 확장</span>' : "";
    const rows = group.rows.map(([name, detail]) =>
      `<tr${group.proOnly ? ' class="obsProRow"' : ""}><td class="obsIndex">${index++}</td><td>${esc(name)}</td><td>${esc(detail)}</td></tr>`).join("");
    return `<tbody><tr class="obsGroup${group.proOnly ? " obsProGroup" : ""}"><th colspan="3">${esc(group.name)} · ${group.rows.length}차원 (${start}–${index - 1}번)${proBadge}</th></tr>${rows}</tbody>`;
  }).join("");
  const stats = activeGroups.map(group =>
    `<span${group.proOnly ? ' class="obsProStat"' : ""}><b>${group.rows.length}</b> ${esc(group.name)}</span>`).join("");
  const introDesc = is137
    ? `Pro 137 아키텍처(<code>pro_137</code>, <code>pro_137_xl</code>) 입력은 <b>${totalDims}차원</b>으로 구성됩니다. 기본 82차원(0–81번)에 물리 키 상태·재입력 쿨다운(82–95번), 드리프트·부스터·타이어 상세(96–101번), 원거리 경로 게이트 +6~+25(102–136번) 총 55차원이 추가됩니다.`
    : `표준 82 아키텍처(<code>mlp_82</code>, <code>mlp_82_wide</code>) 입력은 <b>${totalDims}차원</b>으로 고정됩니다. 순서는 학습 엔진 <code>observe()</code> 와 동일합니다 (구 76/78/80차원 폐기).`;
  put("dimensionsBody", `
    <div class="dimensionsTabs" role="tablist" aria-label="아키텍처별 관측 차원 선택">
      <button type="button" role="tab" class="dimensionsTab${!is137 ? " is-active" : ""}" data-dim-arch="82" aria-selected="${!is137}">
        <b>82 아키텍처</b><span>mlp_82 / mlp_82_wide · ${OBSERVATION_DIM_COUNT}차원</span>
      </button>
      <button type="button" role="tab" class="dimensionsTab${is137 ? " is-active" : ""}" data-dim-arch="137" aria-selected="${is137}">
        <b>137 아키텍처</b><span>pro_137 / pro_137_xl · ${typeof OBSERVATION_DIM_COUNT_137 !== "undefined" ? OBSERVATION_DIM_COUNT_137 : 137}차원</span>
      </button>
    </div>
    <div class="dimensionsIntro"><div><h2>${is137 ? "137 아키텍처 관측 차원" : "82 아키텍처 관측 차원"}</h2><p>${introDesc}</p></div><div class="dimensionsStats">${stats}</div></div>
    <div class="dimensionsTableWrap"><table class="dimensionsTable"><thead><tr><th>차원</th><th>항목명</th><th>값 / 설명</th></tr></thead>${groups}</table></div>`);
}

function speedHelpHTML() {
  const rows = SPEED_RANKING.map((row, index) =>
    `<tr${index < 2 ? ' class="speedTop"' : ""}><td class="num">${index + 1}</td><td>${esc(speedVersionLabel(row.version))}</td><td>${esc(speedTierLabel(row.version, row.tier))}</td><td class="num speedRelative">${row.relative.toFixed(1)}%</td></tr>`).join("");
  return `<div class="speedHelpIntro"><b>이론 최고속도 빠른 순</b><span>동일 카트·부스터 미사용 기준 추정; 중섭 · 표준 = 100%</span></div>
    <table class="speedHelpTable"><thead><tr><th>순위</th><th>버전</th><th>채널/등급</th><th>표준 대비</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="speedHelpNote">비율이 높을수록 빠릅니다. 한섭/중섭 클래식 Pro가 가장 빠르며, 중섭 표준과 무한부스터의 기본 최고속도는 동일합니다.</p>`;
}

function openSpeedHelp() {
  const body = $("#speedHelpBody");
  if (body) body.innerHTML = speedHelpHTML();
  const dialog = $("#speedHelpDialog");
  if (dialog && !dialog.open) dialog.showModal();
}

function closeSpeedHelp() {
  $("#speedHelpDialog")?.close();
}

function syncTaskPrimary() {
  const start = $("#taskStartButton"), next = $("#taskNextButton"), custom = $("#taskCustomButton");
  if (!start || !next || !custom) return;
  const d = S.d, simple = S.taskLevel === "simple", advanced = S.taskLevel === "advanced";
  const machine = advanced ? S.custom.machine : S.machine;
  const ready = Boolean(d && machine);
  const ownModel = Boolean(d && d.jobs.some(job => jobAtSelection(job) && job.model && job.best != null));
  const continueReady = ready && Boolean(d.latestFirst || ownModel || S.borrow !== null);
  for (const [button, visible] of [[start, simple], [next, simple], [custom, advanced]]) {
    button.hidden = !visible;
    button.disabled = !visible || !ready;
  }
  next.disabled = !simple || !continueReady;
  next.title = continueReady ? "현재 카트의 1단계 기록에서 이어서 훈련합니다" : "이 트랙에서 이 카트의 1단계 훈련을 먼저 완료하거나, 완주 기록이 있는 다른 카트의 주행 라인을 참고하세요";
  start.textContent = !d ? "1단계 · 불러오는 중…" : !machine ? "1단계 · 워커 대기" : "1단계 · 처음부터 시작";
  next.textContent = !d ? "2단계 · 불러오는 중…" : !machine ? "2단계 · 워커 대기"
    : d.latestFirst || ownModel ? "2단계 · 이어서 훈련"
    : S.borrow !== null ? "2단계 · 라인 빌려 이어서 훈련"
    : "2단계 · 1단계 먼저 필요";
  custom.textContent = !d ? "고급 · 불러오는 중…" : !machine ? "고급 · 워커 대기" : "고급 훈련 시작";
  const context = $("#taskPrimaryContext");
  if (!context) return;
  if (!d) {
    context.innerHTML = "<b>훈련 상태 불러오는 중</b><span>잠시만 기다려 주세요</span>";
    return;
  }
  const track = S.o?.maps.find(row => row.track === S.track);
  const label = track ? trackDisplayName(track) : S.track;
  const rhythm = ` · ${esc(taskRaceLabel())}` + (taskFrequencyNow() === TASK_DEFAULTS.freq ? "" : ` · ${esc(taskFrequencyNow())} Hz`);
  const setup = simple ? `1단계 ${esc(S.hours.start)}시간 · 2단계 ${esc(S.hours.next)}시간${rhythm}` : `고급 설정 · ${esc(S.custom.hours)}시간${rhythm}`;
  context.innerHTML = `<b>${esc(label)} · ${esc(kartName())}</b><span>${setup}${machine ? ` · ${esc(machine)}` : ""}</span>`;
}
function renderTaskHint() {
  if (!S.d || !isTaskSetupView() || S.taskLevel !== "simple") { put("hint", ""); return; }
  const [now, next] = hintOf();
  put("hint", `<div class="num">→</div><div><b>${esc(now)}</b><span class="dim">${esc(next)}</span></div>`);
}
const TASK_LEVEL_NOTES = {
  novice: "초보자 모드: 트랙과 카트를 고르고 시작만 누르면 2단계 훈련이 자동으로 이어집니다.",
  simple: "간편 모드: 표준 2단계 훈련, 기본 랜덤 시드 적용. 우측 하단에서 바로 시작할 수 있습니다.",
  advanced: "고급 모드: 시작 모델, KSV 참고, 보상 가중치 등 모든 훈련 파라미터를 직접 설정합니다.",
};
const noviceAvailable = () => typeof renderNovice === "function";  // a panel program older than this page lacks the script
// `remember` only for a level the user picked: falling back to 简单 on an old panel program must not stick.
function setTaskLevel(level, remember = false) {
  const wasNovice = S.taskLevel === "novice";
  S.taskLevel = level === "advanced" ? "advanced" : level === "novice" && noviceAvailable() ? "novice" : "simple";
  if (remember) localStorage.setItem("panel.level", S.taskLevel);
  if (document.body) document.body.dataset.taskLevel = S.taskLevel;
  for (const button of document.querySelectorAll("button[data-task-level]")) {
    const selected = button.dataset.taskLevel === S.taskLevel;
    button.setAttribute("aria-pressed", String(selected));
    button.classList.toggle("on", selected);
  }
  const simple = S.taskLevel === "simple", novice = S.taskLevel === "novice";
  if ($("#hint")) $("#hint").hidden = !simple;
  if ($("#train")) $("#train").hidden = !simple;
  if ($("#customHome")) $("#customHome").hidden = S.taskLevel !== "advanced";
  if ($("#taskLevelNote")) $("#taskLevelNote").textContent = TASK_LEVEL_NOTES[S.taskLevel];
  if ($("#newTaskLead")) $("#newTaskLead").textContent = novice
    ? "3단계로 바로 시작: 트랙 선택 → 카트 선택 → 훈련 시작."
    : "트랙과 카트를 선택한 뒤 바로 훈련을 시작하세요.";
  // 新手 always trains with the default race and rhythm: its page shows no menu that could say otherwise.
  // (The kart's 튜닝 is part of choosing the kart, so it stays.)
  const taskRace = taskRaceNow();
  if (novice && S.taskDraft && (taskFrequencyNow() !== TASK_DEFAULTS.freq || Number(taskRace.pet || 0) > 0
      || [taskRace.mode, taskRace.speedVersion, taskRace.speedTier].join("|") !== [TASK_DEFAULTS.mode, TASK_DEFAULTS.speedVersion, TASK_DEFAULTS.speedTier].join("|"))) {
    S.taskDraft = defaultTaskDraft(S.track, S.kart);
    renderTaskPickers();
    refreshTrainingLists();
  } else if (wasNovice && !novice && typeof restoredTaskDraft === "function"
      && (rememberedTaskFrequency() !== TASK_DEFAULTS.freq || rememberedTaskPet() > 0)) {
    S.taskDraft = restoredTaskDraft(S.track, S.kart);
    renderTaskPickers();
    refreshTrainingLists();
  }
  renderTaskHint();
  syncTaskPrimary();
  if (noviceAvailable()) renderNovice();
}
function openAppearance() { $("#appearanceDialog").showModal(); }
function closeAppearance() { $("#appearanceDialog").close(); }
function openDiagnostics() { $("#diagnosticsDialog").showModal(); }
function closeDiagnostics() { $("#diagnosticsDialog").close(); }
function renderHeroLoading(message = "트랙 및 기록 불러오는 중…", busy = true) {
  const hero = $("#hero");
  if (!hero) return;
  hero.hidden = false;
  hero.className = busy ? "hero loading" : "hero";
  hero.ariaBusy = String(busy);
  hero.innerHTML = `<div class="trackTitle"><span class="heroSkeleton thumb" aria-hidden="true"></span><div><div class="heroLoadingText" role="status">${esc(message)}</div><span class="heroSkeleton subtitle" aria-hidden="true"></span></div></div>
    <div class="tiles" aria-hidden="true">${["내 기록", "AI 대비", "AI 최고 기록"].map((label, index) => `<div class="tile${index === 0 ? " headline" : ""}"><span>${label}</span><span class="heroSkeleton score"></span><em>트랙 기록</em></div>`).join("")}</div>`;
  hero._html = hero.innerHTML;
}

function renderHero() {
  const d = S.d, best = bestOf(d), own = d.game.own;
  const old = currentBestOf(d) === Infinity && best < Infinity;
  // 差值以"내 기록"为基准：AI 比你快显示负数(绿)，比你慢显示正数(红)，一眼看出你该快/慢多少。
  const delta = best < Infinity && own != null ? best - own : null;
  const deltaText = delta == null ? "—" : `${delta > 0 ? "+" : ""}${delta.toFixed(2)}`;
  const deltaCls = delta == null ? "" : delta > 0 ? "slower" : "faster";
  const deltaNote = delta == null ? "양쪽 기록이 모두 있을 때 표시" : delta < 0 ? "초 · AI가 더 빠릅니다" : "초 · AI가 더 느립니다";
  $("#hero").hidden = false;
  $("#hero").classList.remove("loading");
  $("#hero").ariaBusy = "false";
  put("hero", `<div class="trackTitle"><span class="heroThumb"><img src="/img/${encodeURIComponent(d.track)}" alt="" onerror="this.style.display='none'">${/_rvs$/i.test(d.track) ? '<i class="reverseMark" aria-label="리버스 트랙"></i>' : ""}</span><div><h2>${esc(d.name)}</h2><span class="dim">${esc(d.track)} · ${d.laps} 랩 · ${esc(d.kind === "道具" ? "아이템" : d.kind === "竞速" ? "스피드" : d.kind)} · ${esc(kartName())}</span></div></div>
    <div class="tiles">
      <div class="tile headline" title="${own == null ? "기록 없음" : sec(own) + "초"}"><span>내 기록 <small>현재 트랙</small></span><b class="own">${raceTime(own)}</b><em>${own == null ? "게임에 이 트랙의 주행 기록이 없습니다" : "게임 원본 기록 · 분:초:밀리초"}</em></div>
      <div class="tile"><span>AI 대비</span><b class="${deltaCls}">${deltaText}</b><em>${deltaNote}</em></div>
      <div class="tile" title="${best < Infinity ? sec(best) + "초" : "기록 없음"}"><span>AI 최고 기록 <small>전체 카트</small></span><b>${raceTime(best)}</b><em>${best < Infinity ? "이 트랙 전체 카트 중 최단 기록 · 분:초:밀리초" : "이 트랙에 아직 AI 기록이 없습니다"}</em></div>
    </div>`);
}

function hintOf() {
  const o = S.o, d = S.d, active = d.jobs.filter(job => jobAtSelection(job) && job.active), replays = d.replays.filter(replayAtFrequency), newest = replays.length ? replays[0].seconds : null;
  // This hint is about the selected kart only. mapBest/allJobs cover every kart on the map and must not make a
  // different kart look trained.
  const best = Math.min(currentBestOf(d), historicalBestOf(d));
  if (!o.hub) return ["작업 분배기가 꺼져 있어 로컬 워커가 작업을 받을 수 없습니다.", "우측 상단의 '작업 분배기' 옆 '백그라운드 서비스 시작'을 누르세요."];
  if (!panelMachines(o).some(m => m.approved && m.online)) return ["로컬 워커가 오프라인입니다.", "'작업 분배기' 옆 '백그라운드 서비스 시작'을 누르고 자동 연결될 때까지 잠시 기다리세요."];
  if (active.length) {
    const job = active[0];
    return [`훈련 중: 작업 ${active.length}개 · ${job.name} (${job.hours.toFixed(2)} / ${job.planned}시간 진행${job.best != null ? `, 최고 ${raceTime(job.best)}` : ", 아직 완주 기록 없음"}).`,
            job.stage === 1 ? "완료된 뒤 '이어서 훈련 (2단계)'을 실행하세요. 초반 몇 분간 완주 기록이 없는 것은 정상입니다." : "언제든 리플레이를 내보내 주행을 확인할 수 있으며, 완료 후 더 빠르게 하려면 2단계를 다시 실행하세요."];
  }
  const free = panelMachines(o).some(usable);
  if (d.verified && d.jobs.some(job => jobAtSelection(job) && job.oldRules)
      && !d.jobs.some(job => jobAtSelection(job) && !job.oldRules && job.best != null))
    return [`기존 모델을 현재 차량 설정으로 재측정한 기록은 ${sec(d.verified.seconds)}초 (실시간 계측 ${sec(d.verified.pageSeconds)}초)입니다.`, "아래 '구 규칙' 기록은 참고용으로 보존되며, 이어서 훈련 시 현재 차량 설정으로 새 기록이 집계됩니다."];
  if (best === Infinity) return ["이 카트는 아직 이 트랙 기록이 없습니다.", free ? "처음부터 시작하거나, 이미 완주한 다른 카트의 라인을 빌려 이어서 훈련할 수 있습니다." : "로컬 훈련 슬롯이 모두 사용 중입니다. 빈 슬롯을 기다리거나 다른 작업을 중지하세요."];
  if (d.latestFirst && !d.jobs.some(job => jobAtSelection(job) && job.stage === 2)) return [`1단계 완료, 최고 ${sec(best)}초.`, "2단계(약 2시간)를 실행해 기록을 단축하세요."];
  if (newest == null || newest > best + 0.05) return [`훈련 최고 ${sec(best)}초, ${newest == null ? "아직 내보낸 리플레이 없음" : `내보낸 리플레이는 ${sec(newest)}초`}.`, "아래 주행 라인 비교에서 리플레이 내보내기를 누르면 주행을 확인할 수 있습니다."];
  return [`이 트랙의 현재 최고 기록은 ${sec(best)}초이며 리플레이가 내보내졌습니다.`, "더 단축하려면 '이어서 훈련 (2단계)'을 다시 실행하거나 '고급 훈련 설정'에서 시작점과 설정을 바꿔 보세요. AI 실시간 주행을 보려면 우측 상단 '게임 본체 / AI 드라이버 → AI 주행'을 선택하세요."];
}

function workerIsLocal(machine) {
  const address = String(machine?.address || "").trim();
  return Boolean(machine?.localWorker || machine?.local || ["127.0.0.1", "localhost", "::1", "[::1]"].includes(address));
}
function workerAddress(machine) {
  const address = String(machine?.address || "").trim();
  return workerIsLocal(machine) ? "로컬" : address;
}

function workerMonitorUrl(machine) {
  const address = workerIsLocal(machine) ? "127.0.0.1" : String(machine?.address || "").trim();
  if (!address || address === "?" || /[\s/@?#\\]/.test(address)) return null;
  try {
    const port = Number(S.o?.workerPort) || 8892;
    const url = new URL(`http://${address.includes(":") && !address.startsWith("[") ? `[${address}]` : address}:${port}/`);
    return url.port === String(port) && !url.username && !url.password ? url.href : null;
  } catch { return null; }
}

// ---- 1·2·3단계 배치/정밀도 프리셋 (farm/state/gpu-profile.json 동적 연동 + VRAM 자동 비활성화) ----
const TRAIN_PHASES = [
  { id: "stage1", label: "1단계 · 초반 고속 (1/8 · BF16 · LR 4e-4 · 기본값)", shortLabel: "1단계(1/8)", divisor: 8, defaultPrecision: "bf16", lr: 4e-4, lrLabel: "4e-4" },
  { id: "stage2", label: "2단계 · 중후반 정밀화 (1/16 · BF16 · LR 2e-4)", shortLabel: "2단계(1/16)", divisor: 16, defaultPrecision: "bf16", lr: 2e-4, lrLabel: "2e-4" },
  { id: "stage3", label: "3단계 · 후반 고밀도 정밀화 (1/32 · BF16 · LR 1e-4)", shortLabel: "3단계(1/32·BF16)", divisor: 32, defaultPrecision: "bf16", lr: 1e-4, lrLabel: "1e-4" },
  { id: "stage4", label: "4단계 · 최종 미세 조정 (1/32 · FP32 · LR 5e-5)", shortLabel: "4단계(1/32·FP32)", divisor: 32, defaultPrecision: "fp32", lr: 5e-5, lrLabel: "5e-5" },
];
const PHASE_BATCH_RATIOS = [4, 8, 16, 32, 64];
const PHASE_VRAM_SAFE_PCT = 92.0; // 벤치마크가 이미 80% VRAM 상한을 강제하므로 실 학습 안전 상한 92% 적용
const PHASE_TRAIN_VRAM_MULT = 1.06; // 실 학습 시 allocator 단편화·체크포인트·eval 오버헤드(+6%)
function getArchMaxMicrobatch(archId) {
  const key = String(archId || "mlp_82").trim();
  if (key === "foundation_v1_xl") return 256;
  if (key === "foundation_v1") return 512;
  if (key.startsWith("pro_137")) return 16384;
  if (key === "mlp_82") return 524288;
  return 262144;
}
function estimatePhaseVram(profile, targetMb, bf16, oomPairs, archId = "mlp_82") {
  if (!profile || !targetMb) return { insufficient: false, estMib: 0, totalMib: 0, estPct: 0, reason: "" };
  const totalMib = Number(profile.totalVramMib) || 0;
  const peakMib = Number(profile.peakVramMib) || 0;
  const benchMb = Number(profile.minibatch) || 0;
  const envs = Number(profile.envs) || 0;
  const maxMicro = getArchMaxMicrobatch(archId);
  const effectiveTargetMb = Math.min(targetMb, maxMicro);
  // 1) Explicit OOM recorded in benchmark report for same/smaller (envs, effective microbatch)
  if (Array.isArray(oomPairs) && oomPairs.some(([e, m]) => e <= envs && m <= effectiveTargetMb)) {
    return { insufficient: true, estMib: totalMib, totalMib, estPct: 100, reason: "벤치마크 OOM 이력" };
  }
  if (totalMib <= 0 || peakMib <= 0 || benchMb <= 0) {
    return { insufficient: false, estMib: peakMib, totalMib, estPct: totalMib > 0 ? (100 * peakMib / totalMib) : 0, reason: "" };
  }
  // 2) Activation VRAM caps at maxMicro via automatic microbatch gradient accumulation
  const effectiveBenchMb = Math.min(benchMb, maxMicro);
  const mibPerSample = bf16 ? (4864 / 1048576) : (6963 / 1048576);
  let benchEstMib;
  if (effectiveTargetMb <= effectiveBenchMb) {
    benchEstMib = Math.max(2048, peakMib - (effectiveBenchMb - effectiveTargetMb) * mibPerSample * 0.85);
  } else {
    benchEstMib = peakMib + (effectiveTargetMb - effectiveBenchMb) * mibPerSample;
  }
  const runtimeMarginMib = Math.min(1024, totalMib * 0.03);
  const estMib = benchEstMib * PHASE_TRAIN_VRAM_MULT + runtimeMarginMib;
  const estPct = (100 * estMib) / totalMib;
  const insufficient = estPct > PHASE_VRAM_SAFE_PCT;
  const reason = insufficient ? `실 학습 VRAM 여유 부족 (${(estMib / 1024).toFixed(1)}/${(totalMib / 1024).toFixed(1)} GiB)` : "";
  return { insufficient, estMib: Math.round(estMib), totalMib, estPct: Math.round(estPct * 10) / 10, reason };
}
function resolveArchGpuProfiles(gp, archId = null) {
  const archKey = String(archId || S.singleArch || "mlp_82").trim() || "mlp_82";
  const archsMap = gp && gp.archs && typeof gp.archs === "object" ? gp.archs : null;
  const hasAnyArchs = Boolean(archsMap && Object.keys(archsMap).length > 0);
  if (archsMap && archsMap[archKey] && typeof archsMap[archKey] === "object") {
    return {
      arch: archKey,
      fp32: archsMap[archKey].fp32 || null,
      bf16: archsMap[archKey].bf16 || null,
      fromArch: true,
    };
  }
  if (archKey === "mlp_82" || !hasAnyArchs) {
    return {
      arch: archKey,
      fp32: (gp && gp.fp32) || null,
      bf16: (gp && gp.bf16) || null,
      fromArch: false,
    };
  }
  return { arch: archKey, fp32: null, bf16: null, fromArch: false };
}
function resolveTrainPhase(phaseId, precisionPref = "auto", ratioOverride = null, archId = null) {
  const phase = TRAIN_PHASES.find(p => p.id === phaseId) || TRAIN_PHASES[0];
  const gp = S.o?.gpuProfiles || {};
  const archProf = resolveArchGpuProfiles(gp, archId);
  const hasBf16 = Boolean(archProf.bf16 && Number(archProf.bf16.envs) > 0);
  const hasFp32 = Boolean(archProf.fp32 && Number(archProf.fp32.envs) > 0);
  let precision = precisionPref === "auto" ? phase.defaultPrecision : precisionPref;
  if (precision === "bf16" && !hasBf16 && hasFp32) precision = "fp32";
  if (precision === "fp32" && !hasFp32 && hasBf16) precision = "bf16";
  const profile = precision === "bf16" ? (archProf.bf16 || archProf.fp32 || null) : (archProf.fp32 || archProf.bf16 || null);
  const envs = profile ? Number(profile.envs) : 0;
  const rollout = profile ? (Number(profile.rollout) || 256) : 256;
  const graphSteps = profile ? Number(profile.graph_steps ?? 64) : 64;
  const divisor = PHASE_BATCH_RATIOS.includes(Number(ratioOverride)) ? Number(ratioOverride) : phase.divisor;
  const totalSamples = envs > 0 ? envs * rollout : 0;
  const minibatch = totalSamples > 0 ? Math.max(4096, Math.min(totalSamples, Math.floor(totalSamples / divisor))) : null;
  const updatesPerEpoch = (totalSamples > 0 && minibatch > 0) ? Math.max(1, Math.round(totalSamples / minibatch)) : divisor;
  const updatesPerRound = updatesPerEpoch * 4;
  const bf16 = precision === "bf16" && (hasBf16 || precisionPref === "bf16");
  const oomSource = (archProf.fromArch && gp.archs?.[archProf.arch]?.oom) || (archProf.arch === "mlp_82" ? gp.oom : null);
  const oomPairs = (oomSource && oomSource[bf16 ? "bf16" : "fp32"]) || [];
  const vram = estimatePhaseVram(profile, minibatch, bf16, oomPairs, archProf.arch);
  return {
    phase, phaseId: phase.id, arch: archProf.arch, fromArch: archProf.fromArch,
    divisor, ratioOverridden: PHASE_BATCH_RATIOS.includes(Number(ratioOverride)),
    precision: bf16 ? "bf16" : "fp32",
    bf16, profile, hasProfile: Boolean(profile), hasBf16, hasFp32,
    gpu: gp.gpu || "", envs, rollout, graphSteps, totalSamples, minibatch,
    updatesPerEpoch, updatesPerRound,
    lr: phase.lr, lrLabel: phase.lrLabel || (phase.lr != null ? String(phase.lr) : "3e-4"),
    vram, disabled: vram.insufficient,
  };
}
function pickAvailablePhaseId(preferredId, precisionPref = "auto") {
  const all = TRAIN_PHASES.map(p => resolveTrainPhase(p.id, precisionPref));
  const wanted = all.find(r => r.phaseId === preferredId);
  if (wanted && !wanted.disabled) return wanted.phaseId;
  const firstOk = all.find(r => !r.disabled);
  return firstOk ? firstOk.phaseId : TRAIN_PHASES[TRAIN_PHASES.length - 1].id;
}
function pickAvailableRatio(phaseId, precisionPref, preferredDivisor) {
  const div = Number(preferredDivisor);
  if (!PHASE_BATCH_RATIOS.includes(div)) return null;
  const startIdx = PHASE_BATCH_RATIOS.indexOf(div);
  for (let i = startIdx; i < PHASE_BATCH_RATIOS.length; i++) {
    const r = resolveTrainPhase(phaseId, precisionPref, PHASE_BATCH_RATIOS[i]);
    if (!r.disabled) return PHASE_BATCH_RATIOS[i];
  }
  return PHASE_BATCH_RATIOS[PHASE_BATCH_RATIOS.length - 1];
}
function getTrainPrecisionPref() {
  if (!S.trainPrecision) {
    const saved = localStorage.getItem("panel.trainPrecision");
    S.trainPrecision = ["auto", "bf16", "fp32"].includes(saved) ? saved : "auto";
  }
  return S.trainPrecision;
}
function getTrainPhaseId() {
  if (!S.trainPhase) {
    const saved = localStorage.getItem("panel.trainPhase");
    S.trainPhase = TRAIN_PHASES.some(p => p.id === saved) ? saved : "stage1";
  }
  if (!S.trainRatio) {
    const safeId = pickAvailablePhaseId(S.trainPhase, getTrainPrecisionPref());
    if (safeId !== S.trainPhase) S.trainPhase = safeId;
  }
  return S.trainPhase;
}
function getTrainRatioOverride() {
  if (S.trainRatio === undefined) {
    const saved = Number(localStorage.getItem("panel.trainRatio"));
    S.trainRatio = PHASE_BATCH_RATIOS.includes(saved) ? saved : null;
  }
  if (S.trainRatio != null) {
    const safeRatio = pickAvailableRatio(getTrainPhaseId(), getTrainPrecisionPref(), S.trainRatio);
    if (safeRatio !== S.trainRatio) S.trainRatio = safeRatio;
  }
  return S.trainRatio;
}
function phaseMetricsHtml(resolved) {
  if (!resolved) return "";
  const vram = resolved.vram || {};
  const vramCls = vram.insufficient ? "bad" : (vram.estPct >= 78 ? "warn" : "");
  const vramVal = vram.totalMib > 0
    ? `${(vram.estMib / 1024).toFixed(1)} / ${(vram.totalMib / 1024).toFixed(1)} GiB (${vram.estPct}%)`
    : "프로파일 미측정";
  const mbVal = resolved.minibatch ? `${resolved.minibatch.toLocaleString()} (1/${resolved.divisor})` : `1/${resolved.divisor}`;
  return `<div class="phaseMetrics">
    <span class="phaseMetric ${vramCls}">예상 VRAM <b>${esc(vramVal)}</b></span>
    <span class="phaseMetric">라운드당 학습 수 <b>최대 ${resolved.updatesPerRound.toLocaleString()}회</b> (${resolved.updatesPerEpoch}×4에폭)</span>
    <span class="phaseMetric">미니배치 <b>${esc(mbVal)}</b></span>
    <span class="phaseMetric">LR <b>${esc(resolved.lrLabel)}</b></span>
  </div>`;
}
function phaseSummaryText(resolved) {
  const archTag = resolved.arch ? `[${resolved.arch}] ` : "";
  if (!resolved.hasProfile) {
    return `${archTag}${resolved.bf16 ? "BF16" : "FP32"} · GPU 벤치마크 프로파일(gpu-profile.json) 없음 (기본 설정 사용${resolved.lrLabel ? ` · LR ${resolved.lrLabel}` : ""})`;
  }
  return `${archTag}적용값: ${resolved.bf16 ? "BF16" : "FP32"} · envs=${resolved.envs.toLocaleString()} · minibatch=${resolved.minibatch.toLocaleString()} (1/${resolved.divisor}) · graph=${resolved.graphSteps} · LR ${resolved.lrLabel}`;
}
function applyCustomPhase(phaseId, overrideBf16 = null, overrideDivisor = null) {
  const c = S.custom;
  if (phaseId === "manual") {
    c.phase = "manual";
    if (PHASE_BATCH_RATIOS.includes(Number(overrideDivisor))) {
      const pref = overrideBf16 === null ? (c.switches["--bf16"] ? "bf16" : "fp32") : (overrideBf16 ? "bf16" : "fp32");
      const safeRatio = pickAvailableRatio("stage1", pref, Number(overrideDivisor));
      c.ratioDivisor = safeRatio;
      const r = resolveTrainPhase("stage1", pref, safeRatio);
      c.switches["--bf16"] = r.bf16;
      if (r.minibatch) c.values["--minibatch"] = String(r.minibatch);
    }
    return;
  }
  const pref = overrideBf16 === null ? "auto" : (overrideBf16 ? "bf16" : "fp32");
  const safeId = overrideDivisor == null ? pickAvailablePhaseId(phaseId, pref) : phaseId;
  const safeRatio = overrideDivisor == null ? null : pickAvailableRatio(safeId, pref, overrideDivisor);
  c.phase = safeId;
  c.ratioDivisor = safeRatio;
  const resolved = resolveTrainPhase(safeId, pref, safeRatio);
  c.switches["--bf16"] = resolved.bf16;
  c.values["--minibatch"] = resolved.minibatch ? String(resolved.minibatch) : "";
  c.values["--lr"] = resolved.lrLabel || (resolved.lr != null ? String(resolved.lr) : "");
}
function ensureCustomPhaseInit() {
  const c = S.custom;
  if (!c.phaseInitialized && S.o?.gpuProfiles) {
    c.phaseInitialized = true;
    applyCustomPhase(c.phase || "stage1");
  }
}

function workerSlotsSelectHTML(machine) {
  const slots = Math.min(4, Math.max(1, Number(machine.slots) || 1));
  const disabled = !machine.approved || !machine.online;
  return `<select class="workerSlotsSelect" data-act="worker-slots" data-machine="${esc(machine.name)}" data-prev-slots="${slots}" aria-label="${esc(machine.name)} 동시 작업 수" title="동시 실행 가능한 최대 작업 수 (1~4개)" style="width:auto;min-width:0;padding:2px 6px;font-size:12px" ${disabled ? "disabled" : ""}>${[1, 2, 3, 4].map(n => `<option value="${n}" ${n === slots ? "selected" : ""}>동시 ${n}개</option>`).join("")}</select>`;
}

async function changeWorkerSlots(selectEl) {
  const machine = selectEl.dataset.machine;
  const slots = Number(selectEl.value);
  const prev = selectEl.dataset.prevSlots || String(slots);
  if (!machine || !Number.isInteger(slots) || slots < 1 || slots > 4) {
    selectEl.value = prev;
    return;
  }
  selectEl.disabled = true;
  try {
    const result = await postJsonResult("/api/do", { action: "worker-slots", machine, slots });
    const text = (result.text || result.error || "").trim();
    if (!result.ok) {
      selectEl.value = prev;
      note(false, text || "동시 작업 수 변경에 실패했습니다.");
      return;
    }
    const nextSlots = String(result.slots ?? slots);
    selectEl.dataset.prevSlots = nextSlots;
    selectEl.value = nextSlots;
    note(true, text || `${machine} 동시 작업 수를 ${nextSlots}개로 변경했습니다.`);
    await refresh();
  } catch (error) {
    selectEl.value = prev;
    note(false, "패널 프로그램 응답 없음: " + error.message);
  } finally {
    selectEl.disabled = false;
  }
}

function renderTrain() {
  const o = S.o, d = S.d, hasModel = d.jobs.some(job => jobAtSelection(job) && job.model && job.best != null);
  const machines = panelMachines(o);
  if (!machines.some(m => m.name === S.machine && usable(m))) S.machine = (machines.find(usable) || {}).name || null;
  const kartLabel = id => (S.o.karts || []).find(k => k.id === id)?.name || `카트 ${id}`;
  const machineCard = m => {
    const available = usable(m), slots = Math.max(1, m.slots || 1), running = m.running ?? (m.job ? 1 : 0);
    const ready = m.approved && m.online;
    const status = !m.approved ? "연결 대기" : !m.online ? "오프라인" : !running ? "여유" : freeSlots(m) > 0 ? "여유 있음" : "가득 참";
    const jobs = m.jobs || (m.job ? [{ name: m.job, kart: m.jobKart }] : []);
    const environmentBusy = m.environmentPending || m.environmentState === "preparing";
    return `<div class="machine ${available ? "" : "off"} ${ready || !m.approved ? "" : "unavailable"} ${m.name === S.machine ? "pick" : ""}" data-worker="${esc(m.name)}" ${m.online ? "" : 'inert aria-disabled="true" title="워커가 오프라인이라 현재 작업을 실행할 수 없습니다"'} ${available ? `data-machine="${esc(m.name)}" role="button" tabindex="0" aria-pressed="${m.name === S.machine}" aria-label="로컬 워커 ${esc(m.name)} 선택"` : ""}>${m.name === S.machine ? '<span class="machinePick" aria-label="선택됨">선택됨</span>' : ""}
      <div class="machineHead"><b><span class="machineName">${esc(m.name)}</span>${workerIsLocal(m) ? '<small class="machineLocal">로컬</small>' : ""}${m.runtime?.device === "cuda" ? '<small class="machineGpu" title="CUDA 실측 완료">&#9889; GPU</small>' : m.runtime?.device === "cpu" ? '<small class="machineCpu" title="CPU 실측 완료">&#128034; CPU</small>' : ""}</b><span class="state ${ready && freeSlots(m) > 0 ? "run" : ""}">${status}</span></div>
      <span>위치: <strong>${esc(workerAddress(m) || "알 수 없음")}</strong> · ${m.cpus ?? "?"} 스레드</span>
      ${m.runtime?.device ? `<span title="${esc(m.runtime.python || '')}">훈련 장치: <strong>${esc(m.runtime.device === 'cuda' ? m.runtime.gpu || 'NVIDIA GPU' : 'CPU')}</strong> · Torch ${esc(m.runtime.torch || '')}</span>` : ""}
      <div class="machineActions"><div><span>자동 부하 분산</span><span class="dim">${esc(m.loadBalance || (m.adaptive ? "단일 작업 시 전체 리소스 사용, 다중 작업 시 공유" : "워커 재시작 후 동적 조절 활성화"))}</span></div>
        <button class="small monitorOpen" data-open="worker-monitor" data-name="${esc(m.name)}" ${!m.online ? 'disabled title="PC 오프라인"' : workerMonitorUrl(m) ? `title="${esc(workerMonitorUrl(m))}"` : 'disabled title="PC IP 미확인"'}>모니터링 열기</button></div>
      ${ready ? `<div class="machineSlots" role="img" aria-label="훈련 슬롯 ${slots}개 중 ${running}개 사용, ${freeSlots(m)}개 여유">${Array.from({ length: slots }, (_, index) => `<i class="machineSlot ${index < running ? "busy" : ""}" title="${index < running ? "훈련 중" : "여유 슬롯"}"></i>`).join("")}</div>
        <div class="machineSummary"><span><strong>${running}/${slots}</strong> 훈련 중</span><span class="free">여유 ${freeSlots(m)}</span>${m.queued ? `<span>대기 ${m.queued}</span>` : ""}${workerSlotsSelectHTML(m)}</div>` : `<div class="machineSummary">${workerSlotsSelectHTML(m)}</div>`}
      ${jobs.length ? `<details data-machine-details="${esc(m.name)}"><summary>작업 ${jobs.length}개 보기</summary>${jobs.map(j => `<span class="machineJob" title="${esc(j.name)} · ${esc(kartLabel(j.kart))}">${j.status === "queued" ? "대기 · " : "● "}${esc(j.name)}</span>`).join("")}</details>` : ""}
      ${m.resourceWait ? `<span class="dim">${esc(m.resourceWait)}</span>` : ""}
      ${m.approved ? `<button class="small" data-act="worker-environment" data-name="${esc(m.name)}" ${!m.online || !m.environmentManage || environmentBusy ? "disabled" : ""} title="${m.environmentManage ? 'CUDA 또는 CPU 환경을 자동 선택합니다. 진행 중인 훈련이 있으면 종료 후 실행됩니다' : '프로젝트 업데이트 및 백그라운드 서비스 재시작 후 여기서 환경을 준비할 수 있습니다'}">${m.environmentPending ? "설치 대기" : m.environmentState === "preparing" ? "환경 준비 중…" : m.environmentState === "failed" ? "환경 설치 재시도" : "훈련 환경 설치/검사"}</button>${!m.environmentManage ? '<span class="dim">워커 버전이 오래되었습니다. 업데이트 후 백그라운드 서비스를 재시작하세요</span>' : ""}` : ""}</div>`;
  };
  const canContinue = hasModel || S.borrow !== null || d.latestFirst;
  const expanded = [...document.querySelectorAll("#train details[open]")].map(el => el.dataset.machineDetails);
  const machineCards = machines.map(machineCard).join("") || `<p class="dim">로컬 워커가 오프라인입니다. 백그라운드 서비스를 시작하세요.</p>`;
  const statusNote = d.jobs.some(job => jobAtSelection(job) && job.active && job.stage === 1) ? "현재 1단계 훈련 중입니다. 완료 후 2단계를 시작하세요." : hasModel ? "이 카트는 이미 이 트랙 모델이 있으므로 2단계(이어서 훈련)를 권장합니다." : "이 카트는 아직 사용 가능한 모델이 없습니다. 처음부터 시작하거나 다른 카트의 라인을 참고할 수 있습니다.";
  const rhythm = `경기 설정 ${esc(taskRaceLabel())}; 작업 빈도 ${esc(taskFrequencyNow())} Hz (${16 * taskRepeatNow()}ms · repeat=${taskRepeatNow()}).`;
  const destination = `${S.machine ? `로컬 워커(${esc(S.machine)})에서 실행됩니다.` : "로컬 워커가 오프라인이라 우측 하단 버튼을 누를 수 없습니다."} ${rhythm}${canContinue ? "" : " 2단계는 1단계 기록이 있거나 참고할 카트를 선택해야 시작할 수 있습니다."}`;
  put("train", `<div class="trainColumns">
    <div class="trainLeft"><div class="trainColHead"><h2>로컬 훈련</h2><span class="dim">워커 상태</span></div>
      <div class="machines" id="trainMachines">${machineCards}</div>
      <p id="trainStatusNote">${statusNote}</p>
      <p class="dim" id="trainDestination">${destination}</p></div>
    <div class="steps">${(() => {
      const precPref = getTrainPrecisionPref();
      const phaseId = getTrainPhaseId();
      const ratioOverride = getTrainRatioOverride();
      const resolved = resolveTrainPhase(phaseId, precPref, ratioOverride);
      const phaseOpts = TRAIN_PHASES.map(p => {
        const r = resolveTrainPhase(p.id, "auto");
        const detail = r.disabled ? ` — ${r.vram.reason || "VRAM 부족"}`
          : r.minibatch ? ` — ${r.bf16 ? "BF16" : "FP32"} mb=${r.minibatch.toLocaleString()}` : "";
        return `<option value="${p.id}" ${p.id === phaseId ? "selected" : ""}${r.disabled ? " disabled" : ""}>${esc(p.label + detail)}</option>`;
      }).join("");
      const ratioOpts = PHASE_BATCH_RATIOS.map(div => {
        const r = resolveTrainPhase(phaseId, resolved.precision, div);
        const tag = r.disabled ? ` — ${r.vram.reason || "VRAM 부족"}` : ` (라운드당 최대 ${r.updatesPerRound}회)`;
        return `<option value="${div}" ${resolved.divisor === div ? "selected" : ""}${r.disabled ? " disabled" : ""}>배치 비율 1/${div}${esc(tag)}</option>`;
      }).join("");
      return `<div class="phaseCard">
        <div class="phaseCardHead"><b>훈련 단계 프리셋 (배치 비율 · 정밀도)</b><span>${esc(resolved.gpu ? `${resolved.gpu} · ${resolved.arch} 프로파일 연동` : `${resolved.arch} · gpu-profile.json 동적 연동`)}</span></div>
        <div class="phaseControls">
          <select id="trainPhaseSelect" aria-label="훈련 배치·정밀도 단계">${phaseOpts}</select>
          <select id="trainRatioSelect" aria-label="미니배치 비율">${ratioOpts}</select>
          <select id="trainPrecisionSelect" aria-label="연산 정밀도 프로파일">
            <option value="bf16" ${resolved.precision === "bf16" ? "selected" : ""}${!resolved.hasBf16 && resolved.hasFp32 ? " disabled" : ""}>BF16 프로파일${resolved.hasBf16 ? "" : " (미측정)"}</option>
            <option value="fp32" ${resolved.precision === "fp32" ? "selected" : ""}${!resolved.hasFp32 && resolved.hasBf16 ? " disabled" : ""}>FP32 프로파일${resolved.hasFp32 ? "" : " (미측정)"}</option>
          </select>
        </div>
        ${phaseMetricsHtml(resolved)}
        <p class="phaseSummary ${resolved.hasProfile ? "" : "dim"}" id="trainPhaseSummary">${esc(phaseSummaryText(resolved))}</p>
      </div>`;
    })()}<div class="step stack"><div class="head"><b>1단계: 처음부터 학습</b><br><span>완주와 드리프트·부스터 충전을 처음부터 학습합니다. 이미 모델이 있다면 2단계로 이어서 훈련하는 편이 좋습니다.</span></div>
      <div class="controls"><label class="hours"><input type="number" data-hours="start" min="0.1" max="24" step="0.5" value="${S.hours.start}"> 시간</label><span class="taskControlHint">우측 하단 버튼으로 시작</span></div></div>
    <div class="step stack"><div class="head"><b>2단계: 이어서 훈련 (기록 단축)</b><br><span>기본적으로 현재 카트의 최고 모델에서 이어서 훈련합니다. 다른 카트의 주행 라인을 시작점으로 빌려올 수도 있습니다(원본 모델은 변경되지 않음).</span></div>
      <div class="controls"><label>라인 참고 카트: <select id="borrowSelect" data-borrow>
         <option value="" ${S.borrow === null && !S.fromFirst ? "selected" : ""}>참고 안 함 (현재 카트의 최고 모델 사용)</option>
         ${d.latestFirst ? `<option value="__latest_first__" ${S.fromFirst ? "selected" : ""}>현재 카트 최근 1단계 (${sec(d.latestFirst.seconds)}초)</option>` : ""}
         ${(d.borrowable || []).map(k => `<option value="${k.id}" ${k.id === S.borrow ? "selected" : ""}>${esc(k.name)} (${sec(k.seconds)}초)</option>`).join("")}
      </select></label>
      <button class="small" data-act="borrow-refresh" aria-label="목록 새로고침" ${S.listsRefreshing ? "disabled" : ""}>${S.listsRefreshing ? "새로고침 중…" : "새로고침"}</button>
      <label class="hours"><input type="number" data-hours="next" min="0.1" max="24" step="0.5" value="${S.hours.next}"> 시간</label>
      <span class="taskControlHint">${canContinue ? "우측 하단 버튼으로 이어서 훈련" : "기록이 있거나 참고 카트를 선택해야 시작 가능"}</span></div></div></div></div>`);
  // The hours/borrowing fields may keep the form focused for minutes. Machine state and dispatch availability
  // still follow each overview, without replacing those fields or losing what the user is typing.
  put("trainMachines", machineCards);
  put("trainStatusNote", statusNote);
  put("trainDestination", destination);
  $("#train").classList.remove("taskLoading");
  for (const details of document.querySelectorAll("#train details[data-machine-details]")) details.open = expanded.includes(details.dataset.machineDetails);
  syncTaskPrimary();
}

// ---- 고급 훈련 설정 ----
const isChainedStart = value => {
  const s = String(value || "");
  return s === "__prev_best__" || s === "__prev_last__" || s.startsWith("after:");
};
function parseChainedStart(value) {
  const s = String(value || "");
  if (s === "__prev_best__" || s === "__prev_last__") {
    return { kind: "prev", start: s, after: null, afterWhich: s === "__prev_last__" ? "last" : "best" };
  }
  if (s.startsWith("after:")) {
    const rest = s.slice("after:".length);
    const sep = rest.lastIndexOf(":");
    if (sep > 0) {
      const suffix = rest.slice(sep + 1);
      if (suffix === "best" || suffix === "last") {
        return { kind: "after", start: "", after: rest.slice(0, sep), afterWhich: suffix };
      }
    }
    return { kind: "after", start: "", after: rest, afterWhich: "best" };
  }
  return null;
}
function customModelStarts() {
  return [...(S.d?.jobs || [])].filter(job => jobAtSelection(job))
    .sort((a, b) => (a.best ?? 1e9) - (b.best ?? 1e9)).flatMap(job => [
    job.model && job.imported ? [job.name, `가져옴 · ${job.imported.filename} (파일명 기록, 미검증)`] :
    job.model && job.best != null ? [job.name, `${job.name} · 최고 기록 ${sec(job.best)}초`] : null,
    job.last ? [job.name + ":last", job.imported ? `가져옴 · ${job.imported.filename} (마지막 모델, 미검증)` : `${job.name} · 마지막 네트워크`] : null]).filter(Boolean);
}
function customVariantModelStarts(sibling) {
  return [...(S.d?.variantModels || [])]
    .filter(job => Boolean(job.isSiblingVariant) === sibling && jobAtSelection(job))
    .flatMap(job => {
      const prefix = job.map ? `[${job.map}] ` : "";
      return [
        job.model && job.imported ? [job.name, `${prefix}가져옴 · ${job.imported.filename} (best, 미검증)`] :
        job.model && job.best != null ? [job.name, `${prefix}${job.name} · best (${sec(job.best)}초)`] :
        job.model ? [job.name, `${prefix}${job.name} · best`] : null,
        job.last ? [job.name + ":last", job.imported ? `${prefix}가져옴 · ${job.imported.filename} (last, 미검증)` : `${prefix}${job.name} · last`] : null,
      ];
    }).filter(Boolean);
}
function customChainedJobs() {
  const byName = new Map();
  for (const job of [...(S.d?.jobs || []), ...(S.o?.activeJobs || [])]) {
    if (!job || !job.name) continue;
    byName.set(job.name, job);
  }
  return [...byName.values()]
    .filter(job => (job.status === "queued" || job.status === "running" || job.status === "stopping")
      && job.trainMode !== "base"
      && (job.map == null || job.map === S.track)
      && (job.kart == null || Number(job.kart) === Number(S.kart))
      && jobAtSelection(job))
    .sort((a, b) => (Number(b.submitted) || jobStart(b)) - (Number(a.submitted) || jobStart(a))
      || String(b.name).localeCompare(String(a.name)));
}
function customChainedStarts() {
  const jobs = customChainedJobs();
  if (!jobs.length) return [];
  return [
    ["__prev_best__", "[이전 큐 작업의 best 모델로 계속]"],
    ["__prev_last__", "[이전 큐 작업의 last 모델로 계속]"],
    ...jobs.flatMap(job => [
      [`after:${job.name}:best`, `${job.name} · 완료 후 best 모델로 계속`],
      [`after:${job.name}:last`, `${job.name} · 완료 후 last 모델로 계속`],
    ]),
  ];
}
// [value, label] of every model or chained active/queued job of this map and kart a run can start from.
function customStarts() {
  return [...customModelStarts(), ...customVariantModelStarts(true), ...customVariantModelStarts(false), ...customChainedStarts()];
}

async function importModel(file) {
  if (!file) return;
  const button = $("#importModelButton");
  if (button) { button.disabled = true; button.textContent = "가져오는 중…"; }
  try {
    if (!file.size || file.size > 64 * 1024 * 1024) throw new Error("PT 파일이 비어 있거나 64 MB를 초과합니다.");
    const response = await fetch("/api/model-import", { method: "POST", headers: {
      "Content-Type": "application/octet-stream", "X-Model-Filename": encodeURIComponent(file.name) }, body: file });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || result.text || "가져오기 실패");
    const dialog = $("#transferDialog");
    if (dialog?.open) dialog.close();
    setTaskLevel("advanced");
    selectContext(result.track, result.kart);
    setKartBuild(result.kart, result.build || "");  // a model of a built kart continues on that build
    setTaskRace(result.mode, `${result.speedVersion}:${result.speedTier}`);
    await refresh();
    if (S.track === result.track && S.kart === result.kart) {
      S.custom.start = result.start; renderCustom();
      $("#custom")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    note(true, result.text);
  } catch (error) { note(false, error.message); }
  finally {
    if (button) { button.disabled = false; button.textContent = "모델 가져오기 · PT"; }
    $("#importModelFile").value = "";
  }
}
const customMachines = () => panelMachines(S.o).filter(m => m.approved && m.online);
// The value the standard steps give a setting: only the gauge reward depends on where the run starts.
const customStandard = knob => knob.name === "--gauge-reward" ? (isChainedStart(S.custom.start) || S.custom.start ? 0 : S.d.gauge) : knob.standard;
const customValue = knob => { const text = S.custom.values[knob.name]; return text == null || text === "" ? null : Number(text); };
const isPopartLossNow = () => (typeof taskCriticLossNow === "function" ? taskCriticLossNow() : "mse") === "hl_gauss_popart";
const isPopartManagedKnob = knob => isPopartLossNow() && (knob.name === "--critic-vmin" || knob.name === "--critic-vmax");
const customChanged = knob => !isPopartManagedKnob(knob) && customValue(knob) != null
  && (knob.name === "--seed" || customValue(knob) !== customStandard(knob));
// What the form changes, in words.
function customChanges() {
  const popartExtra = isPopartLossNow()
    ? [
        ...(popartSigmaNow() !== 5 ? [`적응형 HL-Gauss 범위: ±${popartSigmaNow()}σ`] : []),
        ...(popartResetNow() !== "auto" ? [`PopArt 처리: ${popartResetLabel(popartResetNow())}`] : []),
      ]
    : [];
  return [...S.d.knobs.filter(customChanged).map(knob => knob.name === "--seed"
            ? `${knob.label}: ${customValue(knob)}` : POSITION_FLAGS.includes(knob.name)
              ? `${knob.label}: ${positionLabel(customValue(knob))}` : `${knob.label} ${customStandard(knob)} → ${customValue(knob)}`),
          ...popartExtra,
          ...(S.custom.ksvRef ? [`KSV 참고: ${S.custom.ksvRef.source} (${sec(S.custom.ksvRef.seconds)}초)`] : []),
          ...(S.custom.shortcutStart && Number(S.custom.shortcutStartProb) > 0
            ? [`지름길 시작: ${S.custom.shortcutStart} (${Math.round(Number(S.custom.shortcutStartProb) * 100)}%)`] : []),
          ...S.d.switches.filter(item => S.custom.switches[item.name]).map(item => item.label)];
}
function customDiff() {
  const rows = customChanges();
  return rows.length ? `기본 설정과 다른 항목 (${rows.length}개): <b>${rows.map(esc).join("; ")}</b>`
    : `현재 기본 설정과 동일합니다: ${S.custom.start ? "2단계(이어서 훈련)와 동일 (시작 모델만 지정)" : "1단계(처음부터)와 동일"}.`;
}
// Typing in a box updates the summary line and the 已改 marks only: the form is never redrawn under the cursor.
const isHlGaussCriticLoss = loss => loss === "hl_gauss" || loss === "hl_gauss_popart";
const POPART_SIGMA_OPTIONS = [3, 4, 5, 6, 7];
const popartSigmaNow = () => {
  const raw = Number(S.custom?.popartSigma ?? localStorage.getItem("panel.popartSigma"));
  return POPART_SIGMA_OPTIONS.includes(raw) ? raw : 5;
};
function popartSigmaHintText(sigma = popartSigmaNow(), bins = hlGaussEffectiveValues().bins) {
  const k = POPART_SIGMA_OPTIONS.includes(Number(sigma)) ? Number(sigma) : 5;
  const nBins = Number.isFinite(Number(bins)) && Number(bins) > 0 ? Number(bins) : 51;
  const step = ((2 * k) / nBins).toFixed(4);
  if (k === 3) return `범위 [-3, +3] (폭 6) · 현재 ${nBins} bins 기준 폭 ${step}σ — 중앙(일반 주행) 구간 해상도 최대화, 극단 충돌·대형 페널티 꼬리 클리핑 가능`;
  if (k === 4) return `범위 [-4, +4] (폭 8) · 현재 ${nBins} bins 기준 폭 ${step}σ — 일반 주행 해상도와 극단 꼬리 포용 간 균형`;
  if (k === 6) return `범위 [-6, +6] (폭 12) · 현재 ${nBins} bins 기준 폭 ${step}σ — 대형 충돌·희귀 이상치 꼬리 클리핑 완화(201 bins 권장), 중앙 구간 해상도 소폭 감소`;
  if (k === 7) return `범위 [-7, +7] (폭 14) · 현재 ${nBins} bins 기준 폭 ${step}σ — 매우 넓은 꼬리 여유 확보(201 bins 권장), 일반 주행 구간 해상도는 더 낮아짐`;
  return `범위 [-5, +5] (폭 10, 기본값) · 현재 ${nBins} bins 기준 폭 ${step}σ — 충돌·완주 직전 등 극단적 리턴 이상치까지 폭넓게 수용`;
}
const POPART_RESET_OPTIONS = [
  { value: "auto", label: "자동 (보상 변경 시 초기화, 기본)" },
  { value: "stats", label: "버퍼만 초기화" },
  { value: "full", label: "버퍼 + 최종 출력층 초기화" },
  { value: "keep", label: "항상 유지" },
];
const popartResetNow = () => {
  const raw = String(S.custom?.popartReset ?? localStorage.getItem("panel.popartReset") ?? "auto").trim();
  return POPART_RESET_OPTIONS.some(opt => opt.value === raw) ? raw : "auto";
};
const popartResetLabel = (mode = popartResetNow()) =>
  (POPART_RESET_OPTIONS.find(opt => opt.value === mode) || POPART_RESET_OPTIONS[0]).label;
function popartResetHintText(mode = popartResetNow()) {
  if (mode === "stats") return "PopArt 평균·표준편차·카운트만 초기화해 첫 라운드에 새 스케일로 즉시 재정렬하고, 크리틱 출력층 가중치는 유지합니다. 소폭 보상 조정 시 충격을 줄이기에 적합합니다.";
  if (mode === "full") return "PopArt 버퍼와 최종 크리틱 출력층을 함께 초기화합니다(액터·크리틱 본체 유지). 게이지 보상 100→0처럼 리턴 규모와 가치 함수 모양이 크게 바뀔 때 적합합니다.";
  if (mode === "keep") return "보상 설정이 바뀌어도 기존 PopArt 통계를 그대로 유지합니다. 미세 튜닝이나 수동 비교 실험 시 사용합니다(bin 개수·±σ 변경 시에는 자동 재정렬).";
  return "이어 학습(--init) 시 체크포인트와 보상·환경 설정 차이를 자동 감지합니다. 주요 스케일(게이지 보상·트랙·γ 등) 변경 시 버퍼+출력층 초기화, 소폭 페널티 변경 시 버퍼만 초기화, 동일 시 유지합니다. (재개 학습에는 미적용)";
}
const CRITIC_BINS_MULTIPLE = 8;

function criticBinsBounds() {
  const binsKnob = S.d?.knobs?.find(k => k.name === "--critic-bins");
  const minBins = Number(binsKnob?.low ?? 5);
  const maxBins = Number(binsKnob?.high ?? 255);
  return { minBins, maxBins };
}

function snapCriticBins(raw, minBins = 5, maxBins = 255) {
  const s = String(raw ?? "").trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n)) return null;
  const lo = Math.ceil(minBins / CRITIC_BINS_MULTIPLE) * CRITIC_BINS_MULTIPLE;
  const hi = Math.floor(maxBins / CRITIC_BINS_MULTIPLE) * CRITIC_BINS_MULTIPLE;
  if (lo > hi) return null;
  const snapped = Math.max(lo, Math.min(hi, Math.round(n / CRITIC_BINS_MULTIPLE) * CRITIC_BINS_MULTIPLE));
  return { raw: n, value: snapped, adjusted: n !== snapped };
}

function formatCriticBinsSnapNotice(raw, snapped) {
  return `Tensor Core(8배수) 정렬을 위해 ${raw} → ${snapped}(으)로 자동 조정되었습니다.`;
}

function updateCriticBinsNotice() {
  const el = $("#customCriticBinsNotice");
  if (!el) return;
  const msg = String(S.custom?.criticBinsNotice || "");
  el.textContent = msg;
  el.hidden = !msg;
}

function commitCriticBinsValue(rawValue, { clearIfExact = true } = {}) {
  const c = S.custom;
  if (!c) return null;
  const text = String(rawValue ?? "").trim();
  const input = document.querySelector('#custom [data-knob="--critic-bins"]');
  if (text === "") {
    c.values["--critic-bins"] = "";
    c.criticBinsNotice = "";
    c.criticBinsFromCheckpoint = false;
    if (input) input.value = "";
    updateCriticBinsNotice();
    return null;
  }
  const { minBins, maxBins } = criticBinsBounds();
  const snapped = snapCriticBins(text, minBins, maxBins);
  if (!snapped) {
    if (clearIfExact) c.criticBinsNotice = "";
    updateCriticBinsNotice();
    return null;
  }
  c.values["--critic-bins"] = String(snapped.value);
  if (snapped.adjusted) {
    c.criticBinsNotice = formatCriticBinsSnapNotice(snapped.raw, snapped.value);
  } else if (clearIfExact) {
    c.criticBinsNotice = "";
  }
  if (input && input.value !== String(snapped.value)) input.value = String(snapped.value);
  updateCriticBinsNotice();
  return snapped;
}

function hlGaussEffectiveValues() {
  const vals = S.custom?.values || {};
  const parseOr = (raw, fallback) => {
    const s = String(raw ?? "").trim();
    if (!s) return fallback;
    const n = Number(s);
    return Number.isFinite(n) ? n : fallback;
  };
  const { minBins, maxBins } = criticBinsBounds();
  const curLoss = typeof taskCriticLossNow === "function" ? taskCriticLossNow() : "mse";
  const bins = parseOr(vals["--critic-bins"], 51);
  if (curLoss === "hl_gauss_popart") {
    const k = popartSigmaNow();
    const vmin = -k;
    const vmax = k;
    const span = 2 * k;
    const actualStep = bins > 0 ? (span / bins) : null;
    return { vmin, vmax, bins, minBins, maxBins, span, actualStep };
  }
  const vmin = parseOr(vals["--critic-vmin"], -10);
  const vmax = parseOr(vals["--critic-vmax"], 10);
  const span = vmax - vmin;
  const actualStep = (span > 0 && bins > 0) ? (span / bins) : null;
  return { vmin, vmax, bins, minBins, maxBins, span, actualStep };
}

function taskHlGaussRangePayload() {
  const vals = S.custom?.values || {};
  const out = {};
  const rawBins = String(vals["--critic-bins"] ?? "").trim();
  if (rawBins !== "") {
    const { minBins, maxBins } = criticBinsBounds();
    const snapped = S.custom?.criticBinsFromCheckpoint ? null : snapCriticBins(rawBins, minBins, maxBins);
    if (snapped) out.criticBins = snapped.value;
    else if (Number.isInteger(Number(rawBins))) out.criticBins = Number(rawBins);
  }
  if (isPopartLossNow()) {
    const k = popartSigmaNow();
    if (k !== 5) {
      out.criticVmin = -k;
      out.criticVmax = k;
    }
    return out;
  }
  const rawVmin = String(vals["--critic-vmin"] ?? "").trim();
  const rawVmax = String(vals["--critic-vmax"] ?? "").trim();
  if (rawVmin !== "" && Number.isFinite(Number(rawVmin))) out.criticVmin = Number(rawVmin);
  if (rawVmax !== "" && Number.isFinite(Number(rawVmax))) out.criticVmax = Number(rawVmax);
  return out;
}

function hlGaussRatioHintText() {
  const { bins, minBins, maxBins, span, actualStep } = hlGaussEffectiveValues();
  if (!(span > 0)) return "vmin < vmax 조건이 필요합니다.";
  const raw = String(S.custom?.hlGaussStep ?? "").trim();
  const fmtSpan = +span.toFixed(4);
  if (raw !== "") {
    const target = Number(raw);
    if (!Number.isFinite(target) || target <= 0) return "0보다 큰 숫자를 입력하세요 (예: 0.4, 0.5).";
    const rawBins = span / target;
    const roundedBins = Math.round(rawBins);
    const snapped = snapCriticBins(roundedBins, minBins, maxBins);
    const adjBins = snapped ? snapped.value : Math.max(minBins, Math.min(maxBins, roundedBins));
    const effStep = span / adjBins;
    if (rawBins < minBins || rawBins > maxBins) {
      return `근사 조정 (${minBins}~${maxBins} 제한 · 8배수): bins=${adjBins} · 실제 비율 ${effStep.toFixed(4)} (범위 ${fmtSpan})`;
    }
    if (Math.abs(rawBins - adjBins) > 1e-6) {
      return `근사 조정 (8배수): 목표 ${target} → bins=${adjBins} (실제 비율 ${effStep.toFixed(4)}, 범위 ${fmtSpan})`;
    }
    return `정확 일치: bins=${adjBins} · 비율 ${effStep.toFixed(4)} (범위 ${fmtSpan})`;
  }
  return `비율 = (vmax − vmin) / bins. 입력 시 가장 가까운 정수 bins로 자동 조정 (현재: 범위 ${fmtSpan} / ${bins}구간 = ${actualStep ? actualStep.toFixed(4) : "-"})`;
}

function updateHlGaussRatioHint() {
  const hint = $("#customHlGaussRatioHint");
  const input = $("#customHlGaussRatio");
  const popartHint = $("#customPopartSigmaHint");
  if (!hint && !input && !popartHint) return;
  const { bins, actualStep } = hlGaussEffectiveValues();
  if (hint) hint.textContent = hlGaussRatioHintText();
  if (popartHint) popartHint.textContent = popartSigmaHintText(popartSigmaNow(), bins);
  if (input) {
    input.placeholder = actualStep ? `현재 ${actualStep.toFixed(4)}` : "예: 0.4";
    input.closest(".field")?.classList.toggle("changed", String(S.custom?.hlGaussStep ?? "").trim() !== "");
  }
}

function applyHlGaussRatio(rawValue) {
  S.custom.hlGaussStep = String(rawValue ?? "");
  const raw = S.custom.hlGaussStep.trim();
  if (raw === "") {
    updateHlGaussRatioHint();
    return;
  }
  const target = Number(raw);
  const { minBins, maxBins, span } = hlGaussEffectiveValues();
  if (!Number.isFinite(target) || target <= 0 || !(span > 0)) {
    updateHlGaussRatioHint();
    return;
  }
  const roundedBins = Math.round(span / target);
  const snapped = snapCriticBins(roundedBins, minBins, maxBins);
  const adjBins = snapped ? snapped.value : Math.max(minBins, Math.min(maxBins, roundedBins));
  S.custom.values["--critic-bins"] = String(adjBins);
  S.custom.criticBinsDirty = false;
  S.custom.criticBinsFromCheckpoint = false;
  S.custom.criticBinsNotice = (snapped && snapped.adjusted)
    ? formatCriticBinsSnapNotice(snapped.raw, snapped.value)
    : "";
  const binsInput = document.querySelector('#custom [data-knob="--critic-bins"]');
  if (binsInput) binsInput.value = String(adjBins);
  customNote();
}

function customNote() {
  const line = $("#customDiff");
  if (!line) return;
  line.innerHTML = customDiff();
  for (const box of document.querySelectorAll("#custom [data-knob]"))
    box.closest(".field").classList.toggle("changed", customChanged(S.d.knobs.find(knob => knob.name === box.dataset.knob)));
  updateCriticBinsNotice();
  updateHlGaussRatioHint();
  updatePositionMap();
}

const POSITION_FLAGS = ["--start-section", "--local-section-start", "--local-section-end"];
const POSITION_LABELS = ["중간 연습 시작점", "페널티 구간 시작", "페널티 구간 끝"];
const positionValue = flag => { const text = S.custom.values[flag]; return text == null || text === "" ? -1 : Number(text); };
const courseData = () => S.course?.track === S.track ? S.course.data : null;
function positionLabel(id) {
  if (id === -1) return "미지정";
  const course = courseData(), section = course?.sections.find(row => row.id === id);
  if (!section) return `구간 ${id} (확인 중)`;
  return `${section.distance == null ? "분기점" : `현재 랩 약 ${Math.min(99, Math.round(section.distance / Math.max(course.lapLength, 1) * 100))}% 지점`} · 번호 ${id}`;
}
function positionProblem() {
  const [start, low, high] = POSITION_FLAGS.map(positionValue), course = courseData();
  const penalty = Number(S.custom.values["--local-wall-penalty"] || 0);
  if (course) {
    for (const id of [start, low, high]) if (id !== -1 && !course.sections.some(s => s.id === id)) return "선택한 트랙 위치가 존재하지 않습니다. 다시 선택하세요.";
    if (start !== -1 && !course.sections.find(s => s.id === start)?.start) return "이 위치에서는 안전하게 중간 출발할 수 없습니다. 다른 위치를 선택하세요.";
  } else if ([start, low, high].some(id => id !== -1) || penalty > 0) return "트랙 위치 맵 로딩이 완료된 후 선택한 위치를 확인하세요.";
  if (low !== -1 && high !== -1 && low > high) return "구간 시작 번호가 종료 번호보다 큽니다. 범위를 다시 선택하세요.";
  if (penalty > 0 && (low === -1 || high === -1)) return "페널티 구간의 시작점과 끝점을 모두 선택하세요.";
  return "";
}
async function loadCourse(force = false) {
  if (!force && S.course?.track === S.track) return;
  const request = S.course = { track: S.track, data: null, error: "" };
  try { request.data = await get(`/api/sections?track=${encodeURIComponent(request.track)}`); }
  catch (error) { request.error = "트랙 위치 맵을 불러오지 못했습니다. 다시 시도하거나 패널 창을 닫고 다시 열어주세요."; }
  if (S.course === request && S.d) renderPositions();
}
function renderPositions() {
  const host = $("#customPositions");
  if (!host) return;
  if (host.contains(document.activeElement) && /INPUT|SELECT/.test(document.activeElement.tagName)) return;
  const course = courseData(), error = S.course?.error;
  const ready = Boolean(course);
  const controls = POSITION_FLAGS.map((flag, i) => {
    const value = positionValue(flag), rows = (course?.sections || []).filter(s => i !== 0 || s.start);
    const missing = value !== -1 && !rows.some(s => s.id === value);
    return `<div class="field ${S.custom.pick === flag ? "picking" : ""}" data-position-field="${flag}">
      <div class="pickHead"><b>${POSITION_LABELS[i]}</b><button class="small" data-pick-position="${flag}" aria-pressed="${S.custom.pick === flag}" ${ready ? "" : "disabled"}>맵에서 선택</button></div>
      <select data-knob="${flag}" aria-label="${POSITION_LABELS[i]}" ${ready ? "" : "disabled"}>
        <option value="-1" ${value === -1 ? "selected" : ""}>${i === 0 ? "랜덤 선택 (기본)" : "미선택"}</option>
        ${missing ? `<option value="${value}" selected>${esc(positionLabel(value))} · 다시 선택하세요</option>` : ""}
        ${rows.map(s => `<option value="${s.id}" ${value === s.id ? "selected" : ""}>${esc(positionLabel(s.id))}</option>`).join("")}</select>
      <span>${i === 0 ? "파란색 표시가 실제 출발 위치이며, 회색 구간 중 일부는 출발할 수 없습니다." : i === 1 ? "시작점과 끝점을 차례로 선택하세요. 주황색 도로가 추가 페널티 구간입니다." : "맵의 두 지점을 클릭해 구간을 지정합니다(강조된 영역 기준)."}</span></div>`;
  }).join("");
  const penalty = S.d.knobs.find(k => k.name === "--local-wall-penalty");
  host.innerHTML = `<h3>트랙 맵에서 연습 위치 선택 (선택)</h3><p>맵 위의 도로 구간을 클릭해 바로 위치를 지정할 수 있습니다. 타임어택 평가는 항상 정식 출발선에서 시작합니다.</p>
    <div class="positionLayout"><div><div class="positionMap" id="positionMap">${ready ? positionSvg(course) : `<p style="padding:32px 16px">${esc(error || "트랙 위치 맵 불러오는 중…")}</p>`}
      <div class="positionLegend"><span><i style="background:#3fb950"></i>정식 출발선 / 주행 방향</span><span><i style="background:#4c9aff"></i>연습 시작점</span><span><i style="background:#ff9a2e"></i>페널티 구간</span></div></div>
      <p id="positionStatus" role="status" aria-live="polite"></p>
      ${error ? '<button class="small" data-act="positions-retry">위치 맵 다시 불러오기</button>' : ""}
      <div class="row"><button class="small" data-act="positions-clear">랜덤 출발 복원 / 구간 초기화</button><button class="small" data-act="positions-flip">위치 맵 좌우 반전</button></div></div>
      <div class="positionControls">${controls}<label class="field"><b>${esc(penalty.label)}</b><input type="number" data-knob="${penalty.name}" min="${penalty.low}" max="${penalty.high}" step="any" value="${esc(S.custom.values[penalty.name] ?? "")}" placeholder="사용 안 함 (0)"><span>${esc(penalty.help)}</span></label></div></div>
    <p id="positionSummary" role="status" aria-live="polite"></p>`;
  customNote();
}
function positionSvg(course) {
  const all = course.sections.flatMap(s => s.points), W = 760, H = 410, pad = 45;
  const xs = all.map(p => p[0]), zs = all.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minZ = Math.min(...zs), maxZ = Math.max(...zs);
  const scale = Math.min((W - pad * 2) / Math.max(maxX - minX, 1), (H - pad * 2) / Math.max(maxZ - minZ, 1));
  const px = x => W / 2 + (S.flip ? (minX + maxX) / 2 - x : x - (minX + maxX) / 2) * scale;
  const py = z => H / 2 - (z - (minZ + maxZ) / 2) * scale;
  const paths = course.sections.map(s => {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${px(p[0]).toFixed(1)},${py(p[1]).toFixed(1)}`).join(" ");
    return `<path class="segment" data-road="${s.id}" d="${d}"/>`;
  }).join("");
  const hits = course.sections.map(s => {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${px(p[0]).toFixed(1)},${py(p[1]).toFixed(1)}`).join(" ");
    const label = `${positionLabel(s.id)}${s.start ? ", 연습 시작점으로 지정 가능" : ", 연습 시작점으로 지정 불가"}`;
    return `<g class="segmentChoice" data-position-id="${s.id}" role="button" tabindex="0" aria-label="${esc(label)}"><title>${esc(label)}</title><path class="segmentHit" d="${d}"/></g>`;
  }).join("");
  const markers = course.sections.filter(s => s.start).map(s => `<circle data-start-marker="${s.id}" cx="${px(s.start[0])}" cy="${py(s.start[1])}" r="7" fill="#4c9aff" stroke="#e8eef5" stroke-width="2" style="display:none;pointer-events:none"/>`).join("");
  const [x, z] = course.official.point, [dx, dz] = course.official.forward;
  const ox = px(x), oy = py(z), angle = Math.atan2(-dz, S.flip ? -dx : dx) * 180 / Math.PI;
  return `<svg viewBox="0 0 ${W} ${H}" aria-label="${esc(S.d.name)}트랙 위치 맵" role="group">${paths}${hits}${markers}
    <g pointer-events="none"><circle cx="${ox}" cy="${oy}" r="7" fill="#3fb950" stroke="#0b1119" stroke-width="2"/>
      <path d="M12,-5 L25,0 L12,5 Z" fill="#3fb950" transform="translate(${ox},${oy}) rotate(${angle})"/>
      <text x="${ox}" y="${oy - 15}" fill="#7de59a" font-size="14" text-anchor="middle" stroke="#0b1119" stroke-width="4" paint-order="stroke">정식 출발선</text></g></svg>`;
}
function updatePositionMap() {
  const course = courseData(), [start, low, high] = POSITION_FLAGS.map(positionValue);
  for (const path of document.querySelectorAll("#positionMap [data-road]")) {
    const id = Number(path.dataset.road);
    path.classList.toggle("penalty", low >= 0 && high >= low && id >= low && id <= high);
    path.classList.toggle("pinned", id === start);
  }
  for (const marker of document.querySelectorAll("#positionMap [data-start-marker]")) marker.style.display = Number(marker.dataset.startMarker) === start ? "" : "none";
  const status = $("#positionStatus");
  if (status) status.textContent = `선택 중: ${POSITION_LABELS[POSITION_FLAGS.indexOf(S.custom.pick)]}. ${S.custom.pick === POSITION_FLAGS[0] ? "도로를 클릭해 출발 위치를 지정하세요." : "도로를 클릭해 구간 경계를 지정하세요."}`;
  const summary = $("#positionSummary");
  if (!summary) return;
  const penalty = Number(S.custom.values["--local-wall-penalty"] || 0);
  const count = course?.sections.filter(s => low >= 0 && high >= low && s.id >= low && s.id <= high).length || 0;
  const problem = positionProblem();
  summary.textContent = problem || `중간 연습: ${start === -1 ? "랜덤 출발" : positionLabel(start)}. ${penalty > 0 ? `주황색 구간 ${count}개, 벽 충돌 시 틱당 ${penalty}m 추가 차감.` : count ? `${count}개 구간 선택됨 (추가 페널티가 0이라 미적용).` : "국소 페널티 미사용."}${start !== -1 && Number(S.custom.values["--official"] || 0.25) === 1 ? " 정식 출발선 비율이 1이므로 중간 연습 시작점은 사용되지 않습니다." : ""}`;
  summary.classList.toggle("warnText", Boolean(problem) || (count > 0 && penalty === 0));
}
function choosePosition(id) {
  const section = courseData()?.sections.find(s => s.id === id);
  if (!section) return;
  const flag = S.custom.pick;
  if (flag === "--start-section" && !section.start) return note(false, "이 위치에서는 안전하게 중간 출발할 수 없습니다. 인접한 위치를 선택하세요.");
  S.custom.values[flag] = String(id);
  if (flag === "--local-section-start") {
    S.custom.values["--local-section-end"] = String(id);
    S.custom.pick = "--local-section-end";
  } else if (flag === "--local-section-end") {
    const low = positionValue("--local-section-start");
    if (low === -1) S.custom.values["--local-section-start"] = String(id);
    else if (id < low) {
      S.custom.values["--local-section-start"] = String(id);
      S.custom.values["--local-section-end"] = String(low);
    }
  }
  renderPositions(); customNote();
}

const CUSTOM_PRESET_EXCLUDED_VALUES = new Set([
  "--start-section", "--local-section-start", "--local-section-end", "--local-wall-penalty",
  "--ksv-time-reward", "--ksv-route-reward", "--seed",
]);
const CUSTOM_PRESET_EXCLUDED_SWITCHES = new Set(["--equal-branch-progress", "--fast-lidar"]);
const CUSTOM_PRESET_PHASES = new Set(["stage1", "stage2", "stage3", "stage4", "manual"]);

function ensureCustomPresetState() {
  if (!Array.isArray(S.customPresets)) S.customPresets = [];
  if (!Array.isArray(S.customPresetErrors)) S.customPresetErrors = [];
  if (typeof S.customPresetDir !== "string") S.customPresetDir = "";
  if (typeof S.customPresetId !== "string") S.customPresetId = "";
  if (typeof S.customPresetsLoaded !== "boolean") S.customPresetsLoaded = false;
  if (typeof S.customPresetsLoading !== "boolean") S.customPresetsLoading = false;
  if (typeof S.customPresetsBusy !== "boolean") S.customPresetsBusy = false;
  if (typeof S.customPresetErrorSig !== "string") S.customPresetErrorSig = "";
}

function syncCustomPresetMeta(body, { alwaysNotifyErrors = false } = {}) {
  ensureCustomPresetState();
  S.customPresetErrors = Array.isArray(body?.errors) ? body.errors : [];
  if (typeof body?.dir === "string") S.customPresetDir = body.dir;
  const errSig = S.customPresetErrors.map(e => `${e?.file || ""}:${e?.error || ""}`).join("|");
  const shouldNotify = S.customPresetErrors.length > 0 && (alwaysNotifyErrors || errSig !== S.customPresetErrorSig);
  S.customPresetErrorSig = errSig;
  if (shouldNotify) {
    const summary = S.customPresetErrors.map(e => `${e?.file || "파일"}: ${e?.error || "형식 오류"}`).join(" / ");
    note(false, `프리셋 .jsonc 로드 오류 (${S.customPresetErrors.length}개): ${summary}`);
  }
  return shouldNotify;
}

function selectedCustomPreset() {
  ensureCustomPresetState();
  return S.customPresets.find(p => p.id === S.customPresetId) || null;
}

async function loadCustomPresets(force = false) {
  ensureCustomPresetState();
  if (S.customPresetsLoading || (!force && S.customPresetsLoaded)) return;
  S.customPresetsLoading = true;
  let shouldRender = false;
  try {
    const body = await get("/api/custom-presets");
    S.customPresets = Array.isArray(body?.presets) ? body.presets : [];
    if (S.customPresetId && !S.customPresets.some(p => p.id === S.customPresetId)) S.customPresetId = "";
    S.customPresetsLoaded = true;
    const notifiedError = syncCustomPresetMeta(body, { alwaysNotifyErrors: force });
    if (force && !notifiedError) {
      note(true, `프리셋 ${S.customPresets.length}개를 다시 불러왔습니다.`);
    }
    shouldRender = true;
  } catch (error) {
    S.customPresetsLoaded = true;
    if (force) note(false, `프리셋 목록 불러오기 실패: ${error.message || error}`);
  } finally {
    S.customPresetsLoading = false;
    if (shouldRender && isTaskSetupView() && S.d && $("#custom")) renderCustom();
  }
}

function customPresetBarHtml() {
  ensureCustomPresetState();
  const staticBuiltins = S.customPresets.filter(p => p && p.builtin && !String(p.id || "").startsWith("dyn-guide-"));
  const dynamicBuiltins = S.customPresets.filter(p => p && p.builtin && String(p.id || "").startsWith("dyn-guide-"));
  const users = S.customPresets.filter(p => p && !p.builtin);
  const sel = selectedCustomPreset();
  const dirLabel = S.customPresetDir || "kart-train/presets/*.jsonc";
  const selectTitle = sel?.file ? `${dirLabel} · ${sel.file}` : dirLabel;
  const optHtml = p => `<option value="${esc(p.id)}"${p.file ? ` title="${esc(p.file)}"` : ""}${p.id === S.customPresetId ? " selected" : ""}>${esc(p.name)}</option>`;
  const disabledAttr = !sel || S.customPresetsBusy ? " disabled" : "";
  const busyAttr = S.customPresetsBusy ? " disabled" : "";
  const refreshDisabledAttr = S.customPresetsBusy || S.customPresetsLoading ? " disabled" : "";
  const errorLine = S.customPresetErrors.length
    ? `<p class="warnText customPresetErrors" role="status" style="margin:-4px 0 8px;font-size:12px;opacity:.9">프리셋 로드 오류 (${S.customPresetErrors.length}개): ${S.customPresetErrors.map(e => `${esc(e?.file || "파일")} (${esc(e?.error || "오류")})`).join(" · ")}</p>`
    : "";
  return `<div class="row customPresetBar" style="margin:6px 0 8px;gap:6px">
      <select id="customPresetSelect" aria-label="훈련 프리셋 선택" title="${esc(selectTitle)}" style="min-width:220px;max-width:100%;flex:1 1 260px"${busyAttr}>
        <option value=""${!S.customPresetId ? " selected" : ""}>${S.customPresetsLoading ? "프리셋 불러오는 중…" : "프리셋 선택…"}</option>
        ${staticBuiltins.length ? `<optgroup label="기본 프리셋 (정적 · Advanced Guide)">${staticBuiltins.map(optHtml).join("")}</optgroup>` : ""}
        ${dynamicBuiltins.length ? `<optgroup label="기본 프리셋 (동적 장애물 · ×1.27)">${dynamicBuiltins.map(optHtml).join("")}</optgroup>` : ""}
        ${users.length ? `<optgroup label="사용자 저장 프리셋">${users.map(optHtml).join("")}</optgroup>` : ""}
      </select>
      <button type="button" class="small" data-act="custom-preset-load"${disabledAttr}>불러오기</button>
      <button type="button" class="small" data-act="custom-preset-refresh" aria-label="프리셋 다시 읽기" title="프리셋 디렉토리(.jsonc) 다시 읽기"${refreshDisabledAttr}>${S.customPresetsLoading ? "…" : "↻ 새로고침"}</button>
      <button type="button" class="small" data-act="custom-preset-save"${busyAttr}>현재 설정 저장</button>
      <button type="button" class="small" data-act="custom-preset-delete"${disabledAttr}>삭제</button>
      <button type="button" class="small" data-act="custom-preset-restore"${busyAttr}>기본 복원</button>
      <button type="button" class="small" data-act="custom-preset-chain-open"${busyAttr}>체인 일괄 등록</button>
    </div>${errorLine}`;
}

function collectCustomPreset(name) {
  const c = S.custom || {};
  const criticLoss = typeof taskCriticLossNow === "function" ? taskCriticLossNow() : null;
  const minRepress = typeof taskMinRepressNow === "function" ? taskMinRepressNow() : null;
  const popartActive = criticLoss === "hl_gauss_popart";
  const values = {};
  for (const [k, raw] of Object.entries(c.values || {})) {
    if (CUSTOM_PRESET_EXCLUDED_VALUES.has(k)) continue;
    if (popartActive && (k === "--critic-vmin" || k === "--critic-vmax")) continue;
    if (raw == null || String(raw).trim() === "") continue;
    const num = Number(raw);
    if (Number.isFinite(num)) values[k] = num;
  }
  const switches = {};
  for (const [k, val] of Object.entries(c.switches || {})) {
    if (CUSTOM_PRESET_EXCLUDED_SWITCHES.has(k)) continue;
    switches[k] = Boolean(val);
  }
  const rawStep = String(c.hlGaussStep ?? "").trim();
  const parsedStep = rawStep === "" ? null : Number(rawStep);
  const parsedDiv = c.ratioDivisor == null || c.ratioDivisor === "" ? null : Number(c.ratioDivisor);
  const hours = Number(c.hours);
  return {
    name: String(name || "").trim(),
    hours: Number.isFinite(hours) ? hours : 1,
    tag: String(c.tag || "").trim(),
    phase: CUSTOM_PRESET_PHASES.has(c.phase) ? c.phase : "manual",
    ratioDivisor: parsedDiv != null && Number.isFinite(parsedDiv) ? parsedDiv : null,
    values,
    switches,
    popartSigma: typeof popartSigmaNow === "function" ? popartSigmaNow() : Number(c.popartSigma || 5),
    popartReset: typeof popartResetNow === "function" ? popartResetNow() : String(c.popartReset || "auto"),
    hlGaussStep: parsedStep != null && Number.isFinite(parsedStep) ? parsedStep : null,
    criticLoss,
    minRepress,
  };
}

function resolvePresetMinibatch(phase, ratioDivisor, precisionPref) {
  const hasRatio = ratioDivisor != null && ratioDivisor !== "" && PHASE_BATCH_RATIOS.includes(Number(ratioDivisor));
  const phaseId = typeof phase === "string" && CUSTOM_PRESET_PHASES.has(phase) ? phase : "stage1";
  if (phaseId === "manual" && !hasRatio) return null;
  const pref = precisionPref === "bf16" || precisionPref === "fp32" ? precisionPref : "auto";
  const targetPhase = phaseId === "manual" ? "stage1" : phaseId;
  const safeId = hasRatio ? targetPhase : pickAvailablePhaseId(targetPhase, pref);
  const safeRatio = hasRatio ? pickAvailableRatio(safeId, pref, Number(ratioDivisor)) : null;
  const resolved = resolveTrainPhase(safeId, pref, safeRatio);
  return resolved && resolved.minibatch ? resolved.minibatch : null;
}

function applyCustomPreset(preset) {
  if (!preset || typeof preset !== "object") return false;
  const c = S.custom;
  if (!c.values || typeof c.values !== "object") c.values = {};
  if (!c.switches || typeof c.switches !== "object") c.switches = {};
  const present = Array.isArray(preset.present) ? new Set(preset.present) : null;
  const has = k => !present || present.has(k);
  if (has("hours") && preset.hours != null && Number.isFinite(Number(preset.hours))) c.hours = Number(preset.hours);
  if (has("tag")) c.tag = typeof preset.tag === "string" && preset.tag.trim() ? preset.tag.trim() : "";
  if (has("phase") && preset.phase && CUSTOM_PRESET_PHASES.has(preset.phase)) c.phase = preset.phase;
  if (has("ratioDivisor")) {
    c.ratioDivisor = preset.ratioDivisor != null && preset.ratioDivisor !== "" && Number.isFinite(Number(preset.ratioDivisor))
      ? Number(preset.ratioDivisor)
      : null;
  }
  if (has("popartSigma") && preset.popartSigma != null && POPART_SIGMA_OPTIONS.includes(Number(preset.popartSigma))) {
    c.popartSigma = Number(preset.popartSigma);
    localStorage.setItem("panel.popartSigma", String(c.popartSigma));
  }
  if (has("popartReset") && preset.popartReset != null && POPART_RESET_OPTIONS.some(opt => opt.value === String(preset.popartReset))) {
    c.popartReset = String(preset.popartReset);
    localStorage.setItem("panel.popartReset", c.popartReset);
  }
  if (has("hlGaussStep")) c.hlGaussStep = preset.hlGaussStep == null ? "" : String(preset.hlGaussStep);
  const presetValues = preset.values && typeof preset.values === "object" ? preset.values : {};
  for (const [k, v] of Object.entries(presetValues)) {
    if (CUSTOM_PRESET_EXCLUDED_VALUES.has(k)) continue;
    if (v == null || String(v).trim() === "") continue;
    c.values[k] = String(v);
  }
  const presetSwitches = preset.switches && typeof preset.switches === "object" ? preset.switches : {};
  for (const [k, v] of Object.entries(presetSwitches)) {
    if (CUSTOM_PRESET_EXCLUDED_SWITCHES.has(k)) continue;
    c.switches[k] = Boolean(v);
  }
  const hasExplicitMinibatch = Object.prototype.hasOwnProperty.call(presetValues, "--minibatch")
    && presetValues["--minibatch"] != null
    && String(presetValues["--minibatch"]).trim() !== "";
  if (!hasExplicitMinibatch && (has("phase") || has("ratioDivisor"))) {
    const hasBf16 = Object.prototype.hasOwnProperty.call(presetSwitches, "--bf16");
    const pref = (hasBf16 ? Boolean(presetSwitches["--bf16"]) : Boolean(c.switches["--bf16"])) ? "bf16" : "fp32";
    const mb = resolvePresetMinibatch(c.phase, c.ratioDivisor, pref);
    if (mb != null) c.values["--minibatch"] = String(mb);
  }
  let taskDraftChanged = false;
  if (has("criticLoss") && preset.criticLoss != null && String(preset.criticLoss).trim() !== "") {
    const criticLoss = typeof normalizeTaskCriticLoss === "function"
      ? normalizeTaskCriticLoss(preset.criticLoss)
      : String(preset.criticLoss).trim();
    localStorage.setItem("panel.taskCriticLoss", criticLoss);
    S.taskDraft = { ...(S.taskDraft || {}), criticLoss };
    taskDraftChanged = true;
  }
  if (has("minRepress") && preset.minRepress != null && String(preset.minRepress).trim() !== "") {
    const minRepress = typeof normalizeTaskMinRepress === "function"
      ? normalizeTaskMinRepress(preset.minRepress)
      : String(preset.minRepress).trim();
    localStorage.setItem("panel.taskMinRepress", minRepress);
    S.taskDraft = { ...(S.taskDraft || {}), minRepress };
    taskDraftChanged = true;
  }
  c.phaseInitialized = true;
  const hasCriticBins = Object.prototype.hasOwnProperty.call(presetValues, "--critic-bins")
    && presetValues["--critic-bins"] != null
    && String(presetValues["--critic-bins"]).trim() !== "";
  if (hasCriticBins) {
    c.criticBinsDirty = false;
    c.criticBinsFromCheckpoint = false;
    c.criticBinsNotice = "";
  }
  if (typeof preset.id === "string" && preset.id) S.customPresetId = preset.id;
  if (taskDraftChanged && typeof renderTaskPickers === "function") renderTaskPickers();
  renderCustom();
  note(true, "프리셋 불러옴: " + preset.name + " (미지정 항목 및 로컬 옵션 유지)");
  return true;
}

async function saveCustomPresetAction() {
  ensureCustomPresetState();
  const sel = selectedCustomPreset();
  const suggested = sel && !sel.builtin ? sel.name : "";
  const raw = window.prompt("저장할 프리셋 이름을 입력하세요 (1~64자):", suggested);
  if (raw === null) return;
  const name = raw.trim();
  if (!name) return note(false, "프리셋 이름을 입력하세요.");
  const existing = S.customPresets.find(p => p.name === name);
  if (existing) {
    const msg = existing.builtin
      ? `"${name}" 기본 프리셋이 이미 있습니다. 같은 이름으로 사용자 프리셋을 덮어쓸까요?`
      : `"${name}" 프리셋이 이미 있습니다. 덮어쓸까요?`;
    if (!window.confirm(msg)) return;
  }
  S.customPresetsBusy = true;
  renderCustom();
  try {
    const res = await postJson("/api/custom-presets", { action: "save", preset: collectCustomPreset(name) });
    if (Array.isArray(res?.presets)) S.customPresets = res.presets;
    if (res?.savedId) S.customPresetId = res.savedId;
    S.customPresetsLoaded = true;
    syncCustomPresetMeta(res);
    note(true, res?.text || `프리셋 저장 완료: ${name}`);
  } catch (error) {
    note(false, `프리셋 저장 실패: ${error.message || error}`);
  } finally {
    S.customPresetsBusy = false;
    renderCustom();
  }
}

async function deleteCustomPresetAction() {
  const sel = selectedCustomPreset();
  if (!sel) return;
  if (!window.confirm(`"${sel.name}" 프리셋을 삭제할까요?`)) return;
  S.customPresetsBusy = true;
  renderCustom();
  try {
    const res = await postJson("/api/custom-presets", { action: "delete", id: sel.id });
    if (Array.isArray(res?.presets)) S.customPresets = res.presets;
    if (!S.customPresets.some(p => p.id === S.customPresetId)) S.customPresetId = "";
    S.customPresetsLoaded = true;
    syncCustomPresetMeta(res);
    note(true, res?.text || `프리셋 삭제 완료: ${sel.name}`);
  } catch (error) {
    note(false, `프리셋 삭제 실패: ${error.message || error}`);
  } finally {
    S.customPresetsBusy = false;
    renderCustom();
  }
}

async function restoreBuiltinCustomPresetsAction() {
  if (!window.confirm("기본 프리셋(adv-guide-1~6 / dyn-guide-1~6.jsonc)을 기본값으로 덮어씁니다. 직접 수정한 기본 프리셋 내용은 사라지며, 사용자 .jsonc 파일은 유지됩니다. 복원할까요?")) return;
  S.customPresetsBusy = true;
  renderCustom();
  try {
    const res = await postJson("/api/custom-presets", { action: "restore-builtins" });
    if (Array.isArray(res?.presets)) S.customPresets = res.presets;
    if (S.customPresetId && !S.customPresets.some(p => p.id === S.customPresetId)) S.customPresetId = "";
    S.customPresetsLoaded = true;
    syncCustomPresetMeta(res);
    note(true, res?.text || "기본 프리셋을 복원했습니다.");
  } catch (error) {
    note(false, `기본 프리셋 복원 실패: ${error.message || error}`);
  } finally {
    S.customPresetsBusy = false;
    renderCustom();
  }
}

const PRESET_CHAIN_DEFAULT_BUILTIN_IDS = [
  "adv-guide-1", "adv-guide-2", "adv-guide-3",
  "adv-guide-4", "adv-guide-5", "adv-guide-6",
];

const PRESET_CHAIN_DYNAMIC_BUILTIN_IDS = [
  "dyn-guide-1", "dyn-guide-2", "dyn-guide-3",
  "dyn-guide-4", "dyn-guide-5", "dyn-guide-6",
];

function presetCompactSummary(preset) {
  const parts = [];
  const hrs = Number(preset?.hours);
  if (Number.isFinite(hrs)) parts.push(`${Number.isInteger(hrs) ? hrs : Number(hrs.toFixed(2))}h`);
  const vals = preset?.values || {};
  const lr = vals["--lr"];
  if (lr != null && String(lr).trim() !== "" && Number.isFinite(Number(lr))) {
    const n = Number(lr);
    const lrStr = n !== 0 && Math.abs(n) < 0.01 ? n.toExponential().replace(/\.0+e/, "e").replace(/(\.\d*?)0+e/, "$1e").replace("e+", "e") : String(n);
    parts.push(`LR ${lrStr}`);
  }
  const gauge = vals["--gauge-reward"];
  if (gauge != null && String(gauge).trim() !== "" && Number.isFinite(Number(gauge))) {
    parts.push(`게이지 ${Number(gauge)}`);
  }
  return parts.join(" · ") || "기본 설정";
}

function buildPresetChainOrder(presets) {
  const list = Array.isArray(presets) ? presets.filter(Boolean) : [];
  const orderedIds = [...PRESET_CHAIN_DEFAULT_BUILTIN_IDS, ...PRESET_CHAIN_DYNAMIC_BUILTIN_IDS];
  const defaultSet = new Set(PRESET_CHAIN_DEFAULT_BUILTIN_IDS);
  const builtinRank = p => {
    const idx = orderedIds.indexOf(p.id);
    return idx >= 0 ? idx : orderedIds.length;
  };
  const builtins = list.filter(p => p.builtin).sort((a, b) => builtinRank(a) - builtinRank(b));
  const users = list.filter(p => !p.builtin);
  return [...builtins, ...users].map(p => ({ preset: p, checked: Boolean(p.builtin && defaultSet.has(p.id)) }));
}

function applyPresetChainGroupSelection(groupIds) {
  const st = ensurePresetChainState();
  if (st.busy) return;
  const idSet = new Set(groupIds);
  for (const item of st.items) {
    item.checked = Boolean(item.preset && item.preset.builtin && idSet.has(item.preset.id));
  }
  st.errorText = "";
  renderPresetChainDialog();
}

function firstStartShortLabel(startVal) {
  const s = String(startVal || "");
  if (!s) return "처음부터";
  if (isChainedStart(s)) return "진행/대기 작업 완료 후";
  return s;
}

function ensurePresetChainState() {
  if (!S.presetChain) {
    S.presetChain = { items: [], afterWhich: "best", busy: false, progressText: "", errorText: "" };
  }
  return S.presetChain;
}

function ensurePresetChainDialog() {
  let dialog = $("#presetChainDialog");
  if (dialog) return dialog;
  dialog = document.createElement("dialog");
  dialog.id = "presetChainDialog";
  dialog.className = "taskDialog";
  dialog.style.width = "min(680px, calc(100vw - 24px))";
  dialog.innerHTML = `<div class="taskDialogHeader">
      <div><h2>프리셋 체인 일괄 등록</h2></div>
      <button type="button" class="taskDialogClose" id="presetChainClose" aria-label="닫기">×</button>
    </div>
    <div class="taskDialogBody" style="display:flex;flex-direction:column;gap:12px;padding:16px 20px 18px">
      <div id="presetChainTarget" class="dim" style="font-size:12px;line-height:1.45;padding:8px 10px;background:var(--raised);border:1px solid var(--line);border-radius:8px;word-break:break-word"></div>
      <div class="row" style="gap:6px;align-items:center;justify-content:flex-end">
        <span class="dim" style="font-size:12px;margin-right:auto">빠른 선택</span>
        <button type="button" class="small" id="presetChainSelectStatic">정적 6종</button>
        <button type="button" class="small" id="presetChainSelectDynamic">동적 6종</button>
      </div>
      <div id="presetChainList" style="display:flex;flex-direction:column;gap:6px;max-height:min(48dvh,380px);overflow:auto"></div>
      <label style="display:flex;align-items:center;justify-content:space-between;gap:12px;font-size:12.5px;padding-top:4px;border-top:1px solid var(--line-soft)">
        <span><b>2단계 이후 연결 기준</b></span>
        <select id="presetChainWhich" style="min-width:190px">
          <option value="best">직전 작업 best 모델</option>
          <option value="last">직전 작업 last 모델</option>
        </select>
      </label>
      <div id="presetChainError" class="warnText" role="status" aria-live="polite" style="font-size:12px;line-height:1.45;white-space:pre-wrap" hidden></div>
      <div class="row between" style="gap:8px;padding-top:6px;border-top:1px solid var(--line)">
        <span id="presetChainSummary" class="dim" style="font-size:12.5px"></span>
        <div class="row" style="gap:6px">
          <button type="button" class="small" id="presetChainCancel">취소</button>
          <button type="button" class="small primary" id="presetChainSubmit">일괄 큐 등록</button>
        </div>
      </div>
    </div>`;
  document.body.appendChild(dialog);
  dialog.querySelector("#presetChainClose").addEventListener("click", () => {
    if (!ensurePresetChainState().busy) dialog.close();
  });
  dialog.querySelector("#presetChainCancel").addEventListener("click", () => {
    if (!ensurePresetChainState().busy) dialog.close();
  });
  dialog.querySelector("#presetChainSelectStatic").addEventListener("click", () => {
    applyPresetChainGroupSelection(PRESET_CHAIN_DEFAULT_BUILTIN_IDS);
  });
  dialog.querySelector("#presetChainSelectDynamic").addEventListener("click", () => {
    applyPresetChainGroupSelection(PRESET_CHAIN_DYNAMIC_BUILTIN_IDS);
  });
  dialog.addEventListener("cancel", event => {
    if (ensurePresetChainState().busy) event.preventDefault();
  });
  dialog.querySelector("#presetChainWhich").addEventListener("change", event => {
    ensurePresetChainState().afterWhich = event.target.value === "last" ? "last" : "best";
  });
  dialog.querySelector("#presetChainList").addEventListener("change", event => {
    const cb = event.target.closest("input[data-chain-idx]");
    if (!cb) return;
    const st = ensurePresetChainState();
    if (st.busy) return;
    const idx = Number(cb.dataset.chainIdx);
    if (st.items[idx]) {
      st.items[idx].checked = Boolean(cb.checked);
      st.errorText = "";
      renderPresetChainDialog();
    }
  });
  dialog.querySelector("#presetChainList").addEventListener("click", event => {
    const btn = event.target.closest("button[data-chain-move]");
    if (!btn) return;
    const st = ensurePresetChainState();
    if (st.busy) return;
    const idx = Number(btn.dataset.chainIdx);
    const dir = Number(btn.dataset.chainMove);
    const next = idx + dir;
    if (next < 0 || next >= st.items.length) return;
    const tmp = st.items[idx];
    st.items[idx] = st.items[next];
    st.items[next] = tmp;
    st.errorText = "";
    renderPresetChainDialog();
  });
  dialog.querySelector("#presetChainSubmit").addEventListener("click", async () => {
    await runPresetChainDialogSubmit();
  });
  return dialog;
}

function renderPresetChainDialog() {
  const dialog = $("#presetChainDialog");
  if (!dialog) return;
  const st = ensurePresetChainState();
  const trackLabel = (S.o?.tracks || []).find(t => t.id === S.track)?.name || S.track || "-";
  const archLabel = S.singleArch || "mlp_82";
  const freqLabel = `${taskFrequencyNow()} Hz`;
  const machineLabel = S.custom?.machine || "로컬";
  const startShort = firstStartShortLabel(S.custom?.start);
  const targetEl = dialog.querySelector("#presetChainTarget");
  if (targetEl) {
    targetEl.textContent = `${trackLabel} / ${kartName()} / ${archLabel} / ${freqLabel} / ${machineLabel} / 시작: ${startShort}`;
    targetEl.title = S.custom?.start ? String(S.custom.start) : "처음부터 시작";
  }
  const whichSel = dialog.querySelector("#presetChainWhich");
  if (whichSel) {
    whichSel.value = st.afterWhich === "last" ? "last" : "best";
    whichSel.disabled = st.busy;
  }
  let stepNo = 0;
  let totalHours = 0;
  const rowsHtml = st.items.length
    ? st.items.map((item, idx) => {
        const p = item.preset;
        const hrs = Number(p.hours);
        if (item.checked) {
          stepNo += 1;
          if (Number.isFinite(hrs) && hrs > 0) totalHours += hrs;
        }
        const badge = item.checked
          ? `<span style="display:inline-grid;place-items:center;min-width:22px;height:22px;padding:0 5px;border-radius:6px;background:var(--accent-soft);color:var(--accent);font-weight:700;font-size:12px">${stepNo}</span>`
          : `<span style="display:inline-grid;place-items:center;min-width:22px;height:22px;padding:0 5px;border-radius:6px;background:var(--inset);color:var(--dim);font-size:12px">–</span>`;
        const tag = p.builtin ? "" : ` <span class="dim" style="font-size:11px">(사용자)</span>`;
        const upDisabled = st.busy || idx === 0 ? " disabled" : "";
        const downDisabled = st.busy || idx === st.items.length - 1 ? " disabled" : "";
        return `<div style="display:flex;align-items:center;gap:8px;padding:7px 10px;border:1px solid ${item.checked ? "#4b6484" : "var(--line)"};border-radius:8px;background:${item.checked ? "var(--raised)" : "var(--inset)"};opacity:${item.checked ? "1" : "0.72"}">
          <input type="checkbox" data-chain-idx="${idx}"${item.checked ? " checked" : ""}${st.busy ? " disabled" : ""} aria-label="${esc(p.name)} 포함">
          ${badge}
          <div style="flex:1 1 auto;min-width:0">
            <div style="font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(p.name)}${tag}</div>
            <div class="dim" style="font-size:11.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(presetCompactSummary(p))}</div>
          </div>
          <div style="display:flex;gap:4px;flex:none">
            <button type="button" class="small" style="padding:2px 7px;min-width:28px" data-chain-move="-1" data-chain-idx="${idx}" aria-label="${esc(p.name)} 위로"${upDisabled}>↑</button>
            <button type="button" class="small" style="padding:2px 7px;min-width:28px" data-chain-move="1" data-chain-idx="${idx}" aria-label="${esc(p.name)} 아래로"${downDisabled}>↓</button>
          </div>
        </div>`;
      }).join("")
    : `<p class="dim" style="margin:8px 0;font-size:12.5px">등록된 프리셋이 없습니다. 먼저 프리셋을 불러오거나 저장하세요.</p>`;
  const listEl = dialog.querySelector("#presetChainList");
  if (listEl) listEl.innerHTML = rowsHtml;
  const errEl = dialog.querySelector("#presetChainError");
  if (errEl) {
    errEl.hidden = !st.errorText;
    errEl.textContent = st.errorText || "";
  }
  const summaryEl = dialog.querySelector("#presetChainSummary");
  if (summaryEl) summaryEl.textContent = `선택 ${stepNo}단계 · 총 ${totalHours.toFixed(1)}시간`;
  const closeBtn = dialog.querySelector("#presetChainClose");
  const cancelBtn = dialog.querySelector("#presetChainCancel");
  const submitBtn = dialog.querySelector("#presetChainSubmit");
  const selectStaticBtn = dialog.querySelector("#presetChainSelectStatic");
  const selectDynamicBtn = dialog.querySelector("#presetChainSelectDynamic");
  if (closeBtn) closeBtn.disabled = st.busy;
  if (cancelBtn) cancelBtn.disabled = st.busy;
  if (selectStaticBtn) selectStaticBtn.disabled = st.busy;
  if (selectDynamicBtn) selectDynamicBtn.disabled = st.busy;
  if (submitBtn) {
    submitBtn.disabled = st.busy || stepNo === 0;
    submitBtn.textContent = st.busy ? (st.progressText || "등록 중…") : "일괄 큐 등록";
  }
}

async function openPresetChainDialog() {
  ensureCustomPresetState();
  if (!S.customPresetsLoaded && !S.customPresetsLoading) await loadCustomPresets(true);
  const st = ensurePresetChainState();
  st.items = buildPresetChainOrder(S.customPresets);
  st.afterWhich = "best";
  st.busy = false;
  st.progressText = "";
  st.errorText = "";
  const dialog = ensurePresetChainDialog();
  renderPresetChainDialog();
  if (!dialog.open) dialog.showModal();
}

async function submitPresetChain(selectedPresets, options = {}) {
  const presets = Array.isArray(selectedPresets) ? selectedPresets.filter(Boolean) : [];
  if (!presets.length) return { ok: false, created: [], error: "등록할 프리셋을 1개 이상 선택하세요." };
  const afterWhich = options.afterWhich === "last" ? "last" : "best";
  const track = options.track ?? S.track;
  const firstStart = options.firstStart !== undefined ? options.firstStart : S.custom.start;
  const onProgress = typeof options.onProgress === "function" ? options.onProgress : null;
  for (let i = 0; i < presets.length; i += 1) {
    const checkStart = i === 0 ? firstStart : { start: "", after: "__chain_prev__", afterWhich, queue: true };
    const check = buildCustomPayload(checkStart, presets[i], track);
    if (check.problems.length) {
      return { ok: false, created: [], failedStep: i + 1, failedName: presets[i].name, error: `${i + 1}단계 "${presets[i].name}" 설정 오류: ${check.problems.join("; ")}` };
    }
  }
  const created = [];
  let prevJob = "";
  for (let i = 0; i < presets.length; i += 1) {
    const preset = presets[i];
    if (onProgress) onProgress(i + 1, presets.length, preset);
    const stepStart = i === 0 ? firstStart : { start: "", after: prevJob, afterWhich, queue: true };
    const { payload, problems } = buildCustomPayload(stepStart, preset, track);
    if (problems.length) {
      return { ok: false, created, failedStep: i + 1, failedName: preset.name, error: `${i + 1}단계 "${preset.name}" 설정 오류: ${problems.join("; ")}` };
    }
    let res;
    try {
      res = await postJsonResult("/api/do", payload);
    } catch (error) {
      return { ok: false, created, failedStep: i + 1, failedName: preset.name, error: error?.message || String(error) };
    }
    if (!res?.ok) {
      const reason = String(res?.error || res?.text || "요청 거부됨").split("\n").filter(line => !line.startsWith("RESULT packed ")).join(" ").trim();
      return { ok: false, created, failedStep: i + 1, failedName: preset.name, error: reason || "요청 거부됨" };
    }
    const jobName = String(res?.job || "").trim();
    if (i < presets.length - 1 && !jobName) {
      return { ok: false, created, failedStep: i + 1, failedName: preset.name, error: "생성된 작업 이름을 응답에서 받지 못해 후속 단계 등록을 중단했습니다." };
    }
    created.push(jobName || preset.name);
    prevJob = jobName;
  }
  return { ok: true, created };
}

async function runPresetChainDialogSubmit() {
  const st = ensurePresetChainState();
  if (st.busy) return;
  const selected = st.items.filter(item => item.checked).map(item => item.preset);
  if (!selected.length) return;
  st.busy = true;
  st.errorText = "";
  st.progressText = `등록 중… (1/${selected.length})`;
  renderPresetChainDialog();
  const result = await submitPresetChain(selected, {
    afterWhich: st.afterWhich,
    track: S.track,
    firstStart: S.custom.start,
    onProgress: (step, total) => {
      st.progressText = `등록 중… (${step}/${total})`;
      const btn = $("#presetChainSubmit");
      if (btn) btn.textContent = st.progressText;
    },
  });
  st.busy = false;
  st.progressText = "";
  if (!result.ok) {
    const doneSummary = result.created.length ? `${result.created.length}개 등록됨 (${result.created.join(" → ")})` : "등록된 작업 없음";
    const msg = `체인 등록 중단: ${doneSummary}\n실패 단계: ${result.failedStep ? `${result.failedStep}단계 "${result.failedName}" — ` : ""}${result.error}`;
    st.errorText = msg;
    renderPresetChainDialog();
    note(false, msg.replace(/\n/g, " · "));
    if (result.created.length) {
      await refresh();
      scheduleFastRefresh(12, 800);
    }
    return;
  }
  const dialog = $("#presetChainDialog");
  if (dialog?.open) dialog.close();
  await refresh();
  scheduleFastRefresh(12, 800);
  const chainText = result.created.length === 1
    ? result.created[0]
    : `${result.created[0]} → ${result.created[result.created.length - 1]}`;
  note(true, `연속 큐 등록 완료: ${result.created.length}개 작업 (${chainText})`);
}

function baseTrackId(track) {
  const raw = String(track || "").trim();
  const idx = raw.toLowerCase().indexOf("-vw-");
  return idx >= 0 ? raw.slice(0, idx) : raw;
}

function ensureShortcutStartState() {
  if (!S.shortcutStarts) {
    S.shortcutStarts = { track: "", baseTrack: "", loading: false, loaded: false, items: [], error: "", reqId: 0 };
  }
  if (S.custom) {
    if (typeof S.custom.shortcutStart !== "string") S.custom.shortcutStart = "";
    if (S.custom.shortcutStartProb == null || S.custom.shortcutStartProb === "") S.custom.shortcutStartProb = "0";
  }
  return S.shortcutStarts;
}

function shortcutStartHintText() {
  const st = ensureShortcutStartState();
  const file = S.custom?.shortcutStart || "";
  if (st.error) return `목록 불러오기 실패: ${st.error}`;
  if (file) {
    const found = (st.items || []).find(item => item.file === file);
    const spawnInfo = found ? ` · 스폰 ${found.spawns}개` : "";
    return `선택됨: ${file}${spawnInfo} · 부스터 보장 스폰 및 연습 전용 조기 실패 종료 적용 (평가(eval)는 항상 정식 출발선 유지).`;
  }
  if (st.loading) return "지름길 시작 설정 목록을 불러오는 중…";
  if (st.loaded && !(st.items || []).length) {
    return `현재 트랙(${baseTrackId(S.track) || "-"})에 등록된 지름길 시작 설정이 없습니다. 부스터 보장 스폰·연습 전용 조기 실패 종료 기능(평가는 항상 정식 출발선 유지).`;
  }
  return "선택 시 부스터 보장 스폰 및 연습 전용 조기 실패 종료가 적용됩니다. 평가(eval) 및 정식 출발선은 항상 기존과 동일합니다.";
}

function syncShortcutStartDom() {
  const st = ensureShortcutStartState();
  const sel = $("#customShortcutStartSelect");
  const probEl = $("#customShortcutStartProb");
  const hint = $("#customShortcutStartHint");
  const file = S.custom?.shortcutStart || "";
  const probVal = Number(S.custom?.shortcutStartProb);
  const active = Boolean(file && Number.isFinite(probVal) && probVal > 0);
  if (sel) {
    const opts = [`<option value=""${!file ? " selected" : ""}>사용 안 함</option>`]
      .concat((st.items || []).map(item => {
        const label = `${item.label || item.name || item.file} (${item.spawns || 0}개 · ${item.file})`;
        return `<option value="${esc(item.file)}"${item.file === file ? " selected" : ""}>${esc(label)}</option>`;
      }));
    if (file && !(st.items || []).some(item => item.file === file)) {
      opts.push(`<option value="${esc(file)}" selected>${esc(file)} (목록 외)</option>`);
    }
    sel.innerHTML = opts.join("");
    sel.closest(".field")?.classList.toggle("changed", active);
  }
  if (probEl) {
    probEl.closest(".field")?.classList.toggle("changed", active);
  }
  if (hint) hint.textContent = shortcutStartHintText();
  const refreshBtn = document.querySelector('#custom [data-act="custom-shortcut-refresh"]');
  if (refreshBtn) {
    refreshBtn.disabled = Boolean(st.loading);
    refreshBtn.textContent = st.loading ? "불러오는 중…" : "새로고침";
  }
}

async function loadShortcutStarts(track = S.track, force = false) {
  const st = ensureShortcutStartState();
  const base = baseTrackId(track);
  if (!base) {
    st.track = "";
    st.baseTrack = "";
    st.loading = false;
    st.loaded = false;
    st.items = [];
    st.error = "";
    syncShortcutStartDom();
    return;
  }
  if (!force && st.baseTrack === base && (st.loading || st.loaded)) return;
  const reqId = (st.reqId || 0) + 1;
  st.reqId = reqId;
  st.track = String(track || "");
  st.baseTrack = base;
  st.loading = true;
  st.error = "";
  syncShortcutStartDom();
  try {
    const res = await get(`/api/shortcut-starts?track=${encodeURIComponent(track || base)}`);
    if (st.reqId !== reqId) return;
    st.items = Array.isArray(res?.items) ? res.items : [];
    st.loaded = true;
    st.loading = false;
    st.error = "";
    if (S.custom?.shortcutStart && !st.items.some(item => item.file === S.custom.shortcutStart)) {
      S.custom.shortcutStart = "";
      S.custom.shortcutStartProb = "0";
      const probEl = $("#customShortcutStartProb");
      if (probEl) probEl.value = "0";
    }
  } catch (error) {
    if (st.reqId !== reqId) return;
    st.items = [];
    st.loaded = true;
    st.loading = false;
    st.error = error?.message || "요청 실패";
  }
  syncShortcutStartDom();
  if ($("#customDiff")) customNote();
}

function renderCustom() {
  ensureCustomPhaseInit();
  ensureCustomPresetState();
  ensureShortcutStartState();
  if (!S.customPresetsLoaded && !S.customPresetsLoading) void loadCustomPresets();
  void loadShortcutStarts(S.track);
  const d = S.d, c = S.custom, modelStarts = customModelStarts(), siblingStarts = customVariantModelStarts(true), otherTrackStarts = customVariantModelStarts(false), chainedStarts = customChainedStarts(), starts = [...modelStarts, ...siblingStarts, ...otherTrackStarts, ...chainedStarts], machines = customMachines();
  if (d.outdated) return put("custom", `<h2>고급 훈련 설정</h2><p class="warnText" style="margin-top:8px">업데이트 이전에 실행된 패널 프로그램입니다. 콘솔 창을 닫고 start.bat을 다시 실행해야 이 영역과 작업 표의 새 버튼을 사용할 수 있습니다 (진행 중인 훈련에는 영향 없음).</p>`);
  if (c.start === undefined || (c.start && !starts.some(([value]) => value === c.start))) c.start = modelStarts.length ? modelStarts[0][0] : "";
  if (!machines.some(m => m.name === c.machine)) c.machine = (machines.find(m => freeSlots(m) > 0) || machines[0] || {}).name || null;
  const machineOptions = machines.map(m => `<option value="${esc(m.name)}" ${m.name === c.machine ? "selected" : ""}>${esc(workerAddress(m) || "로컬")} · ${esc(m.name)} · ${freeSlots(m) > 0 ? `여유 슬롯 ${freeSlots(m)}개` : "슬롯 가득 참, 새 작업 대기열 등록"}</option>`).join("") || `<option value="">로컬 워커 오프라인</option>`;
  const popartActive = isPopartLossNow();
  const popartSigma = popartSigmaNow();
  const box = knob => {
    if (popartActive && (knob.name === "--critic-vmin" || knob.name === "--critic-vmax")) {
      const autoVal = knob.name === "--critic-vmin" ? -popartSigma : popartSigma;
      return `<label class="field"><b>${esc(knob.label)}</b>
      <input type="number" step="any" min="${knob.low}" max="${knob.high}" data-knob="${esc(knob.name)}" value="${autoVal}" disabled>
      <span>±${popartSigma}σ 프리셋으로 자동 설정됨 (z-점수 범위)</span></label>`;
    }
    const binsNotice = knob.name === "--critic-bins"
      ? `<span id="customCriticBinsNotice" class="warnText" role="status" aria-live="polite"${c.criticBinsNotice ? "" : " hidden"}>${esc(c.criticBinsNotice || "")}</span>`
      : "";
    return `<label class="field ${customChanged(knob) ? "changed" : ""}"><b>${esc(knob.label)}</b>
      <input type="number" step="${knob.integer ? 1 : "any"}" min="${knob.low}" max="${knob.high}" data-knob="${esc(knob.name)}" value="${esc(c.values[knob.name] ?? "")}" placeholder="${knob.name === "--seed" ? "자동 랜덤" : knob.name === "--minibatch" ? "자동 (GPU 프로파일)" : `표준 ${customStandard(knob)}`}">
      ${binsNotice}<span>${esc(knob.help)}</span></label>`;
  };
  put("custom", `<div class="row between"><h2>고급 훈련 설정</h2></div>
    ${customPresetBarHtml()}
    <p class="dim">${d.finishVersion === 1 ? "새 작업은 기본적으로 결승선 정보가 활성화되며 기존 모델에서 이어서 훈련할 수 있습니다. 활성화 여부 및 세부 기록은 작업 목록에서 확인할 수 있습니다." : "패널 서비스가 최신 버전이 아닙니다. 콘솔 창을 닫고 start.bat을 다시 실행하세요."}</p>
    <p class="dim">위 두 버튼은 고정 방식입니다. 여기서는 시작점, 훈련 시간, 보상 설정을 직접 지정할 수 있습니다. 랜덤 시드를 제외한 빈 칸은 기본값이 적용되며, 시드를 비워두면 실행마다 자동 랜덤, 정수를 입력하면 재현 가능합니다. 특정 항목의 효과를 검증하려면 해당 항목만 바꾼 작업과 기본 대조 작업을 함께 실행해 "최근 ${d.recent}회 중앙값"을 비교하세요. 최고 기록만 비교하면 운에 따른 편차가 클 수 있습니다.</p>
    <div class="fields">
      <div class="field"><div class="fieldHead"><label for="customStart"><b>이어서 훈련할 모델</b></label><button class="small" data-act="custom-refresh" aria-label="모델 목록 새로고침" ${S.listsRefreshing ? "disabled" : ""}>${S.listsRefreshing ? "새로고침 중…" : "새로고침"}</button></div><select id="customStart"><option value="" ${c.start === "" ? "selected" : ""}>처음부터 시작 (1단계와 동일)</option>
        ${modelStarts.map(([value, label]) => `<option value="${esc(value)}" ${value === c.start ? "selected" : ""}>${esc(label)}</option>`).join("")}
        ${siblingStarts.length ? `<optgroup label="같은 기본 트랙 변형 (-vw-) 모델">${siblingStarts.map(([value, label]) => `<option value="${esc(value)}" ${value === c.start ? "selected" : ""}>${esc(label)}</option>`).join("")}</optgroup>` : ""}
        ${otherTrackStarts.length ? `<optgroup label="다른 트랙 모델">${otherTrackStarts.map(([value, label]) => `<option value="${esc(value)}" ${value === c.start ? "selected" : ""}>${esc(label)}</option>`).join("")}</optgroup>` : ""}
        ${chainedStarts.length ? `<optgroup label="진행/대기 중 작업 완료 후 이어서 훈련">${chainedStarts.map(([value, label]) => `<option value="${esc(value)}" ${value === c.start ? "selected" : ""}>${esc(label)}</option>`).join("")}</optgroup>` : ""}</select>
        <span>${isChainedStart(c.start) ? "선행 작업이 완료되고 체크포인트가 저장된 뒤 자동 시작됩니다. 선행 작업이 실패/중지되면 이 작업도 자동 중단됩니다." : "기본적으로 최고 기록 모델에서 이어가며, 가져온 PT나 마지막 모델도 선택 가능합니다."}</span></div>
      <div class="field"><div class="fieldHead"><label for="customMachine"><b>로컬 실행 위치</b></label><button class="small" data-act="custom-refresh" aria-label="로컬 워커 상태 새로고침" ${S.listsRefreshing ? "disabled" : ""}>${S.listsRefreshing ? "새로고침 중…" : "새로고침"}</button></div><select id="customMachine">${machineOptions}</select>
        <span>슬롯이 가득 차도 대기열에 등록되어 이전 작업 종료 후 자동 시작됩니다.</span></div>
      <label class="field"><b>훈련 시간 (시간)</b><input type="number" id="customHours" min="0.05" max="24" step="0.5" value="${esc(isFinite(c.hours) ? c.hours : "")}">
        <span>0.05 ~ 24시간</span></label>
      <label class="field"><b>메모 태그 (선택)</b><input id="customTag" maxlength="16" value="${esc(c.tag)}" placeholder="예: wsp2">
        <span>작업 이름에 포함되어 구분하기 쉬워집니다. 영문자로 시작하는 영문/숫자만 가능합니다.</span></label>
      ${(() => {
        const curPhase = c.phase || "stage1";
        const curPref = c.switches["--bf16"] ? "bf16" : "fp32";
        const resolved = curPhase === "manual"
          ? (c.ratioDivisor ? resolveTrainPhase("stage1", curPref, c.ratioDivisor) : null)
          : resolveTrainPhase(curPhase, curPref, c.ratioDivisor);
        const activeDiv = resolved ? resolved.divisor : null;
        const gp = S.o?.gpuProfiles || {};
        const archProf = resolveArchGpuProfiles(gp);
        const hasBf16 = Boolean(archProf.bf16 && Number(archProf.bf16.envs) > 0);
        const hasFp32 = Boolean(archProf.fp32 && Number(archProf.fp32.envs) > 0);
        const opts = TRAIN_PHASES.map(p => {
          const r = resolveTrainPhase(p.id, "auto");
          const detail = r.disabled ? ` (${r.vram.reason || "VRAM 부족"})`
            : r.minibatch ? ` (${r.bf16 ? "BF16" : "FP32"} · mb=${r.minibatch.toLocaleString()})` : "";
          return `<option value="${p.id}" ${curPhase === p.id ? "selected" : ""}${r.disabled ? " disabled" : ""}>${esc(p.label + detail)}</option>`;
        }).join("") + `<option value="manual" ${curPhase === "manual" ? "selected" : ""}>직접 입력 (수동 지정)</option>`;
        const ratioOpts = (activeDiv == null ? `<option value="" selected>직접 입력 (수동)</option>` : "") + PHASE_BATCH_RATIOS.map(div => {
          const r = resolveTrainPhase(curPhase === "manual" ? "stage1" : curPhase, curPref, div);
          const tag = r.disabled ? ` (${r.vram.reason || "VRAM 부족"})` : ` (최대 ${r.updatesPerRound}회)`;
          return `<option value="${div}" ${activeDiv === div ? "selected" : ""}${r.disabled ? " disabled" : ""}>1/${div}${esc(tag)}</option>`;
        }).join("");
        return `<label class="field"><b>훈련 단계 프리셋 (1~4단계)</b><select id="customPhaseSelect">${opts}</select><span>${esc(resolved ? phaseSummaryText(resolved) : "아래 미니배치·학습률과 우측 정밀도를 직접 지정합니다.")}</span></label>
      <label class="field"><b>미니배치 비율</b><select id="customRatioSelect" aria-label="고급 설정 미니배치 비율">${ratioOpts}</select><span>단계 변경 시 자동 연동되며, 이후 직접 변경하면 선택한 비율로 적용됩니다.${resolved ? phaseMetricsHtml(resolved) : ""}</span></label>
      <label class="field"><b>연산 정밀도 프로파일</b><select id="customPrecisionSelect" aria-label="고급 설정 연산 정밀도 프로파일">
        <option value="bf16" ${curPref === "bf16" ? "selected" : ""}>BF16 프로파일${hasBf16 ? "" : " (미측정)"}</option>
        <option value="fp32" ${curPref === "fp32" ? "selected" : ""}>FP32 프로파일${hasFp32 ? "" : " (미측정)"}</option>
      </select><span>단계 변경 시 자동 연동되며, 단계 선택 후 변경하면 선택한 정밀도로 덮어씁니다.</span></label>`;
      })()}
      ${typeof backbonesCatalog === "function" ? `<label class="field"><b>단일 트랙 백본 아키텍처</b><select id="customArchSelect">${backbonesCatalog().map(row => `<option value="${esc(row.id)}"${row.id === (S.singleArch || "mlp_82") ? " selected" : ""}>${esc(row.label)}</option>`).join("")}</select><span>기본 mlp_82 (mlp_82_wide / pro_137 등 선택 가능).</span></label>` : ""}
    </div>
    <div class="fields">${d.knobs.filter(k => !POSITION_FLAGS.includes(k.name) && k.name !== "--local-wall-penalty").map(k => {
      const html = box(k);
      if (k.name === "--critic-bins" && popartActive) {
        const effBins = hlGaussEffectiveValues().bins;
        const popartReset = popartResetNow();
        return html + `<label class="field ${popartSigma !== 5 ? "changed" : ""}"><b>적응형 HL-Gauss 범위 (±σ)</b>
        <select id="customPopartSigmaSelect">${POPART_SIGMA_OPTIONS.map(opt =>
          `<option value="${opt}"${opt === popartSigma ? " selected" : ""}>±${opt}σ${opt === 5 ? " (기본)" : ""}</option>`).join("")}</select>
        <span id="customPopartSigmaHint">${esc(popartSigmaHintText(popartSigma, effBins))}</span></label>`
        + `<label class="field ${popartReset !== "auto" ? "changed" : ""}"><b>이어 학습 PopArt 처리</b>
        <select id="customPopartResetSelect">${POPART_RESET_OPTIONS.map(opt =>
          `<option value="${opt.value}"${opt.value === popartReset ? " selected" : ""}>${esc(opt.label)}</option>`).join("")}</select>
        <span id="customPopartResetHint">${esc(popartResetHintText(popartReset))}</span></label>`;
      }
      if (k.name !== "--critic-vmax") return html;
      const { actualStep } = hlGaussEffectiveValues();
      const ratioVal = c.hlGaussStep ?? "";
      return html + `<label class="field ${String(ratioVal).trim() !== "" ? "changed" : ""}"><b>HL-Gauss 구간 비율 ((vmax−vmin)/bins)</b>
        <input type="number" id="customHlGaussRatio" min="0.01" max="100" step="any" value="${esc(ratioVal)}" placeholder="${actualStep ? `현재 ${actualStep.toFixed(4)}` : "예: 0.4"}">
        <span id="customHlGaussRatioHint">${esc(hlGaussRatioHintText())}</span></label>`;
    }).join("")}</div>
    <div class="field ${c.ksvRef ? "changed" : ""}" style="margin:10px 0">
      <div class="fieldHead">
        <b>참고 KSV 리플레이 (선택)</b>
        <div class="row" style="gap:6px">
          <button type="button" class="small" data-act="custom-ksv-pick" ${c.ksvBusy ? "disabled" : ""}>${c.ksvBusy ? "분석 중…" : (c.ksvRef ? "KSV 다시 업로드" : "참고 KSV 업로드")}</button>
          ${c.ksvRef ? `<button type="button" class="small" data-act="custom-ksv-clear" ${c.ksvBusy ? "disabled" : ""}>지우기</button>` : ""}
        </div>
      </div>
      <input type="file" id="customKsvFile" accept=".ksv" hidden>
      <span>${c.ksvRef
        ? `로드됨: <b>${esc(c.ksvRef.source)}</b> · ${sec(c.ksvRef.seconds)} 초 (결승선 진행도 ${Math.round(c.ksvRef.finishProgress || 0)} m)`
        : "현재 트랙의 .ksv 리플레이를 경로/속도 참고용으로 업로드합니다. KSV 속도 보상 또는 KSV 경로 보상(> 0)과 함께 적용됩니다."}</span>
    </div>
    <div class="fields shortcutStartFields" style="margin:10px 0">
      ${(() => {
        const scSt = ensureShortcutStartState();
        const scFile = c.shortcutStart || "";
        const scProbText = c.shortcutStartProb ?? "0";
        const scProbNum = Number(scProbText);
        const scActive = Boolean(scFile && Number.isFinite(scProbNum) && scProbNum > 0);
        const scOpts = (scSt.items || []).map(item => {
          const label = `${item.label || item.name || item.file} (${item.spawns || 0}개 · ${item.file})`;
          return `<option value="${esc(item.file)}"${item.file === scFile ? " selected" : ""}>${esc(label)}</option>`;
        }).join("") + (scFile && !(scSt.items || []).some(item => item.file === scFile)
          ? `<option value="${esc(scFile)}" selected>${esc(scFile)} (목록 외)</option>` : "");
        return `<div class="field ${scActive ? "changed" : ""}">
          <div class="fieldHead">
            <label for="customShortcutStartSelect"><b>지름길 시작 설정 (shortcutStart)</b></label>
            <button type="button" class="small" data-act="custom-shortcut-refresh" ${scSt.loading ? "disabled" : ""}>${scSt.loading ? "불러오는 중…" : "새로고침"}</button>
          </div>
          <select id="customShortcutStartSelect" aria-label="지름길 시작 설정">
            <option value=""${!scFile ? " selected" : ""}>사용 안 함</option>
            ${scOpts}
          </select>
          <span id="customShortcutStartHint">${esc(shortcutStartHintText())}</span>
        </div>
        <label class="field ${scActive ? "changed" : ""}">
          <b>지름길 스폰 비율 (shortcutStartProb)</b>
          <input type="number" id="customShortcutStartProb" min="0" max="1" step="0.05" value="${esc(scProbText)}" placeholder="0">
          <span>0 ~ 1 (0.05 단위). 설정 선택 시 0이면 자동으로 0.4가 입력되며, '사용 안 함'으로 바꾸면 0으로 초기화됩니다.</span>
        </label>`;
      })()}
    </div>
    <details class="positionPicker" ${c.positionsOpen ? "open" : ""}><summary>고급 설정: 트랙 시작 구간 및 국소 벽 페널티</summary><div id="customPositions"></div></details>
    ${d.switches.filter(item => item.name !== "--bf16").map(item => `<label class="switch"><input type="checkbox" data-switch="${esc(item.name)}" ${c.switches[item.name] ? "checked" : ""}><span><b>${esc(item.label)}</b>${esc(item.help)}</span></label>`).join("")}
    <p id="customDiff">${customDiff()}</p>
    <div class="row"><button data-act="custom-reset">기본값으로 복원</button><span class="taskControlHint">우측 하단 버튼으로 고급 훈련 시작</span></div>`);
  put("customMachine", machineOptions, true);  // update options in place, including when this select has focus
  renderPositions(); loadCourse();
  syncTaskPrimary();
}

async function refreshTrainingLists() {
  if (S.listsRefreshing) return;
  S.listsRefreshing = true;
  renderTrain(); renderCustom();
  try { await refresh(); }
  finally {
    S.listsRefreshing = false;
    if (isTaskSetupView() && S.d) { renderTrain(); renderCustom(); }
  }
}

async function uploadKsvReference(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".ksv")) return note(false, ".ksv 리플레이 파일을 선택하세요.");
  if (file.size > 16 * 1024 * 1024) return note(false, "KSV 리플레이 파일은 16 MB를 넘을 수 없습니다.");
  S.custom.ksvBusy = true;
  renderCustom();
  try {
    const response = await fetch("/api/ksv-reference", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-KSV-Track": encodeURIComponent(S.track || ""),
        "X-KSV-Filename": encodeURIComponent(file.name),
      },
      body: file,
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok || !body.ok) {
      note(false, body.error || "참고 KSV 업로드에 실패했습니다.");
      return;
    }
    S.custom.ksvRef = body;
    const tVal = Number(S.custom.values["--ksv-time-reward"]) || 0;
    const rVal = Number(S.custom.values["--ksv-route-reward"]) || 0;
    let extra = "";
    if (tVal <= 0 && rVal <= 0) {
      S.custom.values["--ksv-route-reward"] = "1";
      extra = " (KSV 경로 보상을 자동으로 1로 설정)";
    }
    note(true, `참고 KSV 로드 완료: ${body.source} (${sec(body.seconds)}초)${extra}.`);
  } catch (error) {
    note(false, `참고 KSV 업로드 실패: ${error.message || error}`);
  } finally {
    S.custom.ksvBusy = false;
    renderCustom();
  }
}

function buildCustomPayload(overrideStart, overridePreset, track = S.track) {
  const d = S.d, c = S.custom, settings = {}, problems = [];
  const usePreset = Boolean(overridePreset && typeof overridePreset === "object");
  const normCriticLoss = v => typeof normalizeTaskCriticLoss === "function"
    ? normalizeTaskCriticLoss(v)
    : (["mse", "hl_gauss", "hl_gauss_popart"].includes(String(v || "").trim()) ? String(v).trim() : "mse");
  const criticLoss = usePreset && overridePreset.criticLoss != null && String(overridePreset.criticLoss).trim() !== ""
    ? normCriticLoss(overridePreset.criticLoss)
    : taskCriticLossNow();
  const popartActive = criticLoss === "hl_gauss_popart";
  const rawPopartSigma = usePreset ? Number(overridePreset.popartSigma ?? 5) : popartSigmaNow();
  const popartSigma = POPART_SIGMA_OPTIONS.includes(rawPopartSigma) ? rawPopartSigma : 5;
  const rawPopartReset = usePreset ? String(overridePreset.popartReset ?? "auto").trim() : popartResetNow();
  const popartReset = POPART_RESET_OPTIONS.some(opt => opt.value === rawPopartReset) ? rawPopartReset : "auto";
  const machine = panelMachines(S.o).find(m => m.name === c.machine);
  const startIsObj = Boolean(overrideStart && typeof overrideStart === "object");
  const effectiveStart = overrideStart === undefined ? c.start : (startIsObj ? (overrideStart.start || "") : overrideStart);
  const hasStart = Boolean(startIsObj ? (overrideStart.start || overrideStart.after) : effectiveStart);
  const knobStandard = knob => knob.name === "--gauge-reward" ? (hasStart ? 0 : d.gauge) : knob.standard;
  const rawValues = usePreset ? (overridePreset.values || {}) : (c.values || {});
  const readKnobValue = knob => {
    const src = usePreset && CUSTOM_PRESET_EXCLUDED_VALUES.has(knob.name) ? (c.values || {}) : rawValues;
    const text = src[knob.name];
    return text == null || text === "" ? null : Number(text);
  };
  for (const knob of d.knobs) {
    if (popartActive && (knob.name === "--critic-vmin" || knob.name === "--critic-vmax")) continue;
    if (!usePreset && knob.name === "--critic-bins" && !c.criticBinsFromCheckpoint) {
      c.criticBinsDirty = false;
      commitCriticBinsValue(c.values[knob.name], { clearIfExact: false });
    }
    const value = readKnobValue(knob);
    if (value == null) continue;
    if (!isFinite(value) || value < knob.low || value > knob.high || (knob.integer && !Number.isInteger(value)))
      problems.push(`${knob.label} 항목은 ${knob.low}~${knob.high} 사이의 ${knob.integer ? "정수" : "숫자"}를 입력하세요`);
    else if (knob.name === "--seed" || value !== knobStandard(knob)) settings[knob.name] = value;
  }
  const mbKnob = d.knobs.find(k => k.name === "--minibatch");
  if (mbKnob && settings["--minibatch"] == null && readKnobValue(mbKnob) == null) {
    const presetPresent = usePreset && Array.isArray(overridePreset.present) ? new Set(overridePreset.present) : null;
    const hasMbField = k => !presetPresent || presetPresent.has(k);
    const shouldResolveMb = usePreset
      ? (hasMbField("phase") || hasMbField("ratioDivisor"))
      : (c.ratioDivisor != null || (c.phase && c.phase !== "manual"));
    if (shouldResolveMb) {
      const effPhase = usePreset && hasMbField("phase") ? overridePreset.phase : c.phase;
      const effRatio = usePreset && hasMbField("ratioDivisor") ? overridePreset.ratioDivisor : c.ratioDivisor;
      const effSwitches = usePreset ? (overridePreset.switches || {}) : (c.switches || {});
      const hasBf16 = Object.prototype.hasOwnProperty.call(effSwitches, "--bf16");
      const effPref = (hasBf16 ? Boolean(effSwitches["--bf16"]) : Boolean(c.switches?.["--bf16"])) ? "bf16" : "fp32";
      const mb = resolvePresetMinibatch(effPhase, effRatio, effPref);
      if (mb != null && isFinite(mb) && mb >= mbKnob.low && mb <= mbKnob.high && (!mbKnob.integer || Number.isInteger(mb)) && mb !== knobStandard(mbKnob)) {
        settings["--minibatch"] = mb;
      }
    }
  }
  if (popartActive && popartSigma !== 5) {
    settings["--critic-vmin"] = -popartSigma;
    settings["--critic-vmax"] = popartSigma;
  }
  const hours = usePreset && overridePreset.hours != null && overridePreset.hours !== ""
    ? Number(overridePreset.hours)
    : Number(c.hours);
  const tag = usePreset
    ? (typeof overridePreset.tag === "string" ? overridePreset.tag.trim() : "")
    : String(c.tag || "");
  if (!(hours >= 0.05 && hours <= 24)) problems.push("훈련 시간은 0.05~24 사이의 시간을 입력하세요");
  if (tag && !/^[A-Za-z][A-Za-z0-9]{0,15}$/.test(tag)) problems.push("태그는 영문으로 시작하는 영문/숫자만 가능하며 최대 16자입니다");
  if (positionProblem()) problems.push(positionProblem());
  const effVmin = settings["--critic-vmin"] ?? (popartActive ? -5 : -10);
  const effVmax = settings["--critic-vmax"] ?? (popartActive ? 5 : 10);
  if (Number(effVmin) >= Number(effVmax)) problems.push("HL-Gauss 가치 하한(vmin)은 상한(vmax)보다 작아야 합니다");
  const ksvWeights = (Number(settings["--ksv-time-reward"]) || 0) + (Number(settings["--ksv-route-reward"]) || 0);
  if (ksvWeights > 0 && !c.ksvRef?.id) problems.push("KSV 속도/경로 보상이 입력되었습니다. 먼저 참고 KSV를 업로드하세요");
  if (c.ksvRef?.id && ksvWeights <= 0) problems.push("참고 KSV가 업로드되었습니다. KSV 속도 보상 또는 경로 보상 중 하나 이상을 0보다 크게 설정하세요");
  const scFile = String(c.shortcutStart || "").trim();
  const scProbRaw = c.shortcutStartProb;
  const scProb = scProbRaw == null || String(scProbRaw).trim() === "" ? 0 : Number(scProbRaw);
  if (!Number.isFinite(scProb) || scProb < 0 || scProb > 1) problems.push("지름길 스폰 비율(shortcutStartProb)은 0~1 사이의 숫자를 입력하세요");
  if (!scFile && scProb > 0) problems.push("지름길 스폰 비율이 0보다 큽니다. 먼저 지름길 시작 설정을 선택하세요");
  const scPayload = scFile && Number.isFinite(scProb) && scProb > 0
    ? { shortcutStart: scFile, shortcutStartProb: scProb }
    : {};
  let chained = null;
  let startPayload;
  if (startIsObj) {
    startPayload = { ...overrideStart, queue: overrideStart.queue !== undefined ? Boolean(overrideStart.queue) : true };
    chained = startPayload.after
      ? { kind: "after", start: "", after: startPayload.after, afterWhich: startPayload.afterWhich || "best" }
      : parseChainedStart(startPayload.start);
  } else {
    chained = parseChainedStart(effectiveStart);
    startPayload = chained?.kind === "prev"
      ? { start: chained.start, afterWhich: chained.afterWhich, queue: true }
      : chained?.kind === "after"
        ? { start: "", after: chained.after, afterWhich: chained.afterWhich, queue: true }
        : { start: effectiveStart || null, queue: Boolean(machine && freeSlots(machine) === 0) };
  }
  const startLabel = startIsObj
    ? (startPayload.after ? `${startPayload.after} · 완료 후 ${startPayload.afterWhich === "last" ? "last" : "best"} 모델로 계속` : (startPayload.start || "처음부터 시작"))
    : (effectiveStart ? (customStarts().find(([value]) => value === effectiveStart) || [effectiveStart, effectiveStart])[1] : "처음부터 시작");
  let minRepressTicks = taskMinRepressTicks();
  if (usePreset && overridePreset.minRepress != null && String(overridePreset.minRepress).trim() !== "") {
    const normMinRepress = typeof normalizeTaskMinRepress === "function"
      ? normalizeTaskMinRepress(overridePreset.minRepress)
      : (["auto", "0", "5", "10"].includes(String(overridePreset.minRepress).trim()) ? String(overridePreset.minRepress).trim() : "auto");
    minRepressTicks = normMinRepress === "auto" ? null : Number.parseInt(normMinRepress, 10);
  }
  const rawSwitches = usePreset ? (overridePreset.switches || {}) : (c.switches || {});
  const switches = d.switches
    .filter(item => usePreset && CUSTOM_PRESET_EXCLUDED_SWITCHES.has(item.name)
      ? Boolean(c.switches?.[item.name])
      : Boolean(rawSwitches[item.name]))
    .map(item => item.name);
  const payload = {
    action: "custom", track, machine: c.machine, hours, kart: S.kart, ...startPayload, settings,
    ...(c.ksvRef?.id ? { ksvReference: c.ksvRef.id } : {}),
    ...scPayload,
    repeat: taskRepeatNow(), ...taskRaceNow(),
    ...(criticLoss !== "mse" ? { criticLoss } : {}),
    ...(popartActive && popartReset !== "auto" ? { criticPopartReset: popartReset } : {}),
    ...(minRepressTicks !== null ? { minRepressTicks } : {}),
    ...(S.singleArch && S.singleArch !== "mlp_82" ? { arch: S.singleArch } : {}),
    switches, tag,
  };
  return { payload, problems, startLabel, rows: usePreset ? [] : customChanges(), machine, chained, popartActive, popartReset, criticLoss, hours };
}

function customSubmit(button, track, name) {
  const built = buildCustomPayload(undefined, undefined, track);
  if (built.problems.length) return note(false, built.problems.join("; ") + ".");
  const { payload, startLabel, rows, machine, chained, popartActive, popartReset } = built;
  act(button, payload,
    `로컬에서 고급 훈련을 시작할까요?\n[${name}] · ${kartName()} · ${taskRaceLabel()} · ${payload.hours}시간 · ${taskFrequencyNow()} Hz · 크리틱: ${taskCriticLossLabel()}${popartActive && popartReset !== "auto" ? ` · PopArt 처리: ${popartResetLabel(popartReset)}` : ""}${S.singleArch && S.singleArch !== "mlp_82" ? ` · 아키텍처: ${S.singleArch}` : ""}\n시작점: ${startLabel}\n`
      + (rows.length ? `기본 설정과 다른 항목: ${rows.join("; ")}` : "기본 설정과 동일")
      + (chained ? "\n선행 작업이 완료되고 체크포인트가 저장된 뒤 대기열에서 자동 시작됩니다."
        : machine && freeSlots(machine) === 0 ? "\n로컬 슬롯이 모두 사용 중이므로 대기열 등록 후 자동 시작됩니다." : ""));
}

// Fill the form from a job of the table. like: its own start and settings, so that changing one box gives a run that
// differs from it in that one thing; otherwise: continue from its model with the settings it changed.
function customCopy(name, like) {
  const job = allDetailJobs().find(row => row.name === name), c = S.custom;
  if (!job) return;
  const crossKart = job.kart !== S.kart;
  // A cross-kart "continue" can use the standard second-step borrow path when
  // that kart has a completed first-step model. This keeps the operation in
  // the training form instead of trying to feed another kart's model to the
  // custom-start selector.
  if (crossKart && !like && (S.d.borrowable || []).some(kart => kart.id === job.kart)) {
    S.borrow = job.kart;
    S.fromFirst = false;
    renderTrain();
    $("#train").scrollIntoView({ behavior: "smooth", block: "start" });
    note(true, `"이어서 훈련"으로 전환했습니다. ${jobKartName(job)}의 주행 라인을 시작점으로 참고하며, 기록은 ${kartName()} 물리로 새로 훈련됩니다.`);
    return;
  }
  let missing = false;
  if (crossKart) { c.start = ""; missing = true; }
  else if (!like) c.start = job.model ? job.name : job.last ? job.name + ":last" : "";
  else if (!job.init) c.start = "";
  else {
    const value = job.start ? (job.start[1] === "last" ? job.start[0] + ":last" : job.start[0]) : null;
    if (value && customStarts().some(([known]) => known === value)) c.start = value;
    else missing = true;
  }
  c.values = Object.fromEntries(Object.entries(job.settings).map(([flag, value]) => [flag, String(value)]));
  c.criticBinsDirty = false;
  const copiedBinsRaw = c.values["--critic-bins"];
  const hasCopiedBins = copiedBinsRaw != null && String(copiedBinsRaw).trim() !== "";
  c.criticBinsFromCheckpoint = Boolean(c.start && hasCopiedBins);
  if (c.criticBinsFromCheckpoint) {
    const { minBins, maxBins } = criticBinsBounds();
    const checked = snapCriticBins(copiedBinsRaw, minBins, maxBins);
    c.criticBinsNotice = checked && checked.adjusted
      ? `체크포인트 설정(${checked.raw} bins)이 그대로 유지됩니다. 값을 직접 수정하면 8배수(${checked.value})로 자동 조정됩니다.`
      : "";
  } else {
    c.criticBinsNotice = "";
  }
  if ((job.criticLoss || taskCriticLossNow()) === "hl_gauss_popart") {
    const vminRaw = job.settings["--critic-vmin"];
    const vmaxRaw = job.settings["--critic-vmax"];
    const vmin = vminRaw != null ? Number(vminRaw) : null;
    const vmax = vmaxRaw != null ? Number(vmaxRaw) : null;
    const sym = vmin != null && vmax != null && Number.isFinite(vmin) && Number.isFinite(vmax) && vmin === -vmax && POPART_SIGMA_OPTIONS.includes(vmax) ? vmax : 5;
    c.popartSigma = sym;
    localStorage.setItem("panel.popartSigma", String(sym));
    if (job.criticLoss === "hl_gauss_popart") {
      delete c.values["--critic-vmin"];
      delete c.values["--critic-vmax"];
    }
  }
  c.switches = Object.fromEntries(job.switches.filter(flag => S.d.switches.some(item => item.name === flag)).map(flag => [flag, true]));
  if (!crossKart && job.shortcutStart && Number(job.shortcutStartProb) > 0) {
    c.shortcutStart = String(job.shortcutStart);
    c.shortcutStartProb = String(job.shortcutStartProb);
  } else {
    c.shortcutStart = "";
    c.shortcutStartProb = "0";
  }
  if (job.arch) {
    S.singleArch = String(job.arch).trim() || "mlp_82";
    localStorage.setItem("panel.singleArch", S.singleArch);
  }
  S.taskDraft = { ...defaultTaskDraft(S.track, S.kart), ...(S.taskDraft || {}), track: S.track, kart: S.kart,
    freq: taskFrequencyFromRepeat(job.repeat ?? 2), mode: job.mode || TASK_DEFAULTS.mode,
    speedVersion: job.speedVersion || TASK_DEFAULTS.speedVersion, speedTier: job.speedTier || TASK_DEFAULTS.speedTier };
  renderTaskPickers();
  if ($("#custom").contains(document.activeElement)) document.activeElement.blur();
  renderCustom();
  $("#custom").scrollIntoView({ behavior: "smooth", block: "start" });
  note(!missing, missing ? (crossKart
    ? `${jobKartName(job)}의 훈련 설정을 ${kartName()}(으)로 복사했습니다. 다른 카트의 모델은 직접 재사용할 수 없어 처음부터 시작하며, 주행 라인만 참고하려면 "이어서 훈련"의 라인 참고 옵션을 사용하세요.`
    : `${name}의 변경된 설정을 복사했습니다. 다만 기존 시작점(${job.init})은 현재 트랙·카트에 보존된 모델이 아니므로 시작점을 직접 선택하세요.`)
    : like ? `${name}의 시작점과 변경 설정을 "고급 훈련 설정"에 불러왔습니다. 한 항목만 바꿔 실행하면 대조 실험을 할 수 있습니다.`
    : `${name}에서 이어서 훈련하도록 설정을 채웠습니다. 필요시 수정한 뒤 실행 버튼을 누르세요.`);
}

// “放进游戏对战” is no longer on the page. What is left is one line, and only on a map whose recording in the game
// is still an AI replay put there earlier: without it there would be no button to get the player's own record back.
function renderGame() {
  const g = S.d.game, section = $("#game");
  section.hidden = g.holds !== "ai";
  if (section.hidden) return;
  put("game", `<div class="row"><span>현재 게임 내 이 트랙에 이전에 적용한 <b>AI ${sec(g.ai)}초</b> 기록이 남아 있습니다${g.own != null ? ` (내 기록 ${sec(g.own)}초 백업 있음)` : g.backups ? " (내 기록 백업 있음)" : " (내 기록 백업을 찾을 수 없음)"}.</span>
    <button data-act="restore" ${g.backups ? "" : "disabled"}>내 기록으로 복원</button></div>`);
}

function paceOf(job) {
  const p = job.pace;
  if (!job.active || !p) return "";
  const finished = job.races.filter(race => race[1] === "finished");
  const race = job.best ?? (finished.length ? finished[finished.length - 1][2] : null);
  const wait = p.nextRace < 60 ? "1분 미만" : `약 ${Math.round(p.nextRace / 60)}분`;
  const age = p.updated == null ? "" : Math.max(0, Math.round(Date.now() / 1000 - p.updated));
  const stale = age > 90;
  return `<span class="pace ${stale ? "warnText" : ""}">합산 시뮬 속도: 실시간의 ${p.speedup}배${race ? `<br>${sec(race)}초 1판 기준 분당 약 ${Math.round(60 * p.speedup / race)}판 주행` : ""}<br>누적 환산 주행 ${p.driven}시간, 다음 평가 타임어택까지 ${wait}${age !== "" ? `<br>${stale ? "진행 파일 갱신 지연" : "진행 갱신"} ${age}초 전` : ""}</span>`;
}

const matchesJobFilter = job => S.jobFilter === "all" || (S.jobFilter === "running" ? job.active : !job.active);
const jobStart = job => Number.isFinite(job.started) && job.started > 0 ? job.started : 0;
const allDetailJobs = () => S.d?.allJobs || S.d?.jobs || [];
const jobKartName = job => (S.o?.karts || []).find(kart => kart.id === job.kart)?.name || `카트 ${job.kart}`;
const visibleJobs = () => [...allDetailJobs()].filter(matchesJobFilter).sort((a, b) => {
  const group = Number(b.active) - Number(a.active);
  if (group) return group;
  // Historical jobs follow their real start time, regardless of score or last log update.
  return !a.active ? jobStart(b) - jobStart(a) : (a.best ?? Infinity) - (b.best ?? Infinity);
});
const startedLabel = job => jobStart(job) ? new Date(job.started * 1000).toLocaleString("ko-KR", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false }) : "기록 없음";
function filterButtons() {
  return `<span>작업 표시</span><div class="segmented" role="group" aria-label="작업 상태 필터">${[["all", "전체"], ["running", "훈련 중"], ["history", "기록"]].map(([key, label]) => `<button class="${S.jobFilter === key ? "on" : ""}" data-job-filter="${key}" aria-pressed="${S.jobFilter === key}">${label}</button>`).join("")}</div>`;
}
function renderTaskFilters() { put("taskFilters", filterButtons()); }

function raceResultCard(kind, seconds, row, collisions, outcome, delta = "", hours = null, links = null) {
  const finished = outcome === "finished" && Number.isFinite(seconds);
  const gauge = Number.isFinite(row?.end_gauge) ? row.end_gauge * 100 : null;
  const split = Number.isFinite(row?.final_500_s) ? row.final_500_s : null;
  const crashes = Number.isInteger(collisions) && collisions >= 0 ? collisions : null;
  const nitro = Number.isInteger(row?.end_nitro) && row.end_nitro >= 0 ? row.end_nitro : null;
  const linkCount = Number.isInteger(links) && links > 0 ? links : null;
  const crashTone = crashes == null ? "" : crashes === 0 ? "clean" : crashes <= 3 ? "warn" : "bad";
  const gaugeTone = gauge == null ? "" : gauge >= 50 ? "good" : gauge >= 20 ? "warn" : "bad";
  return `<div class="raceMini ${kind}">
    <div class="raceMiniHead"><span class="raceMiniKind">${kind === "best" ? "최고" : "최근"}${Number.isFinite(hours) ? `<small class="raceMiniAt" title="이 평가 시점까지 훈련 ${Number(hours).toFixed(2)}시간">${Number(hours).toFixed(2)}h</small>` : ""}</span><b class="raceMiniTime ${finished ? "" : outcome ? "miss" : ""}">${finished ? raceTime(seconds) : outcome ? "미완주" : "—"}</b>${delta ? `<div class="raceMiniDeltas">${delta}</div>` : ""}</div>
    <div class="raceMiniMetrics">
      <span class="raceMetric crash ${crashTone}" title="연속 벽 충돌은 1회로 합산됩니다"><span class="raceMetricHead">충돌</span><b>${crashes == null ? "—" : `${crashes}회`}</b></span>
      <span class="raceMetric gauge ${gaugeTone}" title="${outcome === "finished" ? "결승선 통과 시" : "종료 시"} 잔여 부스터 게이지 (이전 로그에는 미기록일 수 있음)"><span class="raceMetricHead">게이지</span><b>${gauge == null ? "—" : `${gauge.toFixed(1)}%`}${gauge == null ? "" : `<i class="miniGauge"><em style="width:${Math.min(100, Math.max(0, gauge))}%"></em></i>`}</b></span>
      <span class="raceMetric split" title="마지막 500m 소요 시간"><span class="raceMetricHead">막판 500m</span><b>${split == null ? "—" : `${split.toFixed(3)}초`}</b></span>
      <span class="raceMetric nitro" title="결승선 통과 시 잔여 부스터 보유 수"><span class="raceMetricHead">보유 부스터</span><b>${nitro == null ? "—" : `${nitro}개`}</b></span>
      ${linkCount == null ? "" : `<span class="raceMetric link" title="연계 드리프트(B50 창 내 가속 유지 재진입) 횟수"><span class="raceMetricHead">연계</span><b>${linkCount}회</b></span>`}
    </div>
  </div>`;
}
function countdownText(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return "0:00";
  const total = Math.ceil(ms / 1000), hours = Math.floor(total / 3600);
  const minutes = Math.floor(total % 3600 / 60), seconds = total % 60;
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`
    : `${minutes}:${String(seconds).padStart(2, "0")}`;
}
function tickCountdowns() {
  const now = Date.now();
  for (const element of document.querySelectorAll("[data-countdown]")) {
    const until = Number(element.dataset.countdown);
    if (!Number.isFinite(until) || until <= 0) continue;
    element.textContent = countdownText(until - now);
    element.classList.toggle("due", until - now <= 0);
  }
}
function deltaChip(seconds, base, label, prefix = "") {
  if (!Number.isFinite(seconds) || !Number.isFinite(base) || base <= 0) return "";
  const percent = seconds / base * 100, sign = seconds > 0 ? "+" : "";
  const kind = Math.abs(seconds) < 0.005 ? "flat" : seconds < 0 ? "faster" : "slower";
  const arrow = kind === "flat" ? "=" : seconds < 0 ? "▼" : "▲";
  return `<span class="delta ${kind}" title="${esc(label)}">${prefix ? `<span class="deltaLabel">${esc(prefix)}</span>` : ""}${arrow} ${sign}${sec(seconds)}초 · ${sign}${percent.toFixed(2)}%</span>`;
}
function medianValue(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function averageValue(values) {
  const numbers = values.filter(Number.isFinite);
  return numbers.length ? numbers.reduce((sum, value) => sum + value, 0) / numbers.length : null;
}
function rollingSeries(races, window = 10) {
  const sorted = races.map(race => [Number(race[0]), Number(race[2])])
    .filter(race => Number.isFinite(race[0]) && Number.isFinite(race[1]))
    .sort((a, b) => a[0] - b[0]);
  const median = [], average = [];
  for (let index = 0; index < sorted.length; index++) {
    const values = sorted.slice(Math.max(0, index - window + 1), index + 1).map(race => race[1]);
    median.push([sorted[index][0], medianValue(values)]);
    average.push([sorted[index][0], averageValue(values)]);
  }
  return { median, average };
}
function curveLegendHTML(scope, color) {
  return `<div class="curveLegend" aria-label="기록 곡선 범례"><span><i class="best" style="background:${color}"></i>최고 기록</span><span><i class="median"></i>${scope} 중앙값</span><span><i class="average"></i>${scope} 평균</span></div>`;
}
function runOriginText(job) {
  if (job.after) {
    const which = job.afterWhich === "last" ? "last" : "best";
    return job.afterResolved
      ? `${job.after} ${which} 모델에서 이어받음`
      : `${job.after} 완료 후 ${which} 모델에서 시작 예정`;
  }
  if (job.parent) return `이전 세대의 ${job.parent.which === "last" ? "마지막" : "최고"} 모델에서 이어서 훈련`;
  if (job.start) return `[${job.start[0]}]의 ${job.start[1] === "last" ? "마지막" : "최고"} 모델에서 시작`;
  if (job.imported) return `가져온 모델: ${job.imported.filename || job.imported.which || "가져옴"}`;
  if (job.init) return `모델 파일 ${job.init}에서 시작`;
  return "처음부터 시작";
}
function runParentText(job) {
  const parent = job.parent;
  if (!parent) return "";
  const bits = [`[${parent.name}]${parent.status ? ` (${parent.status})` : ""}`,
    parent.best == null ? "기록 없음" : `당시 최고 ${raceTime(parent.best)}`];
  if (Number.isFinite(parent.hours)) bits.push(`진행 ${Number(parent.hours).toFixed(2)}${Number.isFinite(parent.planned) ? ` / ${Number(parent.planned).toFixed(2)}` : ""}시간`);
  return bits.join(" · ");
}
function jobRaceSettings(job) {
  const legacy = typeof job.speed === "string" ? job.speed.split("·").map(part => part.trim()) : [];
  const hasMode = ["个人", "组队"].includes(legacy[0]);
  const offset = hasMode ? 1 : 0;
  const mode = job.mode || (hasMode ? legacy[0] : TASK_DEFAULTS.mode);
  const version = job.speedVersion || legacy[offset] || TASK_DEFAULTS.speedVersion;
  const tier = job.speedTier || legacy[offset + 1] || TASK_DEFAULTS.speedTier;
  const frequency = job.frequency || `${taskFrequencyFromRepeat(job.repeat ?? 2)} Hz`;
  return { mode: raceModeLabel(mode), speed: `${speedVersionLabel(version)} · ${speedTierLabel(version, tier)}`, frequency };
}
function evolutionButton(job) {
  return job?.evolution
    ? `<button class="small" data-act="evolution-merge" data-job="${esc(job.name)}" title="이 훈련 체인의 기록 경신 리플레이 보기: 최근 1회 또는 최근 8회 동시 출발 (동일 카트·트랙·모드·속도)">진화전 관전 ${Number(job.evolution)}</button>`
    : "";
}
function jobCardHTML(j, history = false) {
  const driverLabel = state => ({ current: "최신", outdated: "업데이트 필요", missing: "미생성", failed: "업데이트 실패", waiting: "대기 중", updating: "업데이트 중", unavailable: "리소스 불가", untrained: "사용 가능한 모델 없음" }[state] || "로딩 대기");
  const finished = history && j.active === false;
  const recentWindow = Number(S.o?.recentWindow) || 10;
  const hours = Number(j.hours) || 0, planned = Number(j.planned) || 0;
  const percent = planned > 0 ? Math.min(100, Math.max(0, hours / planned * 100)) : 0;
  const p = j.pace, last = j.lastRace, lastFinished = last?.[1] === "finished";
  const paceRace = j.best ?? (lastFinished ? last[2] : null);
  const age = p?.updated == null ? null : Math.max(0, Math.round(Date.now() / 1000 - p.updated));
  const stale = age != null && age > 90;
  const recent = j.recent || {};
  const lastSeconds = lastFinished ? Number(last[2]) : null;
  const until = p && Number.isFinite(p.nextRace)
    ? ((Number.isFinite(p.updated) ? p.updated : Date.now() / 1000) + p.nextRace) * 1000 : null;
  const parentNote = runParentText(j);
  const parentDelta = j.best != null && Number.isFinite(j.parent?.best)
    ? deltaChip(j.best - j.parent.best, j.parent.best, "이전 세대 대비 현재 최고 기록") : "";
  const recentTimes = (j.recentTimes || []).map(Number).filter(Number.isFinite);
  const curveMedian = medianValue(recentTimes);
  const lastDelta = lastSeconds != null && Number.isFinite(j.best)
    ? deltaChip(lastSeconds - j.best, j.best, "최근 평가와 최고 기록 차이") : "";
  const recentScope = Math.min(recentWindow, Math.max(1, recentTimes.length));
  const stabilityGap = curveMedian != null && Number.isFinite(j.best) && recentTimes.length >= 3
    ? deltaChip(curveMedian - j.best, j.best, `최근 ${recentScope}회 완주 중앙값과 최고 기록 차이`,
      `최근 ${recentScope}회 중앙값 대비`) : "";
  const fastest = recentTimes.length ? Math.min(...recentTimes) : null;
  const curveRaces = (j.races?.length ? j.races : recentTimes.map((seconds, index) =>
    [(index + 1) / Math.max(1, recentTimes.length), "finished", seconds]))
    .map(race => [Number(race[0]), race[1], Number(race[2])])
    .filter(race => Number.isFinite(race[0]));
  const curveFinished = curveRaces.filter(race => race[1] === "finished" && Number.isFinite(race[2]));
  const curveUnfinished = curveRaces.length - curveFinished.length;
  const curveBest = curveFinished.length ? Math.min(...curveFinished.map(race => race[2])) : j.best;
  const curveAverage = averageValue(recentTimes);
  const curveHours = Math.max(Number(j.hours) || 0, ...curveRaces.map(race => race[0]), 0);
  const curveColor = S.colors[j.name] || "#7db1ff";
  const reverse = /_rvs$/i.test(j.map);
  const mapUrl = `/img/${encodeURIComponent(j.map)}`;
  const kartUrl = `/kart-img/${encodeURIComponent(j.kart)}.webp`;
  const compactHours = value => Number.isInteger(value) ? String(value) : value.toFixed(2);
  const trainingHours = planned > 0 ? `${compactHours(hours)}/${compactHours(planned)}h` : `${compactHours(hours)}h`;
  const paramsText = j.extras?.length ? j.extras.join(" · ") : "표준훈련 파라미터";
  const seedText = j.seed == null ? "기본 1" : String(j.seed);
  const freshness = age == null ? "미기록" : stale ? "지연" : "";
  const countdownTitle = `다음 평가 타임어택${age == null ? "; 진행 파일 미기록" : `; ${age}초 전 갱신${stale ? " (데이터 지연)" : ""}`}`;
  const driverClass = j.driver?.state === "current" ? "good" : j.driver?.state === "failed" ? "bad" : "";
  const race = jobRaceSettings(j);
  const meta = history
    ? `<span>시작 <b>${startedLabel(j)}</b></span><span>훈련 <b>${trainingHours}</b></span>`
    : `<span><b>${esc(j.machine || "로컬")}</b></span><span>${Number.isFinite(j.stage) ? j.stage : "?"}단계</span><span>훈련 ${trainingHours}</span><span class="runPlanProgress" role="progressbar" aria-label="계획 진행률" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(percent)}" title="계획 진행률 ${Math.round(percent)}% · ${hours.toFixed(2)} / ${planned ? planned.toFixed(2) : "?"}시간${planned ? ` · 남음 ${Math.max(0, planned - hours).toFixed(2)}시간` : ""}"><span>진행률</span><i aria-hidden="true"><em style="width:${percent}%"></em></i><b>${Math.round(percent)}%</b></span>`;
  const liveInfo = history ? null : (S.liveProgress?.[j.name] || j.live || null);
  const liveBar = history ? "" : renderRunLiveBar(j.name, liveInfo);
  const metrics = history
    ? `<div class="runMetrics historyMetrics">
        <div class="runMetric"><span>시작</span><b>${startedLabel(j)}</b></div>
        <div class="runMetric"><span>훈련 시간</span><b>${trainingHours}</b></div>
        <div class="runMetric"><span>완주 횟수</span><b>${Number(recent.finished) || 0}/${Number(recent.races) || 0}</b></div>
        <div class="runMetric"><span>랜덤 시드</span><b>${esc(seedText)}</b></div>
      </div>`
    : `<div class="runMetrics">
        <div class="runMetric" title="실시간 대비 시뮬레이션 배속"><span>시뮬 속도</span><b>${p ? `${p.speedup}×` : "—"}</b></div>
        <div class="runMetric" title="누적 환산 주행 시간"><span>누적 주행</span><b>${p ? `${p.driven} h` : "—"}</b></div>
        <div class="runMetric" title="분당 주행 판수"><span>분당 주행</span><b>${p && paceRace ? `${Math.round(60 * p.speedup / paceRace)}판/분` : "—"}</b></div>
        <div class="runMetric countdownMetric" title="${countdownTitle}"><span>다음 평가${freshness ? `<em class="runMetricNote warnText">${freshness}</em>` : ""}</span><b class="runCountdown ${until && until - Date.now() <= 0 ? "due" : ""}" data-countdown="${until ? Math.round(until) : ""}">${until ? countdownText(until - Date.now()) : "—"}</b></div>
      </div>`;
  const modeBadge = j.trainMode === "base"
    ? `<span class="modeBadge base" title="베이스 모델 일괄 훈련">베이스 · ${esc(j.arch || "pro_137")}${j.cohortSummary?.totalEntries ? ` · ${j.cohortSummary.totalEntries}조합` : ""}</span>`
    : j.trainMode === "lora"
      ? `<span class="modeBadge lora" title="베이스 모델 ${esc(j.baseModel || "")} 기반 LoRA 미세조정">LoRA r=${esc(j.loraRank || 16)} · ${esc(j.baseModel || "베이스")}</span>`
      : (j.arch && j.arch !== "mlp_82" ? `<span class="modeBadge">${esc(j.arch)}</span>` : "");
  const petSetting = Number(j.pet || 0) > 0
    ? `<span class="runSetting"><span>플라잉 펫</span><b>${esc(j.petLabel || petShortName(j.pet) || `#${j.pet}`)}</b></span>`
    : "";
  const loraExportBtns = (j.hasLoraBest ? `<button class="small" data-act="export-model" data-job="${esc(j.name)}" data-which="best_lora" title="경량 LoRA 어댑터 가중치 다운로드 (best_lora.pt)">경량 LoRA 내보내기</button>` : "")
    + (j.hasLoraLast && !j.hasLoraBest ? `<button class="small" data-act="export-model" data-job="${esc(j.name)}" data-which="last_lora" title="마지막 경량 LoRA 어댑터 가중치 다운로드 (last_lora.pt)">경량 LoRA 내보내기</button>` : "");
  const waitBadge = j.waitReason || (j.after && !j.afterResolved && j.status === "queued")
    ? `<span class="state warn" title="${esc(j.after ? `${j.after} 완료 후 ${j.afterWhich === "last" ? "last" : "best"} 모델에서 자동 시작` : (j.waitReason || ""))}">${esc(j.waitReason || `선행 대기 · ${j.after}`)}</span>`
    : "";
  return `<article class="runCard">
    <div class="runCardHead">
      <div class="runArt">
        <span class="runPick runMapPick" title="트랙: ${esc(j.mapName || j.map)}"><span class="runPickImage"><b class="runArtGlyph" aria-hidden="true">트</b><img src="${mapUrl}" alt="" loading="lazy" draggable="false" onerror="this.style.display='none'">${reverse ? '<i class="reverseMark" aria-label="리버스 트랙"></i>' : ""}</span><span class="runPickName">${esc(j.mapName || j.map)}</span></span>
        <span class="runPick runKartPick" title="카트: ${esc(j.kartName || `카트 ${j.kart}`)}"><span class="runPickImage"><b class="runArtGlyph" aria-hidden="true">카</b><img src="${kartUrl}" alt="" loading="lazy" draggable="false" onerror="this.style.display='none'"></span><span class="runPickName">${esc(j.kartName || `카트 ${j.kart}`)}</span></span>
      </div>
      <div class="runTitleBlock">
        <div class="runNameRow"><span class="runCardName" title="${esc(j.name)}">${esc(j.name)}</span>${modeBadge}<span class="state ${jobStatusTone(j.status)}"${j.error ? ` title="${esc(j.error)}"` : ""}>${esc(j.statusText || (finished ? "완료" : "훈련 중"))}</span>${waitBadge}</div>
        <div class="runRaceSettings" aria-label="경기 설정"><span class="runSetting mode"><span>모드</span><b>${esc(race.mode)}</b></span><span class="runSetting speed"><span>속도</span><b>${esc(race.speed)}</b></span><span class="runSetting"><span>빈도</span><b>${esc(race.frequency)}</b></span>${petSetting}</div>
        <div class="runCardMeta">${meta}</div>
      </div>
      <div class="runActions">${loraExportBtns}${j.model ? `<button class="small" data-act="export-model" data-job="${esc(j.name)}" data-which="best" title="${j.trainMode === "lora" ? "자동 병합된 전체 최고 모델(best.pt) 다운로드" : "이 작업의 최고 기록 모델 PT 다운로드"}">${j.trainMode === "lora" ? "병합 PT 내보내기" : "최고 PT 내보내기"}</button>` : ""}${j.last ? `<button class="small" data-act="export-model" data-job="${esc(j.name)}" data-which="last" title="이 작업의 마지막 모델 PT 다운로드">마지막 PT 내보내기</button>` : ""}${(j.model || j.last) && VIZBIN_ARCHS.has(j.arch) ? `<button class="small" data-act="export-vizbin" data-job="${esc(j.name)}" data-which="${j.model ? "best" : "last"}" title="실시간 신경망 시각화용 .vizbin(f16) 번들 다운로드">신경망(.vizbin)</button>` : ""}${j.model ? `<button class="small" data-act="export-keys" data-job="${esc(j.name)}" title="최고 모델로 로컬에서 1회 주행(수 초 소요)해 틱별 키 입력 및 차량 상태 JSON 다운로드">키 입력 내보내기</button>` : ""}${j.model || j.last ? `<button class="small" data-act="critic-trace-eval" data-job="${esc(j.name)}" data-which="${j.model ? "best" : "last"}" title="이 모델(.pt)을 1회 평가해 *-critic-trace.json을 생성하고 3D 히트맵 분석 탭에서 바로 엽니다">히트맵 평가</button>` : ""}<button class="small" data-act="export-critic" data-job="${esc(j.name)}" title="이 작업의 최신 크리틱 구간별 요약 및 전체 틱 트레이스 JSON을 한 번에 다운로드">크리틱 내보내기</button>${j.model || j.last ? `<button class="small" data-act="export-critic-obs" data-job="${esc(j.name)}" data-which="${j.model ? "best" : "last"}" title="틱별 obs 벡터가 포함된 크리틱 트레이스 JSON 다운로드 (기존 트레이스에 obs가 없으면 1회 평가 후 다운로드)">obs 크리틱 JSON</button>` : ""}${j.model || j.last ? `<button class="small" data-act="export-ai-bundle" data-job="${esc(j.name)}" data-which="${j.model ? "best" : "last"}" title="동기화된 키 입력(keys.json), obs 크리틱(critic-obs.json), 신경망(model.vizbin), manifest.json을 한 번에 .zip으로 다운로드">AI 패키지(.zip)</button>` : ""}<button class="small" data-act="analysis-job" data-job="${esc(j.name)}">기록 분석</button><button class="small" data-act="lineage" data-job="${esc(j.name)}">계보 보기</button>${!history && j.active ? `${extendControlHtml(j)}<button class="small danger" data-act="stop" data-job="${esc(j.name)}" aria-label="작업 중지 ${esc(j.name)}">중지</button>` : ""}</div>
    </div>
    <div class="runMain">
      <section class="runPerformance" aria-label="기록 현황">
        <div class="runSectionHead"><span class="runSectionTitle">기록</span></div>
        <div class="runRaceGrid">
          ${raceResultCard("best", j.best, j.resources?.best, j.collisions?.best, j.best == null ? null : "finished", parentDelta, null, j.links?.best)}
          ${raceResultCard("last", lastFinished ? last[2] : null, j.resources?.last, j.collisions?.last, last?.[1] || null, lastDelta, last?.[0], j.links?.last)}
        </div>
      </section>
      <section class="runStatusPanel" aria-label="훈련 상태">
        <div class="runTrendBox">
          <div class="runTrendTop"><span class="runTrendTitle">기록 곡선 <b class="runTrendValue">${raceTime(curveBest)}</b></span>${stabilityGap}</div>
          <div class="runTrendChart">${curveFinished.length ? `<canvas data-task-curve="${esc(j.name)}" role="img" aria-label="${esc(j.name)} 훈련 기록 곡선, 최고 ${raceTime(curveBest)}"></canvas>` : '<div class="runTrendEmpty">아직 완주 기록 없음</div>'}</div>
          ${curveFinished.length ? curveLegendHTML(`최근 ${recentScope}회`, curveColor) : ""}
          <div class="runTrendFoot">${fastest == null ? "<span>완주 기록 없음</span>" : `<span>완주 <b>${Number(recent.finished) || 0}/${Number(recent.races) || 0}</b></span><span>중앙값 <b>${raceTime(curveMedian)}</b></span><span>평균 <b>${raceTime(curveAverage)}</b></span><span>최단 <b>${raceTime(fastest)}</b></span>`}</div>
        </div>
      </section>
    </div>
    ${metrics}
    ${liveBar}
    ${history ? "" : renderRunHeatmapRangeBar(j.name, S.liveHeatmapRanges?.[j.name] || j.heatmapRange || null)}
    <details class="runDetails" data-job-details="${esc(j.name)}" ${S.taskDetails.has(j.name) ? "open" : ""}>
      <summary>작업 상세</summary>
      <div class="runDetailsBody">
        <div class="runDetail"><span>시작</span><b>${startedLabel(j)}</b></div>
        ${history ? "" : `<div class="runDetail"><span>드라이버</span><b class="${driverClass}" title="${esc(j.driver?.reason || "")}">${driverLabel(j.driver?.state)}</b></div>`}
        <div class="runDetail"><span>시드</span><b>${esc(seedText)}</b></div>
        <div class="runDetail wide"><span>시작점</span><b>${esc(runOriginText(j))}</b></div>
        ${parentNote ? `<div class="runDetail wide"><span>이전 세대</span><b>${esc(parentNote)}</b></div>` : ""}
        <div class="runDetail wide"><span>훈련 파라미터</span><b>${esc(paramsText)}</b></div>
        ${j.modelDir ? `<div class="runDetail wide"><span>모델 경로</span><b>${esc(j.modelDir)}${j.outputDir ? ` · 출력 ${esc(j.outputDir)}` : ""}</b></div>` : ""}
        <div class="runDetail wide"><span>결승선 정보</span><b>${esc(finishModeLabel(j.finishMode))}</b></div>
      </div>
    </details>
    ${history ? "" : `<details class="runDetails runHeatmapDetails" data-job-heatmap="${esc(j.name)}" ${S.taskHeatmapDetails?.has(j.name) ? "open" : ""}>
      <summary>구간별 히트맵 세부 데이터 (팝오버 상세)</summary>
      <div class="runHeatmapBody" data-job-heatmap-body="${esc(j.name)}"><div class="runHeatmapEmpty">펼치면 최신 크리틱 히트맵 구간별 팝오버 세부 데이터를 불러옵니다.</div></div>
    </details>`}
  </article>`;
}

function renderActiveJobs() {
  const running = [...(S.o?.activeJobs || [])].sort((a, b) =>
    (Number.isFinite(a.best) ? a.best : Infinity) - (Number.isFinite(b.best) ? b.best : Infinity)
    || a.name.localeCompare(b.name));
  const onlineMachines = panelMachines(S.o).filter(m => m.approved && m.online);
  const slotsSig = onlineMachines.map(m => `${m.name}:${Number(m.slots) || 1}`).join(",");
  const sig = running.map(j => `${j.name}:${j.status}:${j.afterResolved ? 1 : 0}:${j.waitReason || ""}`).join("|") + "#" + slotsSig;
  const changed = S._activeJobsSig !== sig;
  S._activeJobsSig = sig;
  if (!changed && (document.activeElement?.matches?.(".extendHours") || document.activeElement?.matches?.(".workerSlotsSelect"))) return;
  const activeEl = $("#activeJobs");
  activeEl.ariaBusy = "false";
  captureJobHeatmapScrolls();
  const prevWinScrollX = window.scrollX;
  const prevWinScrollY = window.scrollY;
  const prevActiveHeight = activeEl.offsetHeight;
  const preservedHeatmaps = new Map();
  document.querySelectorAll("#activeJobs [data-job-heatmap-body]").forEach(el => {
    const jobName = el.dataset.jobHeatmapBody;
    if (jobName && el.querySelector(".runHeatmapGrid")) {
      preservedHeatmaps.set(jobName, el);
    }
  });
  if (prevActiveHeight > 0 && preservedHeatmaps.size) {
    activeEl.style.minHeight = `${prevActiveHeight}px`;
  }
  const cards = running.map(job => jobCardHTML(job, false)
    .replace('<div class="runActions">', `<div class="runActions">${evolutionButton(job)}`)).join("");
  const slotControls = onlineMachines.map(m => `<label class="workerSlotsInline" style="display:inline-flex;align-items:center;gap:4px;font-size:12px;color:var(--muted,#9aa4b2)"><span>${esc(m.name)}</span>${workerSlotsSelectHTML(m)}</label>`).join("");
  put("activeJobs", `<div class="runningBox"><div class="runningHead"><div class="runningTitle"><h2>현재 작업</h2><span class="runningSub">진행 중 <span class="runningCount"><b>${running.length}</b>개</span></span></div><div class="runningActions">${slotControls}${driverUpdateControls()}</div></div>
    ${running.length ? `<div class="runCards">${cards}</div>` : '<div class="runningEmpty" role="status"><b>진행 중인 작업이 없습니다</b><span>“새 작업” 탭에서 트랙과 카트를 선택해 훈련을 시작하면 여기에 표시됩니다.</span></div>'}</div>`, changed);
  if (preservedHeatmaps.size) {
    document.querySelectorAll("#activeJobs [data-job-heatmap-body]").forEach(slot => {
      const jobName = slot.dataset.jobHeatmapBody;
      const liveBody = preservedHeatmaps.get(jobName);
      if (!liveBody) return;
      slot.replaceWith(liveBody);
      const grid = liveBody.querySelector(".runHeatmapGrid");
      const saved = S.taskHeatmapScroll?.get(jobName);
      if (grid && saved) {
        liveBody.dataset.hmRestoringScroll = "1";
        grid.scrollTop = saved.top;
        grid.scrollLeft = saved.left;
        requestAnimationFrame(() => {
          if (grid.isConnected) {
            grid.scrollTop = saved.top;
            grid.scrollLeft = saved.left;
          }
          requestAnimationFrame(() => {
            delete liveBody.dataset.hmRestoringScroll;
          });
        });
      }
    });
    if (Math.abs(window.scrollY - prevWinScrollY) > 1 || Math.abs(window.scrollX - prevWinScrollX) > 1) {
      window.scrollTo(prevWinScrollX, prevWinScrollY);
    }
    requestAnimationFrame(() => {
      if (Math.abs(window.scrollY - prevWinScrollY) > 1 || Math.abs(window.scrollX - prevWinScrollX) > 1) {
        window.scrollTo(prevWinScrollX, prevWinScrollY);
      }
      requestAnimationFrame(() => {
        activeEl.style.minHeight = "";
      });
    });
  } else if (activeEl.style.minHeight) {
    activeEl.style.minHeight = "";
  }
  scheduleTaskCurves("activeJobs", running);
  tickCountdowns();
  syncActiveJobHeatmapRanges(running);
  if (!activeEl.hidden) hydrateOpenActiveHeatmaps();
}

const historyHours = value => {
  const hours = Number(value) || 0;
  return `${Number.isInteger(hours) ? hours : hours.toFixed(2)} h`;
};

function historySelectionSet() {
  if (!(S.selectedHistoryJobs instanceof Set)) S.selectedHistoryJobs = new Set();
  return S.selectedHistoryJobs;
}
function visibleHistoryJobNames() {
  return (S.o?.jobs || []).filter(row => !row.active)
    .sort((a, b) => jobStart(b) - jobStart(a) || String(a.name).localeCompare(String(b.name)))
    .map(row => row.name);
}
function toggleHistoryJobSelection(jobName, checked, shiftKey = false) {
  const set = historySelectionSet();
  const names = visibleHistoryJobNames();
  if (shiftKey && S.lastSelectedHistoryJob && names.includes(S.lastSelectedHistoryJob) && names.includes(jobName)) {
    const a = names.indexOf(S.lastSelectedHistoryJob), b = names.indexOf(jobName);
    const [from, to] = a <= b ? [a, b] : [b, a];
    for (let idx = from; idx <= to; idx++) {
      if (checked) set.add(names[idx]);
      else set.delete(names[idx]);
    }
  } else {
    if (checked) set.add(jobName);
    else set.delete(jobName);
  }
  S.lastSelectedHistoryJob = jobName;
  renderGlobalTasks(true);
}
function toggleAllHistorySelection(checked) {
  const set = historySelectionSet();
  const names = visibleHistoryJobNames();
  if (checked) for (const name of names) set.add(name);
  else set.clear();
  S.lastSelectedHistoryJob = null;
  renderGlobalTasks(true);
}
function clearHistorySelection() {
  historySelectionSet().clear();
  S.lastSelectedHistoryJob = null;
  renderGlobalTasks(true);
}

function historyRowHTML(job) {
  const mapName = job.mapName || job.map;
  const kart = job.kartName || jobKartName(job);
  const race = jobRaceSettings(job);
  const last = job.lastRace, lastSeconds = last?.[1] === "finished" ? Number(last[2]) : null;
  const seed = job.seed == null ? "기본 1" : String(job.seed);
  const statusTone = jobStatusTone(job.status);
  const menu = `<details class="jobMore historyMore" data-job-more="${esc(job.name)}"><summary aria-label="${esc(job.name)} 작업 메뉴">...</summary><div class="jobMenu historyMenu">
    <div class="historyMenuName" title="${esc(job.name)}">${esc(job.name)}</div>
    ${!job.active && (job.model || job.last) ? `<button class="small" data-act="continue-open" data-job="${esc(job.name)}" title="이번 작업의 최고 기록 또는 마지막 상태를 시작점으로 설정을 이어가거나 AI 코치 제안을 반영해 다음 라운드를 훈련합니다">다음 라운드 훈련…</button>` : ""}
    <button class="small" data-act="analysis-job" data-job="${esc(job.name)}">기록 분석</button>
    <button class="small" data-act="lineage" data-job="${esc(job.name)}">계보 보기</button>
    ${job.hasLoraBest ? `<button class="small" data-act="export-model" data-job="${esc(job.name)}" data-which="best_lora">경량 LoRA 내보내기 PT</button>` : ""}
    ${job.hasLoraLast ? `<button class="small" data-act="export-model" data-job="${esc(job.name)}" data-which="last_lora">마지막 LoRA PT 내보내기</button>` : ""}
    ${job.model ? `<button class="small" data-act="export-model" data-job="${esc(job.name)}" data-which="best">${job.trainMode === "lora" ? "병합 최고 PT 내보내기" : "최고 PT 내보내기"}</button>` : ""}
    ${job.last ? `<button class="small" data-act="export-model" data-job="${esc(job.name)}" data-which="last">마지막 PT 내보내기</button>` : ""}
    ${job.model ? `<button class="small" data-act="export-keys" data-job="${esc(job.name)}" title="최고 모델로 로컬에서 1회 주행(수 초 소요)해 틱별 키 입력 및 차량 상태 JSON 다운로드">키 입력 내보내기</button>` : ""}${job.model || job.last ? `<button class="small" data-act="critic-trace-eval" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="이 모델(.pt)을 1회 평가해 *-critic-trace.json을 생성하고 3D 히트맵 분석 탭에서 바로 엽니다">히트맵 평가</button>` : ""}
    ${(job.model || job.last) && VIZBIN_ARCHS.has(job.arch) ? `<button class="small" data-act="export-vizbin" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="실시간 신경망 시각화용 .vizbin(f16) 번들 다운로드">신경망(.vizbin)</button>` : ""}
    ${job.model || job.last ? `<button class="small" data-act="export-critic-obs" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="틱별 obs 벡터가 포함된 크리틱 트레이스 JSON 다운로드 (기존 트레이스에 obs가 없으면 1회 평가 후 다운로드)">obs 크리틱 JSON</button>` : ""}
    ${job.model || job.last ? `<button class="small" data-act="export-ai-bundle" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="동기화된 키 입력(keys.json), obs 크리틱(critic-obs.json), 신경망(model.vizbin), manifest.json을 한 번에 .zip으로 다운로드">AI 패키지(.zip)</button>` : ""}
    ${job.evolution ? `<button class="small" data-act="evolution-merge" data-job="${esc(job.name)}">진화전 관전 ${Number(job.evolution)}</button>` : ""}
    ${!job.active ? `<button class="small danger" data-act="job-trash-open" data-job="${esc(job.name)}" title="이 모델과 작업 기록을 별도 휴지통 폴더(webclone/farm/trash)로 이동합니다">휴지통으로 이동…</button>` : ""}
  </div></details>`;
  const checked = historySelectionSet().has(job.name);
  return `<div class="historyRow${checked ? " selected" : ""}" role="row" data-created="${jobStart(job)}" title="${esc(job.name)}">
    <div class="historyCheckCell" role="cell"><input type="checkbox" class="historySelect" data-history-select="${esc(job.name)}" ${checked ? "checked" : ""} aria-label="${esc(job.name)} 선택"></div>
    <div class="historyThumbCell" role="cell"><span class="historyThumb"><b aria-hidden="true">맵</b><img src="/img/${encodeURIComponent(job.map)}" alt="" loading="lazy" draggable="false" onerror="this.style.display='none'"></span></div>
    <div class="historyNameCell" role="cell"><span class="historyName" title="${esc(mapName)}">${esc(mapName)}</span><span class="historySub" title="작업명: ${esc(job.name)}">${esc(job.name)}</span></div>
    <div class="historyThumbCell" role="cell"><span class="historyThumb kart"><b aria-hidden="true">차</b><img src="/kart-img/${encodeURIComponent(job.kart)}.webp" alt="" loading="lazy" draggable="false" onerror="this.style.display='none'"></span></div>
    <div class="historyNameCell" role="cell"><span class="historyName" title="${esc(kart)}">${esc(kart)}</span><span class="historySub" title="빈도 · 모드 · 속도${job.build ? ` · 튜닝: ${esc(job.buildLabel || job.build)}` : ""}${job.pet ? ` · 플라잉 펫: ${esc(job.petLabel || `#${job.pet}`)}` : ""}">${esc(race.frequency)} · ${esc(race.mode)} · ${esc(race.speed)}${job.build ? ` · 튜닝 ${esc(buildShort(job.build))}` : ""}${job.pet ? ` · 플라잉 펫 ${esc(job.petLabel || `#${job.pet}`)}` : ""}${job.trainMode === "base" ? ` · 베이스(${esc(job.arch || "pro_137")})` : job.trainMode === "lora" ? ` · LoRA(${esc(job.baseModel || "베이스")})` : ""}</span></div>
    <div class="historyStatus" role="cell"><span class="state ${statusTone}"${job.error ? ` title="${esc(job.error)}"` : ""}>${esc(job.statusText || "완료")}</span></div>
    <div class="num historyTime" role="cell">${raceTime(job.best)}</div>
    <div class="num historyTime" role="cell">${last == null ? "—" : lastSeconds == null ? '<span class="dim">미완주</span>' : raceTime(lastSeconds)}</div>
    <div class="num" role="cell">${historyHours(job.hours)}</div>
    <div class="num" role="cell">${esc(seed)}</div>
    <div class="num historyCreated" role="cell">${startedLabel(job)}</div>
    <div class="historyActionCell" role="cell">${menu}</div>
  </div>`;
}

function renderGlobalTasks(force = false) {
  if (!force && document.activeElement?.matches?.(".extendHours")) return;
  const rows = [...(S.o?.jobs || [])];
  const filtered = S.jobFilter === "running" ? rows.filter(row => row.active) : S.jobFilter === "history" ? rows.filter(row => !row.active) : rows;
  const history = S.jobFilter === "history";
  if (history) filtered.sort((a, b) => jobStart(b) - jobStart(a) || String(a.name).localeCompare(String(b.name)));
  const openMenu = $("#globalTasksBody details.jobMore[open]")?.dataset.jobMore;
  const trash = S.o?.trash || { count: 0, bytes: 0, path: "webclone/farm/trash" };
  const trashManageLabel = trash.count
    ? `휴지통 복구 (${trash.count}개 · ${formatTrashBytes(trash.bytes)})`
    : "휴지통 (비어 있음)";
  const trashEmptyLabel = trash.count
    ? `휴지통 비우기 (${trash.count}개)`
    : "휴지통 비우기";
  const selectedSet = historySelectionSet();
  if (history) {
    const validNames = new Set(filtered.map(row => row.name));
    for (const name of [...selectedSet]) if (!validNames.has(name)) selectedSet.delete(name);
  }
  const selectedCount = history ? selectedSet.size : 0;
  const allSelected = history && filtered.length > 0 && selectedCount === filtered.length;
  const batchTrashControls = history
    ? `${selectedCount ? `<button type="button" class="small" data-act="history-clear-selection">선택 해제</button>` : ""}<button type="button" class="small danger" data-act="job-trash-batch-open" ${selectedCount ? "" : "disabled"} title="선택한 모델들을 한 번에 휴지통으로 이동합니다">${selectedCount ? `선택 ${selectedCount}개 휴지통으로 이동…` : "선택 휴지통으로 이동"}</button>`
    : "";
  const trashActions = `<div class="jobsToolbarActions">${batchTrashControls}<button type="button" class="small" data-act="trash-manager-open" title="휴지통(${esc(trash.path || "webclone/farm/trash")})에 보관된 모델을 확인하고 복구하거나 개별 삭제합니다">${esc(trashManageLabel)}</button><button type="button" class="small danger" data-act="trash-empty-open" ${trash.count ? "" : "disabled"} title="휴지통 폴더(${esc(trash.path || "webclone/farm/trash")}) 안의 삭제된 모델을 영구 삭제합니다">${esc(trashEmptyLabel)}</button></div>`;
  const toolbar = history
    ? `<div class="jobsToolbar"><div class="viewFilters"><b>작업 기록</b><span>작업 ${filtered.length}건${selectedCount ? ` · <b>${selectedCount}건 선택됨</b>` : ""} · 생성 시각 최신순 (Shift+클릭 범위 선택)</span></div>${trashActions}</div>`
    : `<div class="jobsToolbar"><div class="viewFilters">${filterButtons()}<span>작업 ${filtered.length}건</span></div>${trashActions}</div>`;
  const body = history
    ? filtered.length
      ? `<div class="historyTableWrap"><div class="historyTable" role="table" aria-label="작업 기록"><div class="historyHeader" role="row"><div class="historyCheckCell" role="columnheader"><input type="checkbox" class="historySelectAll" data-history-select-all ${allSelected ? "checked" : ""} aria-label="모든 작업 기록 선택" title="전체 선택 / 해제"></div><div role="columnheader"></div><div role="columnheader">트랙</div><div role="columnheader"></div><div role="columnheader">카트</div><div role="columnheader">상태</div><div class="num" role="columnheader">최고 완주</div><div class="num" role="columnheader">최근 완주</div><div class="num" role="columnheader">실행</div><div class="num" role="columnheader">시드</div><div class="num" role="columnheader">생성 시각</div><div role="columnheader" aria-label="작업"></div></div>${filtered.map(historyRowHTML).join("")}</div></div>`
      : `<div class="jobsEmpty">아직 작업 기록이 없습니다.</div>`
    : filtered.length
      ? `<div class="runCards">${filtered.map(job => jobCardHTML(job, false)
          .replace('<div class="runActions">', `<div class="runActions">${evolutionButton(job)}`)).join("")}</div>`
      : `<div class="jobsEmpty">현재 필터에 해당하는 작업이 없습니다.</div>`;
  put("globalTasksBody", `${toolbar}${body}`, force);
  if (openMenu) for (const menu of document.querySelectorAll("#globalTasksBody details.jobMore")) {
    if (menu.dataset.jobMore === openMenu) { menu.open = true; positionJobMenu(menu); }
  }
  if (!history) scheduleTaskCurves("globalTasksBody", filtered);
}

function renderComputerPage() {
  if (!S.o) return;
  const rows = panelMachines(S.o);
  put("computerList", rows.length ? `<div class="machines">${rows.map(m => `<div class="machine ${m.online ? "" : "off"}"><div class="machineHead"><b>${esc(m.name)}</b><span class="state ${m.online && m.approved ? "run" : ""}">${m.approved ? (m.online ? "온라인" : "오프라인") : "연결 대기"}</span></div><span>위치: <strong>${esc(workerAddress(m) || "로컬")}</strong> · ${m.cpus ?? "?"} 스레드</span><span>슬롯 ${m.running || 0}/${m.slots || 0} 사용 중 · 대기 ${m.queued || 0}건</span></div>`).join("")}</div>` : `<p class="dim">로컬 worker가 오프라인입니다.</p>`);
}

function partialProgressText(job) {
  const progress = job.progress;
  if (!progress?.last) return "아직 첫 타임어택 평가 전입니다.";
  const meters = value => Number.isFinite(Number(value)) ? `${Math.round(Number(value))}m` : "거리 미기록";
  const last = progress.last, farthest = progress.farthest;
  const stalled = Number(last.round) - Number(farthest.round);
  const stuck = Number.isFinite(stalled) && stalled > 0
    ? ` (${farthest.round}라운드 이후 ${stalled}라운드 동안 최장 거리 갱신 없음)` : "";
  return `최근 평가: ${last.outcome === "finished" ? `완주 ${raceTime(Number(last.seconds))}` : `미완주 (${meters(last.progress)})`} · 최장 주행: ${meters(farthest.progress)} (${farthest.round}라운드)${stuck}`;
}

function partialReplayHTML(job, state, generating) {
  const last = job.lastReplay, farthest = job.farthestReplay;
  const notes = [];
  if (job.farthestFallback) {
    notes.push("이전 작업이라 별도의 최장 스냅샷이 없지만, 마지막 주행이 최장 거리이므로 두 버튼 모두 같은 리플레이를 엽니다.");
  } else if (!job.canFarthestReplay) {
    notes.push("아직 최장 스냅샷이 저장되지 않았습니다. 평가를 1회 이상 진행하면 최장 거리가 기록됩니다.");
  }
  if (job.canLastReplay && job.lastReplaySnapshot === false) {
    notes.push("평가 스냅샷이 없어 마지막 리플레이는 현재 last.pt로 재생되며 ‘최근’ 기록과 약간 다를 수 있습니다.");
  }
  const note = notes.join(" ");
  const text = state.status || `${partialProgressText(job)}${note}`;
  return `<section class="analysisReplay">
    <div><h3>미완주 리플레이</h3><p class="${state.statusTone === "bad" ? "warnText" : "dim"}" role="status">${esc(text)}</p></div>
    <div class="analysisReplayActions">
      <button type="button" class="${last ? "primary" : ""}" data-act="analysis-partial-replay" data-source="last" ${last?.stale ? 'data-force="1"' : ""} ${generating || !job.canLastReplay ? "disabled" : ""}>${generating ? "생성 중…" : last?.stale ? "최근 주행 리플레이 다시 생성" : last ? "마지막 주행 리플레이 관전" : "마지막 주행 리플레이 생성"}</button>
      <button type="button" class="${farthest ? "primary" : ""}" data-act="analysis-partial-replay" data-source="farthest" ${generating || !job.canFarthestReplay ? "disabled" : ""}>${generating ? "생성 중…" : farthest ? "최장 거리 리플레이 관전" : "최장 거리 리플레이 생성"}</button>
      ${farthest?.stale ? `<button type="button" data-act="analysis-partial-replay" data-source="farthest" data-force="1" ${generating ? "disabled" : ""}>최장 거리 다시 생성</button>` : ""}
    </div>
  </section>`;
}

function renderAnalysisDialog() {
  const state = S.analysis;
  if (!state) return;
  const meta = $("#analysisMeta");
  if (state.error) {
    meta.textContent = "기록 불러오기 실패";
    put("analysisBody", `<div class="analysisEmpty"><b>${esc(state.job)}의 기록을 불러오지 못했습니다</b><span>${esc(state.error)}</span><button type="button" class="small" data-act="analysis-retry" data-job="${esc(state.job)}">다시 시도</button></div>`);
    return;
  }
  const job = state.data;
  if (!job) {
    meta.textContent = `${state.job} 기록 불러오는 중…`;
    put("analysisBody", '<p class="taskLoading" role="status">최고 기록과 최근 기록을 불러오는 중…</p>');
    return;
  }
  const recentTimes = (job.recentTimes || []).map(Number).filter(Number.isFinite);
  const recent = job.recent || {};
  const median = Number.isFinite(recent.median) ? recent.median : null;
  const last = job.lastRace, lastFinished = last?.[1] === "finished";
  const best = job.bestRace?.[1] === "finished" ? Number(job.bestRace[2]) : null;
  const curveRaces = (job.races?.length ? job.races : job.recentRaces || [])
    .map(race => [Number(race[0]), race[1], Number(race[2])])
    .filter(race => Number.isFinite(race[0]));
  const curveFinished = curveRaces.filter(race => race[1] === "finished" && Number.isFinite(race[2]));
  const curveBest = curveFinished.length ? Math.min(...curveFinished.map(race => race[2])) : best;
  const curveMedian = medianValue(recentTimes);
  const curveAverage = averageValue(recentTimes);
  const curveUnfinished = curveRaces.length - curveFinished.length;
  const curveHours = Math.max(Number(job.hours) || 0, ...curveRaces.map(race => race[0]), 0);
  const curveWindow = Number(S.o?.recentWindow) || 10;
  const curveColor = S.colors[job.name] || "#7db1ff";
  const previous = recentTimes.length > 1 ? recentTimes[recentTimes.length - 2] : null;
  const lastSeconds = lastFinished ? Number(last[2]) : null;
  const lastDelta = lastSeconds != null && previous != null ? deltaChip(lastSeconds - previous, previous, "직전 완주 대비 최근 평가 차이") : "";
  const generating = Boolean(state.generating);
  const replay = job.replay;
  const stale = Boolean(replay?.stale);
  const keyless = replayLacksKeys(replay);
  const replayNote = state.status || (replay
    ? stale
      ? `${raceTime(Number(replay.seconds))} 리플레이가 준비되어 바로 볼 수 있습니다. 최고 기록이 ${raceTime(best)}로 갱신되었으니 필요 시 다시 생성하세요.`
      : keyless ? "구버전 리플레이라 키 입력 기록이 없습니다. 클릭해 같은 모델로 다시 생성(약 10여 초)하면 플레이어에서 키 입력을 볼 수 있습니다."
      : "이미 생성된 리플레이 캐시를 바로 재생합니다."
    : job.canReplay ? "현재 최고 모델로 단독 타임어택 리플레이를 1회 생성해 바로 엽니다 (상대·충돌·드래프트 없음)."
      : "아직 사용 가능한 최고 모델이나 완주 기록이 없습니다.");
  const raceRows = (job.recentRaces || []).slice(-Number(S.o?.recentWindow || 10)).map((race, index, all) => {
    const [at, outcome, seconds] = race, finished = outcome === "finished";
    const prior = index > 0 ? all[index - 1] : null;
    const diff = finished && prior?.[1] === "finished" ? deltaChip(Number(seconds) - Number(prior[2]), Number(prior[2]), "직전 회차 대비") : "";
    return `<li><span class="analysisRaceIndex">${index + 1}</span><b class="${finished ? "" : "miss"}">${finished ? raceTime(Number(seconds)) : "미완주"}</b><span>${Number.isFinite(Number(at)) ? `${Number(at).toFixed(2)}h` : "시간 미기록"}</span>${diff || '<span class="dim">—</span>'}</li>`;
  }).reverse().join("");
  const reverse = /_rvs$/i.test(job.map);
  const displayMapName = String(job.mapName || job.map).replace(/虚拟墙/g, "가상 벽");
  meta.textContent = `${displayMapName} · ${job.kartName || `카트 ${job.kart}`} · ${job.active ? "훈련 중" : job.statusText || "완료"}`;
  put("analysisBody", `
    <section class="analysisIdentity">
      <span class="runPick runMapPick" title="트랙: ${esc(displayMapName)}"><span class="runPickImage"><b class="runArtGlyph" aria-hidden="true">맵</b><img src="/img/${encodeURIComponent(job.map)}" alt="" draggable="false">${reverse ? '<i class="reverseMark" aria-label="리버스 트랙"></i>' : ""}</span><span class="runPickName">${esc(displayMapName)}</span></span>
      <div><h3>${esc(job.name)}</h3><p>${esc(displayMapName)} · ${esc(job.kartName || `카트 ${job.kart}`)} · ${esc(job.statusText || (job.active ? "훈련 중" : "완료"))}</p><p class="dim">훈련 ${Number(job.hours || 0).toFixed(2)}시간${Number(job.planned) ? ` / 목표 ${Number(job.planned).toFixed(2)}시간` : ""} · 시드 ${job.seed == null ? "기본 1" : esc(job.seed)}</p>${job.error ? `<p class="dim" title="훈련 프로그램 마지막 출력">종료 사유: ${esc(job.error)}</p>` : ""}</div>
    </section>
    <section class="analysisBlock"><div class="analysisBlockHead"><h3>최고 기록 및 최근 기록</h3><span class="dim">리플레이는 현재 최고 모델로 단독 주행합니다</span></div>
      <div class="runRaceGrid analysisRaceGrid">
        ${raceResultCard("best", best, job.resources?.best, job.collisions?.best, job.bestRace?.[1] || null, "", null, job.links?.best)}
        ${raceResultCard("last", lastSeconds, job.resources?.last, job.collisions?.last, last?.[1] || null, lastDelta, last?.[0], job.links?.last)}
      </div>
    </section>
    <section class="analysisBlock"><div class="analysisBlockHead"><h3>기록 곡선</h3><span class="dim">전체 훈련 과정 · 낮을수록 우수</span></div>
      ${curveFinished.length ? `<div class="curveCard analysisCurveCard">
        <div class="curveHead"><div class="curveName"><i class="swatch" style="background:${curveColor}"></i><span title="${esc(job.name)}"><b>${esc(job.kartName || `카트 ${job.kart}`)}</b><small class="dim"> · #${job.kart}</small><br>${esc(job.name)}</span></div><div class="curveResult"><b class="curveScore" style="color:${curveColor}">${raceTime(curveBest)}</b><small class="curveGap record">${curveFinished.length}회 완주</small></div></div>
        <div class="curveMeta">훈련 ${Math.max(0, Math.round(curveHours * 60))}분 · ${curveFinished.length}회 완주${curveUnfinished ? ` · ${curveUnfinished}회 미완주` : ""}</div>
        ${curveLegendHTML(`최근 ${Math.min(curveWindow, Math.max(1, recentTimes.length))}회`, curveColor)}
        <canvas id="analysisCurve" role="img" aria-label="${esc(job.name)} 전체 훈련 기록 곡선, 최고 ${raceTime(curveBest)}"></canvas>
      </div>` : '<div class="curveEmpty">아직 완주 기록이 없습니다. 아래 최근 기록에 미완주 내역이 표시됩니다.</div>'}
      <div class="runTrendFoot">${recentTimes.length ? `<span>최근 ${recentTimes.length}회 중앙값 <b>${raceTime(curveMedian)}</b></span><span>최근 ${recentTimes.length}회 평균 <b>${raceTime(curveAverage)}</b></span><span>최근 <b>${raceTime(recentTimes[recentTimes.length - 1])}</b></span>` : "<span>아직 완주 기록 없음</span>"}</div>
    </section>
    <section class="analysisBlock"><div class="analysisBlockHead"><h3>최근 기록</h3><span class="dim">최신순</span></div>
      ${raceRows ? `<ol class="analysisRaces">${raceRows}</ol>` : '<p class="dim">이 작업에는 아직 평가 주행 기록이 없습니다.</p>'}
    </section>
    ${best == null ? partialReplayHTML(job, state, generating) : `<section class="analysisReplay">
      <div><h3>최고 기록 리플레이</h3><p class="${state.statusTone === "bad" ? "warnText" : "dim"}" role="status">${esc(replayNote)}</p></div>
      <div class="analysisReplayActions">
        <button type="button" class="${replay ? "primary" : ""}" data-act="analysis-replay" data-job="${esc(job.name)}" ${generating || !job.canReplay && !replay ? "disabled" : ""}>${generating ? "경기 리플레이 생성 중…" : keyless ? "키입력 보완 후 리플레이 관전" : replay ? "생성된 리플레이 관전" : "최고 기록 리플레이 생성 및 관전"}</button>
        ${replay && stale ? `<button type="button" data-act="analysis-replay-refresh" data-job="${esc(job.name)}" ${generating ? "disabled" : ""}>최신 기록으로 다시 생성</button>` : ""}
        ${!job.active && (job.model || job.last) ? `<button type="button" data-act="analysis-next" data-job="${esc(job.name)}" title="이번 훈련 모델을 시작점으로 다음 라운드를 진행하며 AI 코치의 설정 제안을 받을 수 있습니다">다음 라운드 훈련…</button>` : ""}
      </div>
    </section>`}`);
  if (curveFinished.length) scheduleAnalysisCurve();
}

function scheduleAnalysisCurve() {
  const draw = () => {
    if (!S.analysis?.data || !$("#analysisDialog").open) return;
    const job = S.analysis.data, canvas = $("#analysisCurve");
    if (!canvas) return;
    const races = job.races?.length ? job.races : job.recentRaces || [];
    drawJobCurve(canvas, { ...job, races }, null, 1, true);
  };
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(draw);
  else setTimeout(draw, 0);
}

function scheduleTaskCurves(rootId, jobs) {
  const draw = () => {
    const root = document.getElementById(rootId);
    if (!root?.querySelectorAll) return;
    const byName = new Map(jobs.map(job => [job.name, job]));
    for (const canvas of root.querySelectorAll("canvas[data-task-curve]")) {
      const job = byName.get(canvas.dataset.taskCurve);
      if (!job) continue;
      drawJobCurve(canvas, job, null, 1, true, 130);
    }
  };
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(draw);
  else setTimeout(draw, 0);
}

// "진화전 관전": merge any user-selected N newest record-breaking races of a training chain (1 <= N <= total, up to 256).
// 9+ karts cycle through the spectator paint palette in race-viewer/native-kart.js.
const EVOLUTION_DEFAULT = 8;
const EVOLUTION_MAX = 256;
const evolutionTime = seconds => Number.isFinite(seconds) ? sec(seconds) + "초" : "기록 미상";
function evolutionCountState(view) {
  const total = view.total ?? view.fallbackTotal ?? 0;
  const maxAllowed = Math.min(Number(view.maxLimit) || EVOLUTION_MAX, total);
  const raw = String(view.countInput ?? "").trim();
  const parsed = raw === "" ? NaN : Number(raw);
  const valid = total >= 1 && Number.isInteger(parsed) && parsed >= 1 && parsed <= maxAllowed;
  return { total, maxAllowed, raw, parsed, valid };
}
function renderEvolutionDialog() {
  const view = S.evolution;
  if (!view) return;
  const recent = view.recent || [];
  const { total, maxAllowed, parsed, valid } = evolutionCountState(view);
  put("evolutionMeta", esc(view.error ? view.error
    : view.loading ? `${view.job} · 리플레이 불러오는 중…`
    : `${view.job} · 이 훈련 체인에 총 ${total}개의 기록 경신 리플레이가 있습니다`));
  const countRow = $("#evolutionCountRow");
  const countInput = $("#evolutionCount");
  const countHint = $("#evolutionCountHint");
  if (countInput) {
    countInput.min = "1";
    countInput.max = String(Math.max(1, maxAllowed));
    countInput.disabled = total < 1 || Boolean(view.busy);
    if (document.activeElement !== countInput) countInput.value = String(view.countInput ?? "");
  }
  const showInvalid = total >= 1 && !valid;
  if (countRow) countRow.classList.toggle("invalid", showInvalid);
  if (countHint) {
    countHint.textContent = total < 1 ? "리플레이 없음"
      : showInvalid ? (Number.isInteger(parsed) && parsed > maxAllowed
        ? `최대 ${maxAllowed}개 이하로 입력하세요`
        : `1~${maxAllowed} 사이의 정수를 입력하세요`)
      : `/ 최대 ${maxAllowed}개`;
  }
  const newest = recent[0];
  const oldest = valid ? recent[parsed - 1] : null;
  const one = `<button type="button" class="nextChoice" data-act="evolution-watch" data-count="1" ${total < 1 || view.busy ? "disabled" : ""}>
    <b>최근 1회</b><small>${newest ? `가장 최근 1회만 보기: ${esc(evolutionTime(newest.seconds))}` : "가장 최근 1회만 보기"}</small></button>`;
  const severalTitle = !valid ? "N회 동시 비교"
    : parsed === 1 ? "최근 1회 보기" : `최근 ${parsed}회 동시 비교`;
  const severalDesc = total < 1 ? "아직 저장된 리플레이가 없습니다"
    : !valid ? (Number.isInteger(parsed) && parsed > maxAllowed
      ? `설정한 수(${parsed}개)가 최대 리플레이 개수(${maxAllowed}개)를 초과합니다`
      : `1~${maxAllowed} 사이의 숫자를 입력하세요`)
    : parsed === 1 ? (newest ? `가장 최근 1회만 보기: ${esc(evolutionTime(newest.seconds))}` : "가장 최근 1회만 보기")
    : newest && oldest ? `동시 출발: ${esc(evolutionTime(oldest.seconds))} → ${esc(evolutionTime(newest.seconds))}`
    : `최근 ${parsed}개 기록을 동시에 출발시켜 발전 과정을 비교합니다`;
  const several = `<button type="button" class="nextChoice" data-act="evolution-watch" data-count="${valid ? parsed : ""}" ${!valid || view.busy ? "disabled" : ""}>
    <b>${severalTitle}</b><small>${severalDesc}</small></button>`;
  put("evolutionChoices", one + several);
  $("#evolutionNote").textContent = view.busy ? "경기 합성 중입니다. 잠시만 기다리세요…"
    : valid && parsed > EVOLUTION_DEFAULT
      ? `최고 기록을 경신할 때마다 리플레이가 저장됩니다. ${parsed}대 동시 합성 시 9번째 차량부터는 페인트 색상이 팔레트 색상을 순회하여 적용됩니다.`
      : `최고 기록을 경신할 때마다 리플레이가 저장됩니다. 원하는 수(N ≤ 최대 리플레이 개수)만큼 동시 합성할 수 있으며, 9대 이상은 페인트 팔레트 색상을 순회하여 적용합니다.`;
}
async function openEvolution(jobName) {
  if (!jobName) return;
  const row = (S.d?.jobs || []).find(job => job.name === jobName);
  const fallbackTotal = Number(row?.evolution) || 0;
  const initialCount = Math.max(1, Math.min(EVOLUTION_DEFAULT, fallbackTotal || EVOLUTION_DEFAULT));
  S.evolution = {
    job: jobName, loading: true, fallbackTotal,
    maxLimit: EVOLUTION_MAX, countInput: String(initialCount), userEdited: false,
  };
  renderEvolutionDialog();
  const dialog = $("#evolutionDialog");
  if (!dialog.open) dialog.showModal();
  try {
    const response = await fetch("/api/evolution?" + new URLSearchParams({ job: jobName }));
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `불러오기 실패 (${response.status})`);
    if (S.evolution?.job === jobName) {
      const total = Number(result.total) || 0;
      const maxLimit = Number(result.maxLimit || result.limit) || EVOLUTION_MAX;
      const defaultN = Number(result.defaultCount) || EVOLUTION_DEFAULT;
      const nextCount = S.evolution.userEdited ? S.evolution.countInput : String(Math.max(1, Math.min(defaultN, total || 1)));
      S.evolution = {
        job: jobName, total, maxLimit, recent: result.recent || [],
        countInput: nextCount, userEdited: S.evolution.userEdited,
      };
    }
  } catch (error) {
    // The count on the button is enough to offer both choices; only the times are missing.
    if (S.evolution?.job === jobName) {
      const total = S.evolution.fallbackTotal;
      const nextCount = S.evolution.userEdited ? S.evolution.countInput : String(Math.max(1, Math.min(EVOLUTION_DEFAULT, total || 1)));
      S.evolution = {
        job: jobName, total, maxLimit: EVOLUTION_MAX, recent: [],
        countInput: nextCount, userEdited: S.evolution.userEdited,
      };
    }
  }
  renderEvolutionDialog();
}
function closeEvolution() {
  S.evolution = null;
  if ($("#evolutionDialog").open) $("#evolutionDialog").close();
}
async function mergeEvolution(jobName, count = EVOLUTION_DEFAULT) {
  if (!jobName) return;
  const parsed = Number(count);
  const maxAllowed = S.evolution?.job === jobName
    ? Math.min(Number(S.evolution.maxLimit) || EVOLUTION_MAX, S.evolution.total ?? S.evolution.fallbackTotal ?? EVOLUTION_MAX)
    : EVOLUTION_MAX;
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > maxAllowed) {
    note(false, `합성 수(N)는 1~${Math.max(1, maxAllowed)} 사이의 정수로 입력해 주세요.`);
    return;
  }
  count = parsed;
  if (S.evolution) { S.evolution.busy = true; renderEvolutionDialog(); }
  note(true, count === 1 ? `${jobName} 최근 1회 리플레이 준비 중…` : `${jobName} 최근 ${count}회 동시 출발 경기 합성 중…`);
  try {
    const response = await fetch("/api/evolution-merge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job: jobName, count }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `합성 실패 (${response.status})`);
    closeEvolution();
    await loadReplays(true);
    const item = S.replays.find(row => row.id === result.replay?.id && !row.error);
    if (item) openReplay(item.id);
    const shown = Number(result.summary?.output?.players || result.replay?.participants) || count;
    note(true, shown === 1 ? `${jobName} 최근 1회 리플레이를 열었습니다.` : `${jobName} 최근 ${shown}회 합성 완료: ${shown}대 동시 출발.`);
  } catch (error) {
    if (S.evolution) { S.evolution.busy = false; renderEvolutionDialog(); }
    note(false, "훈련 기록 합성 실패: " + (error.message || String(error)));
  }
}

async function openAnalysis(jobName) {
  const dialog = $("#analysisDialog");
  const request = ++S.analysisRequest;
  S.analysisJob = jobName;
  S.analysis = { job: jobName, data: null, error: "" };
  renderAnalysisDialog();
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  try {
    const data = await get(`/api/job?name=${encodeURIComponent(jobName)}`);
    if (request !== S.analysisRequest || !dialog.open) return;
    S.analysis = { job: jobName, data, error: "" };
    renderAnalysisDialog();
  } catch (error) {
    if (request !== S.analysisRequest || !dialog.open) return;
    S.analysis = { job: jobName, data: null, error: error.message || String(error) };
    renderAnalysisDialog();
  }
}

function closeAnalysis() {
  const dialog = $("#analysisDialog");
  if (!dialog?.open) return;
  S.analysisRequest++;
  S.analysis = null;
  S.analysisJob = null;
  dialog.close();
}

async function showAnalysisReplay(replay) {
  if (!replay?.id) {
    note(false, "리플레이는 생성되었으나 재생 가능한 파일을 받지 못했습니다. 잠시 후 기록 분석을 다시 열어보세요.");
    return;
  }
  closeAnalysis();
  await loadReplays(true);
  const found = S.replays.find(row => row.id === replay.id);
  if (found && !found.error) openReplay(found.id);
  else if (found?.error) note(false, `경기 리플레이가 생성되었으나 불러오지 못했습니다: ${found.error}`);
  else note(false, "경기 리플레이가 생성되었으나 목록에 아직 반영되지 않았습니다. '전체 리플레이'를 새로고침한 뒤 다시 시도하세요.");
}

async function watchAnalysisReplay(state, taskId) {
  const started = Date.now();
  let failures = 0;
  while (S.analysis === state && state.taskId === taskId) {
    if (Date.now() - started > 15 * 60 * 1000) throw new Error("리플레이 생성이 15분을 초과했습니다. 잠시 후 다시 시도하세요.");
    await new Promise(resolve => setTimeout(resolve, 1200));
    if (S.analysis !== state || state.taskId !== taskId) return;
    let task;
    try {
      task = await get(`/api/task?id=${encodeURIComponent(taskId)}`);
      failures = 0;
    } catch (error) {
      if (++failures < 5) continue;
      throw new Error("리플레이 생성 진행 상황을 불러올 수 없습니다. 잠시 후 다시 시도하세요.");
    }
    if (task.state === "running") {
      state.status = task.text || task.title || "단독 타임어택 리플레이 생성 중…";
      renderAnalysisDialog();
      continue;
    }
    if (task.state === "done" && task.replay) {
      await showAnalysisReplay(task.replay);
      return;
    }
    throw new Error(task.text || "경기 리플레이 생성에 실패했습니다.");
  }
}

// A current replay made before keys were recorded: the panel rebuilds it once instead of reopening it.
function replayLacksKeys(replay) {
  return Boolean(replay) && !replay.stale && replay.keys === false;
}

async function startAnalysisReplay(force = false) {
  const state = S.analysis;
  if (!state?.data || state.generating) return;
  if (state.data.replay && !force && !replayLacksKeys(state.data.replay)) {
    await showAnalysisReplay(state.data.replay);
    return;
  }
  state.generating = true;
  state.status = "리플레이 생성 작업 요청 중…";
  state.statusTone = "";
  renderAnalysisDialog();
  try {
    const result = await postJsonResult("/api/do", { action: "job-replay", job: state.job, force });
    if (S.analysis !== state) return;
    if (!result.ok) throw new Error(result.text || result.error || "리플레이 생성을 시작하지 못했습니다.");
    if (result.replay) {
      await showAnalysisReplay(result.replay);
      return;
    }
    if (!result.task) throw new Error("리플레이 생성 작업 번호가 반환되지 않았습니다.");
    state.taskId = result.task;
    state.status = result.text || "단독 타임어택 리플레이 생성을 시작했습니다…";
    renderAnalysisDialog();
    await watchAnalysisReplay(state, result.task);
  } catch (error) {
    if (S.analysis !== state) return;
    state.generating = false;
    state.taskId = null;
    state.status = error.message || String(error);
    state.statusTone = "bad";
    renderAnalysisDialog();
  }
}

async function startPartialReplay(source, force = false) {
  const state = S.analysis;
  if (!state?.data || state.generating || !["last", "farthest"].includes(source)) return;
  const existing = source === "last" ? state.data.lastReplay : state.data.farthestReplay;
  if (existing && !force && !replayLacksKeys(existing)) {
    await showAnalysisReplay(existing);
    return;
  }
  state.generating = true;
  state.status = source === "last" ? "마지막 리플레이 생성 작업 요청 중…" : "최장 거리 리플레이 생성 작업 요청 중…";
  state.statusTone = "";
  renderAnalysisDialog();
  try {
    const result = await postJsonResult("/api/do", { action: "job-replay", job: state.job, source, force });
    if (S.analysis !== state) return;
    if (!result.ok) throw new Error(result.text || result.error || "리플레이 생성을 시작하지 못했습니다.");
    if (result.replay) {
      await showAnalysisReplay(result.replay);
      return;
    }
    if (!result.task) throw new Error("리플레이 생성 작업 번호가 반환되지 않았습니다.");
    state.taskId = result.task;
    state.status = result.text || "미완주 리플레이 생성을 시작했습니다…";
    renderAnalysisDialog();
    await watchAnalysisReplay(state, result.task);
  } catch (error) {
    if (S.analysis !== state) return;
    state.generating = false;
    state.taskId = null;
    state.status = error.message || String(error);
    state.statusTone = "bad";
    renderAnalysisDialog();
  }
}

function collisionLabel(count) {
  const known = Number.isInteger(count) && count >= 0;
  return `<small class="collisionCount${known && count === 0 ? " clean" : ""}" title="${known ? "연속 벽 충돌은 1회로 합산되며, 벽에서 떨어진 뒤 다시 닿으면 새 충돌로 집계됩니다 (기본 1틱 32ms)." : "이전 로그에 충돌 횟수가 기록되지 않았으며 무충돌을 의미하지는 않습니다."}">${known ? `충돌 ${count}회` : "충돌 미기록"}</small>`;
}

function linkBadge(count) {
  return Number.isInteger(count) && count > 0
    ? `<small class="collisionCount linkCount" title="연계 드리프트(B50 창 내 가속 유지 재진입) 횟수">연계 ${count}회</small>`
    : "";
}

function lineageValue(value, key) {
  if (value == null) return "미지정";
  if (typeof value === "boolean") return value ? "켜짐" : "꺼짐";
  if (["start_section", "local_section_start", "local_section_end"].includes(key) && value === -1) return key === "start_section" ? "랜덤 출발" : "미지정";
  if (["torch_threads", "inference_threads"].includes(key) && value === 0) return "자동 (0)";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function lineageHTML(data) {
  const end = data.end, endText = end.kind === "scratch" ? "시작점: 처음부터 시작." : end.kind === "cycle"
    ? `출처 기록에 순환이 감지되어 추적을 중단했습니다: ${end.model}` : `보존된 모델 파일까지 추적됨: ${end.model}. 연결된 작업 기록이 없어 이전 출처와 파라미터는 기록되지 않았습니다.`;
  return `<p class="lineageIntro">${esc(data.job)} · 연결된 작업 총 ${data.nodes.length}개. 아래에서 각 세대와 상위 작업의 파라미터를 비교할 수 있습니다. 상위 작업의 파라미터는 자동 상속되지 않으며 모델 가중치만 시작점으로 사용됩니다. 저장되지 않은 항목은 "기록 없음"으로 표시되며 현재 기본값으로 대체하지 않습니다. 동일 이름 작업이 여러 번 이어서 훈련된 경우 현재 남은 설정만 표시됩니다.</p>
    <ol class="lineageList">${data.nodes.map((node, index) => {
      const changes = node.parameters.filter(p => p.changed), compared = node.parameters.some(p => p.known && p.parentKnown);
      const newlyRecorded = node.parameters.filter(p => p.known && !p.parentKnown);
      const source = node.configSource === "config" ? "훈련 머신에 저장된 실행 설정" : "전달된 파라미터 (일부 기록)";
      const origin = node.parent ? `${node.parent.name}에서 계승 · ${node.parent.which === "last" ? "마지막 네트워크" : "최고 모델"}` : node.init ? `시작점 모델 파일: ${node.init}` : "처음부터 시작";
      const time = node.started || node.submitted;
      return `<li class="lineageNode${index === 0 ? " selected" : ""}"><div class="row between"><h3>${index === 0 ? "현재 작업" : `${index}세대 이전`} · ${esc(node.name)}</h3><span class="state">${esc(node.status || "상태 기록 없음")}</span></div>
        <p class="lineageMeta">${esc(node.machine || "머신 기록 없음")}${time ? ` · ${esc(new Date(time * 1000).toLocaleString("ko-KR", {hour12:false}))}` : ""}${node.best == null ? "" : ` · 이 작업 최고 ${raceTime(node.best)}`} · ${source}</p>
        <p class="lineageOrigin">${esc(origin)}</p>${node.warning ? `<p class="lineageMeta warnText">${esc(node.warning)}</p>` : ""}
        ${index + 1 < data.nodes.length ? `<div class="lineageChanges">상위 작업 대비${changes.length ? ` ${changes.length}개 항목 변경:<ul>${changes.map(p => `<li>${esc(p.label)}: ${esc(lineageValue(p.parentValue, p.key))} → ${esc(lineageValue(p.value, p.key))}</li>`).join("")}</ul>` : compared ? ": 양쪽에 모두 기록된 파라미터가 동일합니다." : ": 공통 파라미터 기록이 없어 비교할 수 없습니다."}<span class="dim"> 양쪽에 모두 저장된 항목만 비교합니다.</span>${newlyRecorded.length ? `<p class="lineageMeta">현재 세대에만 기록됨: ${newlyRecorded.map(p => `${esc(p.label)} ${esc(lineageValue(p.value, p.key))}`).join("; ")}. 변경 여부는 확인할 수 없습니다.</p>` : ""}</div>` : ""}
        <details${index === 0 ? " open" : ""}><summary>당시 파라미터 · ${source} (${node.parameters.filter(p => p.known).length}개 항목 기록)</summary><dl class="lineageParams">${node.parameters.map(p => `<div class="${p.changed ? "changed" : !p.known ? "unknown" : ""}"><dt>${esc(p.label)}</dt><dd>${p.known ? esc(lineageValue(p.value, p.key)) : "기록 없음"}</dd></div>`).join("")}</dl>
          <details><summary>전체 원본 기록 보기</summary><pre class="lineageRaw">${esc(JSON.stringify(node.config, null, 2))}</pre></details></details></li>`;
    }).join("")}</ol><p class="lineageEnd">${esc(endText)}</p>`;
}

async function openLineage(job) {
  const dialog = $("#lineageDialog"), request = S.lineage = {job};
  for (const menu of document.querySelectorAll(".jobMore[open]")) menu.open = false;
  put("lineageBody", `<p class="dim">${esc(job)}의 계보와 당시 파라미터를 불러오는 중…</p>`);
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  try {
    const data = await get(`/api/lineage?job=${encodeURIComponent(job)}`);
    if (S.lineage !== request || !dialog.open) return;
    put("lineageBody", lineageHTML(data));
  } catch (error) {
    if (S.lineage !== request || !dialog.open) return;
    put("lineageBody", `<p class="warnText">계보 기록을 불러오지 못했습니다. 닫은 뒤 다시 시도하세요. 페이지를 방금 업데이트했다면 훈련 패널 프로그램을 다시 열어주세요.</p>`);
  }
}

// 接着练: keep every setting of a finished job and only ask how long this run should last.
function hoursText(value) {
  const hours = Math.max(0.05, Math.min(24, Number(value) || 0.05));
  const minutes = Math.round(hours * 60), whole = Math.floor(minutes / 60), rest = minutes % 60;
  const label = Number.isInteger(hours) ? `${hours} 시간` : `${Number(hours.toFixed(2))} 시간`;
  return rest ? `${label} (${whole ? `${whole}시간 ` : ""}${rest}분)` : label;
}

const knownJob = name => (S.o?.jobs || []).find(row => row.name === name) || allDetailJobs().find(row => row.name === name);
// The dialog itself (下一轮训练: which model, whose settings, how long) lives in panel-coach.js.

function finishModeLabel(mode) {
  if (mode?.source === "planned") return mode.enabled ? "결승선 정보 사용 예정 · 확인 대기" : "구 관측 사용 예정 · 확인 대기";
  return mode?.enabled === true ? "결승선 정보 활성" : mode?.enabled === false ? "구 관측 · 결승선 정보 없음" : "결승선 정보 미기록";
}

function resourceSummary(row) {
  const known = Number.isInteger(row?.end_nitro) && row.end_nitro >= 0;
  const label = row?.outcome === "finished" ? "완주 시 보유" : "종료 시 보유";
  return `<small class="finishInfo">${known ? `${label} ${row.end_nitro}개` : "부스터 미기록"}${Number.isFinite(row?.end_gauge) ? ` · 게이지 ${(row.end_gauge * 100).toFixed(1)}%` : ""}</small>`
    + (row?.outcome === "finished" && Number.isFinite(row.final_500_s) ? `<small class="finishInfo">막판 500m 약 ${row.final_500_s.toFixed(3)}초</small>` : "");
}

function resourceDetails(resources) {
  const metre = value => Number.isFinite(value) ? `결승선까지 약 ${value.toFixed(1)}m` : "기록 없음 또는 미발생";
  return `<div class="finishDetails"><b>부스터 사용 분석</b>${[["최고 기록", resources?.best], ["최근 주행", resources?.last]].map(([label, row]) =>
    `<p>${label}${row && row.outcome !== "finished" ? " (미완주)" : ""}${resourceSummary(row)}<small class="finishInfo">마지막 게이지 충전: ${metre(row?.last_charge_remaining_m)}<br>마지막 부스터 사용: ${metre(row?.last_use_remaining_m)}</small></p>`).join("")}
    <small class="finishInfo">거리는 트랙 구간 추정치이며 이벤트 정밀도는 1 액션 주기입니다. 미기록은 0을 의미하지 않습니다. 잔여 0은 진단 참고용이며 실제 발전 여부는 전체 완주 기록으로 판단하세요.</small></div>`;
}

function renderJobs() {
  const jobs = visibleJobs();
  // Derive colors from the full set, so filtering and refreshed scores never change a job's color.
  S.colors = Object.fromEntries([...allDetailJobs()].sort((a, b) => a.name.localeCompare(b.name)).map((job, index) => [job.name, COLORS[index % COLORS.length]]));
  const openMenu = $("#jobs details[open]")?.dataset.jobMore;
  const openHistoryCurves = new Set([...document.querySelectorAll("#jobs [data-history-curve][open]")].map(details => details.dataset.historyCurve));
  put("jobs", `<div class="jobsToolbar"><div class="viewFilters">${filterButtons()}<span>작업 ${jobs.length}개 · 기록 곡선 ${jobs.filter(j => !S.hidden.has(j.name) && j.best != null).length}개${S.jobFilter === "history" ? " · 시작 시간 최신순" : ""}</span></div>
    <div class="row"><button class="chip" data-hide-all="0">곡선 표시</button><button class="chip" data-hide-all="1">곡선 숨기기</button></div></div>` + (jobs.length ? `
    <div class="tableWrap"><table class="jobTable"><thead><tr><th>카트</th><th>작업 / 머신</th><th>시작점 / 훈련 파라미터</th><th>상태</th><th>진행 / 계획</th><th>최고 기록</th><th title="최근 ${S.d.recent}회 완주 기록의 중앙값">최근 ${S.d.recent}회 중앙값</th><th>최근 주행</th><th style="text-align:right">작업</th></tr></thead><tbody>${jobs.map(job => {
    const last = job.races[job.races.length - 1], hasBest = job.model && job.best != null, recent = job.recent;
    const from = job.imported ? `가져온 모델: ${job.imported.filename}` : job.start ? `${job.start[0]} (${job.start[1] === "last" ? "마지막 네트워크" : "최고 기록"})에서 시작` : job.init ? `${job.init}에서 시작` : "처음부터 시작";
    const tags = [from, ...(job.extras || []), finishModeLabel(job.finishMode)];
    const color = S.colors[job.name];
    const swatch = job.best != null ? `<button class="swatch ${S.hidden.has(job.name) ? "off" : ""}" style="background:${color}" data-hide="${esc(job.name)}" aria-label="${esc(job.name)} 곡선 ${S.hidden.has(job.name) ? "표시" : "숨기기"}" aria-pressed="${!S.hidden.has(job.name)}" title="기록 곡선 표시 / 숨기기"></button>` : `<i class="swatch" style="background:#39424e"></i>`;
    const exporting = S.o.tasks.some(task => task.state === "running" && ["replay", "probe"].includes(task.key[0]) && task.key[1] === S.d.track && task.key[2] === job.kart);
    const more = S.d.outdated ? "" : `<details class="jobMore" data-job-more="${esc(job.name)}"><summary aria-label="${esc(job.name)} 추가 작업">더보기 ⋯</summary><div class="jobMenu">
      ${!job.active && (job.model || job.last) ? `<button class="small" data-act="continue-open" data-job="${esc(job.name)}" title="이번 작업의 최고 기록 또는 마지막 상태를 시작점으로 설정을 이어가거나 AI 코치 제안을 반영해 다음 라운드를 훈련합니다">다음 라운드 훈련…</button>` : ""}
      <button class="small" data-act="lineage" data-job="${esc(job.name)}">계보 및 파라미터 보기</button>
      <button class="small" data-act="custom-like" data-job="${esc(job.name)}">훈련 설정 복사</button>
      ${hasBest ? `<button class="small" data-act="replay-job" data-job="${esc(job.name)}" data-kart="${job.kart}" data-which="best" ${exporting ? "disabled" : ""}>리플레이 · 최고 모델</button>` : ""}
      ${job.last ? `<button class="small" data-act="replay-job" data-job="${esc(job.name)}" data-kart="${job.kart}" data-which="last" ${exporting ? "disabled" : ""}>리플레이 · 마지막 모델</button>` : ""}
      ${!job.active ? `<button class="small danger" data-act="job-trash-open" data-job="${esc(job.name)}" title="이 모델과 작업 기록을 별도 휴지통 폴더(webclone/farm/trash)로 이동합니다">휴지통으로 이동…</button>` : ""}
      ${resourceDetails(job.resources)}<div class="tags">${tags.map(esc).join("<br>")}${paceOf(job)}</div></div></details>`;
    const historyCurve = !job.active && job.best != null ? `<tr class="jobCurveDetails"><td colspan="9"><details data-history-curve="${esc(job.name)}" ${openHistoryCurves.has(job.name) ? "open" : ""}><summary>이 작업의 기록 곡선 보기</summary><div class="jobCurveInline"><div class="curveCard"><div class="curveHead"><div class="curveName"><i class="swatch" style="background:${color}"></i><span title="${esc(job.name)}"><b>${esc(jobKartName(job))}</b><small class="dim"> · #${job.kart}</small><br>${esc(job.name)}</span></div><div class="curveResult"><b class="curveScore" style="color:${color}">${raceTime(job.best)}</b></div></div><div class="curveMeta">펼치면 이 작업의 기록 곡선을 그립니다</div><canvas data-curve-job="${esc(job.name)}" role="img" aria-label="${esc(job.name)} 훈련 기록 곡선, 최고 ${raceTime(job.best)}"></canvas></div></div></details></td></tr>` : "";
    return `<tr><td><b>${esc(jobKartName(job))}</b><small class="dim">#${job.kart}</small></td><td class="jobIdentity"><div>${swatch}<span>${esc(job.name)}</span></div><small>${esc(job.machine || "미할당")} · ${job.stage}단계</small>${!job.active ? `<small>시작 ${startedLabel(job)}</small>` : ""}</td>
      <td class="jobParameters"><span class="jobOrigin">${esc(from)}</span><div class="jobParameterTags"><span class="seedBadge" title="${job.seed == null ? "작업 파라미터에 --seed가 없어 기본값 1을 사용합니다" : "훈련 랜덤 시드"}">${job.seed == null ? "기본 1" : `시드 ${job.seed}`}</span>${job.extras?.length ? job.extras.map(extra => `<span class="paramChip">${esc(extra)}</span>`).join("") : `<span class="paramDefault">기본 파라미터</span>`}<span class="paramChip" title="훈련 설정 또는 실행 로그 기준입니다. 기존 작업 이어서 훈련 시 기존 관측을 유지하며, 새 작업은 기본적으로 결승선 정보를 활성화합니다.">${esc(finishModeLabel(job.finishMode))}</span></div></td>
      <td><span class="state ${jobStatusTone(job.status)}"${job.error ? ` title="${esc(job.error)}"` : ""}>${esc(job.statusText)}</span>${job.active && job.pace ? `<span class="pace" title="상세 시뮬레이션 진행 상황은 '더보기'에서 확인하세요">${job.pace.speedup}× 시뮬 속도</span>` : ""}</td>
      <td class="num">${job.hours.toFixed(2)} <span class="dim">/ ${job.planned} h</span><span class="bar" role="img" aria-label="훈련 계획 완료 ${Math.round(Math.min(job.hours / (job.planned || 1) * 100, 100))}%"><i style="width:${Math.max(0, Math.min(job.hours / (job.planned || 1) * 100, 100))}%"></i></span></td>
      <td class="num jobScore" title="${job.best == null ? "기록 없음" : sec(job.best) + "초"}">${raceTime(job.best)}${job.best == null ? "" : collisionLabel(job.collisions?.best) + linkBadge(job.links?.best) + resourceSummary(job.resources?.best)}${job.oldRules ? "<small>구 규칙</small>" : ""}</td>
      <td class="num">${raceTime(recent.median)}${recent.finished < recent.races ? `<small>${recent.races}회 중 ${recent.finished}회 완주</small>` : ""}${job.resources?.recent?.recorded ? `<small class="finishInfo" title="최근 ${S.d.recent}회 평가 중 부스터 잔량 기록이 있는 완주만 집계합니다 (미기록은 0으로 계산하지 않음).">잔여 0: ${job.resources.recent.zero} / ${job.resources.recent.recorded}회</small>` : ""}</td>
      <td class="num">${!last ? "—" : (last[1] === "finished" ? raceTime(last[2]) : `<span class="dim">미완주</span>`) + collisionLabel(job.collisions?.last) + linkBadge(job.links?.last) + resourceSummary(job.resources?.last)}</td>
      <td><div class="jobActions">${!S.d.outdated && job.model ? `<button class="small" data-act="export-model" data-job="${esc(job.name)}" data-which="best" title="이 작업의 최고 모델 PT 다운로드">최고 PT 내보내기</button>` : ""}${!S.d.outdated && job.last ? `<button class="small" data-act="export-model" data-job="${esc(job.name)}" data-which="last" title="이 작업의 마지막 모델 PT 다운로드">마지막 PT 내보내기</button>` : ""}${!S.d.outdated && (job.model || job.last) && VIZBIN_ARCHS.has(job.arch) ? `<button class="small" data-act="export-vizbin" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="실시간 신경망 시각화용 .vizbin(f16) 번들 다운로드">신경망(.vizbin)</button>` : ""}${!S.d.outdated && job.model ? `<button class="small" data-act="export-keys" data-job="${esc(job.name)}" title="최고 모델로 로컬에서 1회 주행(수 초 소요)해 틱별 키 입력 및 차량 상태 JSON 다운로드">키 입력 내보내기</button>` : ""}${!S.d.outdated && (job.model || job.last) ? `<button class="small" data-act="critic-trace-eval" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="이 모델(.pt)을 1회 평가해 *-critic-trace.json을 생성하고 3D 히트맵 분석 탭에서 바로 엽니다">히트맵 평가</button>` : ""}${!S.d.outdated && (job.model || job.last) ? `<button class="small" data-act="export-critic-obs" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="틱별 obs 벡터가 포함된 크리틱 트레이스 JSON 다운로드 (기존 트레이스에 obs가 없으면 1회 평가 후 다운로드)">obs 크리틱 JSON</button>` : ""}${!S.d.outdated && (job.model || job.last) ? `<button class="small" data-act="export-ai-bundle" data-job="${esc(job.name)}" data-which="${job.model ? "best" : "last"}" title="동기화된 키 입력(keys.json), obs 크리틱(critic-obs.json), 신경망(model.vizbin), manifest.json을 한 번에 .zip으로 다운로드">AI 패키지(.zip)</button>` : ""}${more}${job.active ? `${extendControlHtml(job)}<button class="small danger" data-act="stop" data-job="${esc(job.name)}" data-kart="${job.kart}">중지</button>` : ""}</div></td></tr>${historyCurve}`;
  }).join("")}</tbody></table></div>${jobs.some(job => job.oldRules) ? `<p class="dim" style="margin-top:10px;font-size:12px">"구 규칙" 기록은 이전 훈련 규칙의 결과이므로 새 규칙 기록과 구분해 비교하세요.</p>` : ""}`
    : `<div class="jobsEmpty">${allDetailJobs().length ? S.jobFilter === "running" ? "현재 트랙에 진행 중인 작업이 없습니다. '전체' 또는 '기록'으로 전환해 기존 기록을 확인하세요." : "현재 필터에 해당하는 작업이 없습니다." : "이 트랙에는 아직 훈련 작업이 없습니다."}</div>`));
  if (openMenu) for (const menu of document.querySelectorAll("#jobs details")) if (menu.dataset.jobMore === openMenu) { menu.open = true; positionJobMenu(menu); }
}

function positionJobMenu(details) {
  const menu = $(".jobMenu", details), rect = $("summary", details).getBoundingClientRect();
  menu.style.left = Math.max(12, Math.min(rect.right - 220, window.innerWidth - 232)) + "px";
  const height = menu.getBoundingClientRect().height;
  const below = rect.bottom + 6;
  menu.style.top = Math.max(12, below + height <= window.innerHeight - 12 ? below : rect.top - height - 6) + "px";
}

function renderCompareHead() {
  const d = S.d;
  const replays = d.replays.filter(replayAtFrequency);
  if (!replays.some(replay => replay.file === S.replay)) S.replay = replays.length ? replays[0].file : null;
  const exporting = S.o.tasks.some(task => task.state === "running" && ["replay", "probe"].includes(task.key[0]) && task.key[1] === d.track && task.key[2] === S.kart);
  const probing = S.o.tasks.some(task => task.state === "running" && task.key[0] === "probe" && task.key[1] === d.track && task.key[2] === S.kart);
  const probe = d.probe || { eligible: false, replays: [] };
  const laps = S.ai && S.ai.laps.length ? S.ai.laps.length + 1 : 0;
  if (S.lap > laps) S.lap = 0;
  put("compareHead", `<div class="row between"><div><h2>주행 라인 비교</h2><p class="dim">트랙을 위에서 내려다봅니다. 그래프에 마우스를 올리면 같은 시점의 AI와 내 위치·속도를 비교할 수 있습니다.</p></div>
    <div class="row">
      ${replays.length ? `<select id="replaySelect">${replays.map(replay => `<option value="${esc(replay.file)}" ${replay.file === S.replay ? "selected" : ""}>${replay.diagnostic ? "진단 리플레이" : "AI"} ${sec(replay.seconds)}초${replay.oldRules ? " · 구 설정" : ""}${replay.job ? " · " + esc(replay.job) : ""}</option>`).join("")}</select>` : ""}
      ${laps ? ["전체", ...Array.from({ length: laps }, (_, index) => `${index + 1}랩`)].map((label, index) => `<button class="chip ${S.lap === index ? "on" : ""}" data-lap="${index}">${label}</button>`).join("") : ""}
      <button class="chip" data-toggle="flip" title="트랙 방향이 게임 미니맵과 좌우 반전되어 보이면 클릭하세요">좌우 반전</button>
      <button class="primary" data-act="replay" ${d.jobs.some(job => jobAtSelection(job) && job.model && job.best != null) && !exporting ? "" : "disabled"}>${exporting && !probing ? "내보내는 중 (약 1분)…" : "리플레이 내보내기"}</button>
      <button data-act="probe" ${probe.eligible && !exporting ? "" : "disabled"}>${probing ? "진단 리플레이 생성 중…" : "최장 거리 진단 리플레이 생성"}</button>
      <button class="danger" data-act="probe-delete" ${probe.replays.length && !exporting ? "" : "disabled"}>진단 리플레이 삭제</button>
    </div></div>`);
}

function renderStats() {
  const ai = S.ai, own = S.own;
  if (!ai && !own) return put("stats", "");
  const drops = trace => trace.drops.length ? `${trace.drops.length}회 (${trace.drops.map(drop => drop.t.toFixed(1) + "초").join(", ")})` : "없음";
  const gaps = trace => trace.gaps.length ? `${trace.gaps.length}구간, 최장 ${Math.max(...trace.gaps.map(gap => gap.seconds)).toFixed(1)}초` : "없음";
  const cell = (label, read) => `<div class="stat"><span>${label}</span><b>${ai ? "AI: " + read(ai) : "—"}</b>${own ? `<em>나: ${read(own)}</em>` : ""}</div>`;
  put("stats", cell("전체 주행 중 부스터 유지 비율", trace => Math.round(trace.coverage * 100) + "%")
    + cell("출발 후 첫 부스터 사용 시점", trace => trace.firstNitro == null ? "미사용" : trace.firstNitro.toFixed(1) + "초")
    + cell("부스터 공백 구간 (1초 초과)", gaps) + cell("급감속 (주로 벽 충돌)", drops));
}

// ---- drawing ----
function setup(canvas, height) {
  const ratio = window.devicePixelRatio || 1, width = canvas.clientWidth;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.height = height + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = "12px 'Segoe UI', 'Microsoft YaHei UI', sans-serif";
  return [ctx, width, height];
}

function empty(ctx, width, height, text) {
  ctx.fillStyle = "#8a97a8";
  ctx.textAlign = "center";
  ctx.fillText(text, width / 2, height / 2);
}

function niceStep(range, about) {
  const raw = range / about, power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map(m => m * power).find(step => step >= raw);
}

function drawProgress() {
  const holder = $("#progressCharts");
  if (!holder || !S.d) return;
  const runningJobs = visibleJobs().filter(job => job.active && job.best != null && !S.hidden.has(job.name));
  const own = S.d.game.own, fastest = bestOf(S.d);
  const cards = jobs => jobs.map((job, index) => {
    const delta = own == null ? "" : ` · 나보다 ${sec(Math.abs(job.best - own))}초 ${job.best < own ? "빠름" : "느림"}`;
    const gap = Math.max(0, job.best - fastest);
    return `<div class="curveCard"><div class="curveHead"><div class="curveName"><i class="swatch" style="background:${S.colors[job.name]}"></i><span title="${esc(job.name)}"><b>${esc(jobKartName(job))}</b><small class="dim"> · #${job.kart}</small><br>${esc(job.name)}</span></div><div class="curveResult"><b class="curveScore" style="color:${S.colors[job.name]}">${raceTime(job.best)}</b><small class="curveGap ${gap < .0005 ? "record" : ""}" title="이 트랙 전체 카트 최단 기록 ${raceTime(fastest)} 대비 차이 (전체 작업 기록 및 일반 리플레이 포함)">(+${gap.toFixed(3)}s)</small></div></div>
      <div class="curveMeta">훈련 ${Math.round(job.hours * 60)}분${delta}${job.oldRules ? " · 구 규칙" : ""}</div>
      <canvas id="progress-running-${index}" data-curve-job="${esc(job.name)}" role="img" aria-label="${esc(job.name)} 훈련 기록 곡선, 최고 ${raceTime(job.best)}"></canvas></div>`;
  });
  const runningMarkup = cards(runningJobs).join("");
  const anyCurves = visibleJobs().some(job => job.best != null);
  put("progressCharts", runningMarkup || `<div class="curveEmpty">${anyCurves ? "완료된 작업의 기록 곡선은 작업 목록에 접혀 있습니다. 해당 작업을 펼쳐 확인하세요." : "현재 필터에 완주 기록이 없습니다. 첫 완주 후 곡선이 표시됩니다."}</div>`);
  if (runningJobs.length) runningJobs.forEach((job, index) => drawJobCurve($("#progress-running-" + index), job, own));
}

document.addEventListener("toggle", event => {
  const details = event.target;
  if (!details.matches("[data-history-curve]") || !details.open || !S.d) return;
  const job = allDetailJobs().find(item => item.name === details.dataset.historyCurve);
  const canvas = details.querySelector("canvas");
  if (job && canvas && !S.hidden.has(job.name)) drawJobCurve(canvas, job, S.d.game.own);
}, true);

function drawJobCurve(canvas, job, own, zoom = S.progressZoom, rolling = false, height = 150) {
  const [ctx, W, H] = setup(canvas, height);
  if (W < 100) return;
  const races = job.races.filter(race => race[1] === "finished" && Number.isFinite(race[2])).sort((a, b) => a[0] - b[0]);
  if (!races.length) return empty(ctx, W, H, "단일 경기 기록 데이터 없음");
  const focus = races.slice(-40).map(r => r[2]).sort((a, b) => a - b);
  const q90 = focus[Math.floor((focus.length - 1) * .9)];
  const best = Math.min(job.best, ...races.map(r => r[2]));
  const rollingLines = rolling ? rollingSeries(races, Number(S.o?.recentWindow) || 10) : null;
  const rollingValues = rollingLines ? [...rollingLines.median, ...rollingLines.average].map(point => point[1]) : [];
  const padding = Math.max(.5, (q90 - best) * .16);
  // Separate scales keep a stalled or much slower task from flattening everyone else's improvements.
  const nearbyOwn = own != null && own <= q90 + Math.max(4, q90 - best) && own >= best - Math.max(4, q90 - best);
  const low = Math.min(best, ...rollingValues, nearbyOwn ? own : Infinity) - padding;
  const high = low + Math.max(2, (Math.max(q90, ...rollingValues,
                                             nearbyOwn ? own : -Infinity) + padding - low) / zoom);
  const hours = Math.max(job.hours, races[races.length - 1][0], .05);
  const L = 52, R = 12, T = 16, B = 26;
  const px = h => L + h / hours * (W - L - R), py = score => H - B - (score - low) / (high - low) * (H - T - B);
  const color = S.colors[job.name] || "#7db1ff";
  ctx.font = "10px 'Segoe UI', 'Microsoft YaHei UI', sans-serif";
  ctx.lineWidth = 1; ctx.textAlign = "right";
  const step = niceStep(high - low, 3);
  for (let score = Math.ceil(low / step) * step; score <= high; score += step) {
    ctx.strokeStyle = "#25303d"; ctx.beginPath(); ctx.moveTo(L, py(score)); ctx.lineTo(W - R, py(score)); ctx.stroke();
    ctx.fillStyle = "#8a97a8"; ctx.fillText(raceTime(score), L - 6, py(score) + 3);
  }
  ctx.fillStyle = "#718093"; ctx.textAlign = "left"; ctx.fillText("기록 ↓", 0, 9);
  ctx.textAlign = "left"; ctx.fillText("0", L, H - 6);
  ctx.textAlign = "center"; ctx.fillText(`${Math.round(hours * 30)}분`, px(hours / 2), H - 6);
  ctx.textAlign = "right"; ctx.fillText(`${Math.round(hours * 60)} 분`, px(hours), H - 6);
  ctx.save(); ctx.beginPath(); ctx.rect(L, T, W - L - R, H - T - B); ctx.clip();
  if (own != null && own >= low && own <= high) {
    ctx.strokeStyle = "#58b4ff"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(L, py(own)); ctx.lineTo(W - R, py(own)); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.setLineDash([]); ctx.lineWidth = 1;
  const cells = new Set();
  ctx.fillStyle = color; ctx.globalAlpha = .3;
  for (const race of races) {
    if (race[2] < low || race[2] > high) continue;
    const cell = `${Math.round(px(race[0]) / 4)},${Math.round(py(race[2]) / 4)}`;
    if (cells.has(cell)) continue;
    cells.add(cell); ctx.beginPath(); ctx.arc(px(race[0]), py(race[2]), 1.7, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;
  const drawRolling = (series, stroke, dash) => {
    if (!series.length) return;
    ctx.strokeStyle = stroke; ctx.lineWidth = 1.4; ctx.setLineDash(dash);
    ctx.beginPath();
    series.forEach((point, index) => index ? ctx.lineTo(px(point[0]), py(point[1])) : ctx.moveTo(px(point[0]), py(point[1])));
    ctx.stroke();
    if (series.length === 1) { ctx.fillStyle = stroke; ctx.beginPath(); ctx.arc(px(series[0][0]), py(series[0][1]), 2.2, 0, Math.PI * 2); ctx.fill(); }
    ctx.setLineDash([]);
  };
  if (rollingLines) {
    drawRolling(rollingLines.median, "#9db0c7", [5, 4]);
    drawRolling(rollingLines.average, "#d6a85d", [2, 3]);
  }
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
  let record = Infinity;
  races.forEach((race, index) => {
    if (index) ctx.lineTo(px(race[0]), py(record));
    record = Math.min(record, race[2]);
    index ? ctx.lineTo(px(race[0]), py(record)) : ctx.moveTo(px(race[0]), py(record));
  });
  ctx.lineTo(px(hours), py(record)); ctx.stroke();
  ctx.beginPath(); ctx.arc(px(hours) - 2, py(record), 3, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
  if (own != null && own >= low && own <= high) { ctx.fillStyle = "#58b4ff"; ctx.textAlign = "right"; ctx.fillText("내 기록", W - R, Math.max(T + 9, py(own) - 5)); }
  canvas._curve = { races, px, py, low, high };
  if (S.progressHover?.job === job.name) {
    const race = S.progressHover.race, x = px(race[0]), y = py(race[2]);
    const text = `${Math.round(race[0] * 60)} 분 · ${raceTime(race[2])}`;
    ctx.strokeStyle = "#8795a8"; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, H - B); ctx.stroke(); ctx.setLineDash([]);
    if (y >= T && y <= H - B) { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill(); }
    const width = ctx.measureText(text).width + 16, left = Math.max(L, Math.min(x - width / 2, W - R - width));
    ctx.fillStyle = "#26384c"; ctx.fillRect(left, 0, width, 18); ctx.fillStyle = "#eef5ff"; ctx.textAlign = "left"; ctx.fillText(text, left + 8, 12);
  }
}

function progressHover(event) {
  const canvas = event.target.closest("canvas");
  if (!canvas?._curve) { if (S.progressHover) { S.progressHover = null; drawProgress(); } return; }
  const x = event.clientX - canvas.getBoundingClientRect().left, data = canvas._curve;
  const race = data.races.reduce((nearest, race) => Math.abs(data.px(race[0]) - x) < Math.abs(data.px(nearest[0]) - x) ? race : nearest);
  S.progressHover = { job: canvas.dataset.curveJob, race };
  drawProgress();
}

function lapRange(trace) {
  if (!S.lap || !trace.laps.length) return [-Infinity, Infinity];
  const bounds = [-Infinity, ...trace.laps, Infinity];
  return [bounds[S.lap - 1], bounds[S.lap]];
}

function indexAt(trace, t) {
  let low = 0, high = trace.t.length - 1;
  while (low < high) { const middle = (low + high) >> 1; trace.t[middle] < t ? low = middle + 1 : high = middle; }
  return low;
}

function drawMap() {
  const [ctx, W, H] = setup($("#mapView"), 460), ai = S.ai, own = S.own, traces = [ai, own].filter(Boolean);
  S.project = null;
  if (!traces.length) return empty(ctx, W, H, S.d.replays.some(replayAtFrequency) || S.d.game.own != null ? "리플레이 불러오는 중…" : "리플레이를 내보내면 여기에 AI 주행 경로가 표시됩니다");
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const trace of traces) for (let i = 0; i < trace.x.length; i++) {
    minX = Math.min(minX, trace.x[i]); maxX = Math.max(maxX, trace.x[i]); minY = Math.min(minY, trace.y[i]); maxY = Math.max(maxY, trace.y[i]);
  }
  const pad = 28, scale = Math.min((W - 2 * pad) / (maxX - minX || 1), (H - 2 * pad) / (maxY - minY || 1));
  const left = (W - (maxX - minX) * scale) / 2, bottom = (H - (maxY - minY) * scale) / 2;
  const px = x => left + (S.flip ? maxX - x : x - minX) * scale, py = y => H - bottom - (y - minY) * scale;
  S.project = { px, py };
  ctx.lineJoin = ctx.lineCap = "round";
  if (own) {
    const [from, to] = lapRange(own);
    ctx.strokeStyle = "#58b4ff"; ctx.lineWidth = 1.6; ctx.globalAlpha = .9; ctx.beginPath();
    let pen = false;
    for (let i = 0; i < own.t.length; i++) {
      if (own.t[i] < from || own.t[i] > to) { pen = false; continue; }
      pen ? ctx.lineTo(px(own.x[i]), py(own.y[i])) : ctx.moveTo(px(own.x[i]), py(own.y[i]));
      pen = true;
    }
    ctx.stroke(); ctx.globalAlpha = 1;
  }
  const labels = [];
  for (const trace of traces) {
    const [from, to] = lapRange(trace);
    if (trace === ai) {
      for (let i = 1; i < ai.t.length; i++) {
        if (ai.t[i] < from || ai.t[i - 1] > to) continue;
        ctx.strokeStyle = KIND_LINE[ai.kind[i]]; ctx.lineWidth = ai.kind[i] ? 3 : 2;
        ctx.beginPath(); ctx.moveTo(px(ai.x[i - 1]), py(ai.y[i - 1])); ctx.lineTo(px(ai.x[i]), py(ai.y[i])); ctx.stroke();
      }
    }
    for (const drop of trace.drops) {
      if (drop.t < from || drop.t > to) continue;
      ctx.strokeStyle = "#f85149"; ctx.lineWidth = 2; ctx.setLineDash(trace === ai ? [] : [4, 3]);
      ctx.beginPath(); ctx.arc(px(drop.x), py(drop.y), 11, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#ff9c96"; ctx.textAlign = "left";
      const at = [px(drop.x) + 15, py(drop.y) + 4];
      while (labels.some(([x, y]) => Math.abs(x - at[0]) < 190 && Math.abs(y - at[1]) < 14)) at[1] += 15;
      labels.push(at);
      ctx.fillText(`${trace === ai ? "AI" : "나"} ${drop.t.toFixed(1)}초 감속 ${drop.from}→${drop.to}`, ...at);
    }
  }
  const first = traces[0], home = indexAt(first, 0);
  ctx.fillStyle = "#3fb950"; ctx.beginPath(); ctx.arc(px(first.x[home]), py(first.y[home]), 5, 0, 7); ctx.fill();
  ctx.textAlign = "left"; ctx.fillText("시작점", px(first.x[home]) + 9, py(first.y[home]) - 7);
  if (S.cursor != null) for (const trace of traces) {
    if (S.cursor > trace.seconds) continue;
    const i = indexAt(trace, S.cursor);
    ctx.fillStyle = trace === ai ? "#ffffff" : "#58b4ff"; ctx.strokeStyle = "#0b0f14"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px(trace.x[i]), py(trace.y[i]), 6, 0, 7); ctx.fill(); ctx.stroke();
  }
}

function speedFrame(W) {
  const reference = S.ai || S.own, [from, to] = lapRange(reference);
  const start = Math.max(from, 0), end = Math.min(to, Math.max(...[S.ai, S.own].filter(Boolean).map(trace => trace.seconds)));
  const L = 50, R = 14;
  return { start, end, L, R, px: t => L + (t - start) / (end - start) * (W - L - R), time: x => start + (x - L) / (W - L - R) * (end - start) };
}

function drawSpeed() {
  const [ctx, W, H] = setup($("#speedView"), 220), traces = [S.ai, S.own].filter(Boolean);
  if (!traces.length) return;
  const { start, end, L, R, px } = speedFrame(W), T = 34, B = 26;
  const top = Math.ceil(Math.max(...traces.flatMap(trace => trace.v)) / 50) * 50 || 50, py = v => H - B - v / top * (H - T - B);
  ctx.strokeStyle = "#222c38"; ctx.fillStyle = "#8a97a8"; ctx.lineWidth = 1; ctx.textAlign = "right";
  for (let v = 0; v <= top; v += 50) { ctx.beginPath(); ctx.moveTo(L, py(v)); ctx.lineTo(W - R, py(v)); ctx.stroke(); ctx.fillText(v, L - 8, py(v) + 4); }
  ctx.save(); ctx.translate(12, T + (H - T - B) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("속도 km/h", 0, 0); ctx.restore();
  ctx.textAlign = "center";
  const stepT = niceStep(end - start, 10);
  for (let t = Math.ceil(start / stepT) * stepT; t <= end; t += stepT) ctx.fillText(t + "초", px(t), H - 8);
  traces.forEach((trace, row) => {
    const y = 6 + row * 12;
    ctx.fillStyle = "#8a97a8"; ctx.textAlign = "right"; ctx.fillText(trace === S.ai ? "AI" : "나", L - 8, y + 8);
    for (let i = 1; i < trace.t.length; i++) {
      if (trace.t[i] < start || trace.t[i - 1] > end || trace.t[i - 1] < 0) continue;
      ctx.fillStyle = KIND_STRIP[trace.kind[i]];
      ctx.fillRect(px(trace.t[i - 1]), y, px(trace.t[i]) - px(trace.t[i - 1]) + .6, 8);
    }
  });
  ctx.save(); ctx.beginPath(); ctx.rect(L, 0, W - L - R, H); ctx.clip();
  for (const trace of [S.own, S.ai].filter(Boolean)) {
    ctx.strokeStyle = trace === S.ai ? "#e8eef5" : "#58b4ff"; ctx.lineWidth = trace === S.ai ? 1.8 : 1.4; ctx.beginPath();
    for (let i = 0; i < trace.t.length; i++) i ? ctx.lineTo(px(trace.t[i]), py(trace.v[i])) : ctx.moveTo(px(trace.t[i]), py(trace.v[i]));
    ctx.stroke();
    for (const drop of trace.drops) { ctx.fillStyle = "#f85149"; ctx.beginPath(); ctx.arc(px(drop.t), py(drop.to), 4, 0, 7); ctx.fill(); }
  }
  ctx.restore();
  if (S.cursor != null && S.cursor >= start && S.cursor <= end) {
    ctx.strokeStyle = "#8a97a8"; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px(S.cursor), T - 4); ctx.lineTo(px(S.cursor), H - B); ctx.stroke(); ctx.setLineDash([]);
    const parts = [`${S.cursor.toFixed(1)}초`];
    for (const trace of traces) if (S.cursor <= trace.seconds) { const i = indexAt(trace, S.cursor); parts.push(`${trace === S.ai ? "AI" : "나"} ${trace.v[i]} km/h (${KIND[trace.kind[i]]})`); }
    const text = parts.join("  "), width = ctx.measureText(text).width + 16, x = Math.min(Math.max(px(S.cursor) - width / 2, L), W - R - width);
    ctx.fillStyle = "#1f2a37"; ctx.fillRect(x, T + 2, width, 22); ctx.fillStyle = "#e8eef5"; ctx.textAlign = "left"; ctx.fillText(text, x + 8, T + 17);
  }
}

function drawCompare() { if ($("#mapView")) { drawMap(); drawSpeed(); } }

function hover(id, event) {
  const box = event.currentTarget.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top, reference = S.ai || S.own;
  if (!reference) return;
  if (id === "speedView") {
    const frame = speedFrame(box.width);
    S.cursor = Math.min(Math.max(frame.time(x), frame.start), frame.end);
  } else if (S.project) {
    const [from, to] = lapRange(reference);
    let nearest = null, distance = 30 * 30;
    for (let i = 0; i < reference.t.length; i++) {
      if (reference.t[i] < Math.max(from, 0) || reference.t[i] > to) continue;
      const dx = S.project.px(reference.x[i]) - x, dy = S.project.py(reference.y[i]) - y;
      if (dx * dx + dy * dy < distance) { distance = dx * dx + dy * dy; nearest = reference.t[i]; }
    }
    S.cursor = nearest;
  }
  cancelAnimationFrame(S.frame);
  S.frame = requestAnimationFrame(drawCompare);
}

// ---- data ----
async function loadTraces() {
  const d = S.d, key = JSON.stringify([d.track, S.kart, S.replay, d.game.file, d.game.own]);
  if (key === S.traceKey) return;
  S.traceKey = key;
  const request = ++S.traceRequest;
  S.ai = S.own = null;
  S.cursor = null;
  renderCompareHead(); renderStats(); drawCompare();
  const query = `track=${encodeURIComponent(d.track)}&kart=${S.kart}`;
  const [ai, own] = await Promise.all([
    S.replay ? get(`/api/trace?${query}&file=${encodeURIComponent(S.replay)}`).catch(() => null) : null,
    d.game.own != null ? get(`/api/trace?${query}&file=own`).catch(() => null) : null]);
  if (request !== S.traceRequest) return;
  S.ai = ai; S.own = own;
  renderCompareHead(); renderStats(); drawCompare();
}

function renderOverview() {
  renderChecks(); renderLiveControl(); renderKsvTools(); renderKsvFile();
  renderActiveJobs();
  renderGlobalTasks();
  if (isTaskSetupView()) {
    renderTaskPickers();
    if (typeof renderModeStudio === "function") renderModeStudio();
  }
  if (noviceAvailable()) renderNovice();  // plan progress needs the overview only, not the selected map's detail
  if (typeof renderCoachTool === "function") renderCoachTool();
}

let environmentRequest = 0;
async function refreshEnvironment() {
  const request = ++environmentRequest;
  try {
    const data = await get("/api/environment");
    if (request !== environmentRequest) return;
    S.environment = data;
    renderChecks();
    if (data.state === "checking") setTimeout(refreshEnvironment, 800);
  } catch (error) {
    if (request !== environmentRequest) return;
    S.environment = {state: "ready", items: [{name: "환경 검사", status: "warn", detail: "검사 결과를 불러올 수 없습니다. 잠시 후 새로고침하세요.", fix: false}]};
    renderChecks();
  }
}

function renderAll() {
  renderOverview();
  if (!S.d || !isTaskSetupView()) return;
  renderTaskHint();
  renderTrain(); renderCustom(); renderKsvTools();
  syncTaskPrimary();
  if (noviceAvailable()) renderNovice();
  if (typeof renderModeStudio === "function") renderModeStudio();
}

function selectContext(track, kart) {
  if (track === S.track && kart === S.kart) return;
  S.selection++;
  S.track = track; S.kart = kart;
  localStorage.setItem("panel.track", track);
  localStorage.setItem("panel.kart", String(kart));
  S.d = null; S.progressZoom = 1; S.colors = {}; S.notes = []; S.borrow = null; S.fromFirst = false; S.replay = null; S.lap = 0; S.cursor = null; S.progressHover = null;
  S.traceKey = ""; S.traceRequest++; S.ai = S.own = null;
  S.custom = freshCustom(); S.hidden = new Set();  // another map or kart: its own jobs, and no setting carried over unseen
  if ($("#newTaskPage").contains(document.activeElement)) document.activeElement.blur();
  $("#train").classList.add("taskLoading");
  put("train", `<div class="taskLoading" role="status">${esc(S.o?.maps.find(m => m.track === track)?.name || track)} · ${esc(kartName())} 불러오는 중…</div>`);
  put("custom", "");
  setView("new");
  refresh();
}

function maybeAlertWorkerUnavailable() {
  if (!S.o?.localOnly) {
    S.workerAlerted = false;
    return;
  }
  if (S.o?.serviceStartup?.state === "starting") {
    S.workerAlerted = false;
    return;
  }
  const online = panelMachines(S.o).some(machine => machine.approved && machine.online);
  if (online) {
    S.workerAlerted = false;
    return;
  }
  if (S.workerAlerted) return;
  S.workerAlerted = true;
  if (typeof alert === "function") {
    alert("로컬 워커를 현재 사용할 수 없어 훈련 작업을 시작할 수 없습니다.\n\n'서비스 진단'을 열어 백그라운드 서비스를 시작하거나 로컬 워커 상태를 확인하세요.");
  }
}

let refreshRequest = 0, appliedRefresh = 0, appliedOverview = 0;
let refreshInFlight = null, refreshQueued = false, refreshDebounceTimer = null;
function scheduleDebouncedRefresh(delayMs = 200) {
  if (refreshDebounceTimer) clearTimeout(refreshDebounceTimer);
  refreshDebounceTimer = setTimeout(() => {
    refreshDebounceTimer = null;
    void refresh({ background: true });
  }, delayMs);
}
async function refresh(opts = {}) {
  if (refreshInFlight) {
    if (!opts.background) refreshQueued = true;
    return refreshInFlight;
  }
  const run = (async () => {
  const selection = S.selection, request = ++refreshRequest;
  const { track, kart } = S;
  const taskSetup = isTaskSetupView();
  const stale = () => selection !== S.selection || request < appliedRefresh;
  try {
    const curRace = taskRaceNow();
    const raceQuery = new URLSearchParams({ mode: curRace.mode, speedVersion: curRace.speedVersion,
      speedTier: curRace.speedTier, ...(curRace.build ? { build: curRace.build } : {}),
      ...(curRace.pet ? { pet: String(curRace.pet) } : {}) });
    let o = await get(taskSetup ? `/api/overview?kart=${kart}&${raceQuery}` : "/api/overview");
    if (stale() || request < appliedOverview) return;
    if (taskSetup && (!S.staticCatalog || S.staticCatalog.version !== o.staticVersion)) {
      const catalog = await get("/api/static");
      if (stale() || request < appliedOverview) return;
      if (catalog.version !== o.staticVersion) throw new Error("트랙 데이터를 업데이트 중입니다. 잠시 후 새로고침하세요");
      S.staticCatalog = catalog;
    }
    if (taskSetup) {
      const dynamic = new Map((o.maps || []).map(row => [row.track.toLowerCase(), row]));
      const staticKeys = new Set(S.staticCatalog.maps.map(row => row.track.toLowerCase()));
      o = {...o, karts: S.staticCatalog.karts, maps: S.staticCatalog.maps.map(row => ({...row,
        ...(dynamic.get(row.track.toLowerCase()) || {best:null,bestOld:false,active:false,trainedAny:false,activeAny:false,ran:false,own:null})}))};
      for (const [key, row] of dynamic) {
        if (row.ran && !staticKeys.has(key)) o.maps.push(row);
      }
    } else {
      o = {...o, maps: [], karts: []};
    }
    if (stale() || request < appliedOverview) return;
    appliedOverview = request;
    S.o = o; S.overviewKart = kart;
    if (o.panelSettings && Number.isFinite(Number(o.panelSettings.progressIntervalMs))) {
      applyPanelSettings(o.panelSettings);
    }
    if (Array.isArray(o.activeJobs)) {
      if (!S.liveProgress) S.liveProgress = {};
      if (!S.liveHeatmapRanges) S.liveHeatmapRanges = {};
      const activeNames = new Set();
      for (const job of o.activeJobs) {
        activeNames.add(job.name);
        if (job.live) S.liveProgress[job.name] = job.live;
        else delete S.liveProgress[job.name];
      }
      for (const key of Object.keys(S.liveProgress)) {
        if (!activeNames.has(key)) delete S.liveProgress[key];
      }
      for (const key of Object.keys(S.liveHeatmapRanges)) {
        if (!activeNames.has(key)) delete S.liveHeatmapRanges[key];
      }
      scheduleLiveProgressPoll();
    }
    notifyJobChanges(o.jobs || []);
    if (!fastRefreshTimer && (o.activeJobs || []).some(j => j.status === "stopping" || j.status === "queued")) {
      scheduleFastRefresh(4, 1000);
    }
    renderOverview();
    maybeAlertWorkerUnavailable();
    if (!S.environment) {
      S.environment = {state: "checking", items: []};
      renderChecks();
      setTimeout(refreshEnvironment, 0);
    }
    if (taskSetup && S.d) { renderTrain(); renderCustom(); }
    const selectedTrack = taskSetup ? (o.maps.some(m => m.track === track && m.trainable) ? track : o.maps.find(m => m.trainable)?.track) : null;
    const d = selectedTrack ? await get(`/api/map?track=${encodeURIComponent(selectedTrack)}&kart=${kart}&repeat=${taskRepeatNow()}&${raceQuery}`) : null;
    if (stale()) return;
    appliedRefresh = request;
    if (selectedTrack && track !== selectedTrack) {
      S.track = selectedTrack;
      S.taskDraft = { ...defaultTaskDraft(selectedTrack, kart), ...S.taskDraft, track: selectedTrack, kart };
      localStorage.setItem("panel.track", selectedTrack);
    }
    if (d) {
      // The panel program may be older than this page: its window was not restarted after the page was updated.
      // It sends none of what 고급 훈련 설정 needs, and the page says so instead of breaking.
      d.outdated = !d.knobs;
      d.knobs ??= []; d.switches ??= []; d.gauge ??= 0; d.recent ??= 10;
      // A running panel may still advertise the old limit until its Python process restarts.
      for (const knob of d.knobs) if (knob.name === "--mini-boost-reward") {
        knob.high = Math.min(knob.high, 50);
        knob.help = "순간 부스터 발동 시 부여하는 진행도(m). 최대 50, 0은 미사용";
      }
      for (const job of d.jobs) Object.assign(job, { recent: { median: null, finished: 0, races: 0 }, settings: {}, switches: [], init: "", start: null, last: false, ...job });
    }
    if (taskSetup) S.d = d;
    if (taskSetup && !d) { $("#train").classList.add("taskLoading"); put("train", '<div class="taskLoading" role="status">훈련 가능한 트랙이 없습니다.</div>'); }
    for (const task of [...o.tasks, ...(o.driverUpdates || [])]) if (task.state !== "running" && !S.told.has(task.id)) {
      S.told.add(task.id);
      if (Date.now() / 1000 - (task.ended || 0) < 60) {
        note(task.state === "done", task.text || task.title);
        if (taskSetup && task.state === "done" && task.key[0] === "replay" && task.key[1] === selectedTrack && task.key[2] === kart) {
          S.replay = null; S.traceKey = "";
        }
      }
    }
    $("#offline")?.remove();
    renderAll();
  } catch (error) {
    if (stale()) return;
    if (taskSetup && !S.d) { $("#train").classList.add("taskLoading"); put("train", '<div class="taskLoading" role="status">트랙 불러오기 실패, 자동으로 다시 시도하는 중…</div>'); }
    if (!$("#offline")) {
      const banner = document.createElement("div");
      banner.id = "offline"; banner.className = "toast bad";
      banner.textContent = `패널 데이터 불러오기 실패: ${error.message || error}. 페이지가 자동으로 다시 시도합니다. 문제가 계속되면 start 콘솔 창의 오류 메시지를 확인하세요.`;
      $("#toasts").append(banner);
    }
  }
  })();
  refreshInFlight = run;
  try {
    return await run;
  } finally {
    if (refreshInFlight === run) refreshInFlight = null;
    if (refreshQueued) {
      refreshQueued = false;
      void refresh();
    }
  }
}

document.addEventListener("click", event => {
  const histBox = event.target?.closest?.("input[data-history-select]");
  if (histBox) {
    toggleHistoryJobSelection(histBox.dataset.historySelect, Boolean(histBox.checked), Boolean(event.shiftKey));
    return;
  }
  if (typeof handleModeClick === "function" && handleModeClick(event)) return;
  const inboxFilterBtn = event.target.closest("[data-inbox-filter]");
  if (inboxFilterBtn) { setInboxFilter(inboxFilterBtn.dataset.inboxFilter); return; }
  const viewTab = event.target.closest("[data-view][role=tab]");
  if (viewTab) { setView(viewTab.dataset.view); return; }
  const taskLevel = event.target.closest("button[data-task-level]");
  if (taskLevel) { setTaskLevel(taskLevel.dataset.taskLevel, true); return; }
  const presetChoice = event.target.closest("[data-novice-preset]");
  if (presetChoice) { setNovicePreset(presetChoice.dataset.novicePreset); return; }
  const mapCategory = event.target.closest("[data-map-category]");
  if (mapCategory) {
    S.mapPickerCategory = mapCategory.dataset.mapCategory;
    renderMapPicker(true);
    return;
  }
  const kartCategory = event.target.closest("[data-kart-category]");
  if (kartCategory) {
    S.kartPickerCategory = kartCategory.dataset.kartCategory;
    renderKartPicker(true);
    return;
  }
  const pickerTrack = event.target.closest("[data-picker-track]");
  if (pickerTrack) {
    if (pickerTrack.disabled || pickerTrack.getAttribute?.("aria-disabled") === "true") return;
    S.mapPickerDraft = pickerTrack.dataset.pickerTrack;
    renderMapPicker();
    return;
  }
  const pickerKart = event.target.closest("[data-picker-kart]");
  if (pickerKart) {
    S.kartPickerDraft = Number(pickerKart.dataset.pickerKart);
    renderKartPicker();
    return;
  }
  const workerCard = event.target.closest(".machine[data-worker]");
  if (workerCard && !panelMachines(S.o).find(machine => machine.name === workerCard.dataset.worker)?.online) return;
  if (!event.target.closest(".jobMore")) for (const menu of document.querySelectorAll(".jobMore[open]")) menu.open = false;
  if (event.target.closest(".machine details")) return;
  if (event.target.closest('select[data-act="worker-slots"]')) return;
  const target = event.target.closest("button, [data-machine], [data-position-id]");
  if (!target) return;
  const data = target.dataset;
  if (data.act) {
    event.stopPropagation();
    if (target.disabled || (target.closest("#detail") && !S.d)) return;
    const track = S.track, name = S.d ? S.d.name : track;
    const calls = {
      "services-stop": () => act(target, { action: "services-stop" }, "작업 분배기와 로컬 워커를 중지할까요? 진행 중인 로컬 훈련은 저장 후 결과를 회수하며 대기열 작업은 유지됩니다. 패널과 오프라인 주행은 계속 실행됩니다."),
      "services-start": () => act(target, { action: "services-start" }),
      launch: () => act(target, { action: "launch", what: data.what }),
      "live-stop": () => act(target, { action: "live-stop" }, "게임 본체와 AI 드라이버 서비스를 종료할까요? 현재 게임 페이지가 응답을 중지하며 저장되지 않은 주행 기록이 중단됩니다."),
      "live-restart": () => act(target, { action: "live-restart" }, "게임 본체와 AI 드라이버 서비스를 재시작할까요? 현재 게임 페이지 연결이 끊기며 최신 AI 드라이버를 다시 패키징해 불러옵니다."),
      "driver-update-all": () => updateDriver(),
      "worker-environment": () => act(target, { action: "worker-environment", machine: data.name }),
      start: () => {
        const ph = resolveTrainPhase(getTrainPhaseId(), getTrainPrecisionPref(), getTrainRatioOverride());
        const criticLoss = taskCriticLossNow();
        const hlRange = isHlGaussCriticLoss(criticLoss) ? taskHlGaussRangePayload() : {};
        const popartReset = criticLoss === "hl_gauss_popart" ? popartResetNow() : "auto";
        const minRepressTicks = taskMinRepressTicks();
        return act(target, { action: "start", track, machine: S.machine, hours: S.hours.start, kart: S.kart,
                             repeat: taskRepeatNow(), ...taskRaceNow(),
                             ...(criticLoss !== "mse" ? { criticLoss, ...hlRange } : {}),
                             ...(criticLoss === "hl_gauss_popart" && popartReset !== "auto" ? { criticPopartReset: popartReset } : {}),
                             ...(minRepressTicks !== null ? { minRepressTicks } : {}),
                             bf16: ph.bf16, ...(ph.minibatch ? { minibatch: ph.minibatch } : {}), ...(ph.lr != null ? { lr: ph.lr } : {}),
                             ...(S.singleArch && S.singleArch !== "mlp_82" ? { arch: S.singleArch } : {}) },
          (S.d && S.d.jobs.some(job => jobAtSelection(job) && job.model && job.best != null) ? `${name} (이 카트)는 이미 기록이 있습니다. 1단계를 다시 실행하면 처음부터 새로 훈련하므로 보통 2단계를 바로 실행하면 됩니다.\n그래도 ` : "")
          + `로컬에서 [${name}] · ${kartName()} 1단계 훈련을 시작할까요? (${S.hours.start}시간, ${taskRaceLabel()}, ${taskFrequencyNow()} Hz, 크리틱: ${taskCriticLossLabel()})\n프리셋: ${ph.phase.label}\n${phaseSummaryText(ph)}`);
      },
       next: () => {
        const ph = resolveTrainPhase(getTrainPhaseId(), getTrainPrecisionPref(), getTrainRatioOverride());
        const criticLoss = taskCriticLossNow();
        const hlRange = isHlGaussCriticLoss(criticLoss) ? taskHlGaussRangePayload() : {};
        const popartReset = criticLoss === "hl_gauss_popart" ? popartResetNow() : "auto";
        const minRepressTicks = taskMinRepressTicks();
        return act(target, { action: "next", track, machine: S.machine, hours: S.hours.next, kart: S.kart,
                             borrow: S.borrow, fromFirst: S.fromFirst ? S.d.latestFirst.name : null, repeat: taskRepeatNow(), ...taskRaceNow(),
                             ...(criticLoss !== "mse" ? { criticLoss, ...hlRange } : {}),
                             ...(criticLoss === "hl_gauss_popart" && popartReset !== "auto" ? { criticPopartReset: popartReset } : {}),
                             ...(minRepressTicks !== null ? { minRepressTicks } : {}),
                             bf16: ph.bf16, ...(ph.minibatch ? { minibatch: ph.minibatch } : {}), ...(ph.lr != null ? { lr: ph.lr } : {}) },
          `로컬에서 [${name}] · ${kartName()} 2단계 이어서 훈련을 시작할까요? (${S.hours.next}시간, ${taskRaceLabel()}, ${taskFrequencyNow()} Hz, 크리틱: ${taskCriticLossLabel()})\n프리셋: ${ph.phase.label}\n${phaseSummaryText(ph)}`
            + (S.fromFirst ? `\n이 카트의 가장 최근 1단계 결과(${S.d.latestFirst.name})에서 이어갑니다.` :
               S.borrow !== null ? `\n${S.d.borrowable.find(k => k.id === S.borrow)?.name || `카트 ${S.borrow}`}의 주행 라인을 시작점으로 참고합니다 (주행법만 참고하며 기록은 현재 카트 물리로 새로 훈련됩니다).` : ""));
      },
      stop: () => act(target, { action: "stop", job: data.job }, `${data.job} 작업을 중지할까요? 지금까지 훈련된 모델은 보존됩니다.`),
      extend: () => openExtendDialog(target, data.job),
      replay: () => act(target, { action: "replay", track, kart: S.kart, repeat: taskRepeatNow(), ...taskRaceNow() }),
      probe: () => act(target, { action: "probe", track, kart: S.kart, repeat: taskRepeatNow(), ...taskRaceNow() },
        `${kartName()}(으)로 [${name}]의 최근 1단계 훈련 체크포인트 진단 주행을 실행할까요? 리플레이는 최장 진행 거리 확인용이며 최단 기록에는 반영되지 않습니다.`),
      "probe-delete": () => act(target, { action: "probe-delete", track, kart: S.kart, repeat: taskRepeatNow(), ...taskRaceNow() },
        `[${name}]의 ${kartName()} 진단 리플레이를 삭제할까요? 일반 AI 리플레이나 훈련 체크포인트에는 영향이 없습니다.`),
      restore: () => act(target, { action: "restore", track }, `게임 내 [${name}] 기록을 내 원래 기록으로 복원할까요?`),
      custom: () => customSubmit(target, track, name),
      "task-custom": () => customSubmit(target, track, name),
      "custom-refresh": () => refreshTrainingLists(),
      "borrow-refresh": () => refreshTrainingLists(),
      "custom-reset": () => { localStorage.removeItem("panel.fastLidar"); localStorage.removeItem("panel.popartSigma"); localStorage.removeItem("panel.popartReset"); S.custom = { ...freshCustom(), machine: S.custom.machine, phase: "stage1", ratioDivisor: null, phaseInitialized: false }; if (typeof renderTaskPickers === "function") renderTaskPickers(); renderCustom(); },
      "custom-preset-load": () => { const sel = selectedCustomPreset(); if (sel) applyCustomPreset(sel); },
      "custom-preset-refresh": () => loadCustomPresets(true),
      "custom-preset-save": () => saveCustomPresetAction(),
      "custom-preset-delete": () => deleteCustomPresetAction(),
      "custom-preset-restore": () => restoreBuiltinCustomPresetsAction(),
      "custom-preset-chain-open": () => openPresetChainDialog(),
      "custom-ksv-pick": () => $("#customKsvFile")?.click(),
      "custom-shortcut-refresh": () => loadShortcutStarts(S.track, true),
      "custom-ksv-clear": () => {
        S.custom.ksvRef = null;
        delete S.custom.values["--ksv-time-reward"];
        delete S.custom.values["--ksv-route-reward"];
        renderCustom();
      },
      "positions-retry": () => loadCourse(true),
      "positions-clear": () => {
        for (const flag of [...POSITION_FLAGS, "--local-wall-penalty"]) delete S.custom.values[flag];
        S.custom.pick = "--start-section"; renderPositions(); customNote();
      },
      "positions-flip": () => { S.flip = !S.flip; localStorage.setItem("panel.flip", S.flip ? "1" : "0"); renderPositions(); drawCompare(); },
      "continue-open": () => openContinue(data.job, data.mode),
      "continue-close": () => closeContinue(),
      "continue-confirm": () => submitContinue(target),
      "coach-open": () => openCoachSettings(),
      "coach-close": () => $("#coachDialog").close(),
      "coach-save": () => saveCoachSettings(target),
      "coach-test": () => saveCoachSettings(target, { test: true }),
      "coach-clear": () => confirm("이 컴퓨터에서 API Key를 삭제할까요?") && saveCoachSettings(target, { clearKey: true }),
      "coach-ask": () => nextAskCoach(data.force === "1"),
      "coach-copy-prompt": () => nextExportCoachPrompt("copy"),
      "coach-export-prompt": () => nextExportCoachPrompt("export"),
      "novice-coach-toggle": () => toggleNoviceCoach(),
      "custom-like": () => customCopy(data.job, true),
      lineage: () => openLineage(data.job),
      "lineage-close": () => { S.lineage = null; $("#lineageDialog").close(); },
      "update-guide": () => openUpdateGuide(),
      "update-guide-close": () => $("#updateGuideDialog").close(),
      "diagnostics-open": () => openDiagnostics(),
      "diagnostics-close": () => closeDiagnostics(),
      "replays-refresh": () => loadReplays(true),
      "replay-open": () => openReplay(data.replay),
      "replay-delete": () => deleteReplay(data.replay),
      "replay-close": () => closeReplay(),
      "maps-open": () => openMaps(),
      "appearance-open": () => openAppearance(),
      "appearance-close": () => closeAppearance(),
      "panel-settings-open": () => openPanelSettings(),
      "panel-settings-close": () => closePanelSettings(),
      "panel-settings-save": () => savePanelSettings(),
      "panel-settings-preset": () => selectProgressIntervalPreset(Number(data.ms)),
      "replay-job": () => act(target, { action: "replay", track, kart: Number(data.kart), job: data.which === "last" ? data.job + ":last" : data.job }),
      "transfer-open": () => openTransfer(data.job || null),
      "transfer-close": () => $("#transferDialog").close(),
      "transfer-tab": () => transferTab(data.tab),
      diagnostics: () => { window.location.href = "/api/diagnostics"; },
      "environment-repair": () => fetch("/api/environment-repair", {method: "POST"}).then(() => note(true, "복구 창을 열었습니다. 완료 후 환경 검사를 새로고침하세요."), () => note(false, "복구 창을 열지 못했습니다. 프로젝트 폴더에서 setup.bat을 직접 실행하세요.")),
      "export-model": () => downloadModel(target),
      "export-vizbin": () => downloadVizbin(target),
      "export-keys": () => downloadKeys(target),
      "critic-trace-eval": () => runCriticTraceEval(target),
      "export-critic": () => downloadCriticData(target),
      "export-critic-obs": () => downloadCriticObs(target),
      "export-ai-bundle": () => downloadAiBundle(target),
      "import-model": () => $("#importModelFile").click(),
      "choose-trajectory": () => $("#importTrajectoryFile").click(),
      "convert-ksv": () => convertTrajectory(data.mode),
      "fingering-file": () => downloadFingering(data.mode),
      "ksv-best": () => exportBestKsv(target),
      "evolution-merge": () => openEvolution(data.job),
      "evolution-watch": () => mergeEvolution(S.evolution?.job, data.count),
      "evolution-close": () => closeEvolution(),
      "task-map-open": () => openPicker("#mapPickerDialog"),
      "task-kart-open": () => openPicker("#kartPickerDialog"),
      "picker-close": () => closePicker(),
      "map-picker-confirm": () => confirmMapPicker(),
      "kart-picker-confirm": () => confirmKartPicker(),
      "kart-mobile-tab": () => setKartMobileTab(data.tab),
      "build-reset": () => resetKartBuild(),
      "build-parts-best": () => bestKartBuildParts(),
      "analysis-job": () => openAnalysis(data.job),
      "job-trash-open": () => openTrashJobDialog(data.job),
      "job-trash-batch-open": () => openBatchTrashDialog(),
      "inbox-open": () => openInboxDialog(),
      "inbox-close": () => closeInboxDialog(),
      "inbox-clear": () => clearInboxNotes(),
      "history-clear-selection": () => clearHistorySelection(),
      "trash-manager-open": () => openTrashManager(),
      "trash-manager-close": () => closeTrashManager(),
      "trash-manager-refresh": () => loadTrashItems(),
      "trash-item-restore": () => restoreTrashItem(data.trashId),
      "trash-item-delete": () => openDeleteTrashItemDialog(data.trashId, data.job),
      "trash-empty-open": () => openEmptyTrashDialog(),
      "trash-confirm-ok": () => confirmTrashAction(),
      "trash-confirm-cancel": () => closeTrashDialog(),
      "analysis-retry": () => openAnalysis(data.job),
      "analysis-replay": () => startAnalysisReplay(),
      "analysis-replay-refresh": () => startAnalysisReplay(true),
      "analysis-partial-replay": () => startPartialReplay(String(data.source || "last"), data.force === "1"),
      "analysis-close": () => closeAnalysis(),
      "analysis-next": () => { closeAnalysis(); openContinue(data.job, coachReady() ? "coach" : "same"); },
      "speed-help-open": () => openSpeedHelp(),
      "speed-help-close": () => closeSpeedHelp(),
      "novice-start": () => noviceStart(target),
      "novice-again": () => noviceStart(target, data.plan),
      "novice-stop": () => novicePlanAction(target, "autopilot-stop", data.plan),
      "novice-resume": () => novicePlanAction(target, "autopilot-resume", data.plan),
      "novice-dismiss": () => novicePlanAction(target, "autopilot-dismiss", data.plan),
      "novice-watch": () => noviceWatch(data.job),
    };
    calls[data.act]?.();
  } else if (data.nextFrom || data.nextMode) {
    nextChoose(data.nextFrom ? "from" : "mode", data.nextFrom || data.nextMode);
  } else if (data.coachProvider) {
    coachPickProvider(data.coachProvider);
  } else if (data.pickPosition) {
    S.custom.pick = data.pickPosition; renderPositions();
  } else if (data.positionId != null) {
    choosePosition(Number(data.positionId));
  } else if (data.track) {
    selectContext(data.track, S.kart); window.scrollTo({ top: 0, behavior: "smooth" });
  } else if (data.kart != null) {
    selectContext(S.track, Number(data.kart));
  } else if (data.machine) {
    S.machine = data.machine; renderTrain();
  } else if (data.hide) {
    S.hidden.has(data.hide) ? S.hidden.delete(data.hide) : S.hidden.add(data.hide);
    renderJobs(); drawProgress();
  } else if (data.hideAll != null) {
    for (const job of visibleJobs()) data.hideAll === "1" ? S.hidden.add(job.name) : S.hidden.delete(job.name);
    renderJobs(); drawProgress();
  } else if (data.jobFilter) {
    S.jobFilter = data.jobFilter;
    localStorage.setItem("panel.jobFilter", S.jobFilter);
    S.progressHover = null;
    renderTaskFilters(); renderActiveJobs(); renderGlobalTasks(); renderJobs(); drawProgress();
  } else if (data.lap != null) {
    S.lap = +data.lap; renderCompareHead(); drawCompare();
  } else if (data.progressZoom) {
    if (data.progressZoom === "reset") S.progressZoom = 1;
    else S.progressZoom = Math.min(8, Math.max(.5, S.progressZoom * (data.progressZoom === "in" ? 1.2 : 1 / 1.2)));
    drawProgress();
  } else if (data.toggle === "flip") {
    S.flip = !S.flip; localStorage.setItem("panel.flip", S.flip ? "1" : "0"); renderPositions(); drawCompare();
  } else if (data.open === "web") {
    const host = location.hostname || "127.0.0.1";
    window.open(`http://${host}:${S.o.webPort}/`, "_blank");
  } else if (data.open === "live") {
    // The game as it is. "live-ai" is the same page opened for AI driving (live-hook.ts AI_PAGE): the 驾驶모드
    // panel and the AI driver list are on it, and a driver or a recording may take the wheel.
    const host = location.hostname || "127.0.0.1";
    window.open(`http://${host}:${S.o.livePort}/`, "_blank");
  } else if (data.open === "live-ai") {
    const host = location.hostname || "127.0.0.1";
    window.open(`http://${host}:${S.o.livePort}/?ai`, "_blank");
  } else if (data.open === "worker-monitor") {
    const machine = panelMachines(S.o).find(machine => machine.name === data.name);
    if (target.disabled || !machine?.online) return;
    const url = workerMonitorUrl(machine);
    if (url) window.open(url, "_blank", "noopener,noreferrer");
  }
});
document.addEventListener("input", event => {
  if (typeof handleModeInput === "function" && handleModeInput(event)) return;
  if (event.target.id === "kartPickerSearch") { renderKartPicker(true); }
  else if (event.target.id === "mapPickerSearch") { renderMapPicker(true); }
  else if (event.target.dataset.hours) { S.hours[event.target.dataset.hours] = Math.min(Math.max(parseFloat(event.target.value) || 1, 0.1), 24); syncTaskPrimary(); }
  else if (event.target.dataset.extendJob) { extendHoursStore()[event.target.dataset.extendJob] = event.target.value; }
  else if (event.target.id === "customHlGaussRatio") { applyHlGaussRatio(event.target.value); }
  else if (event.target.dataset.knob) {
    const knobName = event.target.dataset.knob;
    S.custom.values[knobName] = event.target.value;
    if (knobName === "--critic-bins") {
      S.custom.hlGaussStep = "";
      S.custom.criticBinsDirty = true;
      S.custom.criticBinsFromCheckpoint = false;
      S.custom.criticBinsNotice = "";
      const ratioInput = $("#customHlGaussRatio");
      if (ratioInput) ratioInput.value = "";
    } else if ((knobName === "--critic-vmin" || knobName === "--critic-vmax") && String(S.custom.hlGaussStep ?? "").trim() !== "") {
      applyHlGaussRatio(S.custom.hlGaussStep);
      return;
    }
    customNote();
  }
  else if (event.target.id === "customHours") { S.custom.hours = parseFloat(event.target.value); syncTaskPrimary(); }
  else if (event.target.id === "customTag") S.custom.tag = event.target.value.trim();
  else if (event.target.id === "customShortcutStartProb") {
    ensureShortcutStartState();
    S.custom.shortcutStartProb = event.target.value;
    const active = Boolean(S.custom.shortcutStart && Number.isFinite(Number(event.target.value)) && Number(event.target.value) > 0);
    event.target.closest(".field")?.classList.toggle("changed", active);
    $("#customShortcutStartSelect")?.closest(".field")?.classList.toggle("changed", active);
    customNote();
  }
  else if (event.target.id === "continueHours") $("#continueHoursOut").textContent = hoursText(event.target.value);
  else if (event.target.id === "evolutionCount" && S.evolution) { S.evolution.countInput = event.target.value; S.evolution.userEdited = true; renderEvolutionDialog(); }
  else if (event.target.dataset.coachField && event.target.dataset.coachField !== "apiKey" && S.coachForm) S.coachForm[event.target.dataset.coachField] = event.target.value.trim();
});
document.addEventListener("keydown", event => {
  if (event.target.id === "evolutionCount" && event.key === "Enter" && S.evolution && !S.evolution.busy) {
    event.preventDefault();
    const st = evolutionCountState(S.evolution);
    if (st.valid) mergeEvolution(S.evolution.job, st.parsed);
    return;
  }
  if (event.target.matches("[data-view][role=tab]") && ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    const index = PAGE_VIEWS.indexOf(S.view), next = event.key === "Home" ? 0 : event.key === "End" ? PAGE_VIEWS.length - 1 : (index + (event.key === "ArrowRight" ? 1 : PAGE_VIEWS.length - 1)) % PAGE_VIEWS.length;
    setView(PAGE_VIEWS[next], true); return;
  }
  if (event.target.matches('[role="tab"][data-tab]') && ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
    event.preventDefault(); transferTab(event.key === "Home" ? "model" : event.key === "End" ? "keys" : S.transferTab === "model" ? "keys" : "model", true); return;
  }
  const position = event.target.closest("[data-position-id]");
  if (position && ["Enter", " "].includes(event.key)) { event.preventDefault(); choosePosition(Number(position.dataset.positionId)); }
  if (event.target.matches("[data-machine]:not(select)") && ["Enter", " "].includes(event.key)) { event.preventDefault(); event.target.click(); }
  if (event.key === "Escape") for (const menu of document.querySelectorAll(".jobMore[open]")) menu.open = false;
});
document.addEventListener("change", event => {
  if (typeof handleModeChange === "function" && handleModeChange(event)) return;
  if (event.target.matches?.('select[data-act="worker-slots"]')) { changeWorkerSlots(event.target); return; }
  if (["mapPickerItem", "mapPickerSpeed"].includes(event.target.id)) { renderMapPicker(true); }
  else if (event.target.dataset?.build) { const field = event.target.dataset.build, value = event.target.value; event.target.blur(); changeKartBuild(field, value); }
  else if (event.target.id === "bestKsvJob") { S.transferJob = event.target.value; event.target.blur(); renderKsvTools(); }
  else if (event.target.matches?.("[data-history-select-all]")) {
    toggleAllHistorySelection(Boolean(event.target.checked));
  }
  else if (event.target.dataset?.extendJob) {
    const norm = normalizeExtendHours(event.target.value);
    const formatted = norm != null ? norm.toFixed(2) : EXTEND_DEFAULT_HOURS;
    event.target.value = formatted;
    extendHoursStore()[event.target.dataset.extendJob] = formatted;
  }
  else if (event.target.id === "taskFreqSelect") { setTaskFrequency(event.target.value); event.target.blur(); refreshTrainingLists(); }
  else if (event.target.id === "taskPetSelect") { setTaskPet(event.target.value); event.target.blur(); refreshTrainingLists(); }
  else if (event.target.id === "taskCriticLossSelect") { setTaskCriticLoss(event.target.value); event.target.blur(); }
  else if (event.target.id === "customPopartSigmaSelect") {
    const raw = Number(event.target.value);
    const sigma = POPART_SIGMA_OPTIONS.includes(raw) ? raw : 5;
    S.custom.popartSigma = sigma;
    localStorage.setItem("panel.popartSigma", String(sigma));
    if (String(S.custom.hlGaussStep ?? "").trim() !== "") applyHlGaussRatio(S.custom.hlGaussStep);
    const vminEl = document.querySelector('#custom [data-knob="--critic-vmin"]');
    const vmaxEl = document.querySelector('#custom [data-knob="--critic-vmax"]');
    if (vminEl) {
      vminEl.value = String(-sigma);
      const hint = vminEl.closest(".field")?.querySelector("span");
      if (hint) hint.textContent = `±${sigma}σ 프리셋으로 자동 설정됨 (z-점수 범위)`;
    }
    if (vmaxEl) {
      vmaxEl.value = String(sigma);
      const hint = vmaxEl.closest(".field")?.querySelector("span");
      if (hint) hint.textContent = `±${sigma}σ 프리셋으로 자동 설정됨 (z-점수 범위)`;
    }
    event.target.closest(".field")?.classList.toggle("changed", sigma !== 5);
    if (typeof renderTaskPickers === "function") renderTaskPickers();
    customNote();
  }
  else if (event.target.id === "customPopartResetSelect") {
    const raw = String(event.target.value || "auto").trim();
    const mode = POPART_RESET_OPTIONS.some(opt => opt.value === raw) ? raw : "auto";
    S.custom.popartReset = mode;
    localStorage.setItem("panel.popartReset", mode);
    const hint = $("#customPopartResetHint");
    if (hint) hint.textContent = popartResetHintText(mode);
    event.target.closest(".field")?.classList.toggle("changed", mode !== "auto");
    customNote();
  }
  else if (event.target.id === "taskMinRepressSelect") { setTaskMinRepress(event.target.value); event.target.blur(); }
  else if (event.target.id === "taskModeSelect" || event.target.id === "taskSpeedSelect") {
    const race = taskRaceNow();
    const mode = event.target.id === "taskModeSelect" ? event.target.value : race.mode;
    const speed = event.target.id === "taskSpeedSelect" ? event.target.value : `${race.speedVersion}:${race.speedTier}`;
    setTaskRace(mode, speed);
    event.target.blur();
    refreshTrainingLists();
  }
  else if (event.target.id === "importModelFile") { importModel(event.target.files[0]); }
  else if (event.target.id === "importBaseModelFile") { if (typeof importBaseModel === "function") importBaseModel(event.target.files[0]); }
  else if (event.target.id === "importTrajectoryFile") { renderKsvFile(); checkFingering(); }
  else if (event.target.id === "customKsvFile") { const file = event.target.files[0]; event.target.value = ""; if (file) uploadKsvReference(file); }
  else if (event.target.id === "customShortcutStartSelect") {
    ensureShortcutStartState();
    const chosen = String(event.target.value || "").trim();
    S.custom.shortcutStart = chosen;
    const curProb = Number(S.custom.shortcutStartProb);
    if (chosen) {
      if (!Number.isFinite(curProb) || curProb <= 0) {
        S.custom.shortcutStartProb = "0.4";
        const probEl = $("#customShortcutStartProb");
        if (probEl) probEl.value = "0.4";
      }
    } else {
      S.custom.shortcutStartProb = "0";
      const probEl = $("#customShortcutStartProb");
      if (probEl) probEl.value = "0";
    }
    syncShortcutStartDom();
    customNote();
  }
  else if (event.target.id === "customShortcutStartProb") {
    ensureShortcutStartState();
    S.custom.shortcutStartProb = event.target.value;
    syncShortcutStartDom();
    customNote();
  }
  else if (event.target.id === "replaySelect") { S.replay = event.target.value; event.target.blur(); loadTraces(); }
  else if (event.target.id === "borrowSelect") {
    S.fromFirst = event.target.value === "__latest_first__";
    S.borrow = S.fromFirst || event.target.value === "" ? null : Number(event.target.value);
    event.target.blur(); renderTrain();
  } else if (event.target.id === "customStart" || event.target.id === "customMachine") {
    const isStart = event.target.id === "customStart";
    S.custom[isStart ? "start" : "machine"] = event.target.value;
    if (isStart && !event.target.value && S.custom.criticBinsFromCheckpoint) {
      S.custom.criticBinsFromCheckpoint = false;
      S.custom.criticBinsDirty = false;
      commitCriticBinsValue(S.custom.values["--critic-bins"], { clearIfExact: true });
    }
    event.target.blur(); renderCustom();  // the standard gauge reward, shown in its empty box, follows the start
  } else if (event.target.id === "trainPhaseSelect") {
    S.trainPhase = event.target.value;
    S.trainPrecision = "auto";
    S.trainRatio = null;
    localStorage.setItem("panel.trainPhase", S.trainPhase);
    localStorage.setItem("panel.trainPrecision", "auto");
    localStorage.removeItem("panel.trainRatio");
    event.target.blur(); renderTrain();
  } else if (event.target.id === "trainRatioSelect") {
    const div = Number(event.target.value);
    S.trainRatio = PHASE_BATCH_RATIOS.includes(div) ? div : null;
    if (S.trainRatio != null) localStorage.setItem("panel.trainRatio", String(S.trainRatio));
    else localStorage.removeItem("panel.trainRatio");
    event.target.blur(); renderTrain();
  } else if (event.target.id === "trainPrecisionSelect") {
    S.trainPrecision = event.target.value;
    localStorage.setItem("panel.trainPrecision", S.trainPrecision);
    if (S.trainRatio != null) {
      S.trainRatio = pickAvailableRatio(S.trainPhase || "stage1", S.trainPrecision, S.trainRatio);
      localStorage.setItem("panel.trainRatio", String(S.trainRatio));
    } else {
      S.trainPhase = pickAvailablePhaseId(S.trainPhase || "stage1", S.trainPrecision);
      localStorage.setItem("panel.trainPhase", S.trainPhase);
    }
    event.target.blur(); renderTrain();
  } else if (event.target.id === "customPresetSelect") {
    ensureCustomPresetState();
    S.customPresetId = event.target.value;
    event.target.blur(); renderCustom();
  } else if (event.target.id === "customPhaseSelect") {
    applyCustomPhase(event.target.value, null, null);
    event.target.blur(); renderCustom();
  } else if (event.target.id === "customRatioSelect") {
    const div = Number(event.target.value);
    if (PHASE_BATCH_RATIOS.includes(div)) {
      applyCustomPhase(S.custom.phase || "stage1", Boolean(S.custom.switches["--bf16"]), div);
    }
    event.target.blur(); renderCustom();
  } else if (event.target.id === "customPrecisionSelect") {
    const useBf16 = event.target.value === "bf16";
    if (S.custom.phase && S.custom.phase !== "manual") {
      applyCustomPhase(S.custom.phase, useBf16, S.custom.ratioDivisor ?? null);
    } else if (S.custom.ratioDivisor) {
      applyCustomPhase("manual", useBf16, S.custom.ratioDivisor);
    } else {
      S.custom.switches["--bf16"] = useBf16;
    }
    event.target.blur(); renderCustom();
  } else if (event.target.dataset.knob) {
    const knobName = event.target.dataset.knob;
    S.custom.values[knobName] = event.target.value;
    if (knobName === "--critic-bins") {
      S.custom.criticBinsDirty = false;
      S.custom.criticBinsFromCheckpoint = false;
      commitCriticBinsValue(event.target.value, { clearIfExact: true });
    }
    if (knobName === "--minibatch") { S.custom.phase = "manual"; S.custom.ratioDivisor = null; }
    if (POSITION_FLAGS.includes(knobName)) { event.target.blur(); renderPositions(); }
    customNote();
  } else if (event.target.dataset.switch) {
    S.custom.switches[event.target.dataset.switch] = event.target.checked;
    if (event.target.dataset.switch === "--fast-lidar") {
      localStorage.setItem("panel.fastLidar", event.target.checked ? "1" : "0");
    }
    if (event.target.dataset.switch === "--bf16" && S.custom.phase && S.custom.phase !== "manual") {
      applyCustomPhase(S.custom.phase, event.target.checked);
      renderCustom();
    } else {
      customNote();
    }
  }
});
document.addEventListener("focusout", event => {
  if (event.target?.dataset?.knob !== "--critic-bins") return;
  if (!S.custom?.criticBinsDirty) return;
  S.custom.criticBinsDirty = false;
  S.custom.criticBinsFromCheckpoint = false;
  commitCriticBinsValue(event.target.value, { clearIfExact: true });
  customNote();
});
$("#evolutionDialog").addEventListener("close", () => { S.evolution = null; });
$("#mapPickerDialog").addEventListener("cancel", event => {
  event.preventDefault();
  closePicker();
});
$("#kartPickerDialog").addEventListener("cancel", event => {
  event.preventDefault();
  closePicker();
});
$("#analysisDialog").addEventListener("cancel", event => {
  event.preventDefault();
  closeAnalysis();
});
$("#speedHelpDialog").addEventListener("cancel", event => {
  event.preventDefault();
  closeSpeedHelp();
});
document.addEventListener("toggle", event => {
  if (event.target.matches(".positionPicker")) {
    S.custom.positionsOpen = event.target.open;
    return;
  }
  if (event.target.matches(".runHeatmapDetails")) {
    if (!(S.taskHeatmapDetails instanceof Set)) S.taskHeatmapDetails = new Set();
    const name = event.target.dataset.jobHeatmap;
    if (event.target.open) {
      S.taskHeatmapDetails.add(name);
      void loadAndRenderJobHeatmap(name, false);
    } else {
      S.taskHeatmapDetails.delete(name);
    }
    return;
  }
  if (event.target.matches(".runDetails")) {
    const name = event.target.dataset.jobDetails;
    if (event.target.open) S.taskDetails.add(name);
    else S.taskDetails.delete(name);
    return;
  }
  if (!event.target.matches(".jobMore") || !event.target.open) return;
  for (const menu of document.querySelectorAll(".jobMore[open]")) if (menu !== event.target) menu.open = false;
  positionJobMenu(event.target);
}, true);
window.addEventListener("scroll", () => { for (const menu of document.querySelectorAll(".jobMore[open]")) menu.open = false; }, { passive: true });
window.addEventListener("resize", () => {
  for (const menu of document.querySelectorAll(".jobMore[open]")) menu.open = false;
  if (S.d) { drawProgress(); drawCompare(); }
  if ($("#mapPickerDialog")?.open) renderMapPicker();
  if ($("#kartPickerDialog")?.open) renderKartPicker();
});
// Browsers throttle timers in background tabs. Catch up as soon as the user returns to the panel.
document.addEventListener("visibilitychange", () => { if (!document.hidden) scheduleDebouncedRefresh(); });
window.addEventListener("focus", () => scheduleDebouncedRefresh());
if (typeof ResizeObserver !== "undefined") new ResizeObserver(entries => {
  document.documentElement.style.setProperty("--top-height", entries[0].target.offsetHeight + "px");
}).observe($(".top"));
bindPickerPageNavigation("map", "#mapPickerList");
bindPickerPageNavigation("kart", "#kartPickerList");
async function runCriticTraceEval(button) {
  const job = button?.dataset?.job;
  const which = button?.dataset?.which || "best";
  if (!job) return;
  const origText = button.textContent;
  button.disabled = true;
  button.textContent = "평가 중…";
  note(true, `${job} (${which}.pt) 크리틱 트레이스 평가를 시작했습니다…`);
  try {
    const response = await fetch("/api/critic-trace-eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job, which }),
    });
    const data = await response.json();
    if (!response.ok || !data.ok || !data.trace?.url) throw new Error(data.error || `HTTP ${response.status}`);
    note(true, `${job}: 크리틱 트레이스 생성 완료. 히트맵 분석 탭에서 엽니다.`);
    const frame = $("#heatmapFrame");
    let posted = false;
    if (frame && frame.getAttribute("src")) {
      try {
        const win = frame.contentWindow;
        const doc = win?.document;
        if (win && win.location?.origin === window.location.origin && doc?.readyState === "complete" && doc.getElementById("traceSelect")) {
          setView("heatmap");
          win.postMessage({ type: "heatmap-load-trace", url: data.trace.url }, window.location.origin);
          posted = true;
        }
      } catch {}
    }
    if (!posted) {
      if (frame) frame.setAttribute("src", `/heatmap/?trace=${encodeURIComponent(data.trace.url)}&t=${Date.now()}`);
      setView("heatmap");
    }
  } catch (error) {
    note(false, error.message || String(error));
  } finally {
    button.disabled = false;
    button.textContent = origText;
  }
}
function syncPanelHeatmapModeUi(mode) {
  const next = mode === "2d" ? "2d" : "3d";
  S.heatmapViewMode = next;
  const b3 = $("#panelHeatmapMode3D");
  const b2 = $("#panelHeatmapMode2D");
  if (b3) { b3.classList.toggle("is-active", next === "3d"); b3.setAttribute("aria-selected", String(next === "3d")); }
  if (b2) { b2.classList.toggle("is-active", next === "2d"); b2.setAttribute("aria-selected", String(next === "2d")); }
  const openBtn = $("#heatmapOpenNewBtn");
  if (openBtn) openBtn.setAttribute("href", next === "2d" ? "/heatmap/?mode=2d" : "/heatmap/");
}

function setPanelHeatmapMode(mode) {
  const next = mode === "2d" ? "2d" : "3d";
  syncPanelHeatmapModeUi(next);
  const frame = $("#heatmapFrame");
  if (!frame) return;
  if (!frame.getAttribute("src")) {
    frame.setAttribute("src", `/heatmap/?mode=${next}&t=${Date.now()}`);
    return;
  }
  try {
    frame.contentWindow?.postMessage({ type: "heatmap-set-mode", mode: next }, "*");
  } catch {}
}

$("#panelHeatmapMode3D")?.addEventListener("click", () => setPanelHeatmapMode("3d"));
$("#panelHeatmapMode2D")?.addEventListener("click", () => setPanelHeatmapMode("2d"));
$("#heatmapReloadBtn")?.addEventListener("click", () => {
  const frame = $("#heatmapFrame");
  const mode = S.heatmapViewMode === "2d" ? "2d" : "3d";
  if (frame) frame.setAttribute("src", `/heatmap/?mode=${mode}&t=${Date.now()}`);
});
window.addEventListener("message", event => {
  const msg = event?.data;
  if (msg && msg.type === "heatmap-mode-changed" && (msg.mode === "2d" || msg.mode === "3d")) {
    syncPanelHeatmapModeUi(msg.mode);
  }
});
document.addEventListener("click", event => {
  const tab = event.target?.closest?.("[data-dim-arch]");
  if (!tab) return;
  setDimensionsArch(tab.dataset.dimArch);
});
setView(S.view);
setTaskLevel(S.taskLevel);
if (typeof setTrainMode === "function") setTrainMode(S.trainMode);
if (noviceAvailable()) initNoviceHelp();
renderHeroLoading();
function startCountdownTicker() {
  tickCountdowns();
  setTimeout(startCountdownTicker, 1000);
}
startCountdownTicker();
refresh();
void loadCustomPresets();
setInterval(() => refresh({ background: true }), 5000);

let pendingTrashAction = null;

function formatTrashBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n >= 1024 ** 3) return `${(n / (1024 ** 3)).toFixed(2)} GB`;
  if (n >= 1024 ** 2) return `${(n / (1024 ** 2)).toFixed(1)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

function closeTrashDialog() {
  pendingTrashAction = null;
  const dialog = $("#trashConfirmDialog");
  if (dialog?.open) dialog.close();
}

function openTrashJobDialog(jobName) {
  const dialog = $("#trashConfirmDialog");
  if (!dialog) return;
  const job = (S.o?.jobs || []).find(item => item.name === jobName)
    || allDetailJobs().find(item => item.name === jobName);
  if (job?.active) {
    note(false, "실행 중이거나 대기 중인 작업은 먼저 중지한 뒤 삭제할 수 있습니다.");
    return;
  }
  const mapName = job?.mapName || job?.map || "—";
  const kartName = job?.kartName || (job ? jobKartName(job) : "—");
  const trashPath = S.o?.trash?.path || "webclone/farm/trash";
  pendingTrashAction = { kind: "job", job: jobName };
  $("#trashConfirmTitle").textContent = "모델을 휴지통으로 이동할까요?";
  $("#trashConfirmMeta").textContent = jobName;
  $("#trashConfirmBody").innerHTML = `
    <div class="trashConfirmMeta">
      <div><b>작업명</b><span>${esc(jobName)}</span></div>
      <div><b>트랙</b><span>${esc(mapName)}</span></div>
      <div><b>카트</b><span>${esc(kartName)}</span></div>
    </div>
    <p class="trashConfirmNote">이 작업의 모델 파일과 기록이 <code>${esc(trashPath)}</code> 폴더로 이동되고 목록에서 제거됩니다. 완전히 삭제하기 전까지는 휴지통 폴더에서 보관됩니다.</p>`;
  const okBtn = $("#trashConfirmOk");
  okBtn.disabled = false;
  okBtn.textContent = "휴지통으로 이동";
  if (!dialog.open) dialog.showModal();
}

function openBatchTrashDialog() {
  const dialog = $("#trashConfirmDialog");
  if (!dialog) return;
  const names = visibleHistoryJobNames().filter(name => historySelectionSet().has(name));
  if (!names.length) {
    note(false, "휴지통으로 이동할 작업을 먼저 선택해 주세요.");
    return;
  }
  const trashPath = S.o?.trash?.path || "webclone/farm/trash";
  pendingTrashAction = { kind: "jobs-batch", jobs: names };
  $("#trashConfirmTitle").textContent = `선택한 모델 ${names.length}개를 휴지통으로 이동할까요?`;
  $("#trashConfirmMeta").textContent = `총 ${names.length}개 작업`;
  const preview = names.slice(0, 8).map(n => `<li><code>${esc(n)}</code></li>`).join("");
  const extra = names.length > 8 ? `<li class="dim">… 외 ${names.length - 8}개</li>` : "";
  $("#trashConfirmBody").innerHTML = `
    <ul class="trashBatchList">${preview}${extra}</ul>
    <p class="trashConfirmNote">선택한 ${names.length}개 작업의 모델 파일과 기록이 <code>${esc(trashPath)}</code> 폴더로 이동되고 목록에서 제거됩니다. 휴지통에서 복구하거나 영구 삭제할 수 있습니다.</p>`;
  const okBtn = $("#trashConfirmOk");
  okBtn.disabled = false;
  okBtn.textContent = `${names.length}개 휴지통으로 이동`;
  if (!dialog.open) dialog.showModal();
}

function openEmptyTrashDialog() {
  const dialog = $("#trashConfirmDialog");
  if (!dialog) return;
  const trash = S.o?.trash || { count: 0, bytes: 0, path: "webclone/farm/trash" };
  if (!trash.count) {
    note(false, "휴지통이 이미 비어 있습니다.");
    return;
  }
  pendingTrashAction = { kind: "empty" };
  $("#trashConfirmTitle").textContent = "휴지통을 완전히 비울까요?";
  $("#trashConfirmMeta").textContent = `${trash.count}개 항목 · ${formatTrashBytes(trash.bytes)}`;
  $("#trashConfirmBody").innerHTML = `
    <p class="trashConfirmWarn"><code>${esc(trash.path || "webclone/farm/trash")}</code> 폴더 안의 <b>${trash.count}개 모델(${formatTrashBytes(trash.bytes)})</b>을 영구 삭제합니다. 삭제된 파일은 복구할 수 없습니다.</p>`;
  const okBtn = $("#trashConfirmOk");
  okBtn.disabled = false;
  okBtn.textContent = "영구 삭제";
  if (!dialog.open) dialog.showModal();
}

function formatTrashDate(ts) {
  if (!Number.isFinite(Number(ts)) || Number(ts) <= 0) return "—";
  try {
    return new Date(Number(ts) * 1000).toLocaleString("ko-KR", {
      year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

function closeTrashManager() {
  const dialog = $("#trashManagerDialog");
  if (dialog?.open) dialog.close();
}

async function openTrashManager() {
  const dialog = $("#trashManagerDialog");
  if (!dialog) return;
  if (!dialog.open) dialog.showModal();
  await loadTrashItems();
}

async function loadTrashItems() {
  const body = $("#trashManagerBody");
  const meta = $("#trashManagerMeta");
  const emptyBtn = $("#trashManagerEmptyBtn");
  if (body) body.innerHTML = `<div class="trashEmptyState">휴지통 목록을 불러오는 중…</div>`;
  try {
    const response = await fetch("/api/trash");
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.ok) throw new Error(data.error || `불러오기 실패 (${response.status})`);
    const items = Array.isArray(data.items) ? data.items : [];
    const trash = data.trash || { count: items.length, bytes: 0, path: "webclone/farm/trash" };
    if (meta) {
      meta.textContent = `${items.length}개 항목 · ${formatTrashBytes(trash.bytes)} · ${trash.path || "webclone/farm/trash"}`;
    }
    if (emptyBtn) emptyBtn.disabled = items.length === 0;
    if (!items.length) {
      if (body) body.innerHTML = `<div class="trashEmptyState">휴지통이 비어 있습니다. 삭제한 모델은 영구 삭제 전까지 이곳에서 복구할 수 있습니다.</div>`;
      return;
    }
    if (body) {
      body.innerHTML = `<div class="trashItemList">${items.map(item => `
        <div class="trashItemRow">
          <div class="trashItemInfo">
            <div class="trashItemName">${esc(item.name)}${item.conflict ? `<span class="trashConflictBadge" title="동일한 작업명 또는 파일이 이미 존재합니다">이름 충돌</span>` : ""}</div>
            <div class="trashItemSub">
              ${item.map ? `<span>트랙: <b>${esc(item.map)}</b></span>` : ""}
              <span>삭제 시각: ${esc(formatTrashDate(item.trashedAt))}</span>
              <span>용량: ${esc(formatTrashBytes(item.bytes))}</span>
            </div>
          </div>
          <div class="trashItemBtns">
            <button type="button" class="small" data-act="trash-item-restore" data-trash-id="${esc(item.id)}" ${item.conflict ? "disabled" : ""} title="${item.conflict ? "동일한 이름의 작업이나 파일이 이미 있어 복구할 수 없습니다" : "이 모델과 작업 기록을 원래 위치로 복구합니다"}">복구</button>
            <button type="button" class="small danger" data-act="trash-item-delete" data-trash-id="${esc(item.id)}" data-job="${esc(item.name)}" title="이 항목만 영구 삭제합니다">영구 삭제</button>
          </div>
        </div>
      `).join("")}</div>`;
    }
  } catch (error) {
    if (body) body.innerHTML = `<div class="trashEmptyState">목록 로드 실패: ${esc(error.message)}</div>`;
  }
}

async function restoreTrashItem(trashId) {
  if (!trashId) return;
  try {
    const response = await fetch("/api/trash-restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: trashId }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `복구 실패 (${response.status})`);
    note(true, `${result.name} 모델을 복구했습니다.`);
    await Promise.all([loadTrashItems(), refresh(true)]);
  } catch (error) {
    note(false, `복구 실패: ${error.message}`);
  }
}

function openDeleteTrashItemDialog(trashId, jobName) {
  const dialog = $("#trashConfirmDialog");
  if (!dialog || !trashId) return;
  pendingTrashAction = { kind: "delete-item", id: trashId, job: jobName || trashId };
  $("#trashConfirmTitle").textContent = "이 항목을 영구 삭제할까요?";
  $("#trashConfirmMeta").textContent = jobName || trashId;
  $("#trashConfirmBody").innerHTML = `
    <p class="trashConfirmWarn">휴지통의 <b>${esc(jobName || trashId)}</b> 모델 파일을 영구 삭제합니다. 삭제된 파일은 복구할 수 없습니다.</p>`;
  const okBtn = $("#trashConfirmOk");
  okBtn.disabled = false;
  okBtn.textContent = "영구 삭제";
  if (!dialog.open) dialog.showModal();
}

async function confirmTrashAction() {
  if (!pendingTrashAction) return;
  const action = pendingTrashAction;
  const okBtn = $("#trashConfirmOk");
  if (okBtn) {
    okBtn.disabled = true;
    okBtn.textContent = action.kind === "empty" ? "비우는 중…" : action.kind === "delete-item" ? "삭제 중…" : "이동 중…";
  }
  try {
    const endpoint = action.kind === "empty"
      ? "/api/trash-empty"
      : action.kind === "delete-item"
        ? "/api/trash-delete"
        : action.kind === "jobs-batch"
          ? "/api/job-trash-batch"
          : "/api/job-trash";
    const payload = action.kind === "empty"
      ? {}
      : action.kind === "delete-item"
        ? { id: action.id }
        : action.kind === "jobs-batch"
          ? { jobs: action.jobs }
          : { job: action.job };
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `요청 실패 (${response.status})`);
    closeTrashDialog();
    if (action.kind === "empty") {
      note(true, `휴지통을 비웠습니다: ${result.count}개 삭제 (${formatTrashBytes(result.freedBytes)} 확보)`);
    } else if (action.kind === "delete-item") {
      note(true, `${result.name} 항목을 영구 삭제했습니다 (${formatTrashBytes(result.freedBytes)} 확보).`);
    } else if (action.kind === "jobs-batch") {
      const set = historySelectionSet();
      for (const item of (result.moved || [])) set.delete(item.name);
      const failNote = result.failed?.length ? ` (${result.failed.length}개 실패)` : "";
      note(true, `${result.count}개 모델을 휴지통으로 이동했습니다 (${formatTrashBytes(result.bytes)})${failNote}.`);
    } else {
      historySelectionSet().delete(action.job);
      note(true, `${result.name} 모델을 휴지통으로 이동했습니다 (${formatTrashBytes(result.bytes)}).`);
    }
    const mgr = $("#trashManagerDialog");
    if (mgr?.open) await loadTrashItems();
    await refresh(true);
  } catch (error) {
    if (okBtn) {
      okBtn.disabled = false;
      okBtn.textContent = action.kind === "job"
        ? "휴지통으로 이동"
        : action.kind === "jobs-batch"
          ? `${action.jobs.length}개 휴지통으로 이동`
          : "영구 삭제";
    }
    note(false, `작업 실패: ${error.message}`);
  }
}


// ---- Live computation telemetry & persistent panel display settings ----
S.panelSettings = S.panelSettings || { progressIntervalMs: 1000 };
S.liveProgress = S.liveProgress || {};
let liveProgressTimer = null;
let liveProgressInFlight = false;

function clampProgressIntervalMs(raw) {
  const n = Math.round(Number(raw));
  if (!Number.isFinite(n)) return 1000;
  return Math.max(100, Math.min(60000, n));
}

function livePhaseClass(phase) {
  if (phase === "rollout") return "phase-rollout";
  if (phase === "update") return "phase-update";
  if (phase === "eval") return "phase-eval";
  if (phase === "warmup") return "phase-warmup";
  return "phase-idle";
}

function livePhaseText(live) {
  if (!live) return "대기 중";
  if (live.phaseLabel) return live.phaseLabel;
  const map = {
    rollout: "모델 훈련 (롤아웃 수집)",
    update: "가중치 갱신 (PPO)",
    eval: "모델 평가",
    warmup: "초기 워밍업",
    init: "환경 초기화",
  };
  return map[live.phase] || "훈련 진행 중";
}

function liveBatchDisplay(live) {
  if (!live || !Number.isFinite(Number(live.batchSize)) || Number(live.batchSize) <= 0) {
    return { main: "—", sub: "", title: "현재 배치사이즈 대기 중" };
  }
  const batch = Number(live.batchSize);
  const mb = Number(live.minibatch);
  const envs = Number(live.envs);
  const steps = Number(live.rolloutSteps);
  const subParts = [];
  if (Number.isFinite(mb) && mb > 0) subParts.push(`MB ${mb.toLocaleString()}`);
  const titleParts = [`배치사이즈 ${batch.toLocaleString()}`];
  if (Number.isFinite(envs) && envs > 0 && Number.isFinite(steps) && steps > 0) {
    titleParts.push(`환경 ${envs} × 스텝 ${steps}`);
  }
  if (Number.isFinite(mb) && mb > 0) titleParts.push(`미니배치 ${mb.toLocaleString()}`);
  return {
    main: batch.toLocaleString(),
    sub: subParts.join(" · "),
    title: titleParts.join(" · "),
  };
}

function liveOpsText(live) {
  if (!live || !Number.isFinite(Number(live.totalOps)) || Number(live.totalOps) <= 0) return "";
  const done = Number(live.doneOps) || 0;
  const total = Number(live.totalOps);
  const unitMap = { step: "스텝", minibatch: "MB", target: "타겟", eval: "평가", round: "라운드" };
  const unit = unitMap[live.unit] || "";
  return `${done}/${total}${unit ? ` ${unit}` : ""}`;
}

function renderRunLiveBar(jobName, live) {
  const phaseCls = livePhaseClass(live?.phase);
  const phaseTxt = livePhaseText(live);
  const batch = liveBatchDisplay(live);
  const hasPct = live && Number.isFinite(Number(live.progressPct));
  const pct = hasPct ? Math.max(0, Math.min(100, Number(live.progressPct))) : 0;
  const pctText = hasPct ? `${pct.toFixed(1)}%` : "—";
  const opsText = liveOpsText(live);
  const intervalMs = clampProgressIntervalMs(S.panelSettings?.progressIntervalMs);
  return `<div class="runLiveBar" data-live-job="${esc(jobName)}">
    <div class="runLivePhase" title="현재 진행 중인 훈련 과정"><span>훈련 과정</span><span class="runPhaseBadge ${phaseCls}" data-live-phase>${esc(phaseTxt)}</span></div>
    <div class="runLiveBatch" title="${esc(batch.title)}"><span>배치사이즈</span><b data-live-batch>${esc(batch.main)}</b><span class="runLiveBatchSub" data-live-batch-sub>${esc(batch.sub)}</span></div>
    <div class="runLiveProgress" title="현재 단계 연산 진행률 (갱신 주기 ${intervalMs}ms)">
      <span>연산 진행</span>
      <span class="runLiveTrack ${phaseCls}" data-live-track role="progressbar" aria-label="연산 진행률" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(pct)}"><em data-live-fill style="width:${pct}%"></em></span>
      <span class="runLivePct"><b data-live-pct>${pctText}</b><span class="runLiveOps" data-live-ops>${esc(opsText)}</span></span>
    </div>
  </div>`;
}

function updateLiveBarElement(el, live) {
  const phaseCls = livePhaseClass(live?.phase);
  const phaseTxt = livePhaseText(live);
  const batch = liveBatchDisplay(live);
  const hasPct = live && Number.isFinite(Number(live.progressPct));
  const pct = hasPct ? Math.max(0, Math.min(100, Number(live.progressPct))) : 0;
  const pctText = hasPct ? `${pct.toFixed(1)}%` : "—";
  const opsText = liveOpsText(live);

  const badge = el.querySelector("[data-live-phase]");
  if (badge) {
    badge.className = `runPhaseBadge ${phaseCls}`;
    badge.textContent = phaseTxt;
  }
  const batchWrap = el.querySelector(".runLiveBatch");
  if (batchWrap) batchWrap.title = batch.title;
  const batchEl = el.querySelector("[data-live-batch]");
  if (batchEl) batchEl.textContent = batch.main;
  const batchSubEl = el.querySelector("[data-live-batch-sub]");
  if (batchSubEl) batchSubEl.textContent = batch.sub;

  const track = el.querySelector("[data-live-track]");
  if (track) {
    track.className = `runLiveTrack ${phaseCls}`;
    track.setAttribute("aria-valuenow", String(Math.round(pct)));
  }
  const fill = el.querySelector("[data-live-fill]");
  if (fill) fill.style.width = `${pct}%`;
  const pctEl = el.querySelector("[data-live-pct]");
  if (pctEl) pctEl.textContent = pctText;
  const opsEl = el.querySelector("[data-live-ops]");
  if (opsEl) opsEl.textContent = opsText;
  const progWrap = el.querySelector(".runLiveProgress");
  if (progWrap) {
    const intervalMs = clampProgressIntervalMs(S.panelSettings?.progressIntervalMs);
    progWrap.title = `현재 단계 연산 진행률 (갱신 주기 ${intervalMs}ms)`;
  }
}

function applyLiveProgressMap(jobsMap, heatmapRanges) {
  if (!jobsMap || typeof jobsMap !== "object") return;
  if (!S.liveHeatmapRanges) S.liveHeatmapRanges = {};
  for (const [name, live] of Object.entries(jobsMap)) {
    if (live) S.liveProgress[name] = live;
    else delete S.liveProgress[name];
  }
  if (heatmapRanges && typeof heatmapRanges === "object") {
    for (const [name, range] of Object.entries(heatmapRanges)) {
      if (range) S.liveHeatmapRanges[name] = range;
      updateRunHeatmapRangeBar(name, S.liveHeatmapRanges[name] || null);
    }
  }
  for (const el of document.querySelectorAll("[data-live-job]")) {
    const name = el.dataset.liveJob;
    if (Object.prototype.hasOwnProperty.call(jobsMap, name)) {
      updateLiveBarElement(el, jobsMap[name]);
    }
  }
  checkRoundHeatmapUpdates(jobsMap, heatmapRanges);
}

function applyPanelSettings(settings) {
  const prev = S.panelSettings?.progressIntervalMs;
  const next = clampProgressIntervalMs(settings?.progressIntervalMs);
  S.panelSettings = { progressIntervalMs: next };
  if (prev !== next) {
    scheduleLiveProgressPoll(true);
  }
}

function scheduleLiveProgressPoll(reset = false) {
  if (reset && liveProgressTimer) {
    clearTimeout(liveProgressTimer);
    liveProgressTimer = null;
  }
  const hasActive = Boolean(S.o?.activeJobs?.length);
  if (!hasActive || document.hidden) {
    if (liveProgressTimer) {
      clearTimeout(liveProgressTimer);
      liveProgressTimer = null;
    }
    return;
  }
  if (liveProgressTimer) return;
  const intervalMs = clampProgressIntervalMs(S.panelSettings?.progressIntervalMs);
  liveProgressTimer = setTimeout(async () => {
    liveProgressTimer = null;
    if (document.hidden || !S.o?.activeJobs?.length) return;
    if (!liveProgressInFlight) {
      liveProgressInFlight = true;
      try {
        const data = await get("/api/live-progress");
        if (Number.isFinite(Number(data?.progressIntervalMs))) {
          S.panelSettings.progressIntervalMs = clampProgressIntervalMs(data.progressIntervalMs);
        }
        applyLiveProgressMap(data?.jobs || {}, data?.heatmapRanges || null);
      } catch {
        // Ignore transient network hiccups; next tick or overview refresh will recover.
      } finally {
        liveProgressInFlight = false;
      }
    }
    scheduleLiveProgressPoll();
  }, intervalMs);
}

function syncPresetHighlight(ms) {
  for (const btn of document.querySelectorAll("[data-act='panel-settings-preset']")) {
    btn.classList.toggle("on", Number(btn.dataset.ms) === ms);
  }
}

function selectProgressIntervalPreset(ms) {
  const clamped = clampProgressIntervalMs(ms);
  const input = $("#progressIntervalInput");
  if (input) input.value = String(clamped);
  syncPresetHighlight(clamped);
}

async function openPanelSettings() {
  const dialog = $("#panelSettingsDialog");
  const status = $("#panelSettingsStatus");
  const input = $("#progressIntervalInput");
  if (!dialog) return;
  if (status) {
    status.classList.remove("bad");
    status.textContent = "설정 불러오는 중…";
  }
  if (!dialog.open) dialog.showModal();
  try {
    const data = await get("/api/panel-settings");
    applyPanelSettings(data?.settings);
    const ms = S.panelSettings.progressIntervalMs;
    if (input) input.value = String(ms);
    syncPresetHighlight(ms);
    if (status) status.textContent = `현재 저장된 갱신 간격: ${ms}ms`;
  } catch (error) {
    const ms = clampProgressIntervalMs(S.panelSettings?.progressIntervalMs);
    if (input) input.value = String(ms);
    syncPresetHighlight(ms);
    if (status) {
      status.classList.add("bad");
      status.textContent = `설정 불러오기 실패: ${error.message}`;
    }
  }
}

function closePanelSettings() {
  const dialog = $("#panelSettingsDialog");
  if (dialog?.open) dialog.close();
}

async function savePanelSettings() {
  const input = $("#progressIntervalInput");
  const status = $("#panelSettingsStatus");
  const btn = $("#panelSettingsSaveBtn");
  const raw = Number(input?.value);
  if (!Number.isFinite(raw) || raw < 100 || raw > 60000) {
    if (status) {
      status.classList.add("bad");
      status.textContent = "갱신 간격은 100~60000ms 범위의 숫자로 입력해 주세요.";
    }
    input?.focus();
    return;
  }
  const ms = Math.round(raw);
  if (btn) btn.disabled = true;
  if (status) {
    status.classList.remove("bad");
    status.textContent = "저장 중…";
  }
  try {
    const saved = await postJson("/api/panel-settings", { progressIntervalMs: ms });
    applyPanelSettings(saved?.settings || { progressIntervalMs: ms });
    if (input) input.value = String(S.panelSettings.progressIntervalMs);
    syncPresetHighlight(S.panelSettings.progressIntervalMs);
    if (status) status.textContent = `저장 완료 (${S.panelSettings.progressIntervalMs}ms) · 터미널 재시작 후에도 유지됩니다.`;
    note(true, `연산 진행률 갱신 간격을 ${S.panelSettings.progressIntervalMs}ms로 저장했습니다.`);
  } catch (error) {
    if (status) {
      status.classList.add("bad");
      status.textContent = `저장 실패: ${error.message}`;
    }
  } finally {
    if (btn) btn.disabled = false;
  }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) scheduleLiveProgressPoll();
});

/* === Active Job Collapsible Per-Section Heatmap Popover Cards === */
const JOB_HM_METRIC_LABELS = {
  predV: "예상 V",
  std: "분포 σ",
  returnG: "리턴 G",
  absError: "오차 |V-G|",
  speedKmh: "속도 km/h",
};

function jobHmRampCss(t) {
  const c = Math.max(0, Math.min(1, t));
  const stops = [[29, 78, 216], [6, 182, 212], [16, 185, 129], [245, 158, 11], [239, 68, 68]];
  const scaled = c * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx], b = stops[idx + 1];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}

function drawJobPopHistogram(canvas, sec, hm) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const probs = sec.probs;
  if (!Array.isArray(probs) || !probs.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px sans-serif";
    ctx.fillText("MSE 단일 스칼라 (분포 없음)", 8, H / 2 + 3);
    return;
  }
  const maxP = Math.max(...probs, 0.04);
  const padX = 5, padT = 4, padB = 14;
  const plotW = W - padX * 2, plotH = H - padT - padB;
  const bw = plotW / probs.length;
  for (let i = 0; i < probs.length; i++) {
    const bh = (probs[i] / maxP) * plotH;
    ctx.fillStyle = "#4d9cff";
    ctx.fillRect(padX + i * bw, padT + plotH - bh, Math.max(1, bw - 1), bh);
  }
  const vmin = (hm.criticVmin != null && Number.isFinite(Number(hm.criticVmin))) ? Number(hm.criticVmin) : -10;
  const vmax = (hm.criticVmax != null && Number.isFinite(Number(hm.criticVmax))) ? Number(hm.criticVmax) : 10;
  const span = Math.max(vmax - vmin, 1e-6);
  const xOf = v => padX + Math.max(0, Math.min(1, (v - vmin) / span)) * plotW;

  ctx.beginPath(); ctx.moveTo(padX, padT + plotH); ctx.lineTo(W - padX, padT + plotH);
  ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 1; ctx.stroke();

  const gx = xOf(Number(sec.returnG || 0));
  ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH);
  ctx.strokeStyle = "#34d399"; ctx.lineWidth = 1.5; ctx.stroke();

  const vx = xOf(Number(sec.predV || 0));
  ctx.beginPath(); ctx.setLineDash([3, 2]); ctx.moveTo(vx, padT); ctx.lineTo(vx, padT + plotH);
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.3; ctx.stroke();
  ctx.setLineDash([]);

  const ticks = [
    { val: vmin, align: "left" },
    { val: vmin + span * 0.25, align: "center" },
    { val: vmin + span * 0.5, align: "center" },
    { val: vmin + span * 0.75, align: "center" },
    { val: vmax, align: "right" },
  ];
  ctx.fillStyle = "#94a3b8";
  ctx.strokeStyle = "rgba(148,163,184,0.45)";
  ctx.lineWidth = 1;
  ctx.font = "9px sans-serif";
  ctx.textBaseline = "bottom";
  for (const tk of ticks) {
    const tx = xOf(tk.val);
    ctx.beginPath(); ctx.moveTo(tx, padT + plotH); ctx.lineTo(tx, padT + plotH + 2.5); ctx.stroke();
    ctx.textAlign = tk.align;
    ctx.fillText(Number(tk.val).toFixed(1), tx, H - 0.5);
  }
}

function captureJobHeatmapScrolls() {
  if (!(S.taskHeatmapScroll instanceof Map)) S.taskHeatmapScroll = new Map();
  document.querySelectorAll("[data-job-heatmap-body]").forEach(body => {
    const name = body.dataset.jobHeatmapBody;
    const grid = body.querySelector(".runHeatmapGrid");
    if (name && grid) {
      S.taskHeatmapScroll.set(name, { top: grid.scrollTop, left: grid.scrollLeft });
    }
  });
}

function renderJobHeatmapBody(jobName, payload) {
  const bodies = [...document.querySelectorAll(`[data-job-heatmap-body="${CSS.escape(jobName)}"]`)];
  if (!bodies.length) return;
  if (!S.taskHeatmapUi) S.taskHeatmapUi = new Map();
  if (!(S.taskHeatmapScroll instanceof Map)) S.taskHeatmapScroll = new Map();
  const ui = S.taskHeatmapUi.get(jobName) || { metric: "predV", sort: "section", expanded: false };
  if (typeof ui.expanded !== "boolean") ui.expanded = false;
  S.taskHeatmapUi.set(jobName, ui);

  for (const body of bodies) {
    const existingGrid = body.querySelector(".runHeatmapGrid");
    if (existingGrid && body.dataset.hmRestoringScroll !== "1") {
      S.taskHeatmapScroll.set(jobName, { top: existingGrid.scrollTop, left: existingGrid.scrollLeft });
    }
    if (!payload || payload.loading) {
      if (!existingGrid) {
        body.innerHTML = '<div class="runHeatmapEmpty">구간별 히트맵 세부 데이터를 불러오는 중…</div>';
      }
      continue;
    }
    if (payload.error) {
      body.innerHTML = `<div class="runHeatmapEmpty">${esc(payload.error)} <button type="button" class="small" data-job-hm-refresh="${esc(jobName)}">다시 시도</button></div>`;
      continue;
    }
    if (!payload.available || !payload.heatmap) {
      body.innerHTML = `<div class="runHeatmapEmpty"><span>아직 생성된 크리틱 히트맵 트레이스가 없습니다.</span><button type="button" class="small" data-act="critic-trace-eval" data-job="${esc(jobName)}" data-which="best">지금 히트맵 평가</button><button type="button" class="small" data-job-hm-refresh="${esc(jobName)}">새로고침</button></div>`;
      continue;
    }
    const hm = payload.heatmap;
    const renderSig = `${hm.traceFile || ""}|${hm.mtime ?? ""}|${hm.round ?? ""}|${ui.metric}|${ui.sort}`;
    if (existingGrid && body.dataset.hmRenderSig === renderSig) {
      existingGrid.classList.toggle("is-expanded", Boolean(ui.expanded));
      const expBtn = body.querySelector("[data-job-hm-expand]");
      if (expBtn) {
        expBtn.textContent = ui.expanded ? "접기" : "전체 보기";
        expBtn.classList.toggle("on", Boolean(ui.expanded));
        expBtn.setAttribute("aria-pressed", ui.expanded ? "true" : "false");
      }
      continue;
    }
    body.dataset.hmRenderSig = renderSig;
    const rawSections = Array.isArray(hm.sections) ? hm.sections : [];
    const vals = rawSections.map(s => Number(s[ui.metric] ?? 0)).filter(Number.isFinite);
    const minV = vals.length ? Math.min(...vals) : 0;
    const maxV = vals.length ? Math.max(...vals) : 1;
    const denom = Math.max(maxV - minV, 1e-6);

    const sorted = rawSections.slice();
    if (ui.sort === "absError") sorted.sort((a, b) => (b.absError || 0) - (a.absError || 0));
    else if (ui.sort === "std") sorted.sort((a, b) => (b.std || 0) - (a.std || 0));
    else if (ui.sort === "walls") sorted.sort((a, b) => (b.walls || 0) - (a.walls || 0) || (b.absError || 0) - (a.absError || 0));
    else sorted.sort((a, b) => (a.sectionIndex < 0 ? 1 : 0) - (b.sectionIndex < 0 ? 1 : 0) || a.sectionIndex - b.sectionIndex);

    const ov = hm.overall || {};
    const fmt2 = v => (v == null || Number.isNaN(Number(v))) ? "-" : Number(v).toFixed(2);
    const rangeTag = (isHlGaussCriticLoss(hm.criticLoss) && hm.criticVmin != null && hm.criticVmax != null)
      ? ` [${Number(Number(hm.criticVmin).toFixed(2))}~${Number(Number(hm.criticVmax).toFixed(2))}${hm.criticBins ? `, ${Number(hm.criticBins)}bins` : ""}]`
      : "";
    const summaryHtml = `<b>${esc(hm.traceFile || "최신 트레이스")}</b><span>${esc((hm.criticLoss || "mse").toUpperCase())}${esc(rangeTag)} · 구간 ${Number(hm.sectionCount || 0)}개 · 평균 V ${fmt2(ov.meanV)} · 평균 σ ${fmt2(ov.meanStd)} · 평균 오차 ${fmt2(ov.meanAbsError)} · 벽 충돌 ${Number(ov.totalWallTicks || 0)}틱</span>`;
    const cardsHtml = sorted.map((sec, idx) => {
      const color = jobHmRampCss((Number(sec[ui.metric] ?? 0) - minV) / denom);
      return `<div class="runPopCard">
        <div class="runPopHead">
          <span class="runPopTitle"><span class="runPopSwatch" style="background:${color}"></span>${esc(hm.track ? `${hm.track}:${sec.section}` : sec.section)}</span>
          <span class="runPopTicks">${Number(sec.ticks || 0)} ticks</span>
        </div>
        <div class="runPopGrid">
          <div class="runPopCell"><span class="k">예상 V</span><span class="v">${fmt2(sec.predV)}</span></div>
          <div class="runPopCell"><span class="k">리턴 G</span><span class="v">${fmt2(sec.returnG)}</span></div>
          <div class="runPopCell"><span class="k">분포 σ</span><span class="v">${fmt2(sec.std)}</span></div>
          <div class="runPopCell"><span class="k">오차</span><span class="v">${fmt2(sec.absError)}</span></div>
          <div class="runPopCell"><span class="k">속도</span><span class="v">${Math.round(Number(sec.speedKmh || 0))}</span></div>
          <div class="runPopCell"><span class="k">벽 충돌</span><span class="v">${Number(sec.walls || 0)}</span></div>
        </div>
        <canvas class="runPopHist" width="204" height="58" data-pop-hist-idx="${idx}"></canvas>
        <div class="runPopFoot"><span>${esc(JOB_HM_METRIC_LABELS[ui.metric] || ui.metric)}: ${fmt2(sec[ui.metric])}</span><span>최대 σ ${fmt2(sec.maxStd)}</span></div>
      </div>`;
    }).join("");

    const prevWinScrollX = window.scrollX;
    const prevWinScrollY = window.scrollY;
    const savedScroll = S.taskHeatmapScroll.get(jobName) || (existingGrid ? { top: existingGrid.scrollTop, left: existingGrid.scrollLeft } : null);
    body.dataset.hmRestoringScroll = "1";

    if (existingGrid) {
      const prevGridHeight = existingGrid.offsetHeight;
      if (prevGridHeight > 0) existingGrid.style.minHeight = `${prevGridHeight}px`;
      const summaryEl = body.querySelector(".runHeatmapSummary");
      if (summaryEl) summaryEl.innerHTML = summaryHtml;
      const mSel = body.querySelector("[data-job-hm-metric]");
      if (mSel && mSel.value !== ui.metric) mSel.value = ui.metric;
      const sSel = body.querySelector("[data-job-hm-sort]");
      if (sSel && sSel.value !== ui.sort) sSel.value = ui.sort;
      const expBtn = body.querySelector("[data-job-hm-expand]");
      if (expBtn) {
        expBtn.textContent = ui.expanded ? "접기" : "전체 보기";
        expBtn.classList.toggle("on", Boolean(ui.expanded));
        expBtn.setAttribute("aria-pressed", ui.expanded ? "true" : "false");
      }
      existingGrid.classList.toggle("is-expanded", Boolean(ui.expanded));
      existingGrid.innerHTML = cardsHtml || '<div class="runHeatmapEmpty">구간 데이터가 없습니다.</div>';
    } else {
      body.innerHTML = `
        <div class="runHeatmapToolbar">
          <div class="runHeatmapSummary">${summaryHtml}</div>
          <div class="runHeatmapControls">
            <select class="runHmSelect" data-job-hm-metric="${esc(jobName)}" aria-label="히트맵 지표">
              <option value="predV"${ui.metric === "predV" ? " selected" : ""}>예상 V</option>
              <option value="std"${ui.metric === "std" ? " selected" : ""}>분포 σ</option>
              <option value="returnG"${ui.metric === "returnG" ? " selected" : ""}>리턴 G</option>
              <option value="absError"${ui.metric === "absError" ? " selected" : ""}>오차 |V-G|</option>
              <option value="speedKmh"${ui.metric === "speedKmh" ? " selected" : ""}>속도</option>
            </select>
            <select class="runHmSelect" data-job-hm-sort="${esc(jobName)}" aria-label="정렬 기준">
              <option value="section"${ui.sort === "section" ? " selected" : ""}>구간 순</option>
              <option value="absError"${ui.sort === "absError" ? " selected" : ""}>오차 큰 순</option>
              <option value="std"${ui.sort === "std" ? " selected" : ""}>불확실성 큰 순</option>
              <option value="walls"${ui.sort === "walls" ? " selected" : ""}>벽 충돌 순</option>
            </select>
            <button type="button" class="small${ui.expanded ? " on" : ""}" data-job-hm-expand="${esc(jobName)}" aria-pressed="${ui.expanded ? "true" : "false"}">${ui.expanded ? "접기" : "전체 보기"}</button>
            <button type="button" class="small" data-job-hm-export="${esc(jobName)}" title="이 작업의 최신 크리틱 구간별 요약 및 전체 틱 트레이스 JSON을 한 번에 다운로드">크리틱 내보내기</button>
            <button type="button" class="small" data-job-hm-export-obs="${esc(jobName)}" title="틱별 obs 벡터가 포함된 크리틱 트레이스 JSON 다운로드 (기존 트레이스에 obs가 없으면 1회 평가 후 다운로드)">obs 크리틱 JSON</button>
            <button type="button" class="small" data-job-hm-refresh="${esc(jobName)}">새로고침</button>
          </div>
        </div>
        <div class="runHeatmapGrid${ui.expanded ? " is-expanded" : ""}">${cardsHtml || '<div class="runHeatmapEmpty">구간 데이터가 없습니다.</div>'}</div>
      `;
    }

    body.querySelectorAll("canvas[data-pop-hist-idx]").forEach(cv => {
      const sec = sorted[Number(cv.dataset.popHistIdx)];
      if (sec) drawJobPopHistogram(cv, sec, hm);
    });

    const targetGrid = body.querySelector(".runHeatmapGrid");
    if (savedScroll && targetGrid) {
      targetGrid.scrollTop = savedScroll.top;
      targetGrid.scrollLeft = savedScroll.left;
    }
    if (Math.abs(window.scrollY - prevWinScrollY) > 1 || Math.abs(window.scrollX - prevWinScrollX) > 1) {
      window.scrollTo(prevWinScrollX, prevWinScrollY);
    }
    requestAnimationFrame(() => {
      if (savedScroll && targetGrid && targetGrid.isConnected) {
        targetGrid.scrollTop = savedScroll.top;
        targetGrid.scrollLeft = savedScroll.left;
      }
      if (Math.abs(window.scrollY - prevWinScrollY) > 1 || Math.abs(window.scrollX - prevWinScrollX) > 1) {
        window.scrollTo(prevWinScrollX, prevWinScrollY);
      }
      requestAnimationFrame(() => {
        if (targetGrid) targetGrid.style.minHeight = "";
        delete body.dataset.hmRestoringScroll;
      });
    });
  }
}

function buildHeatmapRangeGradient(stops) {
  const s = Array.isArray(stops) && stops.length === 5
    ? stops.map(v => Math.max(0, Math.min(100, Number(v) || 0)))
    : [0, 25, 50, 75, 100];
  return `linear-gradient(90deg, #1d4ed8 ${s[0]}%, #06b6d4 ${s[1]}%, #10b981 ${s[2]}%, #f59e0b ${s[3]}%, #ef4444 ${s[4]}%)`;
}

function getJobHeatmapMetricKey(jobName) {
  return S.taskHeatmapUi?.get(jobName)?.metric || "predV";
}

function formatHmRangeBound(val, metric) {
  if (val == null || !Number.isFinite(Number(val))) return "—";
  const n = Number(val);
  return metric === "speedKmh" ? `${Math.round(n)}` : n.toFixed(2);
}

function renderRunHeatmapRangeBar(jobName, rangeData) {
  const metric = getJobHeatmapMetricKey(jobName);
  const metricLabel = JOB_HM_METRIC_LABELS[metric] || metric;
  const m = rangeData?.metrics?.[metric] || null;
  const minTxt = m ? formatHmRangeBound(m.min, metric) : "—";
  const maxTxt = m ? formatHmRangeBound(m.max, metric) : "—";
  const grad = m ? buildHeatmapRangeGradient(m.stops) : "linear-gradient(90deg, #334155, #475569)";
  const roundNum = rangeData?.round ?? S.liveProgress?.[jobName]?.round ?? null;
  const secCount = Number(rangeData?.sectionCount || 0);
  const metaNote = m
    ? `${roundNum != null ? `R${roundNum} · ` : ""}코너 ${secCount}개`
    : "첫 평가 대기 중";
  return `<div class="runHeatmapRangeBar${m ? "" : " empty"}" data-hm-range-job="${esc(jobName)}" title="맵 코너 전체 히트맵 최소/최대치 (라운드 진행 시 자동 갱신)">
    <div class="runHmRangeMeta">
      <span class="runHmRangeLabel">코너 히트맵</span>
      <span class="runHmRangeMetric" data-hm-range-metric>${esc(metricLabel)}</span>
      <span class="runHmRangeTag" data-hm-range-tag>${esc(metaNote)}</span>
    </div>
    <div class="runHmColorbar" aria-label="맵 코너 전체 히트맵 최소 최대 범위">
      <span class="runHmRangeVal" data-hm-range-min>${minTxt}</span>
      <span class="runHmGrad" data-hm-range-grad style="background:${grad}"></span>
      <span class="runHmRangeVal" data-hm-range-max>${maxTxt}</span>
    </div>
  </div>`;
}

function updateRunHeatmapRangeBar(jobName, rangeData) {
  const els = [...document.querySelectorAll(`[data-hm-range-job="${CSS.escape(jobName)}"]`)];
  if (!els.length) return;
  const metric = getJobHeatmapMetricKey(jobName);
  const metricLabel = JOB_HM_METRIC_LABELS[metric] || metric;
  const m = rangeData?.metrics?.[metric] || null;
  const minTxt = m ? formatHmRangeBound(m.min, metric) : "—";
  const maxTxt = m ? formatHmRangeBound(m.max, metric) : "—";
  const grad = m ? buildHeatmapRangeGradient(m.stops) : "linear-gradient(90deg, #334155, #475569)";
  const roundNum = rangeData?.round ?? S.liveProgress?.[jobName]?.round ?? null;
  const secCount = Number(rangeData?.sectionCount || 0);
  const metaNote = m
    ? `${roundNum != null ? `R${roundNum} · ` : ""}코너 ${secCount}개`
    : "첫 평가 대기 중";
  for (const el of els) {
    el.classList.toggle("empty", !m);
    const mEl = el.querySelector("[data-hm-range-metric]");
    if (mEl) mEl.textContent = metricLabel;
    const tEl = el.querySelector("[data-hm-range-tag]");
    if (tEl) tEl.textContent = metaNote;
    const minEl = el.querySelector("[data-hm-range-min]");
    if (minEl) minEl.textContent = minTxt;
    const maxEl = el.querySelector("[data-hm-range-max]");
    if (maxEl) maxEl.textContent = maxTxt;
    const gEl = el.querySelector("[data-hm-range-grad]");
    if (gEl) gEl.style.background = grad;
  }
}

function syncActiveJobHeatmapRanges(running) {
  if (!S.liveHeatmapRanges) S.liveHeatmapRanges = {};
  const liveMap = {};
  const rangeMap = {};
  for (const j of (running || [])) {
    if (j.heatmapRange) {
      S.liveHeatmapRanges[j.name] = j.heatmapRange;
      rangeMap[j.name] = j.heatmapRange;
    }
    if (S.liveProgress?.[j.name] || j.live) {
      liveMap[j.name] = S.liveProgress?.[j.name] || j.live;
    }
    updateRunHeatmapRangeBar(j.name, S.liveHeatmapRanges[j.name] || null);
  }
  checkRoundHeatmapUpdates(liveMap, rangeMap);
}

function checkRoundHeatmapUpdates(jobsMap, heatmapRanges) {
  if (!(S.taskHeatmapRoundSig instanceof Map)) S.taskHeatmapRoundSig = new Map();
  if (!(S.taskHeatmapCache instanceof Map)) S.taskHeatmapCache = new Map();
  const names = new Set([
    ...Object.keys(jobsMap || {}),
    ...Object.keys(heatmapRanges || {}),
  ]);
  for (const name of names) {
    const live = jobsMap?.[name] || S.liveProgress?.[name] || null;
    const range = heatmapRanges?.[name] || S.liveHeatmapRanges?.[name] || null;
    const roundPart = live?.round != null ? `r:${live.round}` : "";
    const tracePart = range?.mtime != null ? `m:${range.mtime}` : "";
    const sig = `${roundPart}|${tracePart}`;
    if (!sig || sig === "|") continue;
    const prevSig = S.taskHeatmapRoundSig.get(name);
    if (prevSig === sig) continue;
    S.taskHeatmapRoundSig.set(name, sig);

    const hasTraceMtime = range?.mtime != null;
    const cached = S.taskHeatmapCache.get(name);
    const cachedMtime = cached?.heatmap?.mtime ?? null;
    const traceChanged = hasTraceMtime && cachedMtime !== range.mtime;
    const roundChanged = !hasTraceMtime && prevSig !== undefined && roundPart && !prevSig.startsWith(roundPart + "|");
    if (!traceChanged && !roundChanged) continue;

    if (S.taskHeatmapDetails instanceof Set && S.taskHeatmapDetails.has(name)) {
      if (document.querySelector(`[data-job-heatmap-body="${CSS.escape(name)}"]`)) {
        void loadAndRenderJobHeatmap(name, true, { silent: true });
      }
    } else {
      S.taskHeatmapCache.delete(name);
    }
  }
}

async function loadAndRenderJobHeatmap(jobName, force = false, opts = {}) {
  if (!jobName) return;
  if (!(S.taskHeatmapCache instanceof Map)) S.taskHeatmapCache = new Map();
  if (!(S.taskHeatmapInFlight instanceof Set)) S.taskHeatmapInFlight = new Set();
  if (!force && S.taskHeatmapCache.has(jobName)) {
    renderJobHeatmapBody(jobName, S.taskHeatmapCache.get(jobName));
    return;
  }
  if (S.taskHeatmapInFlight.has(jobName)) return;
  S.taskHeatmapInFlight.add(jobName);
  if (!opts.silent || !S.taskHeatmapCache.has(jobName)) {
    renderJobHeatmapBody(jobName, { loading: true });
  }
  try {
    const resp = await fetch(`/api/job-heatmap?job=${encodeURIComponent(jobName)}`);
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    S.taskHeatmapCache.set(jobName, data);
    if (data.available && data.heatmap) {
      if (!S.liveHeatmapRanges) S.liveHeatmapRanges = {};
      S.liveHeatmapRanges[jobName] = {
        traceFile: data.heatmap.traceFile,
        mtime: data.heatmap.mtime,
        round: data.heatmap.round ?? null,
        sectionCount: data.heatmap.sectionCount || 0,
        criticLoss: data.heatmap.criticLoss || "mse",
        metrics: data.heatmap.metrics || {},
      };
      updateRunHeatmapRangeBar(jobName, S.liveHeatmapRanges[jobName]);
    }
    renderJobHeatmapBody(jobName, data);
  } catch (err) {
    if (!opts.silent || !S.taskHeatmapCache.has(jobName)) {
      renderJobHeatmapBody(jobName, { error: `히트맵 데이터 로드 실패: ${err.message || err}` });
    }
  } finally {
    S.taskHeatmapInFlight.delete(jobName);
  }
}

function hydrateOpenActiveHeatmaps() {
  const activeEl = $("#activeJobs");
  if (!activeEl || activeEl.hidden) return;
  if (!(S.taskHeatmapDetails instanceof Set) || !S.taskHeatmapDetails.size) return;
  for (const name of S.taskHeatmapDetails) {
    if (document.querySelector(`[data-job-heatmap-body="${CSS.escape(name)}"]`)) {
      void loadAndRenderJobHeatmap(name, false);
    }
  }
}

document.addEventListener("scroll", event => {
  const grid = event.target;
  if (!grid || !grid.classList?.contains?.("runHeatmapGrid")) return;
  const body = grid.closest?.("[data-job-heatmap-body]");
  if (!body || body.dataset.hmRestoringScroll === "1") return;
  const name = body.dataset.jobHeatmapBody;
  if (!name) return;
  if (!(S.taskHeatmapScroll instanceof Map)) S.taskHeatmapScroll = new Map();
  S.taskHeatmapScroll.set(name, { top: grid.scrollTop, left: grid.scrollLeft });
}, true);

document.addEventListener("click", event => {
  const expandBtn = event.target?.closest?.("[data-job-hm-expand]");
  if (expandBtn) {
    event.stopPropagation();
    const name = expandBtn.dataset.jobHmExpand;
    if (!name) return;
    if (!S.taskHeatmapUi) S.taskHeatmapUi = new Map();
    const ui = S.taskHeatmapUi.get(name) || { metric: "predV", sort: "section", expanded: false };
    ui.expanded = !ui.expanded;
    S.taskHeatmapUi.set(name, ui);
    document.querySelectorAll(`[data-job-heatmap-body="${CSS.escape(name)}"]`).forEach(body => {
      const grid = body.querySelector(".runHeatmapGrid");
      if (grid) grid.classList.toggle("is-expanded", ui.expanded);
      const btnEl = body.querySelector("[data-job-hm-expand]");
      if (btnEl) {
        btnEl.textContent = ui.expanded ? "접기" : "전체 보기";
        btnEl.classList.toggle("on", ui.expanded);
        btnEl.setAttribute("aria-pressed", ui.expanded ? "true" : "false");
      }
    });
    return;
  }
  const exportObsBtn = event.target?.closest?.("[data-job-hm-export-obs]");
  if (exportObsBtn) {
    event.stopPropagation();
    void downloadCriticObs(exportObsBtn, exportObsBtn.dataset.jobHmExportObs);
    return;
  }
  const exportBtn = event.target?.closest?.("[data-job-hm-export]");
  if (exportBtn) {
    event.stopPropagation();
    void downloadCriticData(exportBtn, exportBtn.dataset.jobHmExport);
    return;
  }
  const btn = event.target?.closest?.("[data-job-hm-refresh]");
  if (!btn) return;
  event.stopPropagation();
  const jobName = btn.dataset.jobHmRefresh;
  void loadAndRenderJobHeatmap(jobName, true, { silent: Boolean(S.taskHeatmapCache?.has(jobName)) });
});

document.addEventListener("change", event => {
  const mSel = event.target?.closest?.("[data-job-hm-metric]");
  if (mSel) {
    const name = mSel.dataset.jobHmMetric;
    if (!S.taskHeatmapUi) S.taskHeatmapUi = new Map();
    const ui = S.taskHeatmapUi.get(name) || { metric: "predV", sort: "section" };
    ui.metric = mSel.value;
    S.taskHeatmapUi.set(name, ui);
    if (S.taskHeatmapCache?.has(name)) renderJobHeatmapBody(name, S.taskHeatmapCache.get(name));
    updateRunHeatmapRangeBar(name, S.liveHeatmapRanges?.[name] || null);
    return;
  }
  const sSel = event.target?.closest?.("[data-job-hm-sort]");
  if (sSel) {
    const name = sSel.dataset.jobHmSort;
    if (!S.taskHeatmapUi) S.taskHeatmapUi = new Map();
    const ui = S.taskHeatmapUi.get(name) || { metric: "predV", sort: "section" };
    ui.sort = sSel.value;
    S.taskHeatmapUi.set(name, ui);
    if (S.taskHeatmapCache?.has(name)) renderJobHeatmapBody(name, S.taskHeatmapCache.get(name));
  }
});

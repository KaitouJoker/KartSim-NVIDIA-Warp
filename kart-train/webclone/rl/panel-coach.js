// AI 코치 and 다음 라운드 훈련. The panel program (webclone/rl/coach.py) asks a chat model about a finished training and
// checks what it answers; this page shows that advice and lets one click start the next round from it.
// Loaded after panel-novice.js and before panel.js; everything here is called from panel.js's click table.
const coachInfo = () => S.o?.coach || null;
const coachReady = () => Boolean(coachInfo()?.configured);
const COACH_TRENDS = { improving: ["계속 향상 중", "run"], plateau: ["정체 구간", "warn"], unstable: ["기록 변동 큼", "warn"], not_finishing: ["완주 실패", "fail"] };
const COACH_PROVIDER_KO = {
  deepseek: {
    label: "DeepSeek",
    note: "DeepSeek 공식 API: 별도 프록시 없이 바로 연결 가능하며 비용이 저렴합니다.",
  },
  openai: {
    label: "OpenAI",
    note: "OpenAI 공식 API: GPT 계열 모델을 사용합니다. 네트워크 환경에 따라 프록시가 필요할 수 있습니다.",
  },
  custom: {
    label: "기타 (OpenAI 호환 API)",
    note: "로컬 LLM(LM Studio, vLLM, Ollama 등)이나 OpenAI /chat/completions 호환 서비스: API 주소와 모델명을 입력하세요.",
  },
};
const coachProviderLabel = (id, fallback) => COACH_PROVIDER_KO[id]?.label || fallback || "";
const coachProviderNote = (id, fallback) => COACH_PROVIDER_KO[id]?.note || fallback || "";

function renderCoachTool() {
  const tool = document.getElementById("coachTool");
  if (!tool) return;
  const info = coachInfo();
  tool.textContent = info?.configured ? `AI 코치 · ${coachProviderLabel(info.provider, info.label)}` : "AI 코치";
  tool.classList.toggle("on", Boolean(info?.configured));
}

const coachProvider = () => (S.coach?.providers || []).find(row => row.id === S.coachForm?.provider) || null;

function coachSettingsHTML() {
  const data = S.coach, form = S.coachForm;
  if (!data || !form) return `<p class="dim">${esc(S.coachError || "AI 코치 설정 불러오는 중…")}</p>`;
  const provider = coachProvider();
  const custom = form.provider === "custom";
  const services = data.providers.map(row => `<button type="button" class="nextChoice${row.id === form.provider ? " on" : ""}" role="radio" aria-checked="${row.id === form.provider}" data-coach-provider="${esc(row.id)}"><b>${esc(coachProviderLabel(row.id, row.label))}</b><small>${row.hasKey ? "Key 저장됨" : "Key 미입력"}</small></button>`).join("");
  const models = [...new Set([...(S.coachModels?.[form.provider] || []), ...(provider?.models || [])])];
  const saved = provider?.hasKey;
  const keyHint = saved ? (data.provider === form.provider && data.fromEnv ? "환경 변수의 Key를 사용 중입니다. 여기에 입력하면 입력한 Key로 덮어씁니다"
    : `저장됨${data.provider === form.provider && data.keyTail ? ` (끝자리 ${esc(data.keyTail)})` : ""} · 변경하지 않으려면 비워두세요`) : "서비스 제공자 사이트에서 발급한 API Key를 붙여넣으세요";
  const status = S.coachStatus ? `<p class="coachStatus ${S.coachStatus.ok ? "ok" : "bad"}" role="status">${esc(S.coachStatus.text)}</p>` : "";
  return `<div class="nextBlock"><b class="nextLabel">사용할 AI 서비스</b><div class="nextChoices three" role="radiogroup" aria-label="AI 서비스">${services}</div>
      <p class="dim">${esc(coachProviderNote(provider?.id, provider?.note))}</p></div>
    <div class="coachFields">
      <label for="coachKey">API Key<input id="coachKey" type="password" autocomplete="off" spellcheck="false" placeholder="${esc(keyHint)}" data-coach-field="apiKey"></label>
      <label for="coachModel">모델<input id="coachModel" type="text" list="coachModelList" autocomplete="off" spellcheck="false" value="${esc(form.model)}" placeholder="${esc(provider?.models?.[0] || "모델 ID")}" data-coach-field="model"><datalist id="coachModelList">${models.map(name => `<option value="${esc(name)}">`).join("")}</datalist></label>
    </div>
    <p class="dim">${provider?.keyUrl ? `Key가 없다면 <a href="${esc(provider.keyUrl)}" target="_blank" rel="noopener noreferrer">${esc(coachProviderLabel(provider.id, provider.label))} 사이트</a>에서 발급받을 수 있습니다.` : "Key와 모델명은 사용 중인 서비스에서 확인하세요."} 입력 후 '저장 및 연결 테스트'를 누르면 사용 가능한 모델 목록이 표시됩니다.</p>
    <details class="coachAdvanced" ${custom || form.proxy || (provider && form.baseUrl !== provider.defaultBaseUrl) ? "open" : ""}>
      <summary>API 주소 및 프록시${custom ? "" : " (보통 변경 불필요)"}</summary>
      <div class="coachFields">
        <label for="coachBase">API 주소<input id="coachBase" type="url" autocomplete="off" spellcheck="false" value="${esc(form.baseUrl)}" placeholder="https://…/v1" data-coach-field="baseUrl"></label>
        <label for="coachProxy">프록시 주소 (선택)<input id="coachProxy" type="url" autocomplete="off" spellcheck="false" value="${esc(form.proxy)}" placeholder="예: http://127.0.0.1:7890" data-coach-field="proxy"></label>
      </div>
    </details>
    ${status}
    <div class="continueActions">${saved && !(data.provider === form.provider && data.fromEnv) ? `<button type="button" class="small danger" data-act="coach-clear" title="이 PC에서 해당 서비스의 Key를 삭제합니다">Key 삭제</button>` : ""}<span class="coachSpacer"></span><button type="button" data-act="coach-test">저장 및 연결 테스트</button><button type="button" class="primary" data-act="coach-save">저장</button></div>
    <p class="coachPrivacy"><b>AI 서비스로 전송되는 정보:</b> 트랙/카트 이름, 훈련 설정, 타임어택 기록 및 학습 곡선 통계만 전송됩니다. 파일, 폴더 경로, PC 이름은 전송되지 않으며 Key는 로컬 <code>webclone/local/coach.json</code>에만 저장됩니다.</p>`;
}

function renderCoachSettings() {
  const body = $("#coachBody");
  if (!body) return;
  const typed = $("#coachKey")?.value || "";
  body.innerHTML = coachSettingsHTML();
  if (typed && $("#coachKey")) $("#coachKey").value = typed;
}

async function openCoachSettings() {
  S.coach = null; S.coachForm = null; S.coachStatus = null; S.coachError = "";
  renderCoachSettings();
  $("#coachDialog").showModal();
  try {
    S.coach = await get("/api/coach");
    coachPickProvider(S.coach.provider, false);
    S.coachForm.proxy = S.coach.proxy || "";
  } catch (error) {
    S.coachError = /404/.test(error.message)
      ? "패널 프로그램이 구버전입니다. 실행 창을 닫고 start를 다시 실행하세요." : "설정 불러오기 실패: " + error.message;
  }
  renderCoachSettings();
}

function coachPickProvider(id, render = true) {
  const row = (S.coach?.providers || []).find(item => item.id === id);
  if (!row) return;
  S.coachForm = { provider: row.id, model: row.model, baseUrl: row.baseUrl, proxy: S.coachForm?.proxy ?? S.coach.proxy ?? "" };
  S.coachStatus = null;
  if (render) {
    if ($("#coachKey")) $("#coachKey").value = "";
    renderCoachSettings();
  }
}

function coachReadForm() {
  for (const field of document.querySelectorAll("#coachBody [data-coach-field]")) {
    if (field.dataset.coachField !== "apiKey") S.coachForm[field.dataset.coachField] = field.value.trim();
  }
}

async function saveCoachSettings(button, { test = false, clearKey = false } = {}) {
  if (!S.coachForm) return;
  coachReadForm();
  const label = button.textContent;
  button.disabled = true;
  button.textContent = test ? "테스트 중…" : "저장 중…";
  try {
    const saved = await postJson("/api/coach", { ...S.coachForm, apiKey: clearKey ? "" : $("#coachKey")?.value || "", clearKey });
    S.coach = saved.settings;
    if ($("#coachKey")) $("#coachKey").value = "";
    S.coachStatus = { ok: true, text: clearKey ? "Key를 삭제했습니다." : S.coach.configured ? "저장되었습니다." : "저장되었지만 Key가 없어 코치를 사용할 수 없습니다." };
    if (test && S.coach.configured) {
      renderCoachSettings();
      const result = await postJsonResult("/api/do", { action: "coach-test" });
      S.coachStatus = { ok: Boolean(result.ok), text: result.text || result.error || "응답이 없습니다" };
      if (result.models?.length) S.coachModels = { ...(S.coachModels || {}), [S.coachForm.provider]: result.models };
    }
  } catch (error) {
    S.coachStatus = { ok: false, text: String(error.message || error) };
  }
  button.textContent = label;
  button.disabled = false;
  renderCoachSettings();
  await refresh();
  if (S.next) renderNext();
}

const nextJob = () => S.next ? knownJob(S.next.job) : null;

function coachAdviceHTML(found) {
  const advice = found.advice;
  const [trend, tone] = COACH_TRENDS[advice.trend] || ["", ""];
  const changes = [
    ...advice.settings.map(item => `<li><b>${esc(item.label)}</b> <span class="coachFromTo">${Number(item.before)} → ${Number(item.value)}</span>${item.reason ? `<small>${esc(item.reason)}</small>` : ""}</li>`),
    ...advice.switches.map(item => `<li><b>${item.on ? "켜기" : "끄기"}: ${esc(item.label)}</b>${item.reason ? `<small>${esc(item.reason)}</small>` : ""}</li>`),
  ];
  const when = found.at ? new Date(found.at * 1000).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
  return `<div class="coachAdvice">
    <p class="coachHeadline">${trend ? `<span class="state ${tone}">${trend}</span>` : ""}<b>${esc(advice.headline)}</b></p>
    ${advice.findings.length ? `<ul class="coachFindings">${advice.findings.map(text => `<li>${esc(text)}</li>`).join("")}</ul>` : ""}
    <div class="coachPlan"><b>코치의 다음 라운드 제안</b>
      <ul class="coachChanges">
        <li><b>시작 모델</b> <span class="coachFromTo">${advice.start === "last" ? "마지막 상태 모델" : "최고 기록 모델"}</span></li>
        <li><b>시간</b> <span class="coachFromTo">${esc(hoursText(advice.hours))}</span></li>
        ${changes.length ? changes.join("") : `<li><b>설정</b> <span class="coachFromTo">변경 없음</span><small>현재 설정이 적합하므로 그대로 이어서 훈련하면 됩니다.</small></li>`}
      </ul>
      ${advice.expect ? `<p class="coachExpect">예상 효과: ${esc(advice.expect)}</p>` : ""}
      ${advice.stop ? `<p class="coachStop">코치 판단상 현재 방식의 한계에 근접했습니다. 계속 훈련할 수는 있지만 향상 폭은 제한적일 수 있습니다.</p>` : ""}
    </div>
    <p class="coachMeta">${esc([found.provider, found.model, when].filter(Boolean).join(" · "))}${found.stale ? " · 이 제안 이후 추가 훈련이 진행되어 오래된 분석일 수 있습니다" : ""}
      <button type="button" class="small" data-act="coach-ask" data-force="1" title="다시 분석 요청 (API 비용 발생)">다시 분석</button></p>
  </div>`;
}

function coachExternalBarHTML() {
  const busy = S.next?.exporting || "";
  const status = S.next?.exportStatus
    ? `<p class="coachStatus ${S.next.exportStatus.ok ? "ok" : "bad"}" role="status">${esc(S.next.exportStatus.text)}</p>`
    : "";
  return `<div class="coachExternal">
    <span class="dim">외부 LLM(ChatGPT, Claude, Gemini 등)에 직접 전달:</span>
    <div class="coachExternalActions">
      <button type="button" class="small" data-act="coach-copy-prompt" ${busy ? "disabled" : ""} title="분석 지시문과 훈련 기록(JSON)을 클립보드에 복사합니다">${busy === "copy" ? "복사 중…" : "프롬프트 복사"}</button>
      <button type="button" class="small" data-act="coach-export-prompt" ${busy ? "disabled" : ""} title="분석 지시문과 훈련 기록(JSON)을 Markdown 파일로 저장합니다">${busy === "export" ? "내보내는 중…" : "훈련 기록 내보내기 (.md)"}</button>
    </div>
    ${status}
  </div>`;
}

function coachPanelHTML() {
  const next = S.next, info = coachInfo();
  if (!info) return `<p class="coachStatus bad">패널 프로그램이 구버전이라 AI 코치를 지원하지 않습니다. start를 다시 실행하세요.</p>`;
  const ext = coachExternalBarHTML();
  if (!info.configured) return `<p class="dim">아직 AI 코치가 연동되지 않았습니다. DeepSeek 또는 OpenAI API Key를 입력하면 패널에서 바로 분석할 수 있으며, API Key 없이도 아래 버튼으로 외부 LLM용 프롬프트를 복사·내보낼 수 있습니다.</p><p><button type="button" class="primary" data-act="coach-open">AI 코치 설정</button></p>${ext}`;
  const found = next.advice;
  if (next.asking || found?.state === "running") {
    const waited = Math.max(0, Math.round((Date.now() - (next.askedAt || Date.now())) / 1000));
    return `<p class="coachThinking" role="status"><i></i>코치가 훈련 기록을 분석하는 중…${waited >= 5 ? ` (${waited}초 경과, 보통 1분 이내)` : ""}</p>${ext}`;
  }
  if (found?.state === "failed") return `<p class="coachStatus bad" role="status">${esc(found.error || "코치 응답이 없습니다.")}</p><p><button type="button" data-act="coach-ask">다시 시도</button> <button type="button" class="small" data-act="coach-open">설정 확인</button></p>${ext}`;
  if (found?.state === "done" && found.advice) return coachAdviceHTML(found) + ext;
  return `<p class="dim">${esc(info.label)} (${esc(info.model)})가 이번 훈련 설정, 타임어택 기록, 학습 곡선을 분석해 다음 라운드 시작점·시간·파라미터를 제안합니다.</p>
    <p><button type="button" class="primary" data-act="coach-ask">코치에게 이번 훈련 분석 요청</button> <span class="dim">보통 1분 이내 소요</span></p>${ext}`;
}

function renderNext() {
  const next = S.next, job = nextJob();
  if (!next || !job) return;
  const last = job.lastRace, lastText = !last ? "" : last[1] === "finished" ? `마지막 경기 ${raceTime(Number(last[2]))}` : "마지막 경기 미완주";
  const from = [
    { id: "best", title: `최고 기록 모델${job.best != null ? ` · ${raceTime(Number(job.best))}` : ""}`, text: job.model ? "타임어택 최고 기록을 낸 시점의 모델 (권장)" : "완주 기록이 없어 이 모델이 없습니다", off: !job.model },
    { id: "last", title: "마지막 상태 모델", text: job.last ? `훈련 종료 시점의 모델${lastText ? ` (${lastText})` : ""}` : "마지막 모델이 저장되지 않았습니다", off: !job.last },
  ];
  put("continueFrom", from.map(row => `<button type="button" class="nextChoice${next.from === row.id ? " on" : ""}" role="radio" aria-checked="${next.from === row.id}" data-next-from="${row.id}" ${row.off ? "disabled" : ""}><b>${esc(row.title)}</b><small>${esc(row.text)}</small></button>`).join(""));
  const info = coachInfo();
  const modes = [
    { id: "same", title: "기존 설정 유지", text: "이전과 동일한 훈련 파라미터 사용" },
    { id: "coach", title: "AI 코치 제안 적용", text: info?.configured ? `${info.label}가 기록을 분석해 다음 라운드 설정 조정` : "AI 분석 또는 외부 LLM용 프롬프트 복사·내보내기" },
  ];
  put("continueMode", modes.map(row => `<button type="button" class="nextChoice${next.mode === row.id ? " on" : ""}" role="radio" aria-checked="${next.mode === row.id}" data-next-mode="${row.id}"><b>${esc(row.title)}</b><small>${esc(row.text)}</small></button>`).join(""));
  const panel = $("#continueCoach");
  panel.hidden = next.mode !== "coach";
  put("continueCoach", next.mode === "coach" ? coachPanelHTML() : "");
  const ready = next.mode !== "coach" || (next.advice?.state === "done" && Boolean(next.advice.advice));
  const confirm = $("#continueConfirm");
  confirm.disabled = !ready || !(next.from === "best" ? job.model : job.last);
  confirm.textContent = next.mode === "coach" ? (ready ? "코치 제안대로 시작" : "먼저 코치 분석 필요") : "이번 라운드 시작";
}

function nextTakeAdvice(found) {
  const next = S.next, job = nextJob();
  if (!next || !job) return;
  const fresh = found?.state === "done" && found.advice && next.adopted !== found.at;
  next.advice = found;
  if (fresh && next.mode === "coach") {
    next.adopted = found.at;
    if (found.advice.start === "last" ? job.last : job.model) next.from = found.advice.start === "last" ? "last" : "best";
    $("#continueHours").value = found.advice.hours;
    $("#continueHoursOut").textContent = hoursText(found.advice.hours);
  }
  renderNext();
}

async function nextLoadAdvice(poll = false) {
  const next = S.next;
  if (!next || !coachReady()) return;
  const job = next.job;
  try {
    const found = await get(`/api/coach-advice?job=${encodeURIComponent(job)}`);
    if (S.next !== next || !$("#continueDialog").open) return;
    next.asking = false;
    nextTakeAdvice(found);
    if (found.state === "running") {
      next.askedAt ??= Date.now();
      next.timer = setTimeout(() => nextLoadAdvice(true), 2000);
    }
  } catch (error) {
    if (S.next !== next) return;
    next.asking = false;
    if (poll) next.timer = setTimeout(() => nextLoadAdvice(true), 4000);
    else nextTakeAdvice({ state: "failed", error: /404/.test(error.message) ? "패널 프로그램이 구버전입니다. start를 다시 실행하세요." : error.message });
  }
}

async function nextAskCoach(force = false) {
  const next = S.next;
  if (!next || next.asking) return;
  if (force && !confirm("AI 코치에게 다시 분석을 요청할까요? API 비용이 추가 발생할 수 있습니다.")) return;
  clearTimeout(next.timer);
  next.asking = true; next.askedAt = Date.now(); next.adopted = null;
  renderNext();
  const result = await postJsonResult("/api/do", { action: "coach-advise", job: next.job, force }).catch(error => ({ ok: false, text: error.message }));
  if (S.next !== next) return;
  if (!result.ok) { next.asking = false; return nextTakeAdvice({ state: "failed", error: result.text || result.error || "응답이 없습니다" }); }
  next.timer = setTimeout(() => nextLoadAdvice(true), 1500);
}

async function copyPlainText(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback for non-HTTPS origins or restricted clipboard permissions.
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  area.style.pointerEvents = "none";
  document.body.appendChild(area);
  area.focus();
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } finally {
    area.remove();
  }
  return ok;
}

async function nextExportCoachPrompt(mode) {
  const next = S.next;
  if (!next || next.exporting) return;
  next.exporting = mode;
  next.exportStatus = null;
  renderNext();
  try {
    const data = await get(`/api/coach-prompt?job=${encodeURIComponent(next.job)}`);
    if (S.next !== next) return;
    const text = String(data.prompt || "");
    if (!text) throw new Error("생성된 프롬프트가 비어 있습니다.");
    const raceNote = data.races === 0 ? " (아직 타임어택 기록은 없으며 설정·학습 곡선이 포함됨)" : "";
    if (mode === "copy") {
      const copied = await copyPlainText(text);
      if (!copied) throw new Error("브라우저에서 클립보드 복사가 차단되었습니다. '훈련 기록 내보내기 (.md)'를 이용해 주세요.");
      const msg = `외부 LLM용 프롬프트를 복사했습니다 (${text.length.toLocaleString("ko-KR")}자).${raceNote}`;
      next.exportStatus = { ok: true, text: msg };
      if (typeof note === "function") note(true, msg);
    } else {
      const filename = data.filename || `${next.job}-coach-prompt.md`;
      const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      const msg = `훈련 분석 프롬프트를 내보냈습니다: ${filename}${raceNote}`;
      next.exportStatus = { ok: true, text: msg };
      if (typeof note === "function") note(true, msg);
    }
  } catch (error) {
    if (S.next !== next) return;
    const msg = /404/.test(String(error.message || ""))
      ? "패널 프로그램이 구버전입니다. 실행 창을 닫고 start를 다시 실행하세요."
      : `프롬프트 ${mode === "copy" ? "복사" : "내보내기"} 실패: ${error.message || error}`;
    next.exportStatus = { ok: false, text: msg };
    if (typeof note === "function") note(false, msg);
  } finally {
    if (S.next === next) {
      next.exporting = "";
      renderNext();
    }
  }
}

function nextChoose(kind, value) {
  const next = S.next;
  if (!next) return;
  next[kind] = value;
  if (kind === "mode" && value === "coach" && !next.advice) nextLoadAdvice();
  else if (kind === "mode" && value === "coach") nextTakeAdvice(next.advice);
  renderNext();
}

function openContinue(name, mode = "same") {
  for (const menu of document.querySelectorAll(".jobMore[open]")) menu.open = false;
  const job = knownJob(name);
  if (!job || job.active || !(job.model || job.last)) return;
  clearTimeout(S.next?.timer);
  S.continueJob = job.name;
  S.next = { job: job.name, from: job.model ? "best" : "last", mode: mode === "coach" ? "coach" : "same", advice: null, asking: false };
  const hours = Math.max(0.05, Math.min(24, Number(job.planned) || 2));
  $("#continueTitle").textContent = `다음 라운드 훈련 · ${job.name}`;
  $("#continueMeta").textContent = `${job.mapName || job.map} · ${job.kartName || jobKartName(job)} · ${job.speed || "개인전 · 중섭 · 표준"}${job.best != null ? ` · 최고 기록 ${raceTime(Number(job.best))}` : ""}`;
  $("#continueHours").value = hours;
  $("#continueHoursOut").textContent = hoursText(hours);
  renderNext();
  $("#continueDialog").showModal();
  if (coachReady()) nextLoadAdvice();
}

function closeContinue() {
  clearTimeout(S.next?.timer);
  S.next = null;
  $("#continueDialog").close();
}

async function submitContinue(button) {
  const next = S.next, job = knownJob(S.continueJob);
  const hours = Math.max(0.05, Math.min(24, Number($("#continueHours").value)));
  if (!job || !next) return closeContinue();
  const body = { action: "continue-job", job: job.name, hours, machine: job.machine, from: next.from };
  if (next.mode === "coach") body.coach = true;
  closeContinue();
  await act(button, body);
}

const noviceCoachOn = () => coachReady() && localStorage.getItem("panel.noviceCoach") === "1";

function noviceCoachHTML() {
  const info = coachInfo();
  if (!info) return "";
  if (!info.configured) return `<button type="button" class="noviceCoach" data-act="coach-open"><i>AI</i><span><b>AI 코치 연동 (선택)</b><small>DeepSeek 또는 OpenAI API Key를 입력하면 라운드마다 기록을 보고 설정을 자동 조정합니다.</small></span></button>`;
  const on = noviceCoachOn();
  return `<button type="button" class="noviceCoach${on ? " on" : ""}" role="switch" aria-checked="${on}" data-act="novice-coach-toggle"><i>AI</i><span><b>AI 코치 지도${on ? " · 켜짐" : ""}</b><small>${on ? `기록 단축 단계를 여러 라운드로 나누어 ${esc(info.label)}가 매 라운드 설정을 조정합니다 (총 시간 동일).` : "켜면 라운드마다 AI가 기록을 분석해 다음 설정을 조정합니다 (총 시간 동일)."}</small></span><em>${on ? "켬" : "끔"}</em></button>`;
}

function toggleNoviceCoach() {
  localStorage.setItem("panel.noviceCoach", noviceCoachOn() ? "0" : "1");
  renderNovice();
}

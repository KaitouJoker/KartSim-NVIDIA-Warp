// 초보자 모드 (원클릭 훈련): pick a map, pick a kart, press one button. The panel program runs both standard steps
// in a row (webclone/rl/autopilot.py) and this page only says, in plain words, where that plan stands.
// Loaded before panel.js; everything here is called from its render loop and click table.
const NOVICE_PRESETS = [  // shown until the first overview arrives, and by a panel program older than this page
  { id: "quick", label: "체험하기", note: "빠르게 확인용, 기록은 러프함", hours: [0.4, 0.6] },
  { id: "standard", label: "권장", note: "대부분의 트랙에 적합", hours: [1, 2], default: true },
  { id: "long", label: "기록 단축", note: "취침 전 장시간 학습용", hours: [2, 6] },
];
const novicePresets = () => S.o?.autopilot?.presets?.length ? S.o.autopilot.presets : NOVICE_PRESETS;
const novicePreset = () => {
  const rows = novicePresets();
  return rows.find(row => row.id === S.novicePreset) || rows.find(row => row.default) || rows[0];
};
const novicePlans = () => S.o?.autopilot?.plans || [];
// "40분", "3시간", "2.5시간"
function noviceDuration(hours) {
  const value = Math.max(0, Number(hours) || 0);
  if (value < 0.995) return `${Math.max(1, Math.round(value * 60))}분`;
  return `${Number(value.toFixed(1))}시간`;
}
// When a training that still needs `hours` will be over, as a wall-clock time a person plans around.
function noviceFinishTime(hours, now = Date.now()) {
  const end = new Date(now + Math.max(0, hours) * 3600e3), today = new Date(now);
  const clock = `${String(end.getHours()).padStart(2, "0")}:${String(end.getMinutes()).padStart(2, "0")}`;
  const days = Math.round((new Date(end.getFullYear(), end.getMonth(), end.getDate())
    - new Date(today.getFullYear(), today.getMonth(), today.getDate())) / 86400e3);
  return days <= 0 ? clock : days === 1 ? `내일 ${clock}` : `${end.getMonth() + 1}월 ${end.getDate()}일 ${clock}`;
}
// This kart already finished a race on this map: one click only continues from that model.
const noviceHasModel = () => Boolean(S.d?.jobs?.some(job => jobAtSelection(job) && job.model && job.best != null));
const noviceSamePlan = plan => plan.track?.toLowerCase() === String(S.track).toLowerCase() && plan.kart === S.kart
  && plan.repeat === taskRepeatNow() && (plan.race || []).join("|") === Object.values(taskRaceNow()).join("|");

// Whether this computer can take a training right now, and what to do when it cannot.
function noviceReadiness() {
  const o = S.o;
  if (!o) return { tone: "warn", ready: false, text: "훈련 프로그램에 연결하는 중…" };
  if (!o.autopilot) return { tone: "bad", ready: false, text: "패널 프로그램이 구버전입니다. 실행 창을 닫고 start를 다시 실행한 뒤 새로고침하세요." };
  if (o.serviceStartup?.state === "starting") return { tone: "warn", ready: false, text: "훈련 프로그램을 시작하는 중입니다. 잠시만 기다려 주세요." };
  const online = panelMachines(o).filter(machine => machine.approved && machine.online);
  if (!online.length) return { tone: "bad", ready: false, fix: "services-start", fixLabel: "훈련 프로그램 시작",
    text: "훈련 프로그램이 실행 중이 아닙니다. 오른쪽 버튼으로 시작하세요." };
  if (!online.some(machine => freeSlots(machine) > 0)) {
    const slots = Math.max(...online.map(machine => machine.slots || 1));
    return { tone: "warn", ready: false, text: `이 PC는 동시에 최대 ${slots}개까지 훈련할 수 있습니다. 작업이 끝나길 기다리거나 '현재 작업'에서 하나를 중지하세요.` };
  }
  if (o.autopilot.watching === false) return { tone: "warn", ready: true,
    text: "임시 패널 상태입니다. 훈련 시작은 가능하지만 1단계 종료 후 2단계로 자동 전환되지 않습니다." };
  return { tone: "ok", ready: true, text: "준비 완료. 훈련 중에는 PC 부하가 높아질 수 있으며 다른 작업도 함께 할 수 있습니다." };
}

function novicePlanTip(plan) {
  if (plan.message) return plan.message;
  if (plan.jobStatus === "queued") return "대기열에서 순서를 기다리는 중입니다.";
  if (plan.best == null && plan.continued) return "기존 기록을 바탕으로 이어서 훈련 중입니다. 잠시 후 새 기록이 나옵니다.";
  if (plan.best == null) {
    return plan.doneHours < 0.25
      ? "초반 십여 분은 벽을 피하고 완주하는 법을 배우는 단계라 아직 기록이 없는 것이 정상입니다."
      : "아직 트랙 완주를 학습 중입니다. 난이도가 높은 트랙은 시간이 더 걸릴 수 있습니다.";
  }
  return plan.phase === "step1"
    ? "완주에 성공했습니다! 이 단계가 끝나면 자동으로 '기록 단축' 단계로 넘어갑니다."
    : "랩타임을 줄이는 중입니다. 후반부로 갈수록 단축 폭이 완만해지는 것이 정상입니다.";
}

function novicePlanHTML(plan) {
  const running = plan.state === "running";
  const total = Math.max(Number(plan.totalHours) || 0, 0.01), done = Math.min(Number(plan.doneHours) || 0, total);
  const percent = Math.round(done / total * 100);
  const tone = { running: "run", done: "run", failed: "fail", stopped: "warn", interrupted: "warn" }[plan.state] || "warn";
  const label = { running: plan.waiting ? "대기 중" : "훈련 중", done: "완료", failed: "실패", stopped: "중지됨", interrupted: "중단됨" }[plan.state] || plan.state;
  const second = plan.phase === "step2";
  const phases = plan.continued
    ? '<span class="novicePhase on"><i>✓</i>기초 완료</span><em></em><span class="novicePhase on"><i>2</i>기록 단축</span>'
    : `<span class="novicePhase ${second || plan.state === "done" ? "done" : "on"}"><i>${second || plan.state === "done" ? "✓" : "1"}</i>기초 학습</span><em></em><span class="novicePhase ${plan.state === "done" ? "done" : second ? "on" : ""}"><i>${plan.state === "done" ? "✓" : "2"}</i>기록 단축</span>`;
  const active = running && plan.jobStatus === "running";
  const facts = [
    `${done >= 1 / 60 ? `${noviceDuration(done)} 진행` : running ? "방금 시작" : "진행 전"}${running ? ` / 총 약 ${noviceDuration(total)}` : ""}`,
    active ? `약 ${noviceFinishTime(total - done)} 완료 예정` : "",
    plan.best != null ? `${running ? "현재 " : ""}최고 기록 <b class="noviceBest">${raceTime(Number(plan.best))}</b>`
      : plan.continued ? "이번 라운드 기록 집계 전" : "아직 완주 기록 없음",
  ].filter(Boolean).join(" · ");
  const watchJob = plan.bestJob || plan.job;
  const coach = plan.coach;
  const coached = coach ? `<p class="novicePlanCoach"><i>AI</i>코치 지도 · ${running && coach.thinking ? "코치가 기록을 분석 중" : `${Math.min(Math.max(coach.round, 1), coach.rounds)} / ${coach.rounds} 라운드`}${coach.notes?.length ? ` · 설정 ${coach.notes.filter(note => note.changes?.length).length}회 조정` : ""}</p>` : "";
  const further = !running && plan.canWatch && watchJob
    ? `<button type="button" data-act="continue-open" data-job="${esc(watchJob)}" data-mode="${typeof coachReady === "function" && coachReady() ? "coach" : "same"}" title="최고 기록 또는 마지막 모델에서 한 라운드 더 훈련합니다">다음 라운드…</button>` : "";
  const watch = plan.canWatch || plan.best != null
    ? `<button type="button" class="${plan.state === "done" ? "primary" : ""}" data-act="novice-watch" data-job="${esc(watchJob)}" title="현재 모델로 1회 주행 리플레이를 생성해 재생합니다">${running ? "현재 주행 보기" : "AI 주행 보기"}</button>` : "";
  const actions = running
    ? `${watch}<button type="button" class="danger" data-act="novice-stop" data-plan="${esc(plan.id)}">훈련 중지</button>`
    : plan.state === "done"
      ? `${watch}<button type="button" data-act="novice-again" data-plan="${esc(plan.id)}" title="현재 기록에서 이어서 더 훈련합니다">조금 더 훈련</button>${further}<button type="button" class="small" data-act="novice-dismiss" data-plan="${esc(plan.id)}">확인</button>`
      : `<button type="button" class="primary" data-act="novice-resume" data-plan="${esc(plan.id)}">이어서 훈련</button>${watch}${further}<button type="button" class="small" data-act="novice-dismiss" data-plan="${esc(plan.id)}">닫기</button>`;
  const tip = plan.state === "done"
    ? "더 빠르게 만들려면 '다음 라운드…'를 눌러 최고 기록 모델에서 이어서 훈련하세요. 게임 안에서 직접 보려면 우측 상단 '게임 본체 / AI 드라이버 → 시작'을 누르세요."
    : running ? novicePlanTip(plan) : plan.message;
  return `<article class="novicePlan ${esc(plan.state)}" data-plan-card="${esc(plan.id)}">
    <div class="novicePlanArt"><span><img src="/img/${encodeURIComponent(plan.track)}" alt="" loading="lazy" draggable="false" onerror="this.style.display='none'"></span><span class="kart"><img src="/kart-img/${encodeURIComponent(plan.kart)}.webp" alt="" loading="lazy" draggable="false" onerror="this.style.display='none'"></span></div>
    <div class="novicePlanBody">
      <div class="novicePlanTitle"><span class="state ${tone}">${esc(label)}</span><b>${esc(plan.trackName)} · ${esc(plan.kartName)}</b></div>
      <div class="novicePhases" aria-label="훈련 단계">${phases}</div>
      ${coached}
      <div class="noviceBar" role="progressbar" aria-label="훈련 진행률" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}"><em style="width:${plan.state === "done" ? 100 : percent}%"></em></div>
      <p class="novicePlanFacts">${facts}</p>
      ${tip ? `<p class="novicePlanTip">${esc(tip)}</p>` : ""}
    </div>
    <div class="novicePlanActions">${actions}</div>
  </article>`;
}

function novicePlansHTML() {
  const plans = [...novicePlans()].sort((a, b) => (a.state === "running" ? 0 : 1) - (b.state === "running" ? 0 : 1) || b.created - a.created);
  return plans.map(novicePlanHTML).join("");
}

function noviceSideHTML() {
  const chosen = novicePreset(), continuing = noviceHasModel(), ready = noviceReadiness();
  const planned = novicePlans().some(plan => plan.state === "running" && noviceSamePlan(plan));
  const manual = planned ? null : S.d?.jobs?.find(job => jobAtSelection(job) && job.active) || null;
  const busy = planned || Boolean(manual);
  const length = row => continuing ? row.hours[1] : row.hours[0] + row.hours[1];
  const presets = novicePresets().map(row => `<button type="button" class="novicePreset${row.id === chosen.id ? " on" : ""}" role="radio" aria-checked="${row.id === chosen.id}" data-novice-preset="${esc(row.id)}"><b>${esc(row.label)}</b><strong>약 ${noviceDuration(length(row))}</strong><span>${esc(row.note || "")}</span></button>`).join("");
  const label = !S.d ? "불러오는 중…"
    : busy ? "이 트랙 훈련 중"
    : continuing ? `기존 기록에서 이어서 훈련 · 약 ${noviceDuration(length(chosen))}`
    : `훈련 시작 · 약 ${noviceDuration(length(chosen))}`;
  const plan = manual
    ? `이 트랙과 카트의 수동 훈련 작업(${manual.name})이 진행 중입니다. '현재 작업' 탭에서 진행 상황을 확인하세요.`
    : continuing
    ? "이 카트는 해당 트랙 기록이 이미 있습니다. 기존 모델에서 바로 기록 단축을 이어갑니다."
    : `PC가 2단계를 자동으로 연속 진행합니다: 먼저 '기초 학습' 약 ${noviceDuration(chosen.hours[0])}(완주·드리프트 습득), 이어서 '기록 단축' 약 ${noviceDuration(chosen.hours[1])}. 언제든 중지할 수 있습니다.`;
  return `<div class="noviceStepHead"><i>3</i><div><b>얼마나 훈련할까요?</b><span>오래 훈련할수록 기록이 빨라집니다. 중간에 멈춰도 모델은 저장됩니다.</span></div></div>
    <div class="novicePresets" role="radiogroup" aria-label="훈련 시간">${presets}</div>
    ${typeof noviceCoachHTML === "function" ? noviceCoachHTML() : ""}
    <button type="button" class="noviceStart" id="noviceStartButton" data-act="novice-start" ${!S.d || busy || !ready.ready ? "disabled" : ""}>${esc(label)}</button>
    <p class="novicePlanLine">${esc(plan)}</p>
    <p class="noviceReady ${ready.tone}" role="status"><i></i><span>${esc(ready.text)}</span>${ready.fix ? `<button type="button" class="small primary" data-act="${ready.fix}">${esc(ready.fixLabel)}</button>` : ""}</p>`;
}

function renderNovice() {
  const on = S.taskLevel === "novice" && isTaskSetupView();
  for (const id of ["novicePlans", "noviceSide", "noviceHelp"]) {
    const block = document.getElementById(id);
    if (block) block.hidden = !on;
  }
  if (!on) return;
  put("novicePlans", novicePlansHTML());
  put("noviceSide", noviceSideHTML());
}

function setNovicePreset(id) {
  if (!novicePresets().some(row => row.id === id)) return;
  S.novicePreset = id;
  localStorage.setItem("panel.novicePreset", id);
  renderNovice();
}

function noviceStart(button, planId = null) {
  const plan = planId ? novicePlans().find(row => row.id === planId) : null;
  if (planId && !plan) return;
  const [mode, speedVersion, speedTier, build] = plan ? plan.race : Object.values(taskRaceNow());
  localStorage.setItem("panel.noviceHelpSeen", "1");
  const help = document.getElementById("noviceHelp");
  if (help) help.open = false;
  return act(button, { action: "autopilot-start", track: plan ? plan.track : S.track, kart: plan ? plan.kart : S.kart,
    preset: plan ? plan.preset : novicePreset().id, repeat: plan ? plan.repeat : taskRepeatNow(), mode, speedVersion, speedTier,
    ...(build ? { build } : {}),
    ...(typeof noviceCoachOn === "function" && noviceCoachOn() ? { coach: true } : {}) });
}

async function novicePlanAction(button, action, planId) {
  if (action === "autopilot-dismiss") {
    await postJsonResult("/api/do", { action, plan: planId }).catch(() => ({}));
    return refresh();
  }
  const questions = { "autopilot-stop": "이번 훈련을 중지할까요? 이미 저장된 기록과 모델은 유지되며 나중에 이어서 훈련할 수 있습니다." };
  return act(button, { action, plan: planId }, questions[action]);
}

async function noviceWatch(job) {
  if (!job) return;
  await openAnalysis(job);
  const data = S.analysis?.data;
  if (!data || S.analysis.job !== job) return;
  if (data.replay || data.canReplay) return startAnalysisReplay();
  if (data.farthestReplay || data.canFarthestReplay) return startPartialReplay("farthest");
  if (data.lastReplay || data.canLastReplay) return startPartialReplay("last");
}

function initNoviceHelp() {
  const help = document.getElementById("noviceHelp");
  if (help && !localStorage.getItem("panel.noviceHelpSeen")) help.open = true;
}

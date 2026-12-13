(() => {
  const STYLE_ID = "specInspectorLocalStyle";
  const DIALOG_ID = "specInspectorDialog";
  const BODY_ID = "specInspectorBody";
  const BTN_ID = "specInspectorTool";

  const CODE_RE = /^(?:e(\d{1,4}))?(?:h(\d{1,4}))?(?:w(\d{1,4}))?(?:b(\d{1,4}))?(?:x(\d{1,2}))?(?:p([0-9a]{4})|s((?:[1-9][0-5]){3}))?(?:c((?:[1-9][1-3]){3}))?$/;

  const FALLBACK_SKILL_NAMES = {
    1: "일반 주행 가속",
    2: "코너 가속",
    3: "최고 속도",
    4: "부스터 시간",
    5: "팀 부스터 시간",
    6: "스타트 부스터 시간",
    7: "변신 가속도",
    8: "드리프트 최적화",
    9: "게이지 충전",
  };

  let inspectorMode = "new"; // "new" | "current" | "history"
  const selectedJobByMode = { current: "", history: "" };
  let catalogLoadRequested = false;

  const resolveSkillName = id => {
    if (typeof buildSkillName === "function") return buildSkillName(id);
    return FALLBACK_SKILL_NAMES[id] || `스킬 ${id}`;
  };

  const resolveCubeName = group => {
    if (typeof buildCubeName === "function") return buildCubeName(group);
    return `옵션 ${group}`;
  };

  const escHtml = v => {
    if (typeof esc === "function") return esc(v);
    return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  };

  function ensureStyle() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
      #${DIALOG_ID} { width: min(700px, calc(100vw - 12px)); }
      #${DIALOG_ID} .drawerBody { flex: 1 1 auto; min-height: 0; overflow-y: auto; padding-bottom: 28px; }
      .specModeBar { display: flex; gap: 6px; padding: 4px; background: var(--inset); border: 1px solid var(--line); border-radius: var(--radius-sm); margin-bottom: 12px; }
      .specModeTab { flex: 1 1 0; padding: 6px 10px; border-radius: 6px; border: 1px solid transparent; background: transparent; color: var(--dim); font-size: 12.5px; font-weight: 600; cursor: pointer; text-align: center; }
      .specModeTab:hover { color: var(--text); }
      .specModeTab.on { background: var(--raised); color: var(--text); border-color: var(--line); }
      .specPickerRow { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; padding: 10px 12px; background: var(--raised); border: 1px solid var(--line); border-radius: var(--radius-sm); }
      .specPickerRow label { font-size: 12px; color: var(--dim); font-weight: 600; }
      .specPickerRow select { width: 100%; padding: 7px 10px; border-radius: 6px; border: 1px solid var(--line); background: var(--inset); color: var(--text); font-size: 12.5px; }
      .specGrid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
      .specCard { background: var(--raised); border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 10px 12px; }
      .specCardHead { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12px; color: var(--dim); }
      .specCardMain { font-size: 13.5px; font-weight: 600; color: var(--text); word-break: break-all; }
      .specCardSub { font-size: 12px; color: var(--dim); margin-top: 4px; line-height: 1.45; }
      .specPill { display: inline-flex; align-items: center; padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid var(--line); background: var(--inset); color: var(--dim); }
      .specPill.good { color: var(--good); border-color: color-mix(in srgb, var(--good) 40%, transparent); background: color-mix(in srgb, var(--good) 12%, transparent); }
      .specPill.warn { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 40%, transparent); background: color-mix(in srgb, var(--warn) 12%, transparent); }
      .specPill.bad { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 40%, transparent); background: color-mix(in srgb, var(--bad) 12%, transparent); }
      .specTableWrap { border: 1px solid var(--line); border-radius: var(--radius-sm); overflow: hidden; margin-bottom: 12px; }
      .specTable { width: 100%; border-collapse: collapse; font-size: 12.5px; }
      .specTable th { text-align: left; padding: 7px 10px; background: var(--inset); color: var(--dim); font-weight: 600; font-size: 11.5px; border-bottom: 1px solid var(--line); }
      .specTable td { padding: 6px 10px; border-bottom: 1px solid var(--line-soft); color: var(--text); vertical-align: top; }
      .specTable tr:last-child td { border-bottom: none; }
      .specMono { font-family: Consolas, "Cascadia Mono", monospace; font-size: 12px; }
      .specAlert { padding: 9px 12px; border-radius: var(--radius-sm); border: 1px solid var(--line); margin-bottom: 12px; font-size: 12.5px; line-height: 1.5; }
      .specAlert.warn { border-color: color-mix(in srgb, var(--warn) 45%, transparent); background: color-mix(in srgb, var(--warn) 10%, transparent); color: var(--text); }
      .specAlert.good { border-color: color-mix(in srgb, var(--good) 45%, transparent); background: color-mix(in srgb, var(--good) 10%, transparent); color: var(--text); }
      .specDetails { background: var(--inset); border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 8px 10px; margin-top: 8px; }
      .specDetails summary { cursor: pointer; color: var(--accent); font-weight: 600; font-size: 12px; }
      .specDetails pre { margin: 8px 0 0; padding: 8px; background: var(--bg); border-radius: 6px; font: 11.5px/1.45 Consolas, monospace; color: var(--text); white-space: pre-wrap; word-break: break-all; max-height: 300px; overflow: auto; }
      @media (max-width: 640px) { .specGrid { grid-template-columns: 1fr; } }
    `;
    document.head.appendChild(style);
  }

  function decodeBuildDetailed(code) {
    if (!code) return [];
    const m = CODE_RE.exec(code);
    if (!m) return [{ part: "코드 파싱 실패", value: code, note: "규격 외 문자열" }];
    const [, e, h, w, b, x, p, s, c] = m;
    const rows = [];
    if (e !== undefined) rows.push({ part: "엔진 (e)", value: e, note: Number(e) <= 30 ? `迅 파츠 Lv.${e}` : `X/V1 파츠 값 ${e}` });
    if (h !== undefined) rows.push({ part: "핸들 (h)", value: h, note: Number(h) <= 30 ? `迅 파츠 Lv.${h}` : `X/V1 파츠 값 ${h}` });
    if (w !== undefined) rows.push({ part: "바퀴 (w)", value: w, note: Number(w) <= 30 ? `迅 파츠 Lv.${w}` : `X/V1 파츠 값 ${w}` });
    if (b !== undefined) rows.push({ part: "부스터 (b)", value: b, note: Number(b) <= 30 ? `迅 파츠 Lv.${b}` : `X/V1 파츠 값 ${b}` });
    if (x !== undefined) rows.push({ part: "익시드 (x)", value: x, note: `익시드 타입 #${x}` });
    if (p) {
      const pts = [...p].map(ch => parseInt(ch, 11));
      rows.push({ part: "클래식 강화 (p)", value: p, note: `속도 ${pts[0]} · 코너 ${pts[1]} · 드리프트 ${pts[2]} · 부스터 ${pts[3]}` });
    }
    if (s) {
      const pairs = [];
      for (let i = 0; i < s.length; i += 2) {
        const id = Number(s[i]), lv = Number(s[i + 1]);
        pairs.push(`#${id} ${resolveSkillName(id)} Lv.${lv}`);
      }
      rows.push({ part: "迅 강화 스킬 (s)", value: s, note: pairs.join(" / ") });
    }
    if (c) {
      const cubes = [];
      for (let i = 0; i < c.length; i += 2) {
        const group = Number(c[i]), lv = Number(c[i + 1]);
        cubes.push(`${resolveCubeName(group)} Lv.${lv}`);
      }
      rows.push({ part: "파츠 큐브 (c)", value: c, note: cubes.join(" / ") });
    }
    return rows;
  }

  function readStorageBuilds() {
    try { return JSON.parse(localStorage.getItem("panel.kartBuilds") || "{}") || {}; }
    catch { return {}; }
  }

  function getRunningJobs() {
    if (typeof S === "undefined" || !S?.o) return [];
    const list = Array.isArray(S.o.activeJobs) && S.o.activeJobs.length
      ? S.o.activeJobs
      : (S.o.jobs || []).filter(j => j.active);
    return [...list].sort((a, b) => String(b.started || "").localeCompare(String(a.started || "")));
  }

  function getHistoryJobs() {
    if (typeof S === "undefined" || !S?.o) return [];
    return (S.o.jobs || [])
      .filter(j => !j.active)
      .sort((a, b) => String(b.ended || b.started || "").localeCompare(String(a.ended || a.started || "")));
  }

  function fmtSec(sec) {
    if (typeof sec !== "number" || !Number.isFinite(sec)) return "기록 없음";
    const mins = Math.floor(sec / 60);
    const rem = sec - mins * 60;
    return mins > 0 ? `${mins}:${rem.toFixed(2).padStart(5, "0")}` : `${sec.toFixed(2)}s`;
  }

  function findKartCatalogRow(kartId) {
    if (typeof S === "undefined" || kartId == null) return null;
    const list = S?.o?.karts || S?.staticCatalog?.karts || [];
    return list.find(k => Number(k.id) === Number(kartId)) || null;
  }

  function findPetCatalogRow(petId) {
    if (!petId || typeof flyingPetsCatalog !== "function") return null;
    return flyingPetsCatalog().find(p => Number(p.id) === Number(petId)) || null;
  }

  function collectNewTask() {
    const kartId = typeof S !== "undefined" ? S.kart : null;
    const track = typeof S !== "undefined" ? S.track : null;
    const storedBuilds = readStorageBuilds();
    const storedBuild = kartId != null ? (storedBuilds[kartId] || storedBuilds[String(kartId)] || "") : "";
    const storedPetRaw = localStorage.getItem("panel.taskPet");
    const storedPet = Number.parseInt(String(storedPetRaw || "0"), 10) || 0;
    const storedFreq = localStorage.getItem("panel.taskFreq");
    const activeBuild = typeof taskBuildNow === "function" ? taskBuildNow() : "";
    const activePet = typeof taskPetNow === "function" ? taskPetNow() : 0;
    const racePayload = typeof taskRaceNow === "function" ? taskRaceNow() : null;
    const petRow = findPetCatalogRow(activePet);
    const kartRow = findKartCatalogRow(kartId);
    const trackRow = (typeof S !== "undefined" && S?.o?.maps ? S.o.maps : []).find(m => m.track === track) || null;
    const buildLabelText = activeBuild && typeof buildLabel === "function" ? buildLabel(activeBuild) : "";

    const issues = [];
    if (storedBuild && storedBuild !== activeBuild) {
      issues.push(`localStorage 저장 빌드(${storedBuild})와 실제 전송 빌드(${activeBuild || "없음"})가 다릅니다.`);
    }
    if (storedPet !== activePet) {
      issues.push(`localStorage 저장 플라잉펫(#${storedPet})과 현재 적용 플라잉펫(#${activePet})이 다릅니다.`);
    }
    if (!kartRow) {
      issues.push("카트 카탈로그를 불러오는 중이거나 새 작업 탭이 아직 초기화되지 않았습니다.");
    }

    return {
      source: "kart-train-panel-new",
      track,
      trackName: trackRow?.name || track,
      kartId,
      kartName: kartRow?.name || `카트 #${kartId}`,
      kartGrade: kartRow?.grade ?? null,
      kartType: kartRow?.type || "",
      storedBuild,
      activeBuild,
      buildLabelText,
      buildBreakdown: decodeBuildDetailed(activeBuild),
      storedPet,
      activePet,
      petRow,
      taskDraft: typeof S !== "undefined" ? (S?.taskDraft || null) : null,
      racePayload,
      localStorageState: {
        "panel.track": localStorage.getItem("panel.track"),
        "panel.kart": localStorage.getItem("panel.kart"),
        "panel.taskPet": storedPetRaw ?? "(없음)",
        "panel.taskFreq": storedFreq ?? "(없음)",
        "panel.kartBuildsCount": Object.keys(storedBuilds).length,
        "panel.kartBuildsForCurrent": storedBuild || "(없음)",
      },
      issues,
    };
  }

  function collectJob(mode, job) {
    const kartRow = findKartCatalogRow(job.kart);
    const petId = Number(job.pet || 0) || 0;
    const petRow = findPetCatalogRow(petId);
    const buildCode = String(job.build || "").trim();
    const buildLabelText = job.buildLabel || (buildCode && typeof buildLabel === "function" ? buildLabel(buildCode) : "");

    return {
      source: mode === "current" ? "kart-train-panel-current-job" : "kart-train-panel-history-job",
      mode,
      jobName: job.name,
      status: job.status,
      statusText: job.statusText || (job.active ? "훈련 중" : "완료"),
      active: Boolean(job.active),
      track: job.map,
      trackName: job.mapName || job.map,
      kartId: job.kart,
      kartName: job.kartName || kartRow?.name || `카트 #${job.kart}`,
      kartGrade: kartRow?.grade ?? null,
      kartType: kartRow?.type || "",
      raceMode: job.mode || "개인",
      speedVersion: job.speedVersion || "기본",
      speedTier: job.speedTier || "표준",
      speedLabel: job.speed || "",
      frequency: job.frequency ?? null,
      repeat: job.repeat ?? null,
      build: buildCode,
      buildLabelText,
      buildBreakdown: decodeBuildDetailed(buildCode),
      petId,
      petLabel: job.petLabel || petRow?.name || "",
      petRow,
      machine: job.machine || "",
      stage: job.stage ?? null,
      hours: job.hours ?? null,
      planned: job.planned ?? null,
      best: job.best ?? null,
      seed: job.seed ?? null,
      trainMode: job.trainMode || "",
      arch: job.arch || "",
      baseModel: job.baseModel || "",
      loraRank: job.loraRank ?? null,
      modelDir: job.modelDir || "",
      outputDir: job.outputDir || "",
      started: job.started || "",
      ended: job.ended || "",
      rawJob: job,
    };
  }

  function renderModeBar(runningCount, historyCount) {
    return `
      <div class="specModeBar" role="tablist">
        <button type="button" class="specModeTab${inspectorMode === "new" ? " on" : ""}" data-spec-mode="new">새 작업 설정</button>
        <button type="button" class="specModeTab${inspectorMode === "current" ? " on" : ""}" data-spec-mode="current">현재 작업 (${runningCount})</button>
        <button type="button" class="specModeTab${inspectorMode === "history" ? " on" : ""}" data-spec-mode="history">작업 기록 (${historyCount})</button>
      </div>
    `;
  }

  function renderNewTaskContent(runningCount, historyCount) {
    const d = collectNewTask();
    if (!d.kartGrade && !catalogLoadRequested && typeof ensureStaticCatalog === "function") {
      catalogLoadRequested = true;
      Promise.resolve(ensureStaticCatalog()).then(() => {
        const dlg = document.getElementById(DIALOG_ID);
        if (dlg?.open && inspectorMode === "new") render();
      }).catch(() => {});
    }

    const buildRowsHtml = d.buildBreakdown.length
      ? d.buildBreakdown.map(r => `<tr><td>${escHtml(r.part)}</td><td class="specMono">${escHtml(r.value)}</td><td class="dim">${escHtml(r.note)}</td></tr>`).join("")
      : `<tr><td colspan="3" class="dim" style="text-align:center">적용된 파츠/강화 없음 (순정 카트)</td></tr>`;

    const buildMatch = !d.storedBuild || d.storedBuild === d.activeBuild;
    const petMatch = d.storedPet === d.activePet;

    return {
      dump: d,
      html: `
        ${renderModeBar(runningCount, historyCount)}
        <div class="specAlert ${d.issues.length ? "warn" : "good"}">
          ${d.issues.length
            ? d.issues.map(msg => `<div>• ${escHtml(msg)}</div>`).join("")
            : "<div>• localStorage 저장값(파츠·강화·플라잉펫)과 실제 백엔드 전송 값이 모두 일치합니다.</div>"}
        </div>

        <div class="specGrid">
          <div class="specCard">
            <div class="specCardHead"><span>트랙 · 카트</span><span class="specPill">#${escHtml(d.kartId)}</span></div>
            <div class="specCardMain">${escHtml(d.kartName)}</div>
            <div class="specCardSub">트랙: ${escHtml(d.trackName)} (${escHtml(d.track)})<br>등급/유형: grade=${escHtml(d.kartGrade ?? "?")} ${escHtml(d.kartType)}</div>
          </div>
          <div class="specCard">
            <div class="specCardHead"><span>경기 규칙 (실제 전송)</span><span class="specPill good">${escHtml(d.racePayload?.speedVersion || "기본")}</span></div>
            <div class="specCardMain">${escHtml(d.racePayload?.mode || "개인")} · ${escHtml(d.racePayload?.speedTier || "표준")}</div>
            <div class="specCardSub">제어 주기(freq): ${escHtml(d.taskDraft?.freq || "기본값")}</div>
          </div>
          <div class="specCard">
            <div class="specCardHead"><span>파츠 · 강화 빌드</span><span class="specPill ${d.activeBuild ? (buildMatch ? "good" : "bad") : "warn"}">${d.activeBuild ? (buildMatch ? "적용됨" : "불일치") : "순정"}</span></div>
            <div class="specCardMain specMono">${escHtml(d.activeBuild || "(없음 / 순정)")}</div>
            <div class="specCardSub">localStorage 원본: <span class="specMono">${escHtml(d.storedBuild || "(없음)")}</span>${d.buildLabelText ? `<br>${escHtml(d.buildLabelText)}` : ""}</div>
          </div>
          <div class="specCard">
            <div class="specCardHead"><span>플라잉펫</span><span class="specPill ${d.activePet ? (petMatch ? "good" : "bad") : "warn"}">${d.activePet ? (petMatch ? `#${d.activePet} 장착` : "불일치") : "미장착(0)"}</span></div>
            <div class="specCardMain">${d.activePet ? escHtml(`#${d.activePet} ${d.petRow?.name || ""}`) : "없음 (0)"}</div>
            <div class="specCardSub">localStorage[panel.taskPet]: <span class="specMono">${escHtml(d.localStorageState["panel.taskPet"])}</span>${d.petRow?.summary ? `<br>${escHtml(d.petRow.summary)}` : ""}</div>
          </div>
        </div>

        <div class="specTableWrap">
          <table class="specTable">
            <thead>
              <tr><th style="width:140px">파츠 / 강화 항목</th><th style="width:110px">코드 값</th><th>세부 해석</th></tr>
            </thead>
            <tbody>${buildRowsHtml}</tbody>
          </table>
        </div>

        <div class="specTableWrap">
          <table class="specTable">
            <thead>
              <tr><th style="width:210px">상태 비교 항목</th><th>현재 값</th><th style="width:120px">유지 여부</th></tr>
            </thead>
            <tbody>
              <tr><td>localStorage[panel.kart]</td><td class="specMono">${escHtml(d.localStorageState["panel.kart"] ?? "(없음)")}</td><td><span class="specPill good">새로고침 유지</span></td></tr>
              <tr><td>localStorage[panel.kartBuilds]</td><td class="specMono">${escHtml(d.localStorageState["panel.kartBuildsForCurrent"])}</td><td><span class="specPill good">새로고침 유지</span></td></tr>
              <tr><td>localStorage[panel.taskPet]</td><td class="specMono">${escHtml(d.localStorageState["panel.taskPet"])}</td><td><span class="specPill good">새로고침 유지</span></td></tr>
              <tr><td>localStorage[panel.taskFreq]</td><td class="specMono">${escHtml(d.localStorageState["panel.taskFreq"])}</td><td><span class="specPill good">새로고침 유지</span></td></tr>
              <tr><td>실제 전송 build (taskRaceNow)</td><td class="specMono">${escHtml(d.racePayload?.build || "(생략 → 순정)")}</td><td><span class="specPill ${d.racePayload?.build ? "good" : "warn"}">${d.racePayload?.build ? "전송됨" : "순정 전송"}</span></td></tr>
              <tr><td>실제 전송 pet (taskRaceNow)</td><td class="specMono">${escHtml(d.racePayload?.pet ?? "(생략 → 없음)")}</td><td><span class="specPill ${d.racePayload?.pet ? "good" : "warn"}">${d.racePayload?.pet ? "전송됨" : "미전송"}</span></td></tr>
            </tbody>
          </table>
        </div>

        <div class="row" style="justify-content:flex-end;gap:8px">
          <button type="button" class="small" id="specInspectorRefreshBtn">새로 읽기</button>
          <button type="button" class="primary small" id="specInspectorCopyBtn">진단 JSON 복사</button>
        </div>

        <details class="specDetails">
          <summary>실제 백엔드 전송 페이로드 (taskRaceNow / taskDraft) 원본</summary>
          <pre>${escHtml(JSON.stringify({ racePayload: d.racePayload, taskDraft: d.taskDraft, localStorageState: d.localStorageState }, null, 2))}</pre>
        </details>
      `,
    };
  }

  function renderJobListContent(mode, jobs, runningCount, historyCount) {
    const modeTitle = mode === "current" ? "현재 실행 중인 작업" : "작업 기록";
    if (!jobs.length) {
      return {
        dump: { source: `kart-train-panel-${mode}`, jobs: [] },
        html: `
          ${renderModeBar(runningCount, historyCount)}
          <div class="specAlert warn">
            <div>• ${mode === "current" ? "현재 실행 중인 작업이 없습니다." : "조회 가능한 작업 기록이 없습니다."}</div>
          </div>
          <div class="row" style="justify-content:flex-end;gap:8px">
            <button type="button" class="small" id="specInspectorRefreshBtn">새로 읽기</button>
          </div>
        `,
      };
    }

    let selectedName = selectedJobByMode[mode];
    let job = jobs.find(j => j.name === selectedName);
    if (!job) {
      job = jobs[0];
      selectedJobByMode[mode] = job.name;
    }

    const d = collectJob(mode, job);
    const optionsHtml = jobs.map(j => {
      const statusTag = j.statusText || (j.active ? "훈련 중" : "완료");
      const bestTag = j.best != null ? ` · 최고 ${fmtSec(j.best)}` : "";
      const label = `[${statusTag}] ${j.name} (${j.kartName || `#${j.kart}`}${bestTag})`;
      return `<option value="${escHtml(j.name)}"${j.name === job.name ? " selected" : ""}>${escHtml(label)}</option>`;
    }).join("");

    const buildRowsHtml = d.buildBreakdown.length
      ? d.buildBreakdown.map(r => `<tr><td>${escHtml(r.part)}</td><td class="specMono">${escHtml(r.value)}</td><td class="dim">${escHtml(r.note)}</td></tr>`).join("")
      : `<tr><td colspan="3" class="dim" style="text-align:center">적용된 파츠/강화 없음 (순정 카트)</td></tr>`;

    const hoursText = d.hours != null
      ? `${Number(d.hours).toFixed(2)}h${d.planned != null ? ` / ${d.planned}h` : ""}`
      : "—";

    return {
      dump: d,
      html: `
        ${renderModeBar(runningCount, historyCount)}

        <div class="specPickerRow">
          <label for="specInspectorJobSelect">${escHtml(modeTitle)} 선택 (${jobs.length}개)</label>
          <select id="specInspectorJobSelect">${optionsHtml}</select>
        </div>

        <div class="specAlert good">
          <div>• 선택한 ${escHtml(modeTitle)} <span class="specMono">${escHtml(d.jobName)}</span>에 실제 적용된 차량·파츠·플라잉펫 스펙입니다.</div>
        </div>

        <div class="specGrid">
          <div class="specCard">
            <div class="specCardHead"><span>트랙 · 카트</span><span class="specPill">#${escHtml(d.kartId)}</span></div>
            <div class="specCardMain">${escHtml(d.kartName)}</div>
            <div class="specCardSub">트랙: ${escHtml(d.trackName)} (${escHtml(d.track)})${d.kartGrade != null ? `<br>등급/유형: grade=${escHtml(d.kartGrade)} ${escHtml(d.kartType)}` : ""}</div>
          </div>
          <div class="specCard">
            <div class="specCardHead"><span>경기 규칙 · 실행 환경</span><span class="specPill good">${escHtml(d.speedVersion)}</span></div>
            <div class="specCardMain">${escHtml(d.raceMode)} · ${escHtml(d.speedTier)}</div>
            <div class="specCardSub">제어 주기: ${d.frequency != null ? `${escHtml(d.frequency)} Hz` : "기본값"}${d.repeat != null ? ` (repeat=${escHtml(d.repeat)})` : ""}<br>상태: ${escHtml(d.statusText)}${d.machine ? ` · 머신 ${escHtml(d.machine)}` : ""}</div>
          </div>
          <div class="specCard">
            <div class="specCardHead"><span>파츠 · 강화 빌드</span><span class="specPill ${d.build ? "good" : "warn"}">${d.build ? "적용됨" : "순정"}</span></div>
            <div class="specCardMain specMono">${escHtml(d.build || "(없음 / 순정)")}</div>
            <div class="specCardSub">${d.buildLabelText ? escHtml(d.buildLabelText) : "적용된 파츠/강화 코드 없음"}</div>
          </div>
          <div class="specCard">
            <div class="specCardHead"><span>플라잉펫</span><span class="specPill ${d.petId ? "good" : "warn"}">${d.petId ? `#${d.petId} 장착` : "미장착(0)"}</span></div>
            <div class="specCardMain">${d.petId ? escHtml(`#${d.petId} ${d.petLabel || ""}`) : "없음 (0)"}</div>
            <div class="specCardSub">${d.petRow?.summary ? escHtml(d.petRow.summary) : (d.petId ? "플라잉펫 장착됨" : "플라잉펫 미장착")}</div>
          </div>
        </div>

        <div class="specTableWrap">
          <table class="specTable">
            <thead>
              <tr><th style="width:140px">파츠 / 강화 항목</th><th style="width:110px">코드 값</th><th>세부 해석</th></tr>
            </thead>
            <tbody>${buildRowsHtml}</tbody>
          </table>
        </div>

        <div class="specTableWrap">
          <table class="specTable">
            <thead>
              <tr><th style="width:160px">작업 메타 정보</th><th>값</th></tr>
            </thead>
            <tbody>
              <tr><td>작업 이름</td><td class="specMono">${escHtml(d.jobName)}</td></tr>
              <tr><td>진행 상태 / 최고 기록</td><td>${escHtml(d.statusText)} · 최고 ${escHtml(fmtSec(d.best))} · 누적 ${escHtml(hoursText)}</td></tr>
              <tr><td>학습 모드 / 아키텍처</td><td class="specMono">${escHtml([d.trainMode, d.arch, d.loraRank ? `LoRA r=${d.loraRank}` : ""].filter(Boolean).join(" · ") || "—")}</td></tr>
              <tr><td>시드 / 단계</td><td class="specMono">seed=${escHtml(d.seed ?? "—")} · stage=${escHtml(d.stage ?? "—")}</td></tr>
              <tr><td>모델 경로</td><td class="specMono">${escHtml(d.modelDir || "—")}</td></tr>
            </tbody>
          </table>
        </div>

        <div class="row" style="justify-content:flex-end;gap:8px">
          <button type="button" class="small" id="specInspectorRefreshBtn">새로 읽기</button>
          <button type="button" class="primary small" id="specInspectorCopyBtn">진단 JSON 복사</button>
        </div>

        <details class="specDetails">
          <summary>선택한 작업 원본 데이터 (overview_job) 보기</summary>
          <pre>${escHtml(JSON.stringify(d.rawJob, null, 2))}</pre>
        </details>
      `,
    };
  }

  function render() {
    const body = document.getElementById(BODY_ID);
    if (!body) return;

    const runningJobs = getRunningJobs();
    const historyJobs = getHistoryJobs();

    let result;
    if (inspectorMode === "current") {
      result = renderJobListContent("current", runningJobs, runningJobs.length, historyJobs.length);
    } else if (inspectorMode === "history") {
      result = renderJobListContent("history", historyJobs, runningJobs.length, historyJobs.length);
    } else {
      result = renderNewTaskContent(runningJobs.length, historyJobs.length);
    }

    body.innerHTML = result.html;

    body.querySelectorAll("[data-spec-mode]").forEach(btn => {
      btn.onclick = () => {
        inspectorMode = btn.dataset.specMode || "new";
        render();
      };
    });

    const jobSelect = body.querySelector("#specInspectorJobSelect");
    if (jobSelect) {
      jobSelect.onchange = () => {
        selectedJobByMode[inspectorMode] = jobSelect.value;
        render();
      };
    }

    const refreshBtn = body.querySelector("#specInspectorRefreshBtn");
    if (refreshBtn) refreshBtn.onclick = () => render();

    const copyBtn = body.querySelector("#specInspectorCopyBtn");
    if (copyBtn) {
      copyBtn.onclick = () => {
        navigator.clipboard?.writeText(JSON.stringify(result.dump, null, 2));
        copyBtn.textContent = "복사됨";
        setTimeout(() => { copyBtn.textContent = "진단 JSON 복사"; }, 1200);
      };
    }
  }

  function syncModeFromPageView() {
    const view = typeof S !== "undefined" ? S?.view : "new";
    if (view === "current") inspectorMode = "current";
    else if (view === "history") inspectorMode = "history";
    else inspectorMode = "new";
  }

  function openDialog() {
    const dlg = document.getElementById(DIALOG_ID);
    if (!dlg) return;
    syncModeFromPageView();
    render();
    if (typeof dlg.showModal === "function") {
      if (!dlg.open) dlg.showModal();
    } else {
      dlg.setAttribute("open", "");
    }
  }

  function closeDialog() {
    const dlg = document.getElementById(DIALOG_ID);
    if (!dlg) return;
    if (typeof dlg.close === "function" && dlg.open) dlg.close();
    else dlg.removeAttribute("open");
  }

  function mount() {
    ensureStyle();
    const btn = document.getElementById(BTN_ID);
    const dlg = document.getElementById(DIALOG_ID);
    if (btn) btn.addEventListener("click", openDialog);
    if (dlg) {
      const closeBtn = dlg.querySelector('[data-act="spec-inspector-close"]');
      if (closeBtn) closeBtn.addEventListener("click", closeDialog);
      dlg.addEventListener("click", e => { if (e.target === dlg) closeDialog(); });
    }
    window.addEventListener("keydown", e => {
      if (e.key === "F8") {
        e.preventDefault();
        const d = document.getElementById(DIALOG_ID);
        if (d?.open) closeDialog(); else openDialog();
      }
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();

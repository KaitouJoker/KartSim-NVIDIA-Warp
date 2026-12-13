(() => {
  const PANEL_ID = "trainSpecInspectorPanel";
  const BTN_ID = "trainSpecInspectorBtn";

  function readStorageBuilds() {
    try { return JSON.parse(localStorage.getItem("panel.kartBuilds") || "{}") || {}; }
    catch { return { _parseError: true }; }
  }

  function snapshot() {
    const kartId = typeof S !== "undefined" ? S.kart : null;
    const track = typeof S !== "undefined" ? S.track : null;
    const storedBuilds = readStorageBuilds();
    const storedBuildForKart = kartId != null ? (storedBuilds[kartId] || storedBuilds[String(kartId)] || "") : "";
    const activeBuild = typeof taskBuildNow === "function" ? taskBuildNow() : "(taskBuildNow 없음)";
    const activePet = typeof taskPetNow === "function" ? taskPetNow() : 0;
    const racePayload = typeof taskRaceNow === "function" ? taskRaceNow() : null;
    const petRow = (typeof flyingPetsCatalog === "function" ? flyingPetsCatalog() : [])
      .find(p => Number(p.id) === Number(activePet)) || null;
    const kartRow = (S?.o?.karts || S?.staticCatalog?.karts || [])
      .find(k => Number(k.id) === Number(kartId)) || null;

    const warnings = [];
    if (storedBuildForKart && storedBuildForKart !== activeBuild) {
      warnings.push(`localStorage 빌드(${storedBuildForKart})와 실제 전송 빌드(${activeBuild || "없음"})가 다릅니다.`);
    }
    if (!activePet) {
      warnings.push("현재 플라잉펫이 0(없음)입니다. (panel-task-setup.js는 pet을 localStorage에 저장하지 않아 새로고침 시 초기화됨)");
    }
    if (!kartRow) {
      warnings.push("카트 카탈로그(S.o.karts / staticCatalog.karts)가 아직 로드되지 않아 kartBuildAble()이 null일 수 있습니다.");
    }

    return {
      source: "kart-train-panel",
      track,
      kartId,
      kartName: kartRow?.name || "",
      kartGrade: kartRow?.grade,
      kartBuildCapability: kartRow?.build || null,
      storedBuildForKart,
      activeBuild,
      activePet,
      petRow,
      taskDraft: S?.taskDraft || null,
      racePayloadSentToBackend: racePayload,
      localStorageKeys: {
        "panel.track": localStorage.getItem("panel.track"),
        "panel.kart": localStorage.getItem("panel.kart"),
        "panel.kartBuilds": storedBuilds,
      },
      warnings,
    };
  }

  function render(panel) {
    const data = snapshot();
    const warnHtml = data.warnings.length
      ? `<div style="margin-bottom:8px;padding:6px;background:#450a0a;border:1px solid #dc2626;border-radius:4px;color:#fecaca">${
          data.warnings.map(w => `<div>⚠ ${w}</div>`).join("")
        }</div>`
      : `<div style="margin-bottom:8px;padding:6px;background:#052e16;border:1px solid #16a34a;border-radius:4px;color:#bbf7d0">✓ 저장값과 실제 전송 빌드 일치 / 플라잉펫 선택됨</div>`;

    panel.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <strong style="color:#38bdf8">[kart-train] 차량/파츠/펫 실제 전송 진단</strong>
        <div style="display:flex;gap:6px">
          <button id="trainSpecRefreshBtn" type="button" style="padding:3px 8px;font-size:11px;background:#1e293b;color:#e2e8f0;border:1px solid #64748b;border-radius:4px;cursor:pointer">새로 읽기</button>
          <button id="trainSpecCopyBtn" type="button" style="padding:3px 8px;font-size:11px;background:#1e293b;color:#e2e8f0;border:1px solid #64748b;border-radius:4px;cursor:pointer">JSON 복사</button>
        </div>
      </div>
      ${warnHtml}
      <div style="line-height:1.55;margin-bottom:8px;padding:6px;background:#0f172a;border-radius:4px">
        <div>트랙 / 카트: <b>${data.track}</b> / <b>#${data.kartId}</b> ${data.kartName}</div>
        <div>localStorage 빌드: <code>${data.storedBuildForKart || "(없음)"}</code></div>
        <div>실제 전송 빌드 (taskBuildNow): <b style="color:${data.activeBuild ? "#4ade80" : "#f87171"}"><code>${data.activeBuild || "(없음/순정)"}</code></b></div>
        <div>실제 전송 플라잉펫 (taskPetNow): <b style="color:${data.activePet ? "#4ade80" : "#f87171"}">${data.activePet ? `#${data.activePet} ${data.petRow?.name || ""} (${data.petRow?.summary || ""})` : "0 (없음)"}</b></div>
      </div>
      <div style="font-size:11px;color:#94a3b8;margin-bottom:4px">실제 백엔드 전송 race 페이로드 (taskRaceNow):</div>
      <pre style="white-space:pre-wrap;word-break:break-all;font-size:11px;background:#020617;padding:6px;border-radius:4px;margin:0 0 8px 0">${JSON.stringify(data.racePayloadSentToBackend, null, 2)}</pre>
      <details>
        <summary style="cursor:pointer;color:#93c5fd">전체 상태 (taskDraft / localStorage) 보기</summary>
        <pre style="white-space:pre-wrap;word-break:break-all;font-size:11px;background:#020617;padding:6px;border-radius:4px;margin-top:4px">${JSON.stringify({ taskDraft: data.taskDraft, localStorageKeys: data.localStorageKeys }, null, 2)}</pre>
      </details>
    `;

    panel.querySelector("#trainSpecRefreshBtn").onclick = () => render(panel);
    const copyBtn = panel.querySelector("#trainSpecCopyBtn");
    copyBtn.onclick = () => {
      navigator.clipboard?.writeText(JSON.stringify(data, null, 2));
      copyBtn.textContent = "복사됨";
      setTimeout(() => { copyBtn.textContent = "JSON 복사"; }, 1200);
    };
  }

  function mount() {
    if (document.getElementById(BTN_ID)) return;
    const btn = document.createElement("button");
    btn.id = BTN_ID;
    btn.type = "button";
    btn.textContent = "차량 스펙 진단 (F8)";
    Object.assign(btn.style, {
      position: "fixed",
      bottom: "14px",
      right: "14px",
      zIndex: "99999",
      padding: "7px 12px",
      fontSize: "12px",
      fontFamily: "monospace",
      background: "#0f172a",
      color: "#f8fafc",
      border: "1px solid #38bdf8",
      borderRadius: "6px",
      cursor: "pointer",
      boxShadow: "0 4px 12px rgba(0,0,0,0.35)",
    });

    const panel = document.createElement("div");
    panel.id = PANEL_ID;
    Object.assign(panel.style, {
      position: "fixed",
      bottom: "52px",
      right: "14px",
      width: "460px",
      maxHeight: "78vh",
      overflowY: "auto",
      zIndex: "99999",
      padding: "12px",
      fontSize: "12px",
      fontFamily: "Consolas, monospace",
      background: "rgba(15, 23, 42, 0.96)",
      color: "#e5e7eb",
      border: "1px solid #475569",
      borderRadius: "8px",
      boxShadow: "0 8px 24px rgba(0,0,0,0.45)",
      display: "none",
    });

    const toggle = () => {
      const opening = panel.style.display === "none";
      panel.style.display = opening ? "block" : "none";
      if (opening) render(panel);
    };
    btn.onclick = toggle;
    window.addEventListener("keydown", e => {
      if (e.key === "F8") { e.preventDefault(); toggle(); }
    });

    document.body.appendChild(btn);
    document.body.appendChild(panel);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();

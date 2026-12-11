// Operation toasts and the persistent note list.
function note(ok, text, tone) {
  S.notes.unshift({ ok, text, at: new Date().toTimeString().slice(0, 8) });
  S.notes.length = Math.min(S.notes.length, 12);
  const toast = document.createElement("div");
  toast.className = "toast" + (ok ? "" : " bad") + (tone ? " " + tone : "");
  toast.textContent = text;
  $("#toasts").append(toast);
  setTimeout(() => toast.remove(), ok ? 7000 : 15000);
  renderNotes();
}

function renderNotes() {
  put("notes", `<h2>작업 로그</h2>` + (S.notes.map(item => `<div class="note ${item.ok ? "" : "bad"}"><time>${item.at}</time><pre>${esc(item.text)}</pre></div>`).join("")
    || `<p class="dim">클릭한 버튼과 실행 결과가 여기에 기록됩니다.</p>`));
}

// A task the page was watching stopped being active: say 报错 / 终止 in the corner.
function notifyJobChanges(jobs) {
  const first = S.jobStatus === null;
  if (first) S.jobStatus = {};
  const now = Date.now() / 1000;
  for (const job of jobs) {
    const before = S.jobStatus[job.name];
    S.jobStatus[job.name] = job.status;
    if (job.active) continue;
    const changed = before !== undefined && before !== job.status;
    const arrived = first && now - (job.ended || 0) < 60;
    if (!changed && !arrived) continue;
    if (job.status === "failed") {
      note(false, `작업 ${job.name}이(가) 오류로 종료되었습니다. ${job.error ? "원인: " + job.error : "작업 기록의 '...' 메뉴에서 상세 내용을 확인하세요."}`);
    } else if (job.status === "stopped") {
      note(true, `작업 ${job.name}이(가) 중지되었습니다. 이미 저장된 모델과 기록은 유지됩니다.`, "warn");
    }
  }
}

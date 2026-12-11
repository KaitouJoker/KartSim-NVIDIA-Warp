// Version notice and update-guide controls.
let updatePolls = 0;
async function loadUpdateStatus(save = false) {
  const notice = $("#updateNotice");
  try {
    if (save) updatePolls = 0;
    if (save) await postJson("/api/updates", {version_url:$("#updateUrl").value.trim()});
    const data = await get("/api/updates");
    $("#updateUrl").value = data.settings?.version_url || "";
    if (data.newer && data.status === "ready") {
      notice.innerHTML = `현재 버전 ${esc(data.current)} · 최신 버전 ${esc(data.latest)} · <button type="button" data-act="update-guide">업데이트 방법 보기</button>`;
      notice.hidden = false;
    } else notice.hidden = true;
    if (data.status === "checking" && updatePolls < 10) { updatePolls += 1; setTimeout(() => loadUpdateStatus(), 1500); }
  } catch { notice.hidden = true; }
}
async function openUpdateGuide() {
  const dialog = $("#updateGuideDialog"), body = $("#updateGuideBody");
  body.textContent = "업데이트 안내를 불러오는 중…";
  dialog.showModal();
  try { body.textContent = (await get("/api/update-guide")).content || "현재 업데이트 안내가 없습니다."; }
  catch { body.textContent = "업데이트 안내를 불러올 수 없습니다."; }
}
$("#updateForm").addEventListener("submit", event => { event.preventDefault(); loadUpdateStatus(true); });
loadUpdateStatus();

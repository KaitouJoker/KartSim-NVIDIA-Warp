// Global offline appearance controls.
let appearanceBusy = false;
function appearanceLock(locked) {
  for (const field of document.querySelectorAll("[data-appearance], [data-appearance-text]")) field.disabled = locked;
  $("#appearanceReload").disabled = locked;
  $("#appearanceRetry").disabled = locked;
}
async function loadAppearance() {
  if (appearanceBusy) return;
  appearanceBusy = true; appearanceLock(true);
  $("#appearanceStatus").textContent = "외형 옵션 불러오는 중…";
  $("#appearanceRetry").hidden = true;
  try {
    const data = await get("/api/appearance");
    for (const select of document.querySelectorAll("[data-appearance]")) {
      const key = select.dataset.appearance;
      select.replaceChildren(select.options[0]);
      for (const row of data.catalog[key]) select.add(new Option(`${row.name} · #${row.id}`, String(row.id)));
      select.value = data.settings[key] == null ? "" : String(data.settings[key]);
    }
    for (const field of document.querySelectorAll("[data-appearance-text]"))
      field.value = data.settings[field.dataset.appearanceText] ?? "";
    appearanceLock(false);
    $("#appearanceStatus").textContent = "전역 설정 로드 완료 · 오프라인 외형 적용 가능 · 외형은 다음 출발 시, 드라이버 이름은 다음 로그인 시 반영됩니다";
  } catch (error) {
    $("#appearanceStatus").textContent = `불러오기 실패: ${error.message}. 새로고침을 눌러 재시도하세요 (코드 업데이트 후에는 패널 재시작 필요).`;
    $("#appearanceReload").disabled = false;
  } finally { appearanceBusy = false; }
}
async function saveAppearance() {
  if (appearanceBusy) return;
  appearanceBusy = true; appearanceLock(true);
  $("#appearanceStatus").textContent = "저장 중…";
  $("#appearanceRetry").hidden = true;
  const driverName = $("#appearanceDriverName").value.trim();
  if (!driverName) {
    $("#appearanceStatus").textContent = "드라이버 이름은 비워둘 수 없습니다.";
    appearanceBusy = false; appearanceLock(false);
    $("#appearanceDriverName").focus();
    return;
  }
  const settings = Object.fromEntries([
    ...[...document.querySelectorAll("[data-appearance]")].map(select =>
      [select.dataset.appearance, select.value === "" ? null : Number(select.value)]),
    ...[...document.querySelectorAll("[data-appearance-text]")].map(field =>
      [field.dataset.appearanceText, field.value.trim()]),
  ]);
  try {
    const saved = await postJson("/api/appearance", settings);
    $("#appearanceDriverName").value = saved.settings.driverName;
    $("#appearanceStatus").textContent = "로컬에 저장 완료 · 외형은 다음 출발 시, 드라이버 이름은 다음 로그인 시 반영됩니다";
  } catch (error) {
    $("#appearanceStatus").textContent = `저장 실패: ${error.message}. 현재 선택은 저장되지 않았으니 재시도하세요.`;
    $("#appearanceRetry").hidden = false;
  } finally { appearanceBusy = false; appearanceLock(false); }
}
for (const select of document.querySelectorAll("[data-appearance]")) select.addEventListener("change", saveAppearance);
for (const field of document.querySelectorAll("[data-appearance-text]")) field.addEventListener("change", saveAppearance);
$("#appearanceReload").addEventListener("click", loadAppearance);
$("#appearanceRetry").addEventListener("click", saveAppearance);
loadAppearance();

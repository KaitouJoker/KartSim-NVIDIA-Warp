// 경기 관전: merge any number of same-track KSV files in the existing race viewer.
let spectateFiles = [];

function spectateBytes(bytes) {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function spectateFileSize(file) {
  return spectateBytes(file.size);
}

function spectateBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("파일을 읽는 데 실패했습니다."));
    reader.onload = () => {
      const text = String(reader.result || "");
      resolve(text.slice(text.indexOf(",") + 1));
    };
    reader.readAsDataURL(file);
  });
}

function renderSpectateFiles() {
  const list = $("#spectateFiles");
  if (!list) return;
  list.innerHTML = spectateFiles.length
    ? spectateFiles.map((file, index) => `<div class="spectateFileCard chosen" role="listitem">
        <span class="spectateSlot">${index + 1}</span>
        <div class="spectateFileText"><b>${index + 1}번 KSV (1~8명)</b><span>${esc(file.name)} · ${spectateFileSize(file)}</span></div>
        <button type="button" class="small spectateFileRemove" data-spectate-remove="${index}" aria-label="${index + 1}번 KSV 제거">제거</button>
      </div>`).join("")
    : `<div class="spectateFilesEmpty" role="listitem">동일 트랙 KSV를 여기에 끌어다 놓거나 'KSV 추가'를 누르세요 (1개는 바로 관전, 여러 개는 동시 병합)</div>`;
  const count = $("#spectateFileCount");
  if (count) {
    const total = spectateFiles.reduce((sum, file) => sum + file.size, 0);
    count.textContent = spectateFiles.length ? `${spectateFiles.length}개 선택됨 · ${spectateBytes(total)}` : "선택된 파일 없음";
  }
  const clear = $("#spectateClearButton");
  if (clear) clear.disabled = Boolean(S.spectateBusy) || !spectateFiles.length;
}

function addSpectateFiles(files) {
  const chosen = [...files].filter(file => file);
  const valid = [];
  for (const file of chosen) {
    if (!/\.ksv$/i.test(file.name)) {
      note(false, ".ksv 리플레이 파일을 선택하세요.");
      continue;
    }
    if (file.size > 32 * 1024 * 1024) {
      note(false, `${file.name} 파일이 32 MB를 초과해 제외되었습니다.`);
      continue;
    }
    valid.push(file);
  }
  if (!valid.length) return;
  spectateFiles.push(...valid);
  S.spectateResult = null;
  S.spectateError = "";
  renderSpectatePage();
}

function renderSpectatePage() {
  renderSpectateFiles();
  const busy = Boolean(S.spectateBusy);
  const ready = spectateFiles.length >= 1;
  const merge = $("#spectateMergeButton");
  if (merge) {
    merge.disabled = busy || !ready;
    merge.textContent = busy ? "준비 중…" : spectateFiles.length > 1 ? "병합 후 관전" : "바로 관전";
  }
  const add = $("#spectateAddButton");
  if (add) add.disabled = busy;
  const status = $("#spectateStatus");
  if (status && !busy) {
    status.textContent = S.spectateError || (!spectateFiles.length
      ? "동일 트랙 KSV를 1개 이상 선택하세요 (파일당 1~8명, 총 최대 256명)."
      : spectateFiles.length === 1
        ? "KSV 1개 선택됨. '바로 관전'을 누르세요."
        : `KSV ${spectateFiles.length}개 선택됨. '병합 후 관전'을 누르세요.`);
  }
  const result = $("#spectateResult");
  if (!result) return;
  const merged = S.spectateResult;
  if (!merged) {
    result.hidden = true;
    result.innerHTML = "";
    return;
  }
  const replay = merged.replay || {};
  const summary = merged.summary || {};
  const ksv = merged.ksv || {};
  const inputs = summary.inputs || [];
  const participants = inputs.flatMap(input => Array.isArray(input.participants)
    ? input.participants : (input.playerName ? [{ name: input.playerName }] : []));
  const shownNames = participants.slice(0, 8).map(input => input.name).filter(Boolean);
  const names = `${shownNames.join(" vs ")}${participants.length > shownNames.length ? ` 외 ${participants.length}명` : ""}`;
  const count = Number(summary.output?.players || replay.participants || participants.length) || 0;
  const groups = inputs.map(input => Number(input.playerCount || input.participants?.length) || 1);
  const single = groups.length === 1;
  const groupText = groups.length <= 8
    ? `${groups.join(" + ")}명`
    : `${groups.slice(0, 8).join(" + ")} … (총 ${groups.length}개 파일)`;
  const finish = Number(replay.raceMs);
  result.hidden = false;
  result.innerHTML = `<div class="spectateResultText">
      <b>${esc(summary.displayName || replay.track?.name || summary.trackName || "KSV 병합 경기")} · ${count || "다인"}명 동시 주행</b>
      <span>${esc(names || `${count}명`)} · ${groupText} · ${Number(replay.laps) || 0}랩 · ${Number.isFinite(finish) ? `최고 기록 ${raceTime(finish / 1000)}` : "관전 대기"}</span>
    </div>
    <div class="spectateResultActions">
      <button type="button" class="small" data-spectate-watch="${esc(replay.id || "")}">다시 관전</button>
      ${ksv.download ? `<a class="small spectateDownload" href="${esc(ksv.download)}" download>${single ? "KSV 사본 다운로드" : "병합 KSV 다운로드"}</a>` : ""}
    </div>`;
}

async function loadSpectateReplays(force = false) {
  if (typeof loadReplays === "function") await loadReplays(force);
}

async function showSpectateResult(result, successText) {
  S.spectateResult = result;
  await loadSpectateReplays(true);
  renderSpectatePage();
  const item = S.replays.find(row => row.id === result.replay?.id && !row.error);
  if (item) openReplay(item.id);
  if (successText) note(true, successText);
}

async function mergeSpectate() {
  if (S.spectateBusy || spectateFiles.length < 1) return;
  if (spectateFiles.reduce((sum, file) => sum + file.size, 0) > 64 * 1024 * 1024) {
    S.spectateError = "KSV 파일 합계 크기는 64 MB를 넘을 수 없습니다.";
    renderSpectatePage();
    return;
  }
  S.spectateBusy = true;
  S.spectateError = "";
  renderSpectatePage();
  const status = $("#spectateStatus");
  if (status) status.textContent = spectateFiles.length === 1
    ? "KSV를 읽고 리플레이를 생성하는 중…"
    : `${spectateFiles.length}개 리플레이를 읽고 카운트다운을 동기화하는 중…`;
  try {
    const data = await Promise.all(spectateFiles.map(spectateBase64));
    const response = await fetch("/api/ksv-merge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ files: spectateFiles.map((file, index) => ({ name: file.name, data: data[index] })) }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `병합 실패 (${response.status})`);
    const summary = result.summary || {};
    const count = Number(summary.output?.players || result.replay?.participants) || 0;
    await showSpectateResult(result, spectateFiles.length === 1
      ? `${summary.displayName || summary.trackName || "KSV 경기"} 로드 완료: ${count || "다인"}명.`
      : `${summary.displayName || summary.trackName || "KSV 경기"} 병합 완료: ${count || "다인"}명 동시 주행.`);
  } catch (error) {
    S.spectateError = error.message || String(error);
    note(false, "KSV 병합 실패: " + S.spectateError);
  } finally {
    S.spectateBusy = false;
    renderSpectatePage();
  }
}

// ---- KSV 라이브러리 ----
let ksvLibrary = null;
let ksvLibraryBusy = false;
let ksvLibraryError = "";
let ksvLibrarySelected = new Set();
let ksvLibrarySort = "map";

function ksvLibraryKart(id) {
  return (S.o?.karts || []).find(kart => kart.id === id)?.name || `카트 ${id}`;
}

function ksvLibraryTime(ms) {
  return Number.isFinite(Number(ms)) && Number(ms) > 0 ? raceTime(Number(ms) / 1000) : "기록 없음";
}

function ksvLibraryPeople(names, limit = 6) {
  const values = (names || []).filter(Boolean);
  if (!values.length) return "기록 없음";
  return `${values.slice(0, limit).join(", ")}${values.length > limit ? ` 외 ${values.length}명` : ""}`;
}

function ksvLibraryRoster(entry, limit = 4) {
  const rows = (entry.participants || []).filter(player => player?.name);
  if (!rows.length) return "드라이버 미기록";
  const shown = rows.slice(0, limit).map(player => `${player.name} (${ksvLibraryKart(player.kart)})`);
  return `${shown.join(", ")}${rows.length > limit ? ` 외 ${rows.length}명` : ""}`;
}

function ksvLibraryKarts(ids, limit = 8) {
  const values = [...new Set(ids || [])];
  if (!values.length) return "기록 없음";
  return `${values.slice(0, limit).map(ksvLibraryKart).join(", ")}${values.length > limit ? ` 외 ${values.length}종` : ""}`;
}

function ksvLibrarySelectable(entry) {
  return Boolean(entry?.ok);
}

function ksvLibraryGroups() {
  const groups = [...(ksvLibrary?.groups || [])];
  const nameOrder = (a, b) => (a.trackLabel || a.track).localeCompare(b.trackLabel || b.track, "ko-KR")
    || a.track.localeCompare(b.track);
  const time = value => Number.isFinite(Number(value)) && Number(value) > 0 ? Number(value) : null;
  if (ksvLibrarySort === "files") {
    groups.sort((a, b) => b.count - a.count || nameOrder(a, b));
  } else if (ksvLibrarySort === "players") {
    groups.sort((a, b) => b.playerCount - a.playerCount || nameOrder(a, b));
  } else if (ksvLibrarySort === "fastest" || ksvLibrarySort === "slowest") {
    const direction = ksvLibrarySort === "fastest" ? 1 : -1;
    groups.sort((a, b) => {
      const left = time(a[`${ksvLibrarySort}Ms`]);
      const right = time(b[`${ksvLibrarySort}Ms`]);
      if (left === null && right === null) return nameOrder(a, b);
      if (left === null) return 1;
      if (right === null) return -1;
      return (left - right) * direction || nameOrder(a, b);
    });
  } else {
    groups.sort(nameOrder);
  }
  return groups;
}

function ksvLibrarySyncSelection() {
  if (ksvLibrary) {
    const valid = new Set(ksvLibrary.entries.filter(ksvLibrarySelectable).map(entry => entry.path));
    ksvLibrarySelected = new Set([...ksvLibrarySelected].filter(path => valid.has(path)));
  }
  const count = ksvLibrarySelected.size;
  const button = $("#ksvLibraryMergeSelected");
  if (button) {
    button.disabled = Boolean(S.spectateBusy || ksvLibraryBusy) || !count;
    button.textContent = `선택 항목 병합 (${count})`;
  }
  const all = $("#ksvLibrarySelectAll");
  if (all && ksvLibrary) {
    const valid = ksvLibrary.entries.filter(ksvLibrarySelectable);
    all.checked = valid.length > 0 && valid.every(entry => ksvLibrarySelected.has(entry.path));
    all.indeterminate = valid.some(entry => ksvLibrarySelected.has(entry.path)) && !all.checked;
  }
  const text = $("#ksvLibrarySelectionText");
  if (text) {
    text.textContent = count ? `${count}개 선택됨. 병합 시 MD5 기준으로 중복 파일은 자동 제외됩니다.`
      : "트랙 목록에서 '이 트랙 전체 병합'을 바로 누를 수도 있습니다.";
  }
}

function renderKsvLibrary() {
  const path = $("#ksvLibraryPath");
  if (path) path.textContent = ksvLibrary?.folder || "webclone/local/ksv-library/";
  const duplicates = ksvLibrary?.entries?.filter(entry => entry.duplicateOf).length || 0;
  const status = $("#ksvLibraryStatus");
  if (status) {
    status.classList.toggle("bad", Boolean(ksvLibraryError));
    if (ksvLibraryError) status.textContent = ksvLibraryError;
    else if (ksvLibraryBusy && !ksvLibrary) status.textContent = "KSV 라이브러리 스캔 중…";
    else if (!ksvLibrary) status.textContent = "KSV 라이브러리 불러오는 중…";
    else {
      const stats = ksvLibrary.stats || {};
      status.textContent = `KSV ${stats.files || 0}개 · 트랙 ${stats.maps || 0}개 · 드라이버 ${stats.players || 0}명`
        + (stats.errors ? ` · 읽기 실패 ${stats.errors}개` : "")
        + (duplicates ? ` · 중복 ${duplicates}개` : "")
        + ". 폴더에 파일을 넣은 뒤 '다시 스캔'을 누르세요.";
    }
  }
  const dedupe = $("#ksvLibraryDedupe");
  if (dedupe) {
    dedupe.disabled = Boolean(S.spectateBusy || ksvLibraryBusy) || !duplicates;
    dedupe.textContent = duplicates ? `중복 정리 (${duplicates})` : "중복 정리";
    dedupe.title = duplicates
      ? `MD5 기준으로 각 내용당 1개만 남기고 중복 KSV ${duplicates}개를 삭제합니다`
      : "내용이 중복된 KSV가 없습니다";
  }
  const grid = $("#ksvMapGrid");
  if (grid) {
    const groups = ksvLibraryGroups();
    grid.innerHTML = groups.length ? groups.map(group => `
      <div class="ksvMapRow" role="listitem">
        <span class="ksvMapThumb">
          <b aria-hidden="true">맵</b>
          <img src="/img/${encodeURIComponent(group.track)}" alt="" loading="lazy" draggable="false" onerror="this.remove()">
          ${/_rvs$/i.test(group.track) ? '<i class="reverseMark" aria-label="리버스 트랙"></i>' : ""}
        </span>
        <div class="ksvMapMain">
          <div class="ksvMapTitle"><b>${esc(group.trackLabel || group.track)}</b><small>${esc(group.track)} · ${group.count}개${group.uniqueCount !== group.count ? ` (중복 제외 ${group.uniqueCount})` : ""} · ${group.playerCount}명</small></div>
          <div class="ksvMapPeople"><span>드라이버: ${esc(ksvLibraryPeople(group.players))}</span><span>카트: ${esc(ksvLibraryKarts(group.karts))}</span></div>
          <div class="ksvMapTimes"><span>최고 <b>${ksvLibraryTime(group.fastestMs)}</b></span><span>최저 <b>${ksvLibraryTime(group.slowestMs)}</b></span></div>
        </div>
        <button type="button" class="small" data-ksv-merge-track="${esc(group.track)}" ${S.spectateBusy || ksvLibraryBusy ? "disabled" : ""}>이 트랙 전체 병합</button>
      </div>`).join("")
      : `<div class="ksvLibraryEmpty">KSV 파일이 없습니다. 위 폴더에 파일을 넣거나 '일괄 가져오기'를 누르세요.</div>`;
  }
  const list = $("#ksvFileList");
  if (list) {
    const entries = ksvLibrary?.entries || [];
    list.innerHTML = entries.length ? entries.map(entry => {
      const karts = (entry.karts || []);
      const duplicate = Boolean(entry.duplicateOf);
      return `<div class="ksvFileRow${entry.ok ? "" : " bad"}" role="listitem">
        <input type="checkbox" data-ksv-select="${esc(entry.path)}" ${ksvLibrarySelected.has(entry.path) ? "checked" : ""} ${ksvLibrarySelectable(entry) ? "" : "disabled"} aria-label="${esc(entry.name)} 선택">
        <div class="ksvFileName"><b title="${esc(entry.path)}">${esc(entry.name)}</b><small>${esc(entry.trackLabel || entry.track || "알 수 없는 트랙")} · ${spectateBytes(entry.size)}${entry.recordingMs ? ` · 녹화 ${Math.round(entry.recordingMs / 1000)}초` : ""}</small></div>
        <div class="ksvFilePeople">${esc(ksvLibraryRoster(entry))}</div>
        <div class="ksvFileMeta">${esc(ksvLibraryKarts(karts))}</div>
        <div class="ksvFileBest ${entry.bestMs ? "" : "miss"}" title="KSV 내부 최고 기록">${ksvLibraryTime(entry.bestMs)}</div>
        <div class="ksvFileActions">
          ${duplicate ? '<span class="ksvFileBadge warn">중복</span>' : entry.ok ? `<span class="ksvFileBadge">${entry.playerCount}명</span>` : `<span class="ksvFileBadge warn" title="${esc(entry.error || "")}">읽기 실패</span>`}
          <button type="button" class="small ksvDelete" data-ksv-delete="${esc(entry.path)}" ${ksvLibraryBusy || S.spectateBusy ? "disabled" : ""}>삭제</button>
        </div>
      </div>`;
    }).join("") : `<div class="ksvLibraryEmpty">라이브러리가 비어 있습니다.</div>`;
  }
  ksvLibrarySyncSelection();
}

async function loadKsvLibrary(force = false) {
  if (ksvLibraryBusy) return;
  ksvLibraryBusy = true;
  ksvLibraryError = "";
  renderKsvLibrary();
  try {
    const response = await fetch(`/api/ksv-library${force ? "?force=1" : ""}`);
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `KSV 라이브러리 읽기 실패 (${response.status})`);
    ksvLibrary = result;
  } catch (error) {
    ksvLibraryError = error.message || String(error);
  } finally {
    ksvLibraryBusy = false;
    renderKsvLibrary();
  }
}

async function uploadKsvLibrary(files) {
  const chosen = [...files].filter(file => file && /\.ksv$/i.test(file.name));
  if (!chosen.length) {
    note(false, ".ksv 리플레이 파일을 선택하세요.");
    return;
  }
  const tooLarge = chosen.find(file => file.size > 32 * 1024 * 1024);
  if (tooLarge) {
    note(false, `${tooLarge.name} 파일이 32 MB를 초과해 가져오지 못했습니다.`);
    return;
  }
  if (chosen.reduce((sum, file) => sum + file.size, 0) > 96 * 1024 * 1024) {
    note(false, "한 번에 가져오는 KSV 합계 크기는 96 MB를 넘을 수 없습니다.");
    return;
  }
  ksvLibraryBusy = true;
  ksvLibraryError = "";
  renderKsvLibrary();
  const status = $("#ksvLibraryStatus");
  if (status) status.textContent = `KSV ${chosen.length}개 가져오는 중…`;
  try {
    const payload = [];
    for (let index = 0; index < chosen.length; index += 1) {
      if (status) status.textContent = `읽는 중 ${index + 1}/${chosen.length}: ${chosen[index].name}`;
      payload.push({ name: chosen[index].name, data: await spectateBase64(chosen[index]) });
    }
    const response = await fetch("/api/ksv-library-upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ files: payload }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `가져오기 실패 (${response.status})`);
    note(true, `KSV 가져오기 완료: 추가 ${result.added || 0}개, 중복 건너뜀 ${result.duplicates || 0}개.`);
    ksvLibraryBusy = false;
    await loadKsvLibrary(true);
  } catch (error) {
    ksvLibraryError = error.message || String(error);
    note(false, "KSV 가져오기 실패: " + ksvLibraryError);
  } finally {
    ksvLibraryBusy = false;
    renderKsvLibrary();
  }
}

async function dedupeKsvLibrary() {
  if (ksvLibraryBusy || S.spectateBusy) return;
  const duplicates = ksvLibrary?.entries?.filter(entry => entry.duplicateOf).length || 0;
  if (!duplicates) return;
  if (!confirm(`MD5 검사 결과 중복 KSV ${duplicates}개가 발견되었습니다. 각 내용당 1개만 남기고 나머지를 삭제할까요?`)) return;
  ksvLibraryBusy = true;
  ksvLibraryError = "";
  renderKsvLibrary();
  try {
    const response = await fetch("/api/ksv-library-dedupe", { method: "POST" });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `중복 정리 실패 (${response.status})`);
    for (const path of result.removedPaths || []) ksvLibrarySelected.delete(path);
    note(true, `중복 KSV ${result.removed || 0}개를 정리했습니다.`);
    ksvLibraryBusy = false;
    await loadKsvLibrary(true);
  } catch (error) {
    ksvLibraryError = error.message || String(error);
    note(false, "중복 KSV 정리 실패: " + ksvLibraryError);
  } finally {
    ksvLibraryBusy = false;
    renderKsvLibrary();
  }
}

async function mergeKsvLibrary(payload, label) {
  if (S.spectateBusy || ksvLibraryBusy) return;
  S.spectateBusy = true;
  ksvLibraryError = "";
  renderKsvLibrary();
  renderSpectatePage();
  try {
    const response = await fetch("/api/ksv-library-merge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `병합 실패 (${response.status})`);
    const summary = result.summary || {};
    const count = Number(summary.output?.players || result.replay?.participants) || 0;
    await showSpectateResult(result, `${label} 병합 완료: ${count || "다인"}명 동시 주행.`);
  } catch (error) {
    ksvLibraryError = error.message || String(error);
    note(false, "KSV 라이브러리 병합 실패: " + ksvLibraryError);
  } finally {
    S.spectateBusy = false;
    renderKsvLibrary();
    renderSpectatePage();
  }
}

async function deleteKsvLibrary(entry) {
  if (!entry || ksvLibraryBusy || S.spectateBusy) return;
  if (!confirm(`KSV 라이브러리에서 '${entry.name}'을(를) 삭제할까요? 폴더 내 원본 파일이 삭제됩니다.`)) return;
  ksvLibraryBusy = true;
  ksvLibraryError = "";
  try {
    const response = await fetch("/api/ksv-library-delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: entry.path }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || `삭제 실패 (${response.status})`);
    ksvLibrarySelected.delete(entry.path);
    note(true, `KSV 라이브러리에서 ${entry.name}을(를) 삭제했습니다.`);
    ksvLibraryBusy = false;
    await loadKsvLibrary(true);
  } catch (error) {
    ksvLibraryError = error.message || String(error);
    note(false, "KSV 삭제 실패: " + ksvLibraryError);
  } finally {
    ksvLibraryBusy = false;
    renderKsvLibrary();
  }
}

$("#spectateAddButton")?.addEventListener("click", () => $("#spectateFilesInput")?.click());
$("#spectateFilesInput")?.addEventListener("change", event => {
  const input = event.currentTarget;
  addSpectateFiles(input.files || []);
  input.value = "";
});
$("#spectateClearButton")?.addEventListener("click", () => {
  if (S.spectateBusy) return;
  spectateFiles = [];
  S.spectateResult = null;
  S.spectateError = "";
  renderSpectatePage();
});
$("#spectateFiles")?.addEventListener("click", event => {
  const button = event.target.closest("[data-spectate-remove]");
  if (!button || S.spectateBusy) return;
  const index = Number(button.dataset.spectateRemove);
  if (!Number.isInteger(index) || index < 0 || index >= spectateFiles.length) return;
  spectateFiles.splice(index, 1);
  S.spectateResult = null;
  S.spectateError = "";
  renderSpectatePage();
});
const spectateDrop = $("#spectateFiles");
spectateDrop?.addEventListener("dragover", event => {
  event.preventDefault();
  spectateDrop.classList.add("dragging");
});
spectateDrop?.addEventListener("dragleave", () => spectateDrop.classList.remove("dragging"));
spectateDrop?.addEventListener("drop", event => {
  event.preventDefault();
  spectateDrop.classList.remove("dragging");
  addSpectateFiles(event.dataTransfer?.files || []);
});

$("#spectateMergeButton")?.addEventListener("click", () => void mergeSpectate());
$("#spectateRefresh")?.addEventListener("click", () => void loadSpectateReplays(true));
$("#spectateResult")?.addEventListener("click", event => {
  const button = event.target.closest("[data-spectate-watch]");
  if (!button) return;
  const id = button.dataset.spectateWatch;
  if (id) openReplay(id);
});

$("#ksvLibraryRefresh")?.addEventListener("click", () => void loadKsvLibrary(true));
$("#ksvLibraryDedupe")?.addEventListener("click", () => void dedupeKsvLibrary());
$("#ksvMapSort")?.addEventListener("change", event => {
  ksvLibrarySort = event.currentTarget.value;
  renderKsvLibrary();
});
$("#ksvLibraryOpen")?.addEventListener("click", async () => {
  try {
    const response = await fetch("/api/ksv-library-open", { method: "POST" });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error || "폴더 열기에 실패했습니다.");
    note(true, `KSV 폴더를 열었습니다: ${result.folder}`);
  } catch (error) {
    note(false, error.message || String(error));
  }
});
$("#ksvLibraryUpload")?.addEventListener("click", () => $("#ksvLibraryInput")?.click());
$("#ksvLibraryInput")?.addEventListener("change", event => {
  const input = event.currentTarget;
  void uploadKsvLibrary(input.files || []);
  input.value = "";
});
$("#ksvLibrarySelectAll")?.addEventListener("change", event => {
  if (!ksvLibrary) return;
  ksvLibrarySelected = event.currentTarget.checked
    ? new Set(ksvLibrary.entries.filter(ksvLibrarySelectable).map(entry => entry.path))
    : new Set();
  renderKsvLibrary();
});
$("#ksvLibraryClearSelect")?.addEventListener("click", () => {
  ksvLibrarySelected = new Set();
  renderKsvLibrary();
});
$("#ksvLibraryMergeSelected")?.addEventListener("click", () => {
  if (!ksvLibrary || !ksvLibrarySelected.size) return;
  const chosen = ksvLibrary.entries.filter(entry => ksvLibrarySelected.has(entry.path));
  const tracks = new Set(chosen.map(entry => entry.track));
  if (tracks.size !== 1) {
    note(false, "한 번에 같은 트랙의 KSV만 병합할 수 있습니다. 동일 트랙 파일만 선택하세요.");
    return;
  }
  void mergeKsvLibrary({ paths: chosen.map(entry => entry.path) }, chosen[0].trackLabel || chosen[0].track);
});
$("#ksvLibrary")?.addEventListener("click", event => {
  const trackButton = event.target.closest("[data-ksv-merge-track]");
  if (trackButton && ksvLibrary) {
    const group = ksvLibrary.groups.find(row => row.track === trackButton.dataset.ksvMergeTrack);
    if (group) void mergeKsvLibrary({ track: group.track }, group.trackLabel || group.track);
    return;
  }
  const deleteButton = event.target.closest("[data-ksv-delete]");
  if (deleteButton && ksvLibrary) {
    const entry = ksvLibrary.entries.find(row => row.path === deleteButton.dataset.ksvDelete);
    if (entry) void deleteKsvLibrary(entry);
  }
});
$("#ksvLibrary")?.addEventListener("change", event => {
  const box = event.target.closest("[data-ksv-select]");
  if (!box) return;
  if (box.checked) ksvLibrarySelected.add(box.dataset.ksvSelect);
  else ksvLibrarySelected.delete(box.dataset.ksvSelect);
  ksvLibrarySyncSelection();
});
const ksvLibraryDrop = $("#ksvLibrary");
ksvLibraryDrop?.addEventListener("dragover", event => {
  event.preventDefault();
  ksvLibraryDrop.classList.add("dragging");
});
ksvLibraryDrop?.addEventListener("dragleave", () => ksvLibraryDrop.classList.remove("dragging"));
ksvLibraryDrop?.addEventListener("drop", event => {
  event.preventDefault();
  ksvLibraryDrop.classList.remove("dragging");
  void uploadKsvLibrary(event.dataTransfer?.files || []);
});

renderSpectatePage();
renderKsvLibrary();
if (S.view === "spectate") void loadKsvLibrary();

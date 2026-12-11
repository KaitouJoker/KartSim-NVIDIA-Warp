// Local replay library and its simplified in-panel player.
function replayTrackName(item) {
  return item?.track?.name || item?.track?.id || item?.name || "알 수 없는 트랙";
}

function replayKartName(item) {
  return item?.kart?.name || (item?.kart?.id != null ? `카트 ${item.kart.id}` : "알 수 없는 카트");
}

function replayResultText(item) {
  const finish = Number(item.raceMs);
  const duration = Number(item.durationSeconds ?? item.seconds);
  const distance = Number(item.distance);
  if (item.finished !== false && Number.isFinite(finish)) return `완주 ${raceTime(finish / 1000)}`;
  if (item.finished !== false && !item.outcome && Number.isFinite(duration)) return `완주 ${raceTime(duration)}`;
  return `미완주${Number.isFinite(duration) ? ` · 녹화 ${raceTime(duration)}` : ""}${Number.isFinite(distance) ? ` · 최장 ${Math.round(distance)} m` : ""}`;
}

function renderReplayList() {
  const list = $("#replayList");
  if (!list) return;
  if (S.replaysLoading && !S.replaysLoaded) {
    put("replayList", '<p class="dim" role="status">로컬 리플레이 불러오는 중…</p>');
    return;
  }
  if (S.replayError) {
    put("replayList", `<div class="replayEmpty"><b>리플레이 목록을 불러올 수 없습니다</b><p>${esc(S.replayError)}</p><button type="button" class="small" data-act="replays-refresh">다시 시도</button></div>`);
    return;
  }
  if (!S.replays.length) {
    put("replayList", '<div class="replayEmpty"><b>저장된 리플레이가 없습니다</b><p>kart-race 형식 JSON 파일을 프로젝트의 <code>webclone/local/replays</code> 폴더에 넣은 뒤 새로고침하세요.</p></div>');
    return;
  }
  put("replayList", S.replays.map(item => {
    const name = esc(item.name);
    if (item.error) {
      return `<article class="replayItem bad"><div class="replayText"><b>${name}</b><span>재생 불가: ${esc(item.error)}</span></div><div class="replayActions"><span class="dim">파일 확인 필요</span><button type="button" class="small danger" data-act="replay-delete" data-replay="${esc(item.id)}">삭제</button></div></article>`;
    }
    const track = replayTrackName(item), kart = replayKartName(item);
    return `<article class="replayItem">
      <div class="replayText">
        <b>${name}</b>
        <span>${esc(track)} · ${esc(kart)} · ${Number(item.participants) || 0}명 · ${Number(item.laps) || 0}랩 · ${replayResultText(item)}</span>
      </div>
      <div class="replayActions">
        <button type="button" class="small primary" data-act="replay-open" data-replay="${esc(item.id)}">관전</button>
        <button type="button" class="small danger" data-act="replay-delete" data-replay="${esc(item.id)}">삭제</button>
      </div>
    </article>`;
  }).join(""));
}

async function loadReplays(force = false) {
  if (S.replaysLoading) return;
  if (S.replaysLoaded && !force) {
    renderReplayList();
    return;
  }
  S.replaysLoading = true;
  S.replayError = "";
  renderReplayList();
  try {
    const data = await get("/api/replays");
    S.replays = Array.isArray(data.replays) ? data.replays : [];
    S.replaysLoaded = true;
  } catch (error) {
    S.replayError = error.message || String(error);
  } finally {
    S.replaysLoading = false;
    renderReplayList();
  }
}

function openReplay(id) {
  const item = S.replays.find(row => row.id === id);
  if (!item || item.error) return;
  S.replayOpen = id;
  $("#replayDialogTitle").textContent = `${replayTrackName(item)} · ${replayResultText(item)}`;
  const distance = Number(item.distance);
  $("#replayDialogMeta").textContent = `${item.name} · ${replayKartName(item)} · ${Number(item.participants) || 0}명 · ${Number(item.laps) || 0}랩${item.finished === false && Number.isFinite(distance) ? ` · 최장 ${Math.round(distance)} m` : ""}`;
  $("#replayFullLink").href = `/race/?id=${encodeURIComponent(id)}`;
  $("#replayFrame").src = `/race/?id=${encodeURIComponent(id)}&embed=1`;
  $("#replayDialog").showModal();
}

async function deleteReplay(id) {
  const item = S.replays.find(row => row.id === id);
  if (!item) return;
  const merged = item.source === "dual-ksv" ? "\n연결된 병합 KSV 사본도 함께 삭제됩니다." : "";
  if (!confirm(`리플레이 '${item.name}'을(를) 삭제할까요? 삭제 후 복구할 수 없습니다.${merged}`)) return;
  try {
    const result = await postJson("/api/replay-delete", { id });
    if (S.replayOpen === id) closeReplay();
    S.replays = S.replays.filter(row => row.id !== id);
    S.replayError = "";
    if (S.spectateResult?.replay?.id === id) {
      S.spectateResult = null;
      renderSpectatePage();
    }
    renderReplayList();
    note(true, `리플레이 삭제 완료: ${result.name || item.name}${result.mergedKsvDeleted ? " (병합 KSV 사본도 함께 정리됨)" : ""}`);
  } catch (error) {
    note(false, "리플레이 삭제 실패: " + (error.message || String(error)));
  }
}

function closeReplay() {
  const dialog = $("#replayDialog");
  if (!dialog?.open) return;
  $("#replayFrame").src = "about:blank";
  dialog.close();
  S.replayOpen = null;
}

function openMaps() {
  window.open("/maps/", "_blank", "noopener");
}

$("#replayDialog").addEventListener("cancel", event => {
  event.preventDefault();
  closeReplay();
});

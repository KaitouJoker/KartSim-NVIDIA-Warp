// Operation toasts (bottom-left) and persistent Inbox log.
const INBOX_STORAGE_KEY = "panel.inboxNotes";
const INBOX_MAX = 100;

function loadInboxNotes() {
  if (Array.isArray(S.inboxNotes)) return S.inboxNotes;
  try {
    const raw = JSON.parse(localStorage.getItem(INBOX_STORAGE_KEY) || "[]");
    S.inboxNotes = Array.isArray(raw) ? raw.slice(0, INBOX_MAX) : [];
  } catch {
    S.inboxNotes = [];
  }
  if (typeof S.inboxUnread !== "number") S.inboxUnread = 0;
  if (typeof S.inboxUnreadError !== "boolean") S.inboxUnreadError = false;
  if (!S.inboxFilter) S.inboxFilter = "all";
  return S.inboxNotes;
}

function saveInboxNotes() {
  try {
    localStorage.setItem(INBOX_STORAGE_KEY, JSON.stringify((S.inboxNotes || []).slice(0, INBOX_MAX)));
  } catch {
    // Ignore storage quota errors.
  }
}

function syncInboxBadge() {
  const badge = $("#inboxBadge");
  const btn = $("#inboxTool");
  if (!badge) return;
  const unread = Number(S.inboxUnread) || 0;
  badge.hidden = unread <= 0;
  badge.textContent = unread > 99 ? "99+" : String(unread);
  badge.classList.toggle("hasError", Boolean(S.inboxUnreadError));
  if (btn) btn.classList.toggle("hasUnread", unread > 0);
}

function renderInboxDialog() {
  const list = $("#inboxList");
  const meta = $("#inboxDialogMeta");
  if (!list) return;
  const all = loadInboxNotes();
  const filter = S.inboxFilter === "bad" ? "bad" : "all";
  const items = filter === "bad" ? all.filter(item => !item.ok) : all;
  const errCount = all.filter(item => !item.ok).length;
  if (meta) {
    meta.textContent = all.length
      ? `총 ${all.length}건${errCount ? ` · 오류 ${errCount}건` : ""}`
      : "기록된 작업 로그가 없습니다.";
  }
  for (const btn of document.querySelectorAll("[data-inbox-filter]")) {
    const on = btn.dataset.inboxFilter === filter;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-pressed", String(on));
  }
  if (!items.length) {
    list.innerHTML = `<p class="dim inboxEmpty">${filter === "bad" ? "오류 로그가 없습니다." : "클릭한 버튼과 작업 알림(큐 등록, 중지, 연장, 오류 등)이 여기에 기록됩니다."}</p>`;
    return;
  }
  list.innerHTML = items.map(item => {
    const cls = !item.ok ? "bad" : item.tone === "warn" ? "warn" : "ok";
    const tag = !item.ok ? "오류" : item.tone === "warn" ? "주의" : "알림";
    const stamp = item.date ? `${item.date} ${item.at}` : item.at;
    return `<div class="inboxItem ${cls}"><div class="inboxItemHead"><span class="inboxTag ${cls}">${tag}</span><time>${esc(stamp || "")}</time></div><pre>${esc(item.text || "")}</pre></div>`;
  }).join("");
}

function openInboxDialog() {
  loadInboxNotes();
  S.inboxUnread = 0;
  S.inboxUnreadError = false;
  syncInboxBadge();
  renderInboxDialog();
  const dialog = $("#inboxDialog");
  if (dialog && !dialog.open) dialog.showModal();
}

function closeInboxDialog() {
  const dialog = $("#inboxDialog");
  if (dialog?.open) dialog.close();
}

function clearInboxNotes() {
  S.inboxNotes = [];
  S.inboxUnread = 0;
  S.inboxUnreadError = false;
  saveInboxNotes();
  syncInboxBadge();
  renderInboxDialog();
}

function setInboxFilter(filter) {
  S.inboxFilter = filter === "bad" ? "bad" : "all";
  renderInboxDialog();
}

function note(ok, text, tone) {
  const now = new Date();
  const at = now.toTimeString().slice(0, 8);
  const date = `${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
  const entry = { ok: Boolean(ok), text: String(text || ""), tone: tone || "", at, date };

  S.notes.unshift(entry);
  S.notes.length = Math.min(S.notes.length, 12);

  const inbox = loadInboxNotes();
  inbox.unshift(entry);
  if (inbox.length > INBOX_MAX) inbox.length = INBOX_MAX;
  saveInboxNotes();

  const dialog = $("#inboxDialog");
  if (dialog?.open) {
    renderInboxDialog();
  } else {
    S.inboxUnread = (Number(S.inboxUnread) || 0) + 1;
    if (!entry.ok) S.inboxUnreadError = true;
    syncInboxBadge();
  }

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

const NOTIFIED_EVENTS_KEY = "panel.notifiedJobEvents";
function loadNotifiedEvents() {
  if (Array.isArray(S.notifiedJobEvents)) return S.notifiedJobEvents;
  try {
    const raw = JSON.parse(localStorage.getItem(NOTIFIED_EVENTS_KEY) || "[]");
    S.notifiedJobEvents = Array.isArray(raw) ? raw.slice(-50) : [];
  } catch {
    S.notifiedJobEvents = [];
  }
  return S.notifiedJobEvents;
}
function markEventNotified(eventKey) {
  const list = loadNotifiedEvents();
  if (list.includes(eventKey)) return false;
  list.push(eventKey);
  if (list.length > 50) list.splice(0, list.length - 50);
  try { localStorage.setItem(NOTIFIED_EVENTS_KEY, JSON.stringify(list)); } catch {}
  return true;
}

// A task the page was watching stopped being active: say 报错 / 终止 in the corner (once per event across reloads).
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
    if (job.status !== "failed" && job.status !== "stopped") continue;
    const eventKey = `${job.name}:${job.status}:${Math.round(Number(job.ended) || 0)}`;
    if (!markEventNotified(eventKey)) continue;
    if (job.status === "failed") {
      note(false, `작업 ${job.name}이(가) 오류로 종료되었습니다. ${job.error ? "원인: " + job.error : "작업 기록의 '...' 메뉴에서 상세 내용을 확인하세요."}`);
    } else if (job.status === "stopped") {
      note(true, `작업 ${job.name}이(가) 중지되었습니다. 이미 저장된 모델과 기록은 유지됩니다.`, "warn");
    }
  }
}

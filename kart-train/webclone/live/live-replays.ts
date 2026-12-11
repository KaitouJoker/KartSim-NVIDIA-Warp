/** Local league recordings: the same delete control as 내 리플레이, backed by the offline server. */
import { activeBrowserSession } from "./src/account/account-runtime";
import { featuredEntries, type ReadyReplayController } from "./src/timeattack/ready-replays";
import { parseFeaturedReplays } from "./src/timeattack/timeattack-api";
import type { ReplayMenuEntry } from "./src/ui/main-menu-view";
import { openMessengerMessage } from "./src/ui/messenger-dialogs";

export async function loadLocalFeaturedMenu(): Promise<ReplayMenuEntry[]> {
  const session = activeBrowserSession();
  if (!session) throw new Error("리그 리플레이를 보려면 먼저 로그인해 주세요.");
  const payload = await session.requestJson("/api/timeattack/featured");
  const rows = parseFeaturedReplays(payload);
  const raw = (payload as { replays?: Array<{ id?: unknown; deletable?: unknown }> }).replays ?? [];
  const deletable = new Set(raw.filter(row => row.deletable === true).map(row => row.id));
  return featuredEntries(rows).map(entry => ({ ...entry, deletable: deletable.has(entry.featuredId) }));
}

export async function deleteLeagueReplay(controller: ReadyReplayController, entry: ReplayMenuEntry): Promise<boolean> {
  const library = controller.host.getLibrary();
  const session = activeBrowserSession();
  if (!library || !session || controller.disposed || controller.replayBusy || entry.source !== "featured"
      || !entry.deletable || !entry.featuredId) return false;
  controller.replayBusy = true;
  try {
    const agreed = await openMessengerMessage(library as never, controller.host.root, "리그 리플레이",
      `이 리플레이를 삭제할까요?|${entry.title}|삭제 후에도 다시 내보낼 수 있으며 학습 모델은 유지됩니다.`, { yes: "삭제", no: "취소" });
    if (!agreed || controller.disposed) return false;
    const result = await session.requestJson("/api/timeattack/featured/delete",
      { method: "POST", body: JSON.stringify({ id: entry.featuredId }) }) as { deleted?: boolean };
    if (result.deleted !== true) throw new Error("삭제가 완료되지 않았습니다. 목록을 새로고침한 후 다시 시도해 주세요.");
    return true;
  } finally {
    controller.replayBusy = false;
  }
}

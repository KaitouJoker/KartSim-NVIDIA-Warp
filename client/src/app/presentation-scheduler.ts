import { aiRaceOf } from "../timeattack/ai-race";
import { loadRenderFpsCap, parseRenderFpsCap, subscribeRenderFpsCap, type RenderFpsCap } from "./render-fps-cap";

export type PresentationCallback = (nowMs: number) => void;

export interface PresentationSchedulerEnvironment {
  nowMs(): number;
  isVisible(): boolean;
  requestFrame(callback: PresentationCallback): number;
  cancelFrame(id: number): void;
  requestTask(callback: () => void, delayMs: number): number;
  cancelTask(id: number): void;
  disposeTasks?(): void;
}

export interface PresentationSchedulerOptions {
  /** Render FPS cap (0 = uncapped). Omit to read localStorage and follow live updates. */
  renderFpsCap?: number;
  /** Whether to subscribe to live cap updates via saveRenderFpsCap(). */
  followStoredCap?: boolean;
}

/**
 * Minimum spacing (ms) between unlocked background simulation tasks between
 * display refreshes. 4 ms (~250 Hz cap) stays well above the fastest AI tick
 * (8 ms / 125 Hz) while preventing tight back-to-back spin loops.
 */
export const UNLOCKED_TASK_INTERVAL_MS = 4;

/**
 * Sub-frame tolerance (ms) for the rAF deadline accumulator so minor jitter on
 * a 240 Hz display (4 x 4.167 ms = 16.667 ms) hits exact 60.000 FPS without
 * missing a refresh and dropping to 48 FPS.
 */
const FRAME_CAP_TOLERANCE_MS = 1.0;

/**
 * Owns one cancellable presentation request, independently of the physics clock.
 * Unlocked requests are delivered by asynchronous tasks between display refreshes
 * and by the next display refresh, whichever comes first; only the latter presents.
 */
export class PresentationScheduler {
  private nextId = 0;
  private nextFrameToken = 0;
  private pending?: { id: number; callback: PresentationCallback; unlocked: boolean; task?: number };
  private displayFrame?: { token: number; handle: number };
  private lastTaskAtMs = -Infinity;
  private renderFpsCap: RenderFpsCap;
  private nextDueMs = 0;
  private unsubscribeCap?: () => void;
  disposed = false;
  lastFrameUnlocked = false;
  /** Whether the frame being delivered runs in a display refresh and should draw. */
  lastFramePresents = true;

  constructor(
    private readonly environment: PresentationSchedulerEnvironment,
    options: PresentationSchedulerOptions = {},
  ) {
    this.renderFpsCap = options.renderFpsCap !== undefined
      ? parseRenderFpsCap(options.renderFpsCap)
      : loadRenderFpsCap();
    const follow = options.followStoredCap ?? (options.renderFpsCap === undefined);
    if (follow) {
      this.unsubscribeCap = subscribeRenderFpsCap(cap => this.setRenderFpsCap(cap));
    }
  }

  getRenderFpsCap(): RenderFpsCap {
    return this.renderFpsCap;
  }

  /** Apply a new render FPS cap immediately without resetting the loop or reloading. */
  setRenderFpsCap(cap: number): void {
    const next = parseRenderFpsCap(cap);
    if (this.renderFpsCap === next) return;
    this.renderFpsCap = next;
    this.nextDueMs = 0;
  }

  request(callback: PresentationCallback, unlocked: boolean): number {
    if (this.disposed) return 0;
    if (this.pending) return this.pending.id;
    const id = ++this.nextId;
    const pending = { id, callback, unlocked: unlocked && this.environment.isVisible() };
    this.pending = pending;
    if (pending.unlocked) this.postTask(pending);
    this.requestDisplayFrame();
    return id;
  }

  private postTask(pending: { id: number; task?: number }): void {
    // Space unlocked tasks apart so simulation does not flood the task queue
    // or starve input, compositing, and capture between display refreshes.
    const delayMs = Math.max(0, UNLOCKED_TASK_INTERVAL_MS - (this.environment.nowMs() - this.lastTaskAtMs));
    pending.task = this.environment.requestTask(() => this.deliverTask(pending.id), delayMs);
  }

  /** A pending refresh survives task deliveries, so each refresh presents once. */
  private requestDisplayFrame(): void {
    if (this.displayFrame) return;
    const token = ++this.nextFrameToken;
    const handle = this.environment.requestFrame(atMs => {
      if (this.displayFrame?.token !== token) return;
      this.displayFrame = undefined;
      this.deliverDisplayFrame(atMs);
    });
    this.displayFrame = { token, handle };
  }

  private deliverTask(id: number): void {
    const pending = this.pending;
    if (this.disposed || pending?.id !== id) return;
    pending.task = undefined;
    // A tab can become hidden after an asynchronous task has already been posted;
    // the display refresh that is still pending delivers the frame instead.
    if (!this.environment.isVisible()) {
      pending.unlocked = false;
      return;
    }
    this.pending = undefined;
    const nowMs = this.environment.nowMs();
    this.lastFrameUnlocked = true;
    this.lastFramePresents = false;
    this.lastTaskAtMs = nowMs;
    pending.callback(nowMs);
  }

  private deliverDisplayFrame(atMs: number): void {
    const pending = this.pending;
    if (this.disposed || !pending) return;
    if (this.renderFpsCap > 0) {
      const intervalMs = 1000 / this.renderFpsCap;
      if (this.nextDueMs > 0 && atMs < this.nextDueMs - FRAME_CAP_TOLERANCE_MS) {
        this.requestDisplayFrame();
        return;
      }
      this.nextDueMs = this.nextDueMs > 0 && atMs - this.nextDueMs <= 2 * intervalMs
        ? Math.max(atMs + 0.5 * intervalMs, this.nextDueMs + intervalMs)
        : atMs + intervalMs;
    }
    if (pending.task !== undefined) this.environment.cancelTask(pending.task);
    this.pending = undefined;
    this.lastFrameUnlocked = pending.unlocked;
    this.lastFramePresents = true;
    if (pending.unlocked) this.lastTaskAtMs = this.environment.nowMs();
    pending.callback(atMs);
  }

  cancel(): void {
    const pending = this.pending;
    const displayFrame = this.displayFrame;
    this.pending = undefined;
    this.displayFrame = undefined;
    if (pending?.task !== undefined) this.environment.cancelTask(pending.task);
    if (displayFrame) this.environment.cancelFrame(displayFrame.handle);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.nextDueMs = 0;
    this.unsubscribeCap?.();
    this.unsubscribeCap = undefined;
    this.cancel();
    this.environment.disposeTasks?.();
  }
}

/** Asynchronous timer tasks advance between display refreshes and yield to input, rendering, and capture. */
export function createBrowserPresentationScheduler(): PresentationScheduler {
  const tasks = new Map<number, { callback: () => void; timer: ReturnType<typeof setTimeout> }>();
  let nextTask = 0;
  const runTask = (id: number) => {
    const task = tasks.get(id);
    if (!task) return;
    tasks.delete(id);
    task.callback();
  };
  return new PresentationScheduler({
    nowMs: () => performance.now(),
    isVisible: () => document.visibilityState !== "hidden",
    requestFrame: callback => requestAnimationFrame(callback),
    cancelFrame: id => cancelAnimationFrame(id),
    requestTask(callback, delayMs) {
      const id = ++nextTask;
      // Always yield through setTimeout so slow frames cannot spin back-to-back
      // MessageChannel tasks and starve input, compositing, or capture.
      const timer = setTimeout(() => runTask(id), Math.max(1, delayMs));
      tasks.set(id, { callback, timer });
      return id;
    },
    cancelTask(id) {
      const task = tasks.get(id);
      if (task) clearTimeout(task.timer);
      tasks.delete(id);
    },
    disposeTasks() {
      for (const task of tasks.values()) {
        clearTimeout(task.timer);
      }
      tasks.clear();
    },
  });
}

export interface PresentationLoopPresenter {
  presentationScheduler?: PresentationScheduler;
  presentationDisposed?: boolean;
  animationFrame: number;
  frame: PresentationCallback;
  host?: {
    gameOptions?: { verticalSync?: boolean };
    paused: boolean;
    shell: { started: boolean; halted?: boolean };
    session: { lifecycle: unknown; selection?: unknown };
  };
  stages?: { currentName?: string };
  multiplayerStage?: { touchDrivingAvailable: boolean };
}

interface PresentationSchedulingDependencies {
  requestFrame(callback: PresentationCallback): number;
  isRaceFinished?(lifecycle: unknown): boolean;
  createScheduler?(): PresentationScheduler;
}

export function isPresentationUnlocked(
  presenter: PresentationLoopPresenter,
  isRaceFinished?: (lifecycle: unknown) => boolean,
): boolean {
  const host = presenter.host;
  if (!host || host.gameOptions?.verticalSync === true || host.paused || host.shell.halted) return false;
  if (presenter.stages?.currentName === "MultiplayerDrivingStage") {
    return presenter.multiplayerStage?.touchDrivingAvailable === true;
  }
  return presenter.stages?.currentName === "TimeAttackStage" && host.shell.started &&
    !aiRaceOf(host.session.selection) && !isRaceFinished?.(host.session.lifecycle);
}

export function schedulePresentationFrame(
  presenter: PresentationLoopPresenter,
  dependencies: PresentationSchedulingDependencies,
): void {
  if (presenter.presentationDisposed) {
    presenter.animationFrame = 0;
    return;
  }
  presenter.animationFrame = presenter.presentationScheduler
    ? presenter.presentationScheduler.request(presenter.frame,
      isPresentationUnlocked(presenter, dependencies.isRaceFinished))
    : dependencies.requestFrame(presenter.frame);
}

export function startPresentationLoop(
  presenter: PresentationLoopPresenter,
  dependencies: PresentationSchedulingDependencies,
): void {
  if (presenter.presentationDisposed) return;
  presenter.presentationScheduler ??= dependencies.createScheduler?.() ?? createBrowserPresentationScheduler();
  schedulePresentationFrame(presenter, dependencies);
}

export function disposePresentationLoop(
  presenter: PresentationLoopPresenter & {
    nextFrameCallbacks: Array<{ reject(error: unknown): void }>;
  },
): void {
  // Keep an explicit guard even if disposal happens before the first start.
  presenter.presentationDisposed = true;
  presenter.presentationScheduler?.dispose();
  presenter.animationFrame = 0;
  for (const callback of presenter.nextFrameCallbacks.splice(0)) {
    callback.reject(new Error("页面已关闭。"));
  }
}

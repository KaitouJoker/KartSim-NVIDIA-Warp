import { observeOf } from "./replay-observe";
import { aiRaceOf } from "./ai-race";
import { updateAITelemetryHud } from "./ai-telemetry-hud";
import { updateAILidarHud } from "./ai-lidar-hud";
import { updateAICriticHud } from "./ai-critic-hud";
import { updateAINetworkHud } from "./ai-network-hud";

interface Renderer {
  getDrawingBufferSize(target: unknown): void;
  render(scene: unknown, camera: unknown): void;
}

interface RenderPhysics {
  consumeTimeAttackTachometerGaugePreserve(): unknown;
  consumeTimeAttackTachometerNormalBooster(): unknown;
  driveCameraRuntime?(): unknown;
}

interface RenderLifecycle {
  pausedTotalMs: number;
  effectiveTime(nowMs: number): number;
}

export interface TimeAttackRenderStage {
  released: boolean;
  milliseconds: number;
  effectiveNowMs: number;
  ghostPoses: unknown;
  lastAICameraState?: unknown;
  host: {
    renderer: Renderer;
    drawingBufferSize: unknown;
    session: {
      selection?: unknown;
      lifecycle: RenderLifecycle;
      warpHud?: { hidden: boolean };
      tachometer?: unknown;
      /** 逆向提示 (ui/wrong-way-warning.ts). */
      wrongWay?: { render(renderer: Renderer, nowMs: number): void };
      /** 创世 9 自动版's prompts (ui/autopilot-prank.ts). */
      autopilot?: { render(renderer: Renderer, nowMs: number, width: number, height: number): void };
      outlineBatch?: { flush(): void };
      kartMotionBlur?: { render(renderer: Renderer, nowMs: number): void };
    };
    workProfiler?: { mark(name: string, nowMs: number): void };
    tachometerGaugePreserve: { update(nowMs: number, request: unknown): unknown };
    scene: unknown;
    camera: unknown;
    getPhysics(): RenderPhysics;
    getTrack(): { skydome?: unknown };
  };
  ui?: {
    result?: { render(renderer: Renderer, worldAxis: unknown, depthAxis: unknown): void };
    action2D?: {
      render(renderer: Renderer, nowMs: number, worldAxis: unknown, depthAxis: unknown): void;
    };
  };
  renderGameplayUi(nowMs: number, ghostPoses: unknown): void;
}

export interface TimeAttackRenderDependencies {
  nowMs(): number;
  isRaceFinished(lifecycle: RenderLifecycle): boolean;
  compose(
    renderer: Renderer,
    renderUi: () => void,
    renderWorld: () => void,
    renderSkydome: (() => void) | undefined,
    renderPost: () => void,
  ): void;
  updateTachometer(
    tachometer: unknown,
    physics: RenderPhysics,
    effectiveNowMs: number,
    normalizedNowMs: number,
    rawNowMs: number,
    pausedTotalMs: number,
    preserve: unknown,
    booster: unknown,
  ): void;
  renderTachometer(tachometer: unknown, renderer: Renderer): void;
  prepareWorldScene(scene: unknown, camera: unknown, skydome?: boolean,
    mark?: (name: string) => void): void;
  renderWithColorPipeline(renderer: Renderer, draw: () => void): void;
  worldAxis: unknown;
  depthAxis: unknown;
}

/** Submit UI, world, sky and post-processing passes in release order. */
export function renderTimeAttackStage(
  stage: TimeAttackRenderStage,
  dependencies: TimeAttackRenderDependencies,
): void {
  if (stage.released) return;
  const { host } = stage;
  const rawNowMs = stage.milliseconds;
  const effectiveNowMs = stage.effectiveNowMs;
  const ghostPoses = stage.ghostPoses;
  const mark = host.workProfiler
    ? (name: string) => host.workProfiler!.mark(name, dependencies.nowMs())
    : undefined;

  dependencies.compose(
    host.renderer,
    () => {
      host.renderer.getDrawingBufferSize(host.drawingBufferSize);
      const gameplayVisible = !dependencies.isRaceFinished(host.session.lifecycle) &&
        !host.session.warpHud?.hidden;
      stage.renderGameplayUi(effectiveNowMs, ghostPoses);
      mark?.("ui");
      const preserveRequest = host.getPhysics().consumeTimeAttackTachometerGaugePreserve();
      const normalizedNowMs = Math.trunc(rawNowMs) >>> 0;
      const preserve = host.tachometerGaugePreserve.update(effectiveNowMs, preserveRequest);
      // OB 观看: the replay stage shows the watched rider's speed itself (ui/replay-console).
      if (host.session.tachometer && !observeOf(host.session)) {
        const booster = host.getPhysics().consumeTimeAttackTachometerNormalBooster();
        dependencies.updateTachometer(
          host.session.tachometer,
          host.getPhysics(),
          host.session.lifecycle.effectiveTime(rawNowMs),
          host.session.lifecycle.effectiveTime(normalizedNowMs),
          normalizedNowMs,
          host.session.lifecycle.pausedTotalMs,
          preserve,
          booster,
        );
        mark?.("tacho-update");
        if (gameplayVisible) {
          dependencies.renderTachometer(host.session.tachometer, host.renderer);
        }
        mark?.("tacho-render");
      }
      if (gameplayVisible) host.session.wrongWay?.render(host.renderer, effectiveNowMs);
      if (gameplayVisible) host.session.autopilot?.render(host.renderer, effectiveNowMs,
        Number(dependencies.worldAxis), Number(dependencies.depthAxis));
      stage.ui?.result?.render(host.renderer, dependencies.worldAxis, dependencies.depthAxis);
      stage.ui?.action2D?.render(host.renderer, effectiveNowMs,
        dependencies.worldAxis, dependencies.depthAxis);
      mark?.("ui-action2d");
    },
    () => {
      host.session.outlineBatch?.flush();
      dependencies.prepareWorldScene(host.scene, host.camera, false, mark);
      mark?.("rw-keys");
      dependencies.renderWithColorPipeline(host.renderer,
        () => host.renderer.render(host.scene, host.camera));
      mark?.("rw-render");
      mark?.("render-world");
    },
    host.getTrack().skydome
      ? () => {
          dependencies.prepareWorldScene(host.getTrack().skydome, host.camera);
          dependencies.renderWithColorPipeline(host.renderer,
            () => host.renderer.render(host.getTrack().skydome, host.camera));
          mark?.("render-skydome");
        }
      : undefined,
    () => {
      host.session.kartMotionBlur?.render(host.renderer, effectiveNowMs);
      mark?.("render-post");
    },
  );
  const ai = aiRaceOf(host.session.selection);
  if (ai && !stage.released) {
    const cameraState = stage.lastAICameraState ?? host.getPhysics().driveCameraRuntime?.();
    updateAITelemetryHud(ai, host, cameraState, effectiveNowMs);
    updateAILidarHud(ai, host, cameraState, effectiveNowMs);
    updateAICriticHud(ai, host, cameraState, effectiveNowMs);
    updateAINetworkHud(ai, host, cameraState, effectiveNowMs);
    mark?.("ai-hud");
  }
}

export interface SpecInspectorPayload {
  trackId: string;
  kartId: number;
  kartName?: string;
  engineGrade?: number;
  speed: number;
  version?: string;
  isAi: boolean;
  aiBuildCode?: string;
  aiFlyingPetId?: number;
  garageState: unknown;
  flyingPetItem?: { itemId?: number; internalId?: string; name?: string } | null;
  flyingPetAbility?: unknown;
  baseSpec: Record<string, unknown>;
  tunedSpec: Record<string, unknown>;
  finalSpec: Record<string, unknown>;
}

const KEYS = [
  "forwardAccel",
  "dragFactor",
  "driftEscapeForce",
  "cornerDrawFactor",
  "normalBoosterTime",
  "startBoosterTimeSpeed",
  "startBoosterTimeItem",
  "startForwardAccelSpeed",
  "startForwardAccelItem",
  "driftMaxGauge",
  "transAccelFactor",
  "boostAccelFactor",
] as const;

const fmt = (v: unknown): string =>
  typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : String(v ?? "—");

const fmtDelta = (base: unknown, fin: unknown): { text: string; changed: boolean } => {
  if (typeof base !== "number" || typeof fin !== "number") return { text: "—", changed: false };
  const d = fin - base;
  if (Math.abs(d) < 1e-6) return { text: "0", changed: false };
  const s = Number.isInteger(d) ? String(d) : d.toFixed(4);
  return { text: d > 0 ? `+${s}` : s, changed: true };
};

let lastPayload: SpecInspectorPayload | null = null;
let keyBound = false;

function ensureElements(): { btn: HTMLButtonElement; panel: HTMLDivElement } {
  let btn = document.getElementById("kart-spec-inspector-btn") as HTMLButtonElement | null;
  let panel = document.getElementById("kart-spec-inspector-panel") as HTMLDivElement | null;

  if (!btn) {
    btn = document.createElement("button");
    btn.id = "kart-spec-inspector-btn";
    btn.type = "button";
    btn.textContent = "스펙 진단 (F8)";
    Object.assign(btn.style, {
      position: "fixed",
      top: "10px",
      right: "10px",
      zIndex: "99999",
      padding: "6px 10px",
      fontSize: "12px",
      fontFamily: "monospace",
      background: "#111827",
      color: "#f9fafb",
      border: "1px solid #4b5563",
      borderRadius: "6px",
      cursor: "pointer",
      opacity: "0.9",
    });
    btn.onclick = () => {
      const p = document.getElementById("kart-spec-inspector-panel");
      if (p) p.style.display = p.style.display === "none" ? "block" : "none";
    };
    document.body.appendChild(btn);
  }

  if (!panel) {
    panel = document.createElement("div");
    panel.id = "kart-spec-inspector-panel";
    Object.assign(panel.style, {
      position: "fixed",
      top: "44px",
      right: "10px",
      width: "460px",
      maxHeight: "82vh",
      overflowY: "auto",
      zIndex: "99999",
      padding: "12px",
      fontSize: "12px",
      fontFamily: "Consolas, monospace",
      background: "rgba(15, 23, 42, 0.95)",
      color: "#e5e7eb",
      border: "1px solid #475569",
      borderRadius: "8px",
      boxShadow: "0 8px 24px rgba(0,0,0,0.45)",
      display: "none",
    });
    document.body.appendChild(panel);
  }

  if (!keyBound) {
    keyBound = true;
    window.addEventListener("keydown", e => {
      if (e.key === "F8") {
        e.preventDefault();
        const p = document.getElementById("kart-spec-inspector-panel");
        if (p) p.style.display = p.style.display === "none" ? "block" : "none";
      }
    });
  }

  return { btn, panel };
}

export function updateSpecInspector(payload: SpecInspectorPayload): void {
  lastPayload = payload;
  if (typeof document === "undefined" || !document.body) return;

  const { panel } = ensureElements();
  const rows = KEYS.map(k => {
    const b = payload.baseSpec?.[k];
    const t = payload.tunedSpec?.[k];
    const f = payload.finalSpec?.[k];
    const { text, changed } = fmtDelta(b, f);
    const color = changed ? "#4ade80" : "#9ca3af";
    return `<tr>
      <td style="padding:2px 6px;color:#cbd5e1">${k}</td>
      <td style="padding:2px 6px;text-align:right">${fmt(b)}</td>
      <td style="padding:2px 6px;text-align:right">${fmt(t)}</td>
      <td style="padding:2px 6px;text-align:right;font-weight:bold;color:#f8fafc">${fmt(f)}</td>
      <td style="padding:2px 6px;text-align:right;color:${color}">${text}</td>
    </tr>`;
  }).join("");

  const hasGarage = Boolean(
    payload.garageState && typeof payload.garageState === "object" && Object.keys(payload.garageState as object).length > 0
  );
  const petLabel = payload.flyingPetItem
    ? `#${payload.flyingPetItem.itemId ?? "?"} (${payload.flyingPetItem.internalId ?? payload.flyingPetItem.name ?? ""})`
    : "없음 (미적용)";

  panel.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
      <strong style="color:#38bdf8">[Web Client] 실제 적용 물리 스펙</strong>
      <button id="kart-spec-copy-btn" type="button" style="padding:3px 8px;font-size:11px;background:#1e293b;color:#e2e8f0;border:1px solid #64748b;border-radius:4px;cursor:pointer">JSON 복사</button>
    </div>
    <div style="line-height:1.5;margin-bottom:8px;padding:6px;background:#0f172a;border-radius:4px">
      <div>트랙/카트: <b>${payload.trackId}</b> / <b>#${payload.kartId}</b> ${payload.kartName ?? ""} (grade=${payload.engineGrade ?? "?"})</div>
      <div>속도/버전: <b>speed=${payload.speed}</b> / <b>version=${payload.version ?? "?"}</b> / 모드=<b>${payload.isAi ? "AI 리플레이" : "유저 주행"}</b></div>
      <div>AI 입력값: build=<code>${payload.aiBuildCode || "(없음)"}</code>, pet=<code>${payload.aiFlyingPetId ?? "(없음)"}</code></div>
      <div>실제 플라잉펫: <b style="color:${payload.flyingPetItem ? "#4ade80" : "#f87171"}">${petLabel}</b></div>
      <div>실제 garageState: <b style="color:${hasGarage ? "#4ade80" : "#f87171"}">${hasGarage ? "적용됨" : "비어있음(순정)"}</b></div>
    </div>
    <table style="width:100%;border-collapse:collapse;font-size:11px;margin-bottom:8px">
      <thead>
        <tr style="border-bottom:1px solid #475569;color:#94a3b8">
          <th style="text-align:left;padding:3px 6px">파라미터</th>
          <th style="text-align:right;padding:3px 6px">순정</th>
          <th style="text-align:right;padding:3px 6px">파츠후</th>
          <th style="text-align:right;padding:3px 6px">최종</th>
          <th style="text-align:right;padding:3px 6px">Δ</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
    <details>
      <summary style="cursor:pointer;color:#93c5fd">garageState / flyingPetAbility 원본 보기</summary>
      <pre style="white-space:pre-wrap;word-break:break-all;font-size:11px;background:#020617;padding:6px;border-radius:4px;margin-top:4px">${
        JSON.stringify({ garageState: payload.garageState, flyingPetAbility: payload.flyingPetAbility }, null, 2)
      }</pre>
    </details>
  `;

  const copyBtn = document.getElementById("kart-spec-copy-btn");
  if (copyBtn) {
    copyBtn.onclick = () => {
      if (!lastPayload) return;
      const summary = {
        source: "web-client",
        trackId: lastPayload.trackId,
        kartId: lastPayload.kartId,
        speed: lastPayload.speed,
        version: lastPayload.version,
        isAi: lastPayload.isAi,
        aiBuildCode: lastPayload.aiBuildCode,
        aiFlyingPetId: lastPayload.aiFlyingPetId,
        flyingPetItem: lastPayload.flyingPetItem,
        garageState: lastPayload.garageState,
        finalSpec: Object.fromEntries(KEYS.map(k => [k, lastPayload!.finalSpec?.[k]])),
      };
      navigator.clipboard?.writeText(JSON.stringify(summary, null, 2));
      copyBtn.textContent = "복사됨";
      setTimeout(() => { copyBtn.textContent = "JSON 복사"; }, 1200);
    };
  }
}

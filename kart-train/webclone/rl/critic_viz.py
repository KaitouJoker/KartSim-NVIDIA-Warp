"""Critic evaluation trace recorder and interactive HTML visualizer.

Captures per-step official time-attack telemetry (progress_m, x, y, z, speed_kmh,
normalized_return, critic predicted value, and HL-Gauss bin distribution / std)
and renders a self-contained interactive HTML report with:
  1) 2D track map heatmap (selectable metric + wall-contact markers)
  2) Distance-based charts (normalized return vs. critic expected value +/- 1 std, speed)
  3) Per-tick HL-Gauss bin probability distribution inspector (synced hover & scrubber)

CLI usage:
    python critic_viz.py path/to/critic-trace.json [--out path/to/report.html]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any


def _safe_round(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _round_list(values: list[float], digits: int = 4) -> list[float] | None:
    out: list[float] = []
    for v in values:
        f = float(v)
        if not math.isfinite(f):
            return None
        out.append(round(f, digits))
    return out


def extract_critic_step(
    policy: Any,
    obs_t: Any,
    win_t: Any = None,
    *,
    is_foundation: bool = False,
    hvalid_t: Any = None,
    hidden_t: Any = None,
    include_obs: bool = False,
) -> dict[str, Any]:
    """Evaluate policy critic at the current step (batch size 1) without gradients.

    Works for:
      - train.Policy (mlp_82, MSE or HL-Gauss)
      - model_registry.WideMlpPolicy (wide_mlp_82, MSE or HL-Gauss)
      - pro_model.ProPolicy (pro_137 / pro_137_xl, Twin-Gamma MSE or HL-Gauss)
      - FoundationPolicy (MSE fallback)
    """
    import torch

    out: dict[str, Any] = {
        "pred_value": 0.0,
        "pred_std": 0.0,
        "pred_entropy": 0.0,
        "probs": None,
    }
    if include_obs and obs_t is not None:
        try:
            obs_row = obs_t.detach().float()
            if obs_row.ndim >= 2:
                obs_row = obs_row[0]
            obs_vals = _round_list(obs_row.reshape(-1).cpu().tolist(), 5)
            if obs_vals is not None:
                out["obs"] = obs_vals
        except Exception:
            pass
    try:
        with torch.no_grad():
            critic_loss = str(getattr(policy, "critic_loss", "mse") or "mse")
            raw_critic = None
            is_twin = False

            if is_foundation and hasattr(policy, "actor") and hasattr(policy, "critic"):
                tok, tok_valid, z, _ = policy.actor.encode_tokens(obs_t, policy.veh_normalizer)
                val = policy.critic(tok, tok_valid, z)
                out["pred_value"] = float(val.reshape(-1)[0].item())
                return out

            if getattr(policy, "uses_recurrent", False) and (hasattr(policy, "value_logits_step") or hasattr(policy, "value_step")):
                h_in = hidden_t if hidden_t is not None else policy.init_hidden(obs_t.shape[0], obs_t.device)
                raw_critic = policy.value_logits_step(obs_t, h_in) if hasattr(policy, "value_logits_step") else policy.value_step(obs_t, h_in)
                is_twin = bool(getattr(policy, "twin_critic", True))
            elif win_t is not None and hasattr(policy, "norm_obs_and_win") and hasattr(policy, "critic_body"):
                # ProPolicy (pro_137 / pro_137_xl): Twin-Gamma [V_short, V_long]
                n_obs, n_win = policy.norm_obs_and_win(obs_t, win_t)
                raw_critic = policy.critic_head(policy.critic_body(n_obs, n_win))
                is_twin = True
            elif (hasattr(policy, "critic_logits") or hasattr(policy, "value")) and hasattr(policy, "critic_stem"):
                # ResMlpPolicy (resmlp_82_silu / resmlp_82_twin)
                raw_critic = policy.critic_logits(obs_t) if hasattr(policy, "critic_logits") else policy.value(obs_t)
                is_twin = bool(getattr(policy, "twin_critic", False))
            elif hasattr(policy, "norm") and hasattr(policy, "critic"):
                # train.Policy (mlp_82) or WideMlpPolicy
                raw_critic = policy.critic(policy.norm(obs_t))
            else:
                return out

            if critic_loss in ("hl_gauss", "hl_gauss_popart") and hasattr(policy, "critic_centers"):
                centers = policy.critic_centers.detach().float()
                bins = int(getattr(policy, "critic_bins", centers.numel()))
                is_popart = (
                    critic_loss == "hl_gauss_popart"
                    and hasattr(policy, "critic_popart_mean")
                    and hasattr(policy, "critic_popart_std")
                )
                if is_twin:
                    logits = raw_critic.reshape(-1, 2, bins).float()[0]  # [2, bins]
                    probs = logits.softmax(-1)
                    if is_popart:
                        mu = policy.critic_popart_mean.detach().float().reshape(2, 1)
                        sd = policy.critic_popart_std.detach().float().reshape(2, 1).clamp_min(1e-2)
                        eff_centers = mu + sd * centers.unsqueeze(0)
                    else:
                        eff_centers = centers.unsqueeze(0)
                    means = (probs * eff_centers).sum(-1)  # [2]
                    vars_ = (probs * (eff_centers - means.unsqueeze(-1)).pow(2)).sum(-1).clamp_min(0.0)
                    stds = vars_.sqrt()
                    ents = -(probs * (probs.clamp_min(1e-12)).log()).sum(-1)
                    # Primary display uses V_long (index 1, full-horizon return) while preserving both heads.
                    out["pred_value"] = float(means[1].item())
                    out["pred_std"] = float(stds[1].item())
                    out["pred_entropy"] = float(ents[1].item())
                    out["pred_value_short"] = float(means[0].item())
                    out["pred_value_long"] = float(means[1].item())
                    out["pred_std_short"] = float(stds[0].item())
                    out["pred_std_long"] = float(stds[1].item())
                    out["probs"] = _round_list(probs[1].cpu().tolist(), 4)
                    out["probs_short"] = _round_list(probs[0].cpu().tolist(), 4)
                else:
                    logits = raw_critic.reshape(-1, bins).float()[0]
                    probs = logits.softmax(-1)
                    if is_popart:
                        mu = policy.critic_popart_mean.detach().float().reshape(())
                        sd = policy.critic_popart_std.detach().float().reshape(()).clamp_min(1e-2)
                        eff_centers = mu + sd * centers
                    else:
                        eff_centers = centers
                    mean = (probs * eff_centers).sum(-1)
                    var = (probs * (eff_centers - mean).pow(2)).sum(-1).clamp_min(0.0)
                    std = var.sqrt()
                    ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(-1)
                    out["pred_value"] = float(mean.item())
                    out["pred_std"] = float(std.item())
                    out["pred_entropy"] = float(ent.item())
                    out["probs"] = _round_list(probs.cpu().tolist(), 4)
            else:
                if is_twin:
                    vals = raw_critic.reshape(-1, 2).float()[0]
                    out["pred_value"] = float(vals[1].item())
                    out["pred_value_short"] = float(vals[0].item())
                    out["pred_value_long"] = float(vals[1].item())
                else:
                    out["pred_value"] = float(raw_critic.reshape(-1)[0].item())
    except Exception:
        pass
    return out


def extract_policy_critic_meta(policy: Any) -> dict[str, Any]:
    """Return critic head metadata (mode, bins, vmin, vmax, centers, sigma)."""
    critic_loss = str(getattr(policy, "critic_loss", "mse") or "mse")
    is_hl = critic_loss in ("hl_gauss", "hl_gauss_popart")
    is_twin = bool(
        getattr(policy, "twin_critic", False)
        or (getattr(policy, "critic_head", None) is not None and hasattr(policy, "norm_obs_and_win"))
    )
    meta: dict[str, Any] = {
        "critic_loss": critic_loss,
        "critic_bins": int(getattr(policy, "critic_bins", 51)) if is_hl else 1,
        "critic_vmin": None,
        "critic_vmax": None,
        "critic_sigma": float(getattr(policy, "critic_sigma", 0.0)),
        "bin_centers": None,
        "twin_critic": is_twin,
    }
    if is_hl and hasattr(policy, "critic_edges") and hasattr(policy, "critic_centers"):
        z_edges = policy.critic_edges.detach().float().cpu()
        z_centers = policy.critic_centers.detach().float().cpu()
        if (
            critic_loss == "hl_gauss_popart"
            and hasattr(policy, "critic_popart_mean")
            and hasattr(policy, "critic_popart_std")
        ):
            mu_t = policy.critic_popart_mean.detach().float().cpu()
            sd_t = policy.critic_popart_std.detach().float().cpu().clamp_min(1e-2)
            base_sigma = float(meta["critic_sigma"])
            # Twin critic primary display uses V_long (index 1).
            mu_val = float(mu_t[1].item()) if (is_twin and mu_t.numel() >= 2) else float(mu_t.reshape(-1)[0].item())
            sd_val = float(sd_t[1].item()) if (is_twin and sd_t.numel() >= 2) else float(sd_t.reshape(-1)[0].item())
            edges = (mu_val + sd_val * z_edges).tolist()
            centers = (mu_val + sd_val * z_centers).tolist()
            meta["critic_sigma"] = round(base_sigma * sd_val, 4)
            meta["critic_z_vmin"] = round(float(z_edges[0].item()), 4)
            meta["critic_z_vmax"] = round(float(z_edges[-1].item()), 4)
            meta["critic_popart_mean"] = _round_list(mu_t.reshape(-1).tolist(), 4) if is_twin else round(mu_val, 4)
            meta["critic_popart_std"] = _round_list(sd_t.reshape(-1).tolist(), 4) if is_twin else round(sd_val, 4)
            if is_twin and mu_t.numel() >= 2 and sd_t.numel() >= 2:
                mu_s = float(mu_t[0].item())
                sd_s = float(sd_t[0].item())
                meta["critic_vmin_short"] = round(mu_s + sd_s * float(z_edges[0].item()), 4)
                meta["critic_vmax_short"] = round(mu_s + sd_s * float(z_edges[-1].item()), 4)
                meta["critic_sigma_short"] = round(base_sigma * sd_s, 4)
            if hasattr(policy, "critic_popart_updates"):
                meta["critic_popart_updates"] = int(round(float(policy.critic_popart_updates.detach().float().cpu().item())))
        else:
            edges = z_edges.tolist()
            centers = z_centers.tolist()
            if is_twin and edges:
                meta["critic_vmin_short"] = round(float(edges[0]), 4)
                meta["critic_vmax_short"] = round(float(edges[-1]), 4)
                meta["critic_sigma_short"] = round(float(meta["critic_sigma"]), 4)
        if edges:
            meta["critic_vmin"] = round(float(edges[0]), 4)
            meta["critic_vmax"] = round(float(edges[-1]), 4)
        meta["bin_centers"] = _round_list(centers, 4)
    return meta


def build_critic_trace(
    pose_path: Path | None,
    step_records: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    gamma: float = 0.99,
    gamma_short: float = 0.995,
    ret_std: float = 1.0,
    include_obs: bool = False,
) -> dict[str, Any]:
    """Merge node eval pose telemetry with per-step critic predictions and discounted returns."""
    pose_ticks: list[dict[str, Any]] = []
    pose_meta: dict[str, Any] = {}
    if pose_path is not None and pose_path.is_file():
        try:
            pose_doc = json.loads(pose_path.read_text("utf-8"))
            pose_ticks = list(pose_doc.get("ticks") or [])
            pose_meta = {
                "track_id": pose_doc.get("trackId"),
                **({"kart": int(pose_doc["kart"])} if pose_doc.get("kart") is not None else {}),
                "lap_length_m": pose_doc.get("lapLength"),
                "repeat": pose_doc.get("repeat"),
                **({"hitbox": pose_doc["hitbox"]} if isinstance(pose_doc.get("hitbox"), dict) else {}),
            }
        except Exception:
            pose_ticks = []

    n = len(step_records)
    safe_ret_std = max(float(ret_std), 1e-8)
    g = float(gamma)
    g_short = float(gamma_short)
    is_twin = bool(meta.get("twin_critic"))

    # Backward discounted return accumulation (both raw and reward-normalized scale).
    raw_returns = [0.0] * n
    norm_returns = [0.0] * n
    raw_returns_short = [0.0] * n if is_twin else None
    norm_returns_short = [0.0] * n if is_twin else None
    acc_raw = 0.0
    acc_norm = 0.0
    acc_raw_s = 0.0
    acc_norm_s = 0.0
    for i in range(n - 1, -1, -1):
        r = float(step_records[i].get("reward", 0.0))
        acc_raw = r + g * acc_raw
        acc_norm = (r / safe_ret_std) + g * acc_norm
        raw_returns[i] = acc_raw
        norm_returns[i] = acc_norm
        if is_twin:
            acc_raw_s = r + g_short * acc_raw_s
            acc_norm_s = (r / safe_ret_std) + g_short * acc_norm_s
            raw_returns_short[i] = acc_raw_s
            norm_returns_short[i] = acc_norm_s

    merged_steps: list[dict[str, Any]] = []
    abs_errors: list[float] = []
    abs_errors_short: list[float] = []
    errors: list[float] = []
    errors_short: list[float] = []
    stds: list[float] = []
    stds_short: list[float] = []
    entropies: list[float] = []
    tail_errors: list[float] = []
    tail_errors_short: list[float] = []
    finite_norm_returns_short: list[float] = []
    for i, rec in enumerate(step_records):
        pose = pose_ticks[i] if i < len(pose_ticks) else {}
        pred_v = float(rec.get("pred_value", 0.0))
        pred_s = float(rec.get("pred_std", 0.0))
        pred_e = float(rec.get("pred_entropy", 0.0))
        norm_r = float(norm_returns[i])
        if math.isfinite(pred_v) and math.isfinite(norm_r):
            err = pred_v - norm_r
            errors.append(err)
            abs_errors.append(abs(err))
        if math.isfinite(pred_s):
            stds.append(pred_s)
        if math.isfinite(pred_e):
            entropies.append(pred_e)

        row: dict[str, Any] = {
            "step": i + 1,
            "time_ms": _safe_round(pose.get("timeMs", rec.get("time_ms", 0.0)), 1),
            "progress_m": _safe_round(pose.get("progress", rec.get("progress_m", 0.0)), 2),
            "x": _safe_round(pose["x"], 3) if "x" in pose else None,
            "y": _safe_round(pose["y"], 3) if "y" in pose else None,
            "z": _safe_round(pose["z"], 3) if "z" in pose else None,
            "speed_kmh": _safe_round(pose.get("speedKmh", rec.get("speed_kmh", 0.0)), 1),
            "wall": int(pose.get("wall", rec.get("wall", 0))),
            "section": int(pose.get("section", -1)),
            "reward": _safe_round(rec.get("reward", 0.0), 5),
            "discounted_return": _safe_round(raw_returns[i], 4),
            "normalized_return": _safe_round(norm_r, 4),
            "pred_value": _safe_round(pred_v, 4),
            "pred_std": _safe_round(pred_s, 4),
            "pred_entropy": _safe_round(pred_e, 4),
        }
        if is_twin and raw_returns_short is not None and norm_returns_short is not None:
            norm_rs = float(norm_returns_short[i])
            row["discounted_return_short"] = _safe_round(raw_returns_short[i], 4)
            row["normalized_return_short"] = _safe_round(norm_rs, 4)
            if math.isfinite(norm_rs):
                finite_norm_returns_short.append(norm_rs)
        if "pred_value_short" in rec:
            pvs = float(rec["pred_value_short"])
            row["pred_value_short"] = _safe_round(pvs, 4)
            row["pred_value_long"] = _safe_round(rec["pred_value_long"], 4)
            if is_twin and norm_returns_short is not None and math.isfinite(pvs) and math.isfinite(norm_returns_short[i]):
                err_s = pvs - float(norm_returns_short[i])
                errors_short.append(err_s)
                abs_errors_short.append(abs(err_s))
        if "pred_std_short" in rec:
            pss = float(rec["pred_std_short"])
            row["pred_std_short"] = _safe_round(pss, 4)
            row["pred_std_long"] = _safe_round(rec["pred_std_long"], 4)
            if is_twin and math.isfinite(pss):
                stds_short.append(pss)
        for axis_key in ("r", "u", "f"):
            vec = pose.get(axis_key)
            if isinstance(vec, list) and len(vec) == 3:
                row[axis_key] = [_safe_round(vec[0], 4), _safe_round(vec[1], 4), _safe_round(vec[2], 4)]
        if rec.get("probs") is not None:
            row["probs"] = _sanitize_json(rec["probs"])
        if is_twin and rec.get("probs_short") is not None:
            ps = rec["probs_short"]
            if isinstance(ps, (list, tuple)):
                rounded_ps = _round_list(ps, 4)
                if rounded_ps is not None:
                    row["probs_short"] = rounded_ps
            else:
                row["probs_short"] = _sanitize_json(ps)
        if include_obs and rec.get("obs") is not None:
            obs_rec = rec["obs"]
            if isinstance(obs_rec, (list, tuple)):
                rounded_obs = _round_list(obs_rec, 5)
                if rounded_obs is not None:
                    row["obs"] = rounded_obs
            else:
                row["obs"] = _sanitize_json(obs_rec)
        if include_obs and rec.get("action_probs") is not None:
            row["action_probs"] = _sanitize_json(rec["action_probs"])
        merged_steps.append(row)

    # Finish tail: last 100m by progress_m when outcome=="finished" (if finite progress exists), else last min(200, n) ticks.
    outcome_str = str(meta.get("outcome") or "").lower()
    if n > 0 and outcome_str == "finished":
        finite_progs = [
            float(s["progress_m"])
            for s in merged_steps
            if s.get("progress_m") is not None and math.isfinite(float(s["progress_m"]))
        ]
        if finite_progs:
            prog_cutoff = max(finite_progs) - 100.0
            tail_indices = [
                i for i, s in enumerate(merged_steps)
                if s.get("progress_m") is not None and float(s["progress_m"]) >= prog_cutoff
            ]
        else:
            tail_indices = list(range(max(0, n - 200), n))
    else:
        tail_indices = list(range(max(0, n - 200), n))

    for i in tail_indices:
        rec = step_records[i]
        pred_v = float(rec.get("pred_value", 0.0))
        norm_r = float(norm_returns[i])
        if math.isfinite(pred_v) and math.isfinite(norm_r):
            tail_errors.append(pred_v - norm_r)
        if is_twin and norm_returns_short is not None and "pred_value_short" in rec:
            pvs = float(rec["pred_value_short"])
            norm_rs = float(norm_returns_short[i])
            if math.isfinite(pvs) and math.isfinite(norm_rs):
                tail_errors_short.append(pvs - norm_rs)

    def _z_stats(values: list[float], mu: float | None, sd: float | None, z_lo: float | None, z_hi: float | None) -> tuple[float | None, float | None, float | None, float | None]:
        if not values or mu is None or sd is None or z_lo is None or z_hi is None:
            return None, None, None, None
        if not (math.isfinite(mu) and math.isfinite(sd) and sd > 0.0 and math.isfinite(z_lo) and math.isfinite(z_hi)):
            return None, None, None, None
        zs = [(v - mu) / sd for v in values if math.isfinite(v)]
        if not zs:
            return None, None, None, None
        cnt = len(zs)
        low_pct = 100.0 * sum(1 for z in zs if z < z_lo) / cnt
        high_pct = 100.0 * sum(1 for z in zs if z > z_hi) / cnt
        return _safe_round(min(zs), 4), _safe_round(max(zs), 4), _safe_round(low_pct, 4), _safe_round(high_pct, 4)

    def _head_popart(head_idx: int) -> tuple[float | None, float | None]:
        p_mu = meta.get("critic_popart_mean")
        p_sd = meta.get("critic_popart_std")
        if isinstance(p_mu, (list, tuple)) and isinstance(p_sd, (list, tuple)):
            if len(p_mu) > head_idx and len(p_sd) > head_idx:
                return float(p_mu[head_idx]), float(p_sd[head_idx])
            return None, None
        if head_idx == 0 and isinstance(p_mu, (int, float)) and isinstance(p_sd, (int, float)):
            return float(p_mu), float(p_sd)
        return None, None

    z_vmin_meta = meta.get("critic_z_vmin")
    z_vmax_meta = meta.get("critic_z_vmax")
    z_lo = float(z_vmin_meta) if isinstance(z_vmin_meta, (int, float)) else None
    z_hi = float(z_vmax_meta) if isinstance(z_vmax_meta, (int, float)) else None
    mu_l, sd_l = _head_popart(1 if is_twin else 0)

    finite_norm_returns = [x for x in norm_returns if math.isfinite(x)]
    z_min, z_max, clip_low_pct, clip_high_pct = _z_stats(finite_norm_returns, mu_l, sd_l, z_lo, z_hi)
    summary: dict[str, Any] = {
        "steps": n,
        "has_xy": any(s["x"] is not None and s["y"] is not None for s in merged_steps),
        "mean_abs_error": _safe_round(sum(abs_errors) / len(abs_errors), 4) if abs_errors else None,
        **({"mean_abs_error_short": _safe_round(sum(abs_errors_short) / len(abs_errors_short), 4)} if abs_errors_short else {}),
        "mean_pred_std": _safe_round(sum(stds) / len(stds), 4) if stds else None,
        "max_pred_std": _safe_round(max(stds), 4) if stds else None,
        "min_norm_return": _safe_round(min(finite_norm_returns), 4) if finite_norm_returns else None,
        "max_norm_return": _safe_round(max(finite_norm_returns), 4) if finite_norm_returns else None,
        "mean_bias": _safe_round(sum(errors) / len(errors), 4) if errors else None,
        "rmse": _safe_round(math.sqrt(sum(e * e for e in errors) / len(errors)), 4) if errors else None,
        "z_min": z_min,
        "z_max": z_max,
        "clip_low_pct": clip_low_pct,
        "clip_high_pct": clip_high_pct,
        "mean_pred_entropy": _safe_round(sum(entropies) / len(entropies), 4) if entropies else None,
        "finish_bias": _safe_round(sum(tail_errors) / len(tail_errors), 4) if tail_errors else None,
    }
    if is_twin:
        mu_s, sd_s = _head_popart(0)
        zs_min, zs_max, clip_low_s, clip_high_s = _z_stats(finite_norm_returns_short, mu_s, sd_s, z_lo, z_hi)
        summary.update({
            "mean_bias_short": _safe_round(sum(errors_short) / len(errors_short), 4) if errors_short else None,
            "rmse_short": _safe_round(math.sqrt(sum(e * e for e in errors_short) / len(errors_short)), 4) if errors_short else None,
            "mean_pred_std_short": _safe_round(sum(stds_short) / len(stds_short), 4) if stds_short else None,
            "max_pred_std_short": _safe_round(max(stds_short), 4) if stds_short else None,
            "min_norm_return_short": _safe_round(min(finite_norm_returns_short), 4) if finite_norm_returns_short else None,
            "max_norm_return_short": _safe_round(max(finite_norm_returns_short), 4) if finite_norm_returns_short else None,
            "z_min_short": zs_min,
            "z_max_short": zs_max,
            "clip_low_pct_short": clip_low_s,
            "clip_high_pct_short": clip_high_s,
            "finish_bias_short": _safe_round(sum(tail_errors_short) / len(tail_errors_short), 4) if tail_errors_short else None,
        })

    return {
        "format": "kart-critic-trace-v1",
        "meta": {
            **pose_meta,
            **meta,
            "gamma": g,
            **({"gamma_short": g_short} if is_twin else {}),
            "ret_std": round(safe_ret_std, 6),
        },
        "summary": summary,
        "steps": merged_steps,
    }


def append_critic_history(
    history_path: Path,
    trace: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one compact critic-eval summary record to JSONL and return it."""
    meta_in = trace.get("meta") if isinstance(trace.get("meta"), dict) else {}
    summary_in = trace.get("summary") if isinstance(trace.get("summary"), dict) else {}
    meta_keep = {
        k: meta_in[k]
        for k in (
            "critic_loss", "critic_bins", "twin_critic",
            "critic_z_vmin", "critic_z_vmax",
            "critic_popart_mean", "critic_popart_std", "critic_popart_updates",
            "critic_vmin", "critic_vmax", "critic_sigma",
            "critic_vmin_short", "critic_vmax_short", "critic_sigma_short",
            "gamma", "gamma_short", "ret_std",
            "track", "arch", "outcome", "seconds", "progress_m", "round",
        )
        if k in meta_in
    }
    rec = _sanitize_json({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        **(extra or {}),
        "meta": meta_keep,
        "summary": summary_in,
    })
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    return rec


def save_critic_trace_and_report(
    trace_path: Path,
    pose_path: Path | None,
    step_records: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    gamma: float = 0.99,
    gamma_short: float = 0.995,
    ret_std: float = 1.0,
    history_path: Path | None = None,
    history_extra: dict[str, Any] | None = None,
    include_obs: bool = False,
) -> tuple[Path, Path]:
    """Write trace JSON and companion interactive HTML report; returns (json_path, html_path)."""
    trace = build_critic_trace(
        pose_path,
        step_records,
        meta,
        gamma=gamma,
        gamma_short=gamma_short,
        ret_std=ret_std,
        include_obs=include_obs,
    )
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = trace_path.with_suffix(trace_path.suffix + ".tmp")
    tmp_json.write_text(json.dumps(_sanitize_json(trace), ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf-8")
    tmp_json.replace(trace_path)

    html_path = trace_path.with_suffix(".html")
    render_critic_trace_html(trace, html_path)
    if history_path is not None:
        append_critic_history(history_path, trace, extra=history_extra)
    return trace_path, html_path


def render_critic_trace_html(trace: dict[str, Any], out_html: Path) -> Path:
    """Render a self-contained interactive HTML report (heatmap + distance charts + HL-Gauss bins)."""
    payload = json.dumps(_sanitize_json(trace), ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__TRACE_JSON__", payload)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_html.with_suffix(".html.tmp")
    tmp.write_text(html, "utf-8")
    tmp.replace(out_html)
    return out_html


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kart Critic &amp; HL-Gauss Visualizer</title>
<style>
  :root {
    --bg: #0f1115; --card: #171a21; --border: #282d38;
    --text: #e6e8ee; --muted: #8f96a6; --accent: #4d9cff;
    --good: #34d399; --warn: #f59e0b; --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 18px; background: var(--bg); color: var(--text);
         font: 13px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  .wrap { max-width: 1420px; margin: 0 auto; display: grid; gap: 14px; }
  .header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
            background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; }
  .title { font-size: 17px; font-weight: 600; }
  .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .kpis { display: flex; flex-wrap: wrap; gap: 10px; }
  .kpi { background: #11141a; border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; min-width: 108px; }
  .kpi .k { color: var(--muted); font-size: 11px; }
  .kpi .v { font-size: 14px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .grid { display: grid; grid-template-columns: 1.05fr 1.25fr; gap: 14px; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .card-title { font-weight: 600; font-size: 14px; }
  select, input[type=range] { background: #11141a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; }
  canvas { width: 100%; display: block; background: #101318; border: 1px solid var(--border); border-radius: 8px; cursor: crosshair; }
  .scrubber { display: flex; align-items: center; gap: 10px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px; }
  .scrubber input[type=range] { flex: 1; padding: 0; }
  .pill { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }
  .tick-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; }
  .stat { background: #11141a; border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; }
  .stat .k { color: var(--muted); font-size: 11px; }
  .stat .v { font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .colorbar { display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted); }
  .cb-bar { height: 8px; width: 140px; border-radius: 4px; background: linear-gradient(90deg, #3b82f6, #10b981, #f59e0b, #ef4444); }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title" id="hdrTitle">Kart Critic &amp; HL-Gauss 평가 분석</div>
      <div class="sub" id="hdrSub"></div>
    </div>
    <div class="kpis" id="kpiStrip"></div>
  </div>

  <div class="scrubber">
    <span style="font-weight:600;white-space:nowrap;">틱 탐색 (← / →)</span>
    <input type="range" id="tickSlider" min="0" max="0" value="0">
    <span id="tickCounter" style="font-variant-numeric:tabular-nums;min-width:96px;text-align:right;">0 / 0</span>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-head">
        <span class="card-title">트랙 지도 위 히트맵</span>
        <select id="metricSelect">
          <option value="pred_value">크리틱 예상 점수 (V)</option>
          <option value="pred_std">HL-Gauss 분포 표준편차 (불확실성)</option>
          <option value="normalized_return">정규화 리턴값 (G)</option>
          <option value="abs_error">예측 오차 |V - G|</option>
          <option value="speed_kmh">속도 (km/h)</option>
        </select>
      </div>
      <canvas id="mapCanvas" width="640" height="440"></canvas>
      <div class="card-head">
        <div class="colorbar">
          <span id="cbMin">-</span>
          <div class="cb-bar"></div>
          <span id="cbMax">-</span>
        </div>
        <div class="legend">
          <span class="pill"><span class="dot" style="background:#ffffff"></span>현재 틱</span>
          <span class="pill"><span class="dot" style="background:#f87171"></span>벽 충돌</span>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <span class="card-title">진행 거리(m)별 리턴 · 크리틱 점수 · 속도</span>
        <div class="legend">
          <span class="pill"><span class="dot" style="background:#34d399"></span>정규화 리턴</span>
          <span class="pill"><span class="dot" style="background:#4d9cff"></span>크리틱 예상 (±1σ)</span>
          <span class="pill"><span class="dot" style="background:#f59e0b"></span>속도 (km/h)</span>
        </div>
      </div>
      <canvas id="distCanvas" width="760" height="270"></canvas>
      <div class="card-head" style="margin-top:4px;">
        <span class="card-title">선택 틱의 HL-Gauss 분포 (칸별 확률)</span>
        <span class="sub" id="distMeta"></span>
      </div>
      <canvas id="binCanvas" width="760" height="165"></canvas>
    </div>
  </div>

  <div class="card">
    <div class="card-title">선택 틱 상세 수치</div>
    <div class="tick-stats" id="tickStats"></div>
  </div>
</div>

<script>
const TRACE = __TRACE_JSON__;
const steps = TRACE.steps || [];
const meta = TRACE.meta || {};
const summary = TRACE.summary || {};
let activeIdx = 0;
let mapPts = [];

function fmt(v, d = 3) {
  return (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d);
}

function colorRamp(t) {
  const c = Math.max(0, Math.min(1, t));
  const stops = [
    [59, 130, 246],
    [16, 185, 129],
    [245, 158, 11],
    [239, 68, 68],
  ];
  const scaled = c * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = stops[i], b = stops[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return `rgb(${r},${g},${bl})`;
}

function metricValue(s, key) {
  if (key === "abs_error") return Math.abs((s.pred_value || 0) - (s.normalized_return || 0));
  return Number(s[key] || 0);
}

function initHeader() {
  const track = meta.track || meta.track_id || "unknown";
  const arch = meta.arch || "policy";
  const loss = (meta.critic_loss || "mse").toUpperCase();
  const rangeStr = meta.critic_vmin !== null && meta.critic_vmin !== undefined
    ? ` [${meta.critic_vmin} .. ${meta.critic_vmax}], ${meta.critic_bins} bins` : "";
  document.getElementById("hdrTitle").textContent = `${track} · ${arch} (${loss}${rangeStr})`;
  document.getElementById("hdrSub").textContent =
    `결과: ${meta.outcome || "-"} | 기록: ${fmt(meta.seconds, 3)}s | 진행: ${fmt(meta.progress_m, 1)}m | γ=${meta.gamma ?? "-"} | ret_std=${fmt(meta.ret_std, 4)}`;

  const kpis = [
    ["총 스텝", `${steps.length}`],
    ["평균 오차 (MAE)", fmt(summary.mean_abs_error, 4)],
    ["평균 분포 σ", fmt(summary.mean_pred_std, 4)],
    ["최대 분포 σ", fmt(summary.max_pred_std, 4)],
    ["정규화 리턴 범위", `${fmt(summary.min_norm_return, 2)} ~ ${fmt(summary.max_norm_return, 2)}`],
  ];
  document.getElementById("kpiStrip").innerHTML = kpis.map(([k, v]) =>
    `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`
  ).join("");

  const slider = document.getElementById("tickSlider");
  slider.max = Math.max(0, steps.length - 1);
  slider.value = 0;
}

function drawMap() {
  const cv = document.getElementById("mapCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  mapPts = [];
  const valid = steps.filter(s => s.x !== null && s.y !== null);
  if (!valid.length) {
    ctx.fillStyle = "#8f96a6";
    ctx.font = "14px sans-serif";
    ctx.fillText("좌표 데이터(x, y)가 없습니다 (Node eval 모드에서 자동 기록됨).", 28, H / 2);
    return;
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const key = document.getElementById("metricSelect").value;
  let minV = Infinity, maxV = -Infinity;
  for (const s of valid) {
    if (s.x < minX) minX = s.x; if (s.x > maxX) maxX = s.x;
    if (s.y < minY) minY = s.y; if (s.y > maxY) maxY = s.y;
    const v = metricValue(s, key);
    if (v < minV) minV = v; if (v > maxV) maxV = v;
  }
  document.getElementById("cbMin").textContent = fmt(minV, 2);
  document.getElementById("cbMax").textContent = fmt(maxV, 2);
  const pad = 34;
  const spanX = Math.max(maxX - minX, 1e-3), spanY = Math.max(maxY - minY, 1e-3);
  const scale = Math.min((W - pad * 2) / spanX, (H - pad * 2) / spanY);
  const ox = (W - spanX * scale) / 2, oy = (H - spanY * scale) / 2;
  const toPx = (s) => [ox + (s.x - minX) * scale, H - (oy + (s.y - minY) * scale)];

  // Base faint track polyline
  ctx.beginPath();
  for (let i = 0; i < steps.length; i++) {
    const s = steps[i];
    if (s.x === null || s.y === null) continue;
    const [px, py] = toPx(s);
    mapPts.push({ idx: i, px, py });
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke();

  // Colored heatmap segments
  const denom = Math.max(maxV - minV, 1e-6);
  ctx.lineWidth = 4;
  for (let i = 1; i < mapPts.length; i++) {
    const a = mapPts[i - 1], b = mapPts[i];
    const t = (metricValue(steps[b.idx], key) - minV) / denom;
    ctx.beginPath();
    ctx.moveTo(a.px, a.py);
    ctx.lineTo(b.px, b.py);
    ctx.strokeStyle = colorRamp(t);
    ctx.stroke();
  }

  // Wall contact dots
  for (const pt of mapPts) {
    if (steps[pt.idx].wall) {
      ctx.beginPath();
      ctx.arc(pt.px, pt.py, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "#f87171";
      ctx.fill();
    }
  }

  // Active tick marker
  const cur = mapPts.find(p => p.idx === activeIdx);
  if (cur) {
    ctx.beginPath();
    ctx.arc(cur.px, cur.py, 7, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#0f1115";
    ctx.stroke();
  }
}

function drawDistanceChart() {
  const cv = document.getElementById("distCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!steps.length) return;

  const padL = 52, padR = 48, padT = 18, padB = 30;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxD = Math.max(...steps.map(s => s.progress_m), 1);
  let minY = Infinity, maxY = -Infinity, maxSpd = 1;
  for (const s of steps) {
    const lo = Math.min(s.normalized_return, s.pred_value - (s.pred_std || 0));
    const hi = Math.max(s.normalized_return, s.pred_value + (s.pred_std || 0));
    if (lo < minY) minY = lo; if (hi > maxY) maxY = hi;
    if (s.speed_kmh > maxSpd) maxSpd = s.speed_kmh;
  }
  const yMargin = Math.max((maxY - minY) * 0.1, 0.5);
  minY -= yMargin; maxY += yMargin;
  const xOf = (d) => padL + (d / maxD) * plotW;
  const yOf = (v) => padT + (1 - (v - minY) / Math.max(maxY - minY, 1e-6)) * plotH;
  const ySpd = (v) => padT + (1 - v / Math.max(maxSpd * 1.1, 1)) * plotH;

  // Grid lines
  ctx.strokeStyle = "#222733";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8f96a6";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const val = maxY - ((maxY - minY) * i) / 4;
    ctx.fillText(fmt(val, 1), 8, y + 4);
    const spdVal = (maxSpd * 1.1) * (1 - i / 4);
    ctx.fillText(Math.round(spdVal), W - padR + 6, y + 4);
  }

  // +-1 std band for HL-Gauss
  ctx.beginPath();
  for (let i = 0; i < steps.length; i++) {
    const x = xOf(steps[i].progress_m);
    const y = yOf(steps[i].pred_value + (steps[i].pred_std || 0));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  for (let i = steps.length - 1; i >= 0; i--) {
    const x = xOf(steps[i].progress_m);
    const y = yOf(steps[i].pred_value - (steps[i].pred_std || 0));
    ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(77, 156, 255, 0.18)";
  ctx.fill();

  // Speed line (amber, subtle)
  ctx.beginPath();
  steps.forEach((s, i) => {
    const x = xOf(s.progress_m), y = ySpd(s.speed_kmh);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "rgba(245, 158, 11, 0.55)";
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Normalized return line (green)
  ctx.beginPath();
  steps.forEach((s, i) => {
    const x = xOf(s.progress_m), y = yOf(s.normalized_return);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 1.8;
  ctx.stroke();

  // Critic predicted value line (blue)
  ctx.beginPath();
  steps.forEach((s, i) => {
    const x = xOf(s.progress_m), y = yOf(s.pred_value);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#4d9cff";
  ctx.lineWidth = 2.0;
  ctx.stroke();

  // Active vertical cursor
  const s = steps[activeIdx];
  const cx = xOf(s.progress_m);
  ctx.beginPath();
  ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB);
  ctx.strokeStyle = "rgba(255,255,255,0.65)";
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // X ticks
  for (let i = 0; i <= 5; i++) {
    const d = (maxD * i) / 5;
    ctx.fillStyle = "#8f96a6";
    ctx.fillText(`${Math.round(d)}m`, xOf(d) - 12, H - 10);
  }
}

function drawBins() {
  const cv = document.getElementById("binCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const s = steps[activeIdx];
  if (!s) return;
  const probs = s.probs;
  const centers = meta.bin_centers;
  const metaEl = document.getElementById("distMeta");

  if (!probs || !centers || !probs.length) {
    metaEl.textContent = "MSE 단일 스칼라 모드 (분포 없음)";
    ctx.fillStyle = "#8f96a6";
    ctx.font = "13px sans-serif";
    ctx.fillText(`MSE 예측값: ${fmt(s.pred_value, 4)} | 실제 정규화 리턴: ${fmt(s.normalized_return, 4)}`, 24, H / 2);
    return;
  }

  metaEl.textContent = `예측=${fmt(s.pred_value, 3)} | σ=${fmt(s.pred_std, 3)} | 엔트로피=${fmt(s.pred_entropy, 3)}`;
  const padL = 42, padR = 20, padT = 16, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxP = Math.max(...probs, 0.05);
  const barW = plotW / probs.length;

  for (let i = 0; i < probs.length; i++) {
    const bh = (probs[i] / maxP) * plotH;
    const x = padL + i * barW;
    const y = padT + plotH - bh;
    ctx.fillStyle = "#4d9cff";
    ctx.fillRect(x + 1, y, Math.max(1, barW - 2), bh);
  }

  const vmin = meta.critic_vmin ?? centers[0];
  const vmax = meta.critic_vmax ?? centers[centers.length - 1];
  const xVal = (v) => padL + Math.max(0, Math.min(1, (v - vmin) / Math.max(vmax - vmin, 1e-6))) * plotW;

  // Normalized return marker (green)
  const gx = xVal(s.normalized_return);
  ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH);
  ctx.strokeStyle = "#34d399"; ctx.lineWidth = 2; ctx.stroke();

  // Critic expected value marker (white dashed)
  const vx = xVal(s.pred_value);
  ctx.beginPath(); ctx.setLineDash([4, 3]);
  ctx.moveTo(vx, padT); ctx.lineTo(vx, padT + plotH);
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#8f96a6";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const v = vmin + ((vmax - vmin) * i) / 4;
    ctx.fillText(fmt(v, 1), padL + (plotW * i) / 4 - 10, H - 8);
  }
}

function renderTickStats() {
  const s = steps[activeIdx];
  document.getElementById("tickCounter").textContent = `${activeIdx + 1} / ${steps.length}`;
  document.getElementById("tickSlider").value = activeIdx;
  if (!s) return;
  const items = [
    ["시간", `${fmt(s.time_ms / 1000, 2)} s`],
    ["진행 거리", `${fmt(s.progress_m, 1)} m`],
    ["좌표 (x, y)", s.x !== null ? `${fmt(s.x, 1)}, ${fmt(s.y, 1)}` : "-"],
    ["속도", `${fmt(s.speed_kmh, 1)} km/h`],
    ["벽 충돌 / 구간", `${s.wall ? "충돌" : "정상"} / #${s.section}`],
    ["정규화 리턴 (G)", fmt(s.normalized_return, 4)],
    ["크리틱 예상 (V)", fmt(s.pred_value, 4)],
    ["분포 표준편차 (σ)", fmt(s.pred_std, 4)],
  ];
  document.getElementById("tickStats").innerHTML = items.map(([k, v]) =>
    `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`
  ).join("");
}

function setActive(idx) {
  if (!steps.length) return;
  activeIdx = Math.max(0, Math.min(steps.length - 1, idx));
  drawMap();
  drawDistanceChart();
  drawBins();
  renderTickStats();
}

document.getElementById("metricSelect").addEventListener("change", () => drawMap());
document.getElementById("tickSlider").addEventListener("input", (e) => setActive(Number(e.target.value)));
window.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") setActive(activeIdx - 1);
  else if (e.key === "ArrowRight") setActive(activeIdx + 1);
});

document.getElementById("mapCanvas").addEventListener("mousemove", (e) => {
  if (!mapPts.length) return;
  const rect = e.target.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (e.target.width / rect.width);
  const my = (e.clientY - rect.top) * (e.target.height / rect.height);
  let best = -1, bestD = 900;
  for (const pt of mapPts) {
    const d = (pt.px - mx) ** 2 + (pt.py - my) ** 2;
    if (d < bestD) { bestD = d; best = pt.idx; }
  }
  if (best >= 0 && best !== activeIdx) setActive(best);
});

document.getElementById("distCanvas").addEventListener("mousemove", (e) => {
  if (!steps.length) return;
  const rect = e.target.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (e.target.width / rect.width);
  const padL = 52, padR = 48;
  const frac = Math.max(0, Math.min(1, (mx - padL) / (e.target.width - padL - padR)));
  const maxD = Math.max(...steps.map(s => s.progress_m), 1);
  const targetD = frac * maxD;
  let best = 0, bestDiff = Infinity;
  for (let i = 0; i < steps.length; i++) {
    const diff = Math.abs(steps[i].progress_m - targetD);
    if (diff < bestDiff) { bestDiff = diff; best = i; }
  }
  if (best !== activeIdx) setActive(best);
});

initHeader();
setActive(0);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Render interactive HTML report from a kart critic trace JSON.")
    ap.add_argument("trace_json", help="Path to *-critic-trace.json")
    ap.add_argument("--out", default="", help="Output HTML path (default: same stem with .html)")
    args = ap.parse_args()
    src = Path(args.trace_json)
    trace = json.loads(src.read_text("utf-8"))
    out_html = Path(args.out) if args.out else src.with_suffix(".html")
    render_critic_trace_html(trace, out_html)
    print(f"Rendered critic report: {out_html}")


if __name__ == "__main__":
    main()

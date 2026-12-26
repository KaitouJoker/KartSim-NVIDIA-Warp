"""Export a ResMlpPolicy checkpoint (.pt) to a single-file `.vizbin` bundle for live browser visualization.

Binary layout ("KVIZ"):
    bytes [0..3]                : ASCII magic "KVIZ"
    bytes [4..7]                : uint32 LE headerLen
    bytes [8..8+headerLen)      : UTF-8 JSON header (includes explicit 4-byte-aligned payloadOffset)
    bytes [8+headerLen..payload): zero padding to payloadOffset
    bytes [payloadOffset..)     : little-endian tensor payloads (each tensor 4-byte aligned)

Supported architectures:
    - resmlp_82_silu
    - resmlp_82_twin
    - resmlp_96_link
    - resmlp_obs_twin

CLI usage:
    python export_viz_policy.py <ckpt.pt> -o <out.vizbin> [--dtype f16|f32]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from action_space import checkpoint_heads
from model_registry import build_policy, infer_arch, infer_critic_config, inspect_checkpoint
from resmlp_model import ResMlpPolicy

MAGIC = b"KVIZ"
FORMAT_ID = "kart-resmlp-viz-v1"
SUPPORTED_ARCHS = ("resmlp_82_silu", "resmlp_82_twin", "resmlp_96_link", "resmlp_obs_twin")


def _encode_header_aligned(header: dict[str, Any]) -> tuple[bytes, int, bytes]:
    """Serialize header JSON with a fixed-point 4-byte-aligned `payloadOffset`."""
    payload_offset = 0
    header_bytes = b""
    for _ in range(5):
        header["payloadOffset"] = payload_offset
        header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        aligned = (8 + len(header_bytes) + 3) & ~3
        if aligned == payload_offset:
            break
        payload_offset = aligned
    pad_len = payload_offset - (8 + len(header_bytes))
    return header_bytes, payload_offset, b"\x00" * pad_len


def _collect_inference_tensors(policy: ResMlpPolicy) -> list[tuple[str, torch.Tensor]]:
    """Collect ordered inference tensors matching ResMlpPolicy.norm / _actor_logits / _critic_raw."""
    state = policy.state_dict()
    names: list[str] = ["obs_mean", "obs_var", "actor_stem.weight", "actor_stem.bias"]
    for i in range(policy.num_blocks):
        p = f"actor_blocks.{i}"
        names.extend([
            f"{p}.norm.weight", f"{p}.norm.bias",
            f"{p}.fc1.weight", f"{p}.fc1.bias",
            f"{p}.fc2.weight", f"{p}.fc2.bias",
        ])
    names.extend([
        "actor_norm.weight", "actor_norm.bias",
        "actor_head.weight", "actor_head.bias",
        "critic_stem.weight", "critic_stem.bias",
    ])
    for i in range(policy.num_blocks):
        p = f"critic_blocks.{i}"
        names.extend([
            f"{p}.norm.weight", f"{p}.norm.bias",
            f"{p}.fc1.weight", f"{p}.fc1.bias",
            f"{p}.fc2.weight", f"{p}.fc2.bias",
        ])
    names.extend(["critic_norm.weight", "critic_norm.bias"])
    if policy.twin_critic:
        names.extend([
            "critic_head_short.0.weight", "critic_head_short.0.bias",
            "critic_head_short.2.weight", "critic_head_short.2.bias",
            "critic_head_long.0.weight", "critic_head_long.0.bias",
            "critic_head_long.2.weight", "critic_head_long.2.bias",
        ])
    else:
        names.extend(["critic_head.weight", "critic_head.bias"])
    return [(name, state[name].detach().cpu().contiguous()) for name in names]


def export_resmlp_vizbin(
    ckpt_path: str | Path,
    out_path: str | Path,
    dtype: str = "f16",
) -> dict[str, Any]:
    """Export a ResMlpPolicy `.pt` checkpoint to `.vizbin` and return the parsed JSON header dict."""
    if dtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'f16' or 'f32'.")

    src = Path(ckpt_path)
    dst = Path(out_path)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    info = inspect_checkpoint(ckpt)
    if info.get("isLoraAdapter"):
        raise ValueError(f"{src} is an unmerged LoRA adapter; export a merged checkpoint first.")

    arch = infer_arch(ckpt)
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture {arch!r}; expected one of {SUPPORTED_ARCHS}.")

    heads = list(checkpoint_heads(ckpt))
    critic_cfg = infer_critic_config(ckpt)
    policy = build_policy(arch, heads=heads, **critic_cfg)
    if not isinstance(policy, ResMlpPolicy):
        raise TypeError(f"Expected ResMlpPolicy for {arch!r}, got {type(policy).__name__}.")
    policy.load_state_dict(ckpt["policy"], strict=True)
    policy.eval()

    is_hl = policy.critic_loss in ("hl_gauss", "hl_gauss_popart")
    is_popart = policy.critic_loss == "hl_gauss_popart"
    critic_edges: list[float] | None = None
    critic_centers: list[float] | None = None
    z_vmin: float | None = None
    z_vmax: float | None = None
    if is_hl:
        edges_t = policy.critic_edges.detach().float().cpu()
        centers_t = policy.critic_centers.detach().float().cpu()
        critic_edges = [float(x) for x in edges_t.tolist()]
        critic_centers = [float(x) for x in centers_t.tolist()]
        z_vmin = float(edges_t[0].item())
        z_vmax = float(edges_t[-1].item())

    popart_mean: list[float] | None = None
    popart_std: list[float] | None = None
    popart_updates = 0
    if is_popart:
        mu_t = policy.critic_popart_mean.detach().float().cpu().reshape(-1)
        sd_t = policy.critic_popart_std.detach().float().cpu().reshape(-1).clamp_min(1e-2)
        popart_mean = [float(x) for x in mu_t.tolist()]
        popart_std = [float(x) for x in sd_t.tolist()]
        if hasattr(policy, "critic_popart_updates"):
            popart_updates = int(round(float(policy.critic_popart_updates.detach().float().cpu().item())))

    payload_parts: list[bytes] = []
    tensor_entries: list[dict[str, Any]] = []
    offset = 0
    for name, tensor in _collect_inference_tensors(policy):
        use_f16 = (dtype == "f16") and (tensor.ndim == 2) and name.endswith(".weight")
        np_dtype = np.dtype("<f2" if use_f16 else "<f4")
        arr = tensor.to(torch.float32).numpy().astype(np_dtype, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in tensor {name!r} after casting to {np_dtype}.")
        raw = arr.tobytes(order="C")
        pad = (-len(raw)) & 3
        tensor_entries.append({
            "name": name,
            "shape": [int(s) for s in tensor.shape],
            "dtype": "f16" if use_f16 else "f32",
            "offsetBytes": offset,
            "byteLength": len(raw),
        })
        payload_parts.append(raw)
        if pad:
            payload_parts.append(b"\x00" * pad)
        offset += len(raw) + pad

    header: dict[str, Any] = {
        "format": FORMAT_ID,
        "arch": arch,
        "obsDim": int(policy.obs_dim),
        "normDim": int(policy.norm_dim),
        "dynObsSlots": int(policy.dyn_obs_slots),
        "actorDim": int(policy.actor_dim),
        "criticDim": int(policy.critic_dim),
        "numBlocks": int(policy.num_blocks),
        "twinCritic": bool(policy.twin_critic),
        "criticLoss": str(policy.critic_loss),
        "criticBins": int(policy.critic_bins),
        "criticZVmin": z_vmin,
        "criticZVmax": z_vmax,
        "criticSigma": round(float(policy.critic_sigma), 6),
        "heads": [int(h) for h in policy.heads],
        "popartMean": popart_mean,
        "popartStd": popart_std,
        "popartUpdates": popart_updates,
        "criticEdges": critic_edges,
        "criticCenters": critic_centers,
        "payloadOffset": 0,
        "tensors": tensor_entries,
    }
    header_bytes, payload_offset, header_pad = _encode_header_aligned(header)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)
        if header_pad:
            fh.write(header_pad)
        for chunk in payload_parts:
            fh.write(chunk)
    tmp.replace(dst)
    assert payload_offset == 8 + len(header_bytes) + len(header_pad)
    return header


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a ResMlpPolicy checkpoint (.pt) to a .vizbin bundle.")
    ap.add_argument("ckpt", help="Path to ResMlpPolicy .pt checkpoint")
    ap.add_argument("-o", "--out", required=True, help="Output .vizbin path")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16", help="Linear weight dtype (default: f16)")
    args = ap.parse_args()
    header = export_resmlp_vizbin(args.ckpt, args.out, dtype=args.dtype)
    size_mb = Path(args.out).stat().st_size / (1024.0 * 1024.0)
    print(
        f"Exported {args.out}: arch={header['arch']} loss={header['criticLoss']} "
        f"bins={header['criticBins']} obs={header['obsDim']} dtype={args.dtype} "
        f"tensors={len(header['tensors'])} payloadOffset={header['payloadOffset']} size={size_mb:.2f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()

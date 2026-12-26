"""Extensible multi-backbone policy registry for Single, Base, and LoRA training.

New base-model architectures can be plugged in via `register_backbone(...)` without modifying
LoRA injection, cohort training, or panel APIs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from action_space import HEADS, checkpoint_heads
from foundation_model import (
    FOUNDATION_NATIVE_OBS_DIM,
    FOUNDATION_WINDOW,
    OBS_SCHEMA_NATIVE,
    KartFoundationPolicy,
)
from pro_gru_model import ProGruLitePolicy
from pro_model import (
    CRITIC_LOSS_MODES,
    DEFAULT_CRITIC_POPART_BETA,
    DEFAULT_WINDOW,
    PRO_OBS_DIM,
    ProPolicy,
    default_hl_gauss_support,
    hl_gauss_probs,
    is_hl_gauss_loss,
    is_popart_hl_gauss_loss,
    update_popart_stats,
)
from resmlp_model import ResMlpPolicy

LINK_OBS_DIM = 96


class WideMlpPolicy(nn.Module):
    """High-capacity 82-dim Tanh MLP (512x3) compatible with both Warp/Node and live-policy.ts."""

    def __init__(
        self,
        obs_dim: int = 82,
        heads: Sequence[int] | None = None,
        hidden_dim: int = 512,
        reverse_start: bool = False,
        critic_loss: str = "mse",
        critic_bins: int = 51,
        critic_vmin: float | None = None,
        critic_vmax: float | None = None,
        critic_sigma_ratio: float = 0.75,
    ):
        super().__init__()
        if critic_loss not in CRITIC_LOSS_MODES:
            raise ValueError(f"unsupported critic_loss: {critic_loss}")
        self.obs_dim = int(obs_dim)
        self.heads = list(HEADS if heads is None else heads)
        self.hidden_dim = int(hidden_dim)
        self.critic_loss = critic_loss
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim))
        self.register_buffer("obs_var", torch.ones(self.obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        def mlp(out_dim: int, gain: float) -> nn.Sequential:
            net = nn.Sequential(
                nn.Linear(self.obs_dim, self.hidden_dim), nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh(),
                nn.Linear(self.hidden_dim, out_dim),
            )
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, 2 ** 0.5)
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(net[-1].weight, gain)
            return net

        self.actor = mlp(sum(self.heads), 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor[-1].bias.copy_(torch.tensor(steer_bias + accel_bias + [1.0, -1.0, 0.5, -0.5, 1.0, -1.0]))
        if is_hl_gauss_loss(self.critic_loss):
            bins = max(2, int(critic_bins))
            def_vmin, def_vmax = default_hl_gauss_support(self.critic_loss)
            vmin = float(def_vmin if critic_vmin is None else critic_vmin)
            vmax = float(def_vmax if critic_vmax is None else critic_vmax)
            if vmax <= vmin:
                raise ValueError(f"critic_vmax ({vmax}) must exceed critic_vmin ({vmin})")
            self.critic_bins = bins
            self.critic = mlp(bins, 0.01)
            edges = torch.linspace(vmin, vmax, bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("critic_edges", edges)
            self.register_buffer("critic_centers", centers)
            self.critic_sigma = max(1e-6, float(critic_sigma_ratio) * (vmax - vmin) / bins)
            if is_popart_hl_gauss_loss(self.critic_loss):
                self.register_buffer("critic_popart_mean", torch.tensor(0.0))
                self.register_buffer("critic_popart_nu", torch.tensor(1.0))
                self.register_buffer("critic_popart_std", torch.tensor(1.0))
                self.register_buffer("critic_popart_updates", torch.tensor(0.0))
                self._last_popart_clip_rate: torch.Tensor | None = None
        else:
            self.critic_bins = 1
            self.critic = mlp(1, 1.0)
            self.critic_sigma = 0.0

    def update_norm(self, x: torch.Tensor) -> None:
        n = x.shape[0]
        if n == 0:
            return
        mean = x.mean(0)
        var = x.var(0, unbiased=False)
        total = self.obs_count + n
        delta = mean - self.obs_mean
        self.obs_mean += delta * (n / total)
        m2 = self.obs_var * self.obs_count + var * n + delta.pow(2) * (self.obs_count * n / total)
        self.obs_var = (m2 / total).clamp(min=1e-4)
        self.obs_count = total

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8, 8)

    def update_critic_popart(self, targets: torch.Tensor, beta: float = DEFAULT_CRITIC_POPART_BETA) -> torch.Tensor | None:
        if is_popart_hl_gauss_loss(self.critic_loss):
            clip_rate = update_popart_stats(
                self.critic_popart_mean,
                self.critic_popart_nu,
                self.critic_popart_std,
                self.critic_popart_updates,
                targets,
                beta=beta,
                edges=self.critic_edges,
            )
            self._last_popart_clip_rate = clip_rate
            return clip_rate
        return None

    def critic_value_from_logits(self, raw_out: torch.Tensor) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            val = (raw_out.float().softmax(-1) * self.critic_centers).sum(-1)
            if is_popart_hl_gauss_loss(self.critic_loss):
                return self.critic_popart_mean + self.critic_popart_std * val
            return val
        return raw_out.squeeze(-1).float()

    def critic_loss_from_logits(self, raw_out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            t = targets.float()
            if is_popart_hl_gauss_loss(self.critic_loss):
                t = (t - self.critic_popart_mean) / self.critic_popart_std.clamp_min(1e-2)
            target_probs = hl_gauss_probs(t, self.critic_edges, self.critic_sigma)
            log_probs = raw_out.float().log_softmax(-1)
            return -(target_probs * log_probs).sum(-1).mean()
        return 0.5 * (raw_out.squeeze(-1).float() - targets.float()).pow(2).mean()

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        x = self.norm(obs)
        logits = self.actor(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p, dim=-1) for p in parts]
        if deterministic:
            actions = [lp.argmax(-1) for lp in logps]
        else:
            actions = [
                (lp - torch.empty_like(lp).exponential_().clamp_min(1e-20).log()).argmax(-1)
                for lp in logps
            ]
        logp = sum(lp.gather(-1, a.unsqueeze(-1)).squeeze(-1) for lp, a in zip(logps, actions))
        return torch.stack(actions, -1), logp, self.critic_value_from_logits(self.critic(x))

    def evaluate_with_critic_logits(self, obs: torch.Tensor, action: torch.Tensor):
        x = self.norm(obs)
        logits = self.actor(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p, dim=-1) for p in parts]
        logp = sum(lp.gather(-1, action[:, i : i + 1]).squeeze(-1) for i, lp in enumerate(logps))
        entropy = sum(-(lp.exp() * lp).sum(-1) for lp in logps)
        return logp, entropy, self.critic(x)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        logp, entropy, critic_out = self.evaluate_with_critic_logits(obs, action)
        return logp, entropy, self.critic_value_from_logits(critic_out)


@dataclass(frozen=True)
class BackboneSpec:
    id: str
    label: str
    description: str
    obs_dim: int
    uses_window: bool
    pro_obs: bool
    twin_critic: bool
    min_repress_ticks: int
    supports_live_driver: bool
    params_hint: str
    recommended_for: tuple[str, ...]
    builder: Callable[..., nn.Module]
    default_window: int = DEFAULT_WINDOW
    is_foundation: bool = False
    foundation_obs: bool = False
    dynamic_obs: bool = False
    link_obs: bool = False
    uses_recurrent: bool = False
    recurrent_hidden_dim: int = 0

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "obsDim": self.obs_dim,
            "usesWindow": self.uses_window,
            "usesRecurrent": self.uses_recurrent,
            "defaultWindow": self.default_window if self.uses_window else 1,
            "proObs": self.pro_obs,
            "foundationObs": self.foundation_obs,
            "dynamicObs": self.dynamic_obs,
            "linkObs": self.link_obs,
            "twinCritic": self.twin_critic,
            "isFoundation": self.is_foundation,
            "minRepressTicks": self.min_repress_ticks,
            "supportsLiveDriver": self.supports_live_driver,
            "paramsHint": self.params_hint,
            "recommendedFor": list(self.recommended_for),
        }


BACKBONES: dict[str, BackboneSpec] = {}


def register_backbone(spec: BackboneSpec) -> BackboneSpec:
    """Register a policy architecture for Single, Base, and LoRA workflows."""
    BACKBONES[spec.id] = spec
    return spec


def get_backbone(arch: str) -> BackboneSpec:
    key = str(arch or "mlp_82").strip()
    if key not in BACKBONES:
        raise ValueError(f"등록되지 않은 모델 아키텍처입니다: {arch} (사용 가능: {', '.join(BACKBONES)})")
    return BACKBONES[key]


def list_backbones() -> list[dict[str, Any]]:
    return [spec.public_dict() for spec in BACKBONES.values()]


def build_policy(arch: str, heads: Sequence[int] | None = None, **kwargs) -> nn.Module:
    spec = get_backbone(arch)
    return spec.builder(heads=list(HEADS if heads is None else heads), **kwargs)


def infer_arch(ckpt: dict) -> str:
    """Infer registered backbone architecture ID from a checkpoint dict."""
    if not isinstance(ckpt, dict):
        return "mlp_82"
    explicit = ckpt.get("arch") or (ckpt.get("args") or {}).get("arch")
    if isinstance(explicit, str) and explicit in BACKBONES:
        return explicit
    state = ckpt.get("policy") or {}
    if not isinstance(state, dict):
        return "mlp_82"
    if "actor.slots" in state or ckpt.get("foundation_version"):
        d_model = int(state["actor.slots"].shape[1]) if "actor.slots" in state else 384
        return "foundation_xl" if d_model >= 512 else "foundation_base"
    if "actor_gru.weight_ih_l0" in state:
        return "pro_137_gru_lite"
    if "actor_blocks.0.fc1.weight" in state or "actor_blocks.0.fc1.base.weight" in state:
        if "critic_head_short.0.weight" in state:
            stem_w = state.get("actor_stem.weight")
            if not isinstance(stem_w, torch.Tensor):
                stem_w = state.get("actor_stem.base.weight")
            if isinstance(stem_w, torch.Tensor) and stem_w.ndim == 2:
                if int(stem_w.shape[1]) == 154:
                    return "resmlp_obs_twin"
                if int(stem_w.shape[1]) == LINK_OBS_DIM:
                    return "resmlp_96_link"
            return "resmlp_82_twin"
        return "resmlp_82_silu"
    if "actor_body.stem.0.weight" in state or ckpt.get("pro_version"):
        actor_dim = int(state["actor_head.weight"].shape[1]) if "actor_head.weight" in state else 512
        return "pro_137_xl" if actor_dim >= 768 else "pro_137"
    if "actor.6.weight" in state:
        return "mlp_82_wide"
    return "mlp_82"


def inspect_checkpoint(path_or_dict: Path | str | dict) -> dict[str, Any]:
    """Inspect a `.pt` checkpoint file or dict without executing training code."""
    ckpt = (
        path_or_dict
        if isinstance(path_or_dict, dict)
        else torch.load(path_or_dict, map_location="cpu", weights_only=False)
    )
    if "lora_version" in ckpt and "lora_tensors" in ckpt:
        base_meta = ckpt.get("base_meta") or {}
        manifest = ckpt.get("manifest") or {}
        arch = str(base_meta.get("arch") or manifest.get("arch") or "mlp_82")
        return {
            "isLoraAdapter": True,
            "arch": arch,
            "kind": "lora",
            "baseModel": str(base_meta.get("base_model") or ""),
            "loraConfig": ckpt.get("config") or {},
            "manifest": manifest,
            "obsDim": get_backbone(arch).obs_dim if arch in BACKBONES else 82,
            "heads": list(base_meta.get("heads") or HEADS),
        }
    arch = infer_arch(ckpt)
    spec = get_backbone(arch)
    state = ckpt.get("policy") or {}
    obs_mean = state.get("obs_mean")
    stem_w = state.get("actor_stem.weight")
    if not isinstance(stem_w, torch.Tensor):
        stem_w = state.get("actor_stem.base.weight")
    if spec.dynamic_obs and isinstance(stem_w, torch.Tensor) and stem_w.ndim == 2:
        obs_dim = int(stem_w.shape[1])
    elif spec.dynamic_obs:
        obs_dim = spec.obs_dim
    else:
        obs_dim = int(obs_mean.shape[0]) if isinstance(obs_mean, torch.Tensor) else spec.obs_dim
    args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
    return {
        "isLoraAdapter": False,
        "arch": arch,
        "kind": str(ckpt.get("model_kind") or args.get("train_mode") or "single"),
        "baseModel": str(args.get("base_model") or ""),
        "obsDim": obs_dim,
        "obsSchema": str(ckpt.get("obs_schema") or (OBS_SCHEMA_NATIVE if spec.foundation_obs else "")),
        "heads": list(checkpoint_heads(ckpt)),
        "window": int(args.get("window", spec.default_window)) if spec.uses_window else 1,
        "map": str(args.get("map") or ""),
        "kart": int(args.get("kart") or 0),
        "pet": int(args.get("flying_pet") or 0),
        "criticLoss": infer_critic_config(ckpt)["critic_loss"],
    }


def infer_critic_config(ckpt: dict | None) -> dict[str, Any]:
    """Infer critic_loss and HL-Gauss support parameters from a checkpoint dict or its state_dict."""
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    weights = ckpt.get("policy", {}) if isinstance(ckpt, dict) else {}
    critic_loss = str((saved_args or {}).get("critic_loss") or "mse")
    def_vmin, def_vmax = default_hl_gauss_support(critic_loss)
    critic_bins = int((saved_args or {}).get("critic_bins") or 51)
    raw_vmin = (saved_args or {}).get("critic_vmin")
    raw_vmax = (saved_args or {}).get("critic_vmax")
    critic_vmin = float(def_vmin if raw_vmin is None else raw_vmin)
    critic_vmax = float(def_vmax if raw_vmax is None else raw_vmax)
    critic_sigma_ratio = float((saved_args or {}).get("critic_sigma_ratio", 0.75))
    if isinstance(weights, dict):
        has_popart = "critic_popart_mean" in weights or critic_loss == "hl_gauss_popart"
        if "critic_edges" in weights and isinstance(weights["critic_edges"], torch.Tensor) and weights["critic_edges"].ndim == 1 and weights["critic_edges"].numel() >= 3:
            edges = weights["critic_edges"]
            critic_loss = "hl_gauss_popart" if has_popart else "hl_gauss"
            critic_bins = int(edges.numel() - 1)
            critic_vmin = float(edges[0].item())
            critic_vmax = float(edges[-1].item())
        elif "critic_centers" in weights and isinstance(weights["critic_centers"], torch.Tensor) and weights["critic_centers"].ndim == 1 and weights["critic_centers"].numel() >= 2:
            critic_loss = "hl_gauss_popart" if has_popart else "hl_gauss"
            critic_bins = int(weights["critic_centers"].numel())
        elif weights:
            critic_loss = "mse"
    return {
        "critic_loss": critic_loss if critic_loss in CRITIC_LOSS_MODES else "mse",
        "critic_bins": critic_bins,
        "critic_vmin": critic_vmin,
        "critic_vmax": critic_vmax,
        "critic_sigma_ratio": critic_sigma_ratio,
    }


def _critic_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    critic_loss = str(kwargs.get("critic_loss") or "mse")
    def_vmin, def_vmax = default_hl_gauss_support(critic_loss)
    raw_vmin = kwargs.get("critic_vmin")
    raw_vmax = kwargs.get("critic_vmax")
    return {
        "critic_loss": critic_loss,
        "critic_bins": int(kwargs.get("critic_bins") or 51),
        "critic_vmin": float(def_vmin if raw_vmin is None else raw_vmin),
        "critic_vmax": float(def_vmax if raw_vmax is None else raw_vmax),
        "critic_sigma_ratio": float(kwargs.get("critic_sigma_ratio", 0.75)),
    }


def _build_mlp_82(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    from train import Policy
    return Policy(82, heads=list(heads), reverse_start=reverse_start, **_critic_kwargs(kwargs))


def _build_mlp_82_wide(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    return WideMlpPolicy(82, heads=list(heads), hidden_dim=512, reverse_start=reverse_start, **_critic_kwargs(kwargs))


def _build_resmlp_82_silu(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    return ResMlpPolicy(
        obs_dim=82,
        heads=list(heads),
        actor_dim=384,
        critic_dim=512,
        num_blocks=4,
        twin_critic=False,
        reverse_start=reverse_start,
        **_critic_kwargs(kwargs),
    )


def _build_resmlp_82_twin(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    return ResMlpPolicy(
        obs_dim=82,
        heads=list(heads),
        actor_dim=384,
        critic_dim=512,
        num_blocks=4,
        twin_critic=True,
        reverse_start=reverse_start,
        **_critic_kwargs(kwargs),
    )


def _build_resmlp_96_link(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    return ResMlpPolicy(
        obs_dim=LINK_OBS_DIM,
        heads=list(heads),
        actor_dim=384,
        critic_dim=512,
        num_blocks=4,
        twin_critic=True,
        reverse_start=reverse_start,
        **_critic_kwargs(kwargs),
    )


def _build_resmlp_obs_twin(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    return ResMlpPolicy(
        obs_dim=154,
        heads=list(heads),
        actor_dim=384,
        critic_dim=512,
        num_blocks=4,
        twin_critic=True,
        reverse_start=reverse_start,
        norm_dim=82,
        dyn_obs_slots=6,
        **_critic_kwargs(kwargs),
    )


def _build_pro_137_gru_lite(heads: Sequence[int], reverse_start: bool = False, **kwargs) -> nn.Module:
    return ProGruLitePolicy(
        obs_dim=PRO_OBS_DIM,
        heads=list(heads),
        hidden_dim=384,
        reverse_start=reverse_start,
        **_critic_kwargs(kwargs),
    )


def _build_pro_137(heads: Sequence[int], window: int = DEFAULT_WINDOW, reverse_start: bool = False, **kwargs) -> nn.Module:
    return ProPolicy(
        obs_dim=PRO_OBS_DIM,
        heads=list(heads),
        window=int(window),
        actor_dim=512,
        critic_dim=768,
        reverse_start=reverse_start,
        **_critic_kwargs(kwargs),
    )


def _build_pro_137_xl(heads: Sequence[int], window: int = DEFAULT_WINDOW, reverse_start: bool = False, **kwargs) -> nn.Module:
    return ProPolicy(
        obs_dim=PRO_OBS_DIM,
        heads=list(heads),
        window=int(window),
        actor_dim=768,
        critic_dim=1024,
        reverse_start=reverse_start,
        **_critic_kwargs(kwargs),
    )


def _build_foundation_base(
    heads: Sequence[int],
    window: int = FOUNDATION_WINDOW,
    reverse_start: bool = False,
    critic_stem_grad_scale: float = 0.25,
    include_critic: bool = True,
    **_kwargs,
) -> nn.Module:
    return KartFoundationPolicy(
        variant="foundation_base",
        heads=list(heads),
        window=int(window),
        critic_stem_grad_scale=float(critic_stem_grad_scale),
        include_critic=bool(include_critic),
        reverse_start=reverse_start,
    )


def _build_foundation_xl(
    heads: Sequence[int],
    window: int = FOUNDATION_WINDOW,
    reverse_start: bool = False,
    critic_stem_grad_scale: float = 0.25,
    include_critic: bool = True,
    **_kwargs,
) -> nn.Module:
    return KartFoundationPolicy(
        variant="foundation_xl",
        heads=list(heads),
        window=int(window),
        critic_stem_grad_scale=float(critic_stem_grad_scale),
        include_critic=bool(include_critic),
        reverse_start=reverse_start,
    )


register_backbone(BackboneSpec(
    id="mlp_82",
    label="클래식 경량 MLP (82차원)",
    description="오리지널 256×2 Tanh 네트워크로 추론 속도가 매우 빠르며 오프라인 웹 AI 드라이버, KSV 및 키 입력 내보내기를 완벽히 지원합니다.",
    obs_dim=82,
    uses_window=False,
    pro_obs=False,
    twin_critic=False,
    min_repress_ticks=0,
    supports_live_driver=True,
    params_hint="~0.18M",
    recommended_for=("single", "lora"),
    builder=_build_mlp_82,
))

register_backbone(BackboneSpec(
    id="mlp_82_wide",
    label="대용량 MLP (82차원 · 512×3)",
    description="더 큰 용량의 512×3 Tanh 정책 네트워크로 다중 트랙 경량 베이스 모델과 LoRA 미세조정에 적합하며 오프라인 웹 AI 드라이버와 기본 호환됩니다.",
    obs_dim=82,
    uses_window=False,
    pro_obs=False,
    twin_critic=False,
    min_repress_ticks=0,
    supports_live_driver=True,
    params_hint="~1.18M",
    recommended_for=("single", "base", "lora"),
    builder=_build_mlp_82_wide,
))

register_backbone(BackboneSpec(
    id="resmlp_82_silu",
    label="잔차 MLP (82차원 · SiLU)",
    description="Pre-LayerNorm SiLU 4블록 잔차 MLP(Actor 384 / Critic 512)로 82차원 단일 프레임 환경에서 가소성 손실을 줄이고 안정적으로 수렴합니다.",
    obs_dim=82,
    uses_window=False,
    pro_obs=False,
    twin_critic=False,
    min_repress_ticks=0,
    supports_live_driver=False,
    params_hint="~1.5M",
    recommended_for=("single", "base", "lora"),
    builder=_build_resmlp_82_silu,
))

register_backbone(BackboneSpec(
    id="resmlp_82_twin",
    label="잔차 MLP Twin-Gamma (82차원 · SiLU)",
    description="Pre-LayerNorm SiLU 4블록 잔차 MLP에 단기(γ=0.995)·장기(γ=0.9992) Twin-Gamma Critic을 결합해 82차원 고속 학습과 장기 라인 최적화를 동시에 지원합니다.",
    obs_dim=82,
    uses_window=False,
    pro_obs=False,
    twin_critic=True,
    min_repress_ticks=0,
    supports_live_driver=False,
    params_hint="~1.6M",
    recommended_for=("single", "base", "lora"),
    builder=_build_resmlp_82_twin,
))

register_backbone(BackboneSpec(
    id="resmlp_96_link",
    label="잔차 MLP 링크 특화 (96차원 · Twin-Gamma · SiLU)",
    description="82차원 기본 관측에 14차원 링크 드리프트 상태(이전 틱 입력 마스크 7·B50/B44 타이머·듀얼부스터 대기/잔여·accDriftStarted·예약 2)를 추가한 96차원 Pre-LN SiLU 4블록 잔차 MLP + Twin-Gamma Critic 모델입니다.",
    obs_dim=LINK_OBS_DIM,
    uses_window=False,
    pro_obs=False,
    link_obs=True,
    twin_critic=True,
    min_repress_ticks=0,
    supports_live_driver=False,
    params_hint="~3.5M",
    recommended_for=("single", "base", "lora"),
    builder=_build_resmlp_96_link,
))

register_backbone(BackboneSpec(
    id="resmlp_obs_twin",
    label="잔차 MLP 동적 장애물 프로토타입 (154차원 · Twin-Gamma)",
    description="프로토타입: 82차원 기본 관측 + 6개 동적 장애물 토큰(6×12=72차원, rel_pos·rel_vel·half_ext·age·vel_known·valid)을 Pre-LN SiLU 4블록 잔차 MLP와 Twin-Gamma Critic(HL-Gauss PopArt 호환)에 결합했습니다.",
    obs_dim=154,
    uses_window=False,
    pro_obs=False,
    twin_critic=True,
    dynamic_obs=True,
    min_repress_ticks=0,
    supports_live_driver=False,
    params_hint="~3.6M",
    recommended_for=("single", "base", "lora"),
    builder=_build_resmlp_obs_twin,
))

register_backbone(BackboneSpec(
    id="pro_137_gru_lite",
    label="Pro 경량 GRU (137차원)",
    description="137차원 PRO 관측을 고유상태·라이다·원거리 게이트로 분리 인코딩하고 경량 1층 GRU(384)와 Twin-Gamma Critic, ≥160ms 키 쿨다운 마스크를 결합한 시계열 모델입니다.",
    obs_dim=PRO_OBS_DIM,
    uses_window=False,
    uses_recurrent=True,
    recurrent_hidden_dim=384,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="~2.1M",
    recommended_for=("single", "base", "lora"),
    builder=_build_pro_137_gru_lite,
))

register_backbone(BackboneSpec(
    id="pro_137",
    label="Pro 시공간 슬라이딩 윈도우 (137차원)",
    description="16프레임 인과 Conv1d + 12게이트 전방 경로 인코딩 + 듀얼 Gamma ResMLP, ≥160ms 인간 키 입력 쿨다운 마스크 포함.",
    obs_dim=PRO_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="~5.2M",
    recommended_for=("base", "lora", "single"),
    builder=_build_pro_137,
    default_window=16,
))

register_backbone(BackboneSpec(
    id="pro_137_xl",
    label="Pro XL 대용량 베이스 모델 (137차원)",
    description="768/1024 와이드 잔차 백본 기반 범용 베이스 모델로 대량 트랙/카트/튜닝/플라잉 펫 통합 사전학습에 적합합니다.",
    obs_dim=PRO_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="~10.8M",
    recommended_for=("base",),
    builder=_build_pro_137_xl,
    default_window=16,
))

register_backbone(BackboneSpec(
    id="foundation_base",
    label="Foundation 멀티모달 베이스 모델 (18.1M · 추천)",
    description="64-토큰 네이티브 멀티모달 듀얼 BEV + FiLM-SwiGLU (Actor 12.53M) + 84차원 카트 물리 조건 + 32프레임 인과 히스토리 + PopArt 8-Query 풀링 듀얼 헤드 Critic (5.58M).",
    obs_dim=FOUNDATION_NATIVE_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="18.11M (Actor 12.53M)",
    recommended_for=("base", "lora"),
    builder=_build_foundation_base,
    default_window=FOUNDATION_WINDOW,
    is_foundation=True,
    foundation_obs=True,
))

register_backbone(BackboneSpec(
    id="foundation_xl",
    label="Foundation XL 플래그십 베이스 모델 (56.6M)",
    description="네이티브 멀티모달 듀얼 BEV + 8×512 FiLM-SwiGLU Actor (25.04M) + 4×1024 풀링 듀얼 헤드 PopArt Critic (31.60M), 대규모 크로스 트랙/세대별 카트/튜닝/126종 플라잉 펫 베이스 모델 전용 설계.",
    obs_dim=FOUNDATION_NATIVE_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="56.64M (Actor 25.04M)",
    recommended_for=("base", "lora"),
    builder=_build_foundation_xl,
    default_window=FOUNDATION_WINDOW,
    is_foundation=True,
    foundation_obs=True,
))

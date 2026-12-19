"""Pre-LayerNorm SiLU Residual MLP Policies (82-dim) with optional Twin-Gamma Critic.

Implements:
- `resmlp_82_silu`: 82-dim Pre-LN SiLU Residual MLP with single scalar Critic.
- `resmlp_82_twin`: 82-dim Pre-LN SiLU Residual MLP with Twin-Gamma Critic [V_short, V_long].
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from action_space import HEADS


class PreNormResBlock(nn.Module):
    """Pre-LayerNorm SiLU residual MLP block: x + fc2(SiLU(fc1(LN(x))))."""

    def __init__(self, dim: int, num_blocks: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)
        nn.init.orthogonal_(self.fc1.weight, 2 ** 0.5)
        nn.init.zeros_(self.fc1.bias)
        res_gain = 1.0 / math.sqrt(max(2.0, 2.0 * float(num_blocks)))
        nn.init.orthogonal_(self.fc2.weight, res_gain)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class ResMlpPolicy(nn.Module):
    """82-dim Pre-LN SiLU Residual MLP policy with single or Twin-Gamma Critic."""

    def __init__(
        self,
        obs_dim: int = 82,
        heads: Sequence[int] | None = None,
        actor_dim: int = 384,
        critic_dim: int = 512,
        num_blocks: int = 4,
        twin_critic: bool = False,
        reverse_start: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.heads = list(HEADS if heads is None else heads)
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.num_blocks = int(num_blocks)
        self.twin_critic = bool(twin_critic)
        self.critic_loss = "mse"
        self.critic_sigma = 0.0

        self.register_buffer("obs_mean", torch.zeros(self.obs_dim))
        self.register_buffer("obs_var", torch.ones(self.obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        # Actor network (`actor_*` and final `actor_head` naming for automatic lora.py compatibility)
        self.actor_stem = nn.Linear(self.obs_dim, self.actor_dim)
        nn.init.orthogonal_(self.actor_stem.weight, 2 ** 0.5)
        nn.init.zeros_(self.actor_stem.bias)
        self.actor_blocks = nn.ModuleList(
            [PreNormResBlock(self.actor_dim, num_blocks=self.num_blocks) for _ in range(self.num_blocks)]
        )
        self.actor_norm = nn.LayerNorm(self.actor_dim)
        self.actor_head = nn.Linear(self.actor_dim, sum(self.heads))
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor_head.bias.copy_(
                torch.tensor(steer_bias + accel_bias + [1.0, -1.0, 0.5, -0.5, 1.0, -1.0])
            )

        # Critic network
        self.critic_stem = nn.Linear(self.obs_dim, self.critic_dim)
        nn.init.orthogonal_(self.critic_stem.weight, 2 ** 0.5)
        nn.init.zeros_(self.critic_stem.bias)
        self.critic_blocks = nn.ModuleList(
            [PreNormResBlock(self.critic_dim, num_blocks=self.num_blocks) for _ in range(self.num_blocks)]
        )
        self.critic_norm = nn.LayerNorm(self.critic_dim)

        if self.twin_critic:
            self.critic_head_short = nn.Sequential(
                nn.Linear(self.critic_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
            self.critic_head_long = nn.Sequential(
                nn.Linear(self.critic_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
            for head in (self.critic_head_short, self.critic_head_long):
                nn.init.orthogonal_(head[0].weight, 2 ** 0.5)
                nn.init.zeros_(head[0].bias)
                nn.init.orthogonal_(head[2].weight, 1.0)
                nn.init.zeros_(head[2].bias)
        else:
            self.critic_head = nn.Linear(self.critic_dim, 1)
            nn.init.orthogonal_(self.critic_head.weight, 1.0)
            nn.init.zeros_(self.critic_head.bias)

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
        return ((x - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8.0, 8.0)

    def _actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.actor_stem(x)
        for blk in self.actor_blocks:
            h = blk(h)
        return self.actor_head(self.actor_norm(h))

    def _critic_values(self, x: torch.Tensor) -> torch.Tensor:
        h = self.critic_stem(x)
        for blk in self.critic_blocks:
            h = blk(h)
        h = self.critic_norm(h)
        if self.twin_critic:
            v_s = self.critic_head_short(h)
            v_l = self.critic_head_long(h)
            return torch.cat([v_s, v_l], dim=-1).float()
        return self.critic_head(h).squeeze(-1).float()

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self._critic_values(self.norm(obs))

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm(obs)
        logits = self._actor_logits(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p.float(), dim=-1) for p in parts]
        if deterministic:
            actions = [lp.argmax(-1) for lp in logps]
        else:
            actions = [
                (lp - torch.empty_like(lp).exponential_().clamp_min(1e-20).log()).argmax(-1)
                for lp in logps
            ]
        logp = sum(lp.gather(-1, a.unsqueeze(-1)).squeeze(-1) for lp, a in zip(logps, actions))
        values = self._critic_values(x)
        return torch.stack(actions, -1), logp, values

    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm(obs)
        logits = self._actor_logits(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p.float(), dim=-1) for p in parts]
        logp = sum(lp.gather(-1, action[:, i : i + 1]).squeeze(-1) for i, lp in enumerate(logps))
        entropy = sum(-(lp.exp() * lp).sum(-1) for lp in logps)
        values = self._critic_values(x)
        return logp, entropy, values

"""GPU-native GAE and Device-Latched Zero-Sync PPO update kernels for KartSim Warp."""
from __future__ import annotations

import torch
import torch.nn as nn
import warp as wp


# ---------------------------------------------------------------------------
# Warp Kernels (uniform block_dim=128 across module for single NVRTC build)
# ---------------------------------------------------------------------------

@wp.kernel
def gae_cuda_kernel(
    T: int,
    gamma: float,
    lam: float,
    rew_buf: wp.array2d(dtype=float),
    done_buf: wp.array2d(dtype=float),
    val_buf: wp.array2d(dtype=float),
    last_value: wp.array(dtype=float),
    has_trunc_boot: int,
    trunc_boot: wp.array2d(dtype=float),
    adv_out: wp.array2d(dtype=float),
    ret_out: wp.array2d(dtype=float),
):
    b = wp.tid()
    gae = float(0.0)
    for i in range(T):
        t = T - 1 - i
        next_val = last_value[b] if t == T - 1 else val_buf[t + 1, b]
        alive = 1.0 - done_buf[t, b]
        v = val_buf[t, b]
        r = rew_buf[t, b]
        if has_trunc_boot != 0:
            r = r + gamma * trunc_boot[t, b]
        delta = r + gamma * next_val * alive - v
        gae = delta + gamma * lam * alive * gae
        adv_out[t, b] = gae
        ret_out[t, b] = gae + v


@wp.kernel
def ppo_init_round_kernel(
    active_latch: wp.array(dtype=int),
    metrics_gpu: wp.array(dtype=float),
):
    if wp.tid() == 0:
        active_latch[0] = 1
        metrics_gpu[0] = 0.0
        metrics_gpu[1] = 0.0
        metrics_gpu[2] = 0.0
        metrics_gpu[3] = 0.0


@wp.kernel
def ppo_adam_prepare_kernel(
    active_latch: wp.array(dtype=int),
    total_norm: wp.array(dtype=float),
    adam_step: wp.array(dtype=float),
    step_ok: wp.array(dtype=int),
):
    if wp.tid() == 0:
        ok = 0
        if active_latch[0] != 0 and wp.isfinite(total_norm[0]):
            ok = 1
            adam_step[0] = adam_step[0] + 1.0
        step_ok[0] = ok


@wp.kernel
def masked_adam_param_kernel(
    step_ok: wp.array(dtype=int),
    adam_step: wp.array(dtype=float),
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    param: wp.array(dtype=float),
    grad: wp.array(dtype=float),
    exp_avg: wp.array(dtype=float),
    exp_avg_sq: wp.array(dtype=float),
):
    if step_ok[0] == 0:
        return
    i = wp.tid()
    g = grad[i]
    m = beta1 * exp_avg[i] + (1.0 - beta1) * g
    v = beta2 * exp_avg_sq[i] + (1.0 - beta2) * g * g
    exp_avg[i] = m
    exp_avg_sq[i] = v
    step = adam_step[0]
    bc1 = 1.0 - wp.pow(beta1, step)
    bc2 = 1.0 - wp.pow(beta2, step)
    step_size = lr / bc1
    denom = wp.sqrt(v) / wp.sqrt(bc2) + eps
    param[i] = param[i] - step_size * (m / denom)


@wp.kernel
def ppo_kl_latch_and_accum_kernel(
    active_latch: wp.array(dtype=int),
    max_kl: float,
    approx_kl: wp.array(dtype=float),
    v_loss: wp.array(dtype=float),
    ent_mean: wp.array(dtype=float),
    metrics_gpu: wp.array(dtype=float),
):
    if wp.tid() == 0:
        if active_latch[0] != 0:
            kl = approx_kl[0]
            metrics_gpu[0] = metrics_gpu[0] + kl
            metrics_gpu[1] = metrics_gpu[1] + v_loss[0]
            metrics_gpu[2] = metrics_gpu[2] + ent_mean[0]
            metrics_gpu[3] = metrics_gpu[3] + 1.0
            if max_kl > 0.0 and kl > max_kl:
                active_latch[0] = 0


@wp.kernel
def ppo_pack_summary_kernel(
    metrics_gpu: wp.array(dtype=float),
    adam_step: wp.array(dtype=float),
    out_pack: wp.array(dtype=float),
):
    if wp.tid() == 0:
        out_pack[0] = metrics_gpu[0]
        out_pack[1] = metrics_gpu[1]
        out_pack[2] = metrics_gpu[2]
        out_pack[3] = metrics_gpu[3]
        out_pack[4] = adam_step[0]


# ---------------------------------------------------------------------------
# High-level GPU GAE & Zero-Sync PPO Learner
# ---------------------------------------------------------------------------

def compute_gae_gpu(
    rew_buf: torch.Tensor,
    done_buf: torch.Tensor,
    val_buf: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    lam: float,
    adv_out: torch.Tensor | None = None,
    ret_out: torch.Tensor | None = None,
    wp_stream=None,
    trunc_boot: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation and returns on GPU in 1 kernel.

    If `trunc_boot` (shape `[T, B]`) is provided, uses `r_adj = rew_buf + gamma * trunc_boot`
    matching `train_unified._compute_gae_single` exactly. Supports non-contiguous
    sliced inputs (e.g. twin-critic `val_buf[..., 0]`, `trunc_boot[..., 0]`).
    """
    T, B = rew_buf.shape
    rew_in = rew_buf if rew_buf.dtype == torch.float32 else rew_buf.float()
    done_in = done_buf if done_buf.dtype == torch.float32 else done_buf.float()
    val_in = val_buf if val_buf.dtype == torch.float32 else val_buf.float()
    last_in = last_value if last_value.dtype == torch.float32 else last_value.float()
    if adv_out is None:
        adv_out = torch.empty((T, B), dtype=torch.float32, device=rew_buf.device)
    if ret_out is None:
        ret_out = torch.empty((T, B), dtype=torch.float32, device=rew_buf.device)
    if T == 0 or B == 0:
        return adv_out, ret_out
    if trunc_boot is None:
        has_trunc_boot = 0
        trunc_in = rew_in
    else:
        has_trunc_boot = 1
        trunc_in = trunc_boot if trunc_boot.dtype == torch.float32 else trunc_boot.float()
    wp_dev = f"cuda:{rew_buf.device.index or 0}"
    if wp_stream is None:
        wp_stream = wp.stream_from_torch(torch.cuda.current_stream(rew_buf.device))
    wp.launch(
        gae_cuda_kernel,
        dim=B,
        block_dim=128,
        inputs=[
            int(T), float(gamma), float(lam),
            wp.from_torch(rew_in, requires_grad=False),
            wp.from_torch(done_in, requires_grad=False),
            wp.from_torch(val_in, requires_grad=False),
            wp.from_torch(last_in, requires_grad=False),
            has_trunc_boot,
            wp.from_torch(trunc_in, requires_grad=False),
            wp.from_torch(adv_out, requires_grad=False),
            wp.from_torch(ret_out, requires_grad=False),
        ],
        device=wp_dev,
        stream=wp_stream,
    )
    return adv_out, ret_out


class ZeroSyncPpoLearner:
    """Device-latched PPO learner with zero mid-epoch host synchronizations.

    Matches `train.py:learn()` numerically:
    - Same GAE recursion, minibatch advantage normalization, clipped surrogate +
      0.5 value loss - entropy bonus, grad-norm clipping (0.5), Adam(betas=(0.9, 0.999), eps=1e-5).
    - Same post-step `approx_kl` check (`max_kl`): keeps the triggering minibatch
      and disables parameter updates & metric accumulation for all remaining
      minibatches in the round via a GPU latch without ever calling `.item()`.
    - Updates `optim.state` (`exp_avg`, `exp_avg_sq`, `step`) in-place so
      `optim.state_dict()` checkpoints remain 100% compatible with `train.py`.
    """

    def __init__(
        self,
        policy: nn.Module,
        optim: torch.optim.Adam,
        T: int,
        B: int,
        device: torch.device,
        use_bf16: bool = False,
    ):
        self.policy = policy
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.optim = optim
        self.T = int(T)
        self.B = int(B)
        self.device = device
        self.wp_dev = f"cuda:{device.index or 0}"

        # Pre-allocated GAE buffers
        self.adv_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=device)
        self.ret_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=device)

        # Device latch & scalar accumulators (zero host sync during epochs)
        self.active_latch = torch.ones((1,), dtype=torch.int32, device=device)
        self.step_ok = torch.zeros((1,), dtype=torch.int32, device=device)
        self.adam_step = torch.zeros((1,), dtype=torch.float32, device=device)
        self.metrics_gpu = torch.zeros((4,), dtype=torch.float32, device=device)
        self.pack_gpu = torch.zeros((5,), dtype=torch.float32, device=device)
        self.pack_pin = torch.empty((5,), dtype=torch.float32, pin_memory=True)

        self.active_latch_wp = wp.from_torch(self.active_latch, requires_grad=False)
        self.step_ok_wp = wp.from_torch(self.step_ok, requires_grad=False)
        self.adam_step_wp = wp.from_torch(self.adam_step, requires_grad=False)
        self.metrics_wp = wp.from_torch(self.metrics_gpu, requires_grad=False)
        self.pack_wp = wp.from_torch(self.pack_gpu, requires_grad=False)

        self._param_bindings: list[tuple[torch.nn.Parameter, int, wp.array, wp.array, wp.array]] = []
        self.bind_optimizer(optim)

    def bind_optimizer(self, optim: torch.optim.Adam) -> None:
        """Bind optimizer state tensors (exp_avg, exp_avg_sq, step) for in-place Warp Adam."""
        self.optim = optim
        self._param_bindings = []
        init_step = 0.0
        for group in optim.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                st = optim.state[p]
                if "exp_avg" not in st:
                    st["step"] = torch.tensor(0.0, dtype=torch.float32)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                else:
                    if st["exp_avg"].device != self.device:
                        st["exp_avg"] = st["exp_avg"].to(self.device)
                    if st["exp_avg_sq"].device != self.device:
                        st["exp_avg_sq"] = st["exp_avg_sq"].to(self.device)
                    step_val = st["step"]
                    init_step = float(step_val.item() if isinstance(step_val, torch.Tensor) else step_val)
                    st["step"] = torch.tensor(init_step, dtype=torch.float32)
                p_wp = wp.from_torch(p.detach().view(-1), requires_grad=False)
                m_wp = wp.from_torch(st["exp_avg"].view(-1), requires_grad=False)
                v_wp = wp.from_torch(st["exp_avg_sq"].view(-1), requires_grad=False)
                self._param_bindings.append((p, int(p.numel()), p_wp, m_wp, v_wp))
        self.adam_step.fill_(init_step)

    def reset_optimizer(self, new_lr: float) -> torch.optim.Adam:
        """Discard Adam momentum and set reduced LR (used on ROLLBACK)."""
        optim = torch.optim.Adam(self.policy.parameters(), lr=float(new_lr), eps=1e-5)
        self.bind_optimizer(optim)
        return optim

    def sync_adam_step_to_optim(self, step_val: float) -> None:
        """Update CPU scalar `step` in PyTorch optim.state so checkpoints stay exact."""
        for p, _, _, _, _ in self._param_bindings:
            self.optim.state[p]["step"].fill_(step_val)

    def learn_async(
        self,
        obs_buf: torch.Tensor,
        act_buf: torch.Tensor,
        logp_buf: torch.Tensor,
        rew_buf: torch.Tensor,
        done_buf: torch.Tensor,
        val_buf: torch.Tensor,
        last_value: torch.Tensor,
        *,
        gamma: float,
        lam: float,
        epochs: int,
        minibatch: int,
        clip: float,
        entropy_coef: float,
        max_kl: float,
        max_grad_norm: float = 0.5,
        vf_coef: float = 0.5,
        split_grad_clip: bool = False,
        max_microbatch: int = 524288,
        popart_beta: float = 0.005,
    ) -> None:
        """Queue GAE + all PPO epochs + obs_norm update on current CUDA stream with ZERO host syncs.

        Call `read_metrics()` after a single round-end synchronization to retrieve
        `(mean_kl, mean_vloss, mean_entropy, mb_count)` and sync Adam step metadata.
        """
        stream = torch.cuda.current_stream(self.device)
        wp_stream = wp.stream_from_torch(stream)

        # 1. Single-kernel GPU GAE
        compute_gae_gpu(
            rew_buf, done_buf, val_buf, last_value,
            gamma=gamma, lam=lam,
            adv_out=self.adv_buf, ret_out=self.ret_buf,
            wp_stream=wp_stream,
        )

        T, B, D = obs_buf.shape
        n_heads = act_buf.shape[-1]
        flat_obs = obs_buf.reshape(T * B, D)
        flat_act = act_buf.reshape(T * B, n_heads)
        flat_logp = logp_buf.reshape(-1)
        flat_adv = self.adv_buf.reshape(-1)
        flat_ret = self.ret_buf.reshape(-1)
        if getattr(self.policy, "critic_loss", "mse") == "hl_gauss_popart" and hasattr(self.policy, "update_critic_popart"):
            self.policy.update_critic_popart(flat_ret, beta=float(popart_beta))

        # 2. Reset GPU latch & accumulators
        wp.launch(
            ppo_init_round_kernel,
            dim=1,
            block_dim=128,
            inputs=[self.active_latch_wp, self.metrics_wp],
            device=self.wp_dev,
            stream=wp_stream,
        )

        group0 = self.optim.param_groups[0]
        lr = float(group0["lr"])
        beta1, beta2 = float(group0["betas"][0]), float(group0["betas"][1])
        eps = float(group0["eps"])
        n_samples = T * B

        # 3. Fixed-iteration GPU-latched PPO epochs (ZERO .item() / ZERO D2H)
        use_critic_logits = hasattr(self.policy, "evaluate_with_critic_logits") and hasattr(self.policy, "critic_loss_from_logits")
        micro_cap = int(max_microbatch) if (max_microbatch and int(max_microbatch) > 0) else 0
        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=self.device)
            for idx in perm.split(minibatch):
                mb_len = int(idx.numel())
                use_micro = micro_cap > 0 and mb_len > micro_cap
                if not use_micro:
                    mb_obs = flat_obs[idx]
                    mb_act = flat_act[idx]
                    mb_old_logp = flat_logp[idx]
                    mb_adv = flat_adv[idx]
                    mb_ret = flat_ret[idx]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                        if use_critic_logits:
                            logp, entropy, critic_out = self.policy.evaluate_with_critic_logits(mb_obs, mb_act)
                        else:
                            logp, entropy, critic_out = self.policy.evaluate(mb_obs, mb_act)
                    logp = logp.float()
                    entropy = entropy.float()
                    critic_out = critic_out.float()
                    a = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    ratio = (logp - mb_old_logp).exp()
                    pi_loss = -torch.min(ratio * a, ratio.clamp(1.0 - clip, 1.0 + clip) * a).mean()
                    if use_critic_logits:
                        v_loss = self.policy.critic_loss_from_logits(critic_out, mb_ret)
                    else:
                        v_loss = 0.5 * (critic_out - mb_ret).pow(2).mean()
                    ent_mean = entropy.mean()
                    loss = pi_loss + float(vf_coef) * v_loss - entropy_coef * ent_mean

                    self.optim.zero_grad(set_to_none=False)
                    loss.backward()
                else:
                    # Automatic microbatch gradient accumulation (caps activation VRAM at max_microbatch)
                    mb_adv = flat_adv[idx]
                    adv_mean = mb_adv.mean()
                    adv_inv_std = 1.0 / (mb_adv.std() + 1e-8)
                    del mb_adv
                    inv_mb = 1.0 / float(mb_len)
                    self.optim.zero_grad(set_to_none=False)
                    v_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                    ent_mean = torch.zeros((), device=self.device, dtype=torch.float32)
                    for c_start in range(0, mb_len, micro_cap):
                        c_idx = idx[c_start : c_start + micro_cap]
                        c_weight = float(int(c_idx.numel())) * inv_mb
                        c_obs = flat_obs[c_idx]
                        c_act = flat_act[c_idx]
                        c_old_logp = flat_logp[c_idx]
                        c_ret = flat_ret[c_idx]
                        c_a = (flat_adv[c_idx] - adv_mean) * adv_inv_std
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                            if use_critic_logits:
                                logp, entropy, critic_out = self.policy.evaluate_with_critic_logits(c_obs, c_act)
                            else:
                                logp, entropy, critic_out = self.policy.evaluate(c_obs, c_act)
                        logp = logp.float()
                        entropy = entropy.float()
                        critic_out = critic_out.float()
                        ratio = (logp - c_old_logp).exp()
                        pi_loss_c = -torch.min(ratio * c_a, ratio.clamp(1.0 - clip, 1.0 + clip) * c_a).mean()
                        if use_critic_logits:
                            v_loss_c = self.policy.critic_loss_from_logits(critic_out, c_ret)
                        else:
                            v_loss_c = 0.5 * (critic_out - c_ret).pow(2).mean()
                        ent_mean_c = entropy.mean()
                        loss_c = (pi_loss_c + float(vf_coef) * v_loss_c - entropy_coef * ent_mean_c) * c_weight
                        loss_c.backward()
                        v_loss = v_loss + v_loss_c.detach() * c_weight
                        ent_mean = ent_mean + ent_mean_c.detach() * c_weight

                if split_grad_clip and hasattr(self.policy, "actor") and hasattr(self.policy, "critic"):
                    actor_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), max_grad_norm)
                    critic_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), max_grad_norm)
                    total_norm = actor_norm + critic_norm
                else:
                    total_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), max_grad_norm)

                # Masked Warp Adam step (runs ONLY if active_latch == 1 and total_norm is finite)
                total_norm_1d = total_norm.detach().reshape(1)
                wp.launch(
                    ppo_adam_prepare_kernel,
                    dim=1,
                    block_dim=128,
                    inputs=[
                        self.active_latch_wp,
                        wp.from_torch(total_norm_1d, requires_grad=False),
                        self.adam_step_wp,
                        self.step_ok_wp,
                    ],
                    device=self.wp_dev,
                    stream=wp_stream,
                )
                for p, numel, p_wp, m_wp, v_wp in self._param_bindings:
                    g = p.grad
                    if g is None:
                        continue
                    wp.launch(
                        masked_adam_param_kernel,
                        dim=numel,
                        block_dim=128,
                        inputs=[
                            self.step_ok_wp, self.adam_step_wp,
                            lr, beta1, beta2, eps,
                            p_wp, wp.from_torch(g.detach().view(-1), requires_grad=False),
                            m_wp, v_wp,
                        ],
                        device=self.wp_dev,
                        stream=wp_stream,
                    )

                # Post-step KL latch & metric accumulation on GPU
                with torch.no_grad():
                    if not use_micro:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                            if hasattr(self.policy, "log_prob"):
                                updated_logp = self.policy.log_prob(mb_obs, mb_act)
                            else:
                                updated_logp = self.policy.evaluate(mb_obs, mb_act)[0]
                        updated_logp = updated_logp.float()
                        log_ratio = updated_logp - mb_old_logp
                        approx_kl_1d = (log_ratio.exp() - 1.0 - log_ratio).mean().reshape(1)
                    else:
                        kl_accum = torch.zeros((), device=self.device, dtype=torch.float32)
                        inv_mb = 1.0 / float(mb_len)
                        for c_start in range(0, mb_len, micro_cap):
                            c_idx = idx[c_start : c_start + micro_cap]
                            c_weight = float(int(c_idx.numel())) * inv_mb
                            c_obs = flat_obs[c_idx]
                            c_act = flat_act[c_idx]
                            c_old_logp = flat_logp[c_idx]
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                                if hasattr(self.policy, "log_prob"):
                                    updated_logp = self.policy.log_prob(c_obs, c_act)
                                else:
                                    updated_logp = self.policy.evaluate(c_obs, c_act)[0]
                            updated_logp = updated_logp.float()
                            log_ratio = updated_logp - c_old_logp
                            kl_accum = kl_accum + (log_ratio.exp() - 1.0 - log_ratio).mean() * c_weight
                        approx_kl_1d = kl_accum.reshape(1)
                    v_loss_1d = v_loss.detach().reshape(1)
                    ent_1d = ent_mean.detach().reshape(1)
                    wp.launch(
                        ppo_kl_latch_and_accum_kernel,
                        dim=1,
                        block_dim=128,
                        inputs=[
                            self.active_latch_wp, float(max_kl),
                            wp.from_torch(approx_kl_1d, requires_grad=False),
                            wp.from_torch(v_loss_1d, requires_grad=False),
                            wp.from_torch(ent_1d, requires_grad=False),
                            self.metrics_wp,
                        ],
                        device=self.wp_dev,
                        stream=wp_stream,
                    )

        # 4. Unconditional obs normalizer update on GPU (matches train.py:1121)
        self.policy.update_norm(flat_obs)

        # 5. Pack 5 summary floats and queue single non-blocking D2H into pinned memory
        wp.launch(
            ppo_pack_summary_kernel,
            dim=1,
            block_dim=128,
            inputs=[self.metrics_wp, self.adam_step_wp, self.pack_wp],
            device=self.wp_dev,
            stream=wp_stream,
        )
        self.pack_pin.copy_(self.pack_gpu, non_blocking=True)

    def read_metrics_after_sync(self) -> tuple[float, float, float, int]:
        """Read the pinned summary buffer (call AFTER stream synchronize)."""
        kl_sum = float(self.pack_pin[0].item())
        vl_sum = float(self.pack_pin[1].item())
        en_sum = float(self.pack_pin[2].item())
        cnt = int(round(float(self.pack_pin[3].item())))
        step_val = float(self.pack_pin[4].item())
        self.sync_adam_step_to_optim(step_val)
        if cnt <= 0:
            return 0.0, 0.0, 0.0, 0
        return kl_sum / cnt, vl_sum / cnt, en_sum / cnt, cnt

    def learn(
        self,
        obs_buf: torch.Tensor,
        act_buf: torch.Tensor,
        logp_buf: torch.Tensor,
        rew_buf: torch.Tensor,
        done_buf: torch.Tensor,
        val_buf: torch.Tensor,
        last_value: torch.Tensor,
        **kwargs,
    ) -> tuple[list[float], list[float], list[float]]:
        """Synchronous convenience wrapper matching train.py's `(kls, v_losses, entropies)` return."""
        self.learn_async(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value, **kwargs)
        torch.cuda.current_stream(self.device).synchronize()
        kl, vl, en, cnt = self.read_metrics_after_sync()
        if cnt <= 0:
            return [], [], []
        return [kl], [vl], [en]

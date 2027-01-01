"""Synthetic-demo Behavioral Cloning (BC) warmup for jump shortcuts on Warp GPU.

Collects verified passing (obs, UP+BOOST) transitions from targeted shortcut spawns
plus anchor (obs, parent_logits) transitions from normal full-lap rollouts so
fine-tuning ONLY the actor heads fixes low booster-usage / brake traps without
destroying general driving.

Usage:
  python shortcut_bc.py --track tw_korea_R02-track.1s \
    --virtual-walls tw_korea_R02-vw-walls10.json \
    --shortcut-start tw_korea_R02-w17-easy.json \
    --init parent.pt --out parent-bc.pt
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
if str(WEBCLONE) not in sys.path:
    sys.path.insert(0, str(WEBCLONE))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import resmlp_model
import shortcut_start
import virtual_walls
from warp_env.vec_env import WarpKartVecEnv


def _split_logits(pol, obs: torch.Tensor, heads: tuple[int, ...]) -> list[torch.Tensor]:
    raw = pol._actor_logits(obs)
    if isinstance(raw, (tuple, list)):
        return list(raw)
    return list(torch.split(raw, heads, dim=-1))


def _load_policy(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ck.get("args") or {}
    arch = ck.get("arch", "resmlp_82_twin")
    heads = tuple(int(h) for h in ck["heads"])
    if arch not in ("resmlp_82_twin", "resmlp_82_silu"):
        raise SystemExit(f"Unsupported arch for shortcut_bc.py: {arch}")
    pol = resmlp_model.ResMlpPolicy(
        obs_dim=82,
        heads=heads,
        critic_loss=args.get("critic_loss", "hl_gauss_popart"),
        critic_bins=int(args.get("critic_bins", 248)),
        twin_critic=(arch == "resmlp_82_twin"),
    ).to(device)
    pol.load_state_dict(ck["policy"], strict=True)
    return pol, ck, heads


def collect_passing_demos(env: WarpKartVecEnv, num_envs: int, max_steps: int = 80, boost_delay: int = 0):
    """Roll out scripted straight UP+BOOST demos; return (obs, act_5h) from passed episodes only."""
    obs = env.reset_gpu(force_mode=3)
    torch.cuda.synchronize()
    obs_buf = []
    act_buf = []
    alive = np.ones(num_envs, dtype=bool)
    passed = np.zeros(num_envs, dtype=bool)
    act = torch.zeros((num_envs, 5), dtype=torch.int64, device=env.torch_device)
    for step in range(max_steps):
        st = env.rl.sim
        nit = st.nitro.numpy()
        act[:, 0] = 0  # straight
        act[:, 1] = 1  # UP
        act[:, 2] = 0  # no drift
        act[:, 3] = torch.from_numpy(((nit > 0) & (step >= boost_delay)).astype(np.int64)).to(env.torch_device)
        act[:, 4] = 0  # no exceed
        obs_buf.append(obs.clone())
        act_buf.append(act.clone())
        env.step_gpu(act)
        torch.cuda.synchronize()
        obs = env.obs_t
        p_now = env.rl.rl_sc_passed.numpy() != 0
        passed |= (p_now & alive)
        done = env.done_t.cpu().numpy() != 0
        alive &= ~done & ~p_now
        if not alive.any():
            break

    keep_obs, keep_act = [], []
    pass_idx = np.where(passed)[0]
    if len(pass_idx) == 0:
        return None, None, 0
    pass_t = torch.from_numpy(pass_idx).to(env.torch_device)
    for o_t, a_t in zip(obs_buf, act_buf):
        keep_obs.append(o_t[pass_t])
        keep_act.append(a_t[pass_t])
    return torch.cat(keep_obs, dim=0), torch.cat(keep_act, dim=0), int(len(pass_idx))


def collect_anchor_obs(env: WarpKartVecEnv, pol, heads: tuple[int, ...], steps: int = 80):
    """Collect normal driving observations from parent policy for KL preservation."""
    obs = env.reset_gpu(force_mode=2)
    torch.cuda.synchronize()
    obs_list = []
    with torch.no_grad():
        for _ in range(steps):
            obs_list.append(obs.clone())
            parts = _split_logits(pol, obs, heads)
            act = torch.stack([p.argmax(-1) for p in parts], dim=-1)
            env.step_gpu(act)
            torch.cuda.synchronize()
            obs = env.obs_t
    return torch.cat(obs_list, dim=0)


def eval_greedy_shortcut(env: WarpKartVecEnv, pol, heads: tuple[int, ...], num_envs: int, max_steps: int = 80):
    obs = env.reset_gpu(force_mode=3)
    torch.cuda.synchronize()
    passed = np.zeros(num_envs, dtype=bool)
    alive = np.ones(num_envs, dtype=bool)
    p_boost_sum = 0.0
    p_drift_sum = 0.0
    n_steps = 0
    with torch.no_grad():
        for step in range(max_steps):
            parts = _split_logits(pol, obs, heads)
            if step < 15:
                p_boost_sum += float(torch.softmax(parts[3], dim=-1)[:, 1].mean().item())
                p_drift_sum += float(torch.softmax(parts[2], dim=-1)[:, 1].mean().item())
                n_steps += 1
            act = torch.stack([p.argmax(-1) for p in parts], dim=-1)
            env.step_gpu(act)
            torch.cuda.synchronize()
            obs = env.obs_t
            p_now = env.rl.rl_sc_passed.numpy() != 0
            passed |= (p_now & alive)
            done = env.done_t.cpu().numpy() != 0
            alive &= ~done & ~p_now
            if not alive.any():
                break
    return int(passed.sum()), num_envs, p_boost_sum / max(1, n_steps), p_drift_sum / max(1, n_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--virtual-walls", default="")
    ap.add_argument("--shortcut-start", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kart", type=int, default=1552)
    ap.add_argument("--kart-build", default="e30h30w30b30s357585")
    ap.add_argument("--flying-pet", type=int, default=39)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--demo-envs", type=int, default=64)
    ap.add_argument("--anchor-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-coef", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"

    vw_path = ""
    if args.virtual_walls:
        if Path(args.virtual_walls).exists():
            vw_path = args.virtual_walls
        else:
            cand = virtual_walls.FOLDER / Path(args.virtual_walls).name
            vw_path = str(cand if cand.is_file() else (virtual_walls.wall_file(args.virtual_walls) or cand))
    sc_cfg = shortcut_start.load_shortcut_start(args.shortcut_start)
    pol, ck, heads = _load_policy(args.init, device)
    parent = copy.deepcopy(pol).eval()
    for p in parent.parameters():
        p.requires_grad_(False)

    demo_env = WarpKartVecEnv(
        args.track, args.demo_envs, seed=args.seed, mode="train", repeat=args.repeat,
        max_steps=120, official_prob=0.0, kart=args.kart, kart_build=args.kart_build,
        flying_pet=args.flying_pet, virtual_wall_file=vw_path,
        shortcut_start=sc_cfg, shortcut_start_prob=1.0,
    )
    anchor_env = WarpKartVecEnv(
        args.track, args.anchor_envs, seed=args.seed + 1, mode="train", repeat=args.repeat,
        max_steps=200, official_prob=1.0, kart=args.kart, kart_build=args.kart_build,
        flying_pet=args.flying_pet, virtual_wall_file=vw_path,
    )

    pre_pass, pre_n, pre_pb, pre_pd = eval_greedy_shortcut(demo_env, pol, heads, args.demo_envs)
    print(f"BEFORE BC: greedy={pre_pass}/{pre_n} ({100*pre_pass/pre_n:.1f}%) pBoost={pre_pb:.3f} pDrift={pre_pd:.3f}")

    demo_obs, demo_act, n_pass = collect_passing_demos(demo_env, args.demo_envs)
    if demo_obs is None:
        raise SystemExit("No scripted UP+BOOST demos cleared the shortcut; adjust speed_kmh/pos first.")
    print(f"DEMOS: {n_pass}/{args.demo_envs} passed, {len(demo_obs)} transitions")

    anchor_obs = collect_anchor_obs(anchor_env, parent, heads, steps=80)
    with torch.no_grad():
        anchor_probs = [torch.softmax(l, dim=-1) for l in _split_logits(parent, anchor_obs, heads)]

    # Fine-tune only actor parameters (preserve critic weights/body).
    for name, p in pol.named_parameters():
        p.requires_grad_(("actor" in name) or ("pi" in name) or ("policy" in name) or ("stem" in name) or ("trunk" in name) or ("blocks" in name))
    # Prefer actor-only if policy has explicit actor head params:
    actor_only = [p for n, p in pol.named_parameters() if ("actor" in n or "pi_" in n or "policy_head" in n)]
    if actor_only:
        for p in pol.parameters():
            p.requires_grad_(False)
        for p in actor_only:
            p.requires_grad_(True)
        train_params = actor_only
        mode_str = f"actor_only ({len(train_params)} tensors)"
    else:
        train_params = [p for p in pol.parameters() if p.requires_grad]
        mode_str = f"fallback ({len(train_params)} tensors)"
    print(f"BC params: {mode_str}")

    opt = torch.optim.Adam(train_params, lr=args.lr)
    n_d, n_a = len(demo_obs), len(anchor_obs)
    pol.train()
    for step in range(1, args.steps + 1):
        di = torch.randint(0, n_d, (min(args.batch_size, n_d),), device=device)
        ai = torch.randint(0, n_a, (min(args.batch_size, n_a),), device=device)
        d_parts = _split_logits(pol, demo_obs[di], heads)
        d_act = demo_act[di]
        bc_loss = sum(F.cross_entropy(d_parts[h], d_act[:, h]) for h in range(len(heads)))
        a_parts = _split_logits(pol, anchor_obs[ai], heads)
        kl_loss = sum(
            F.kl_div(F.log_softmax(a_parts[h], dim=-1), anchor_probs[h][ai], reduction="batchmean")
            for h in range(len(heads))
        )
        loss = bc_loss + args.kl_coef * kl_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 50, 100, args.steps):
            print(f"  bc step={step:3d} bc={bc_loss.item():.4f} kl={kl_loss.item():.4f}")

    pol.eval()
    post_pass, post_n, post_pb, post_pd = eval_greedy_shortcut(demo_env, pol, heads, args.demo_envs)
    print(f"AFTER  BC: greedy={post_pass}/{post_n} ({100*post_pass/post_n:.1f}%) pBoost={post_pb:.3f} pDrift={post_pd:.3f}")

    out_ck = dict(ck)
    out_ck["policy"] = pol.state_dict()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"SAVED: {args.out}")


if __name__ == "__main__":
    main()

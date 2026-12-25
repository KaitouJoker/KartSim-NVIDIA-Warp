"""Permanent CUDA/Warp regression tests for ResMlpPolicy & PopArt custom kernels."""
from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

import pro_model
import resmlp_model
from pro_model import hl_gauss_probs, update_popart_stats
from resmlp_model import (
    ResMlpPolicy,
    _AddLayerNormBF16OutFn,
    _BiasSiLUFn,
    _HLGaussBandedCEFn,
    _HLGaussBandedCETwinFn,
    _LayerNormBF16OutFn,
    _MultiHeadLogpEntFn,
    _fast_add_layer_norm_bf16out,
    _fast_layer_norm_bf16out,
    _fast_linear_bias_silu,
    _multihead_logp_entropy,
)

_HAS_CUDA_WARP = torch.cuda.is_available() and resmlp_model._wp is not None and pro_model._wp is not None


def _unaligned(t: torch.Tensor, *, grad: bool = False) -> torch.Tensor:
    """Return a contiguous tensor view shifted off a 16-byte boundary."""
    buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    view = buf[1:].view(t.shape)
    view.copy_(t)
    assert (view.data_ptr() & 15) != 0
    return view.detach().requires_grad_(True) if grad else view


def _eager_norm_ref(x: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, count: torch.Tensor):
    xf = x.detach().reshape(-1, x.shape[-1])[:, :mean.numel()].to(torch.float64)
    xf = xf[torch.isfinite(xf).all(dim=-1)]
    if xf.shape[0] == 0:
        return mean.clone(), var.clone(), count.clone()
    cn, oc = float(xf.shape[0]), count.to(torch.float64)
    total = oc + cn
    cm, cv = xf.mean(dim=0), xf.var(dim=0, unbiased=False)
    d = cm - mean.to(torch.float64)
    nm = mean.to(torch.float64) + d * (cn / total)
    m2 = var.to(torch.float64) * oc + cv * cn + d.pow(2) * (oc * cn / total)
    return nm.float(), (m2 / total).clamp(min=1e-4).float(), total.float()


def _eager_hl_gauss(logits, targets, edges, sigma, mu=None, sd=None):
    t = targets.float()
    if mu is not None and sd is not None:
        t = (t - mu) / sd.clamp_min(1e-2)
    tp = hl_gauss_probs(t, edges, sigma)
    return -(tp * logits.float().log_softmax(dim=-1)).sum(dim=-1).mean()


@unittest.skipUnless(_HAS_CUDA_WARP, "CUDA and NVIDIA Warp required")
class TestResMlpWarpKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (resmlp_model._ensure_wp_norm() and pro_model._ensure_wp_pro()):
            raise unittest.SkipTest("Warp initialization failed")

    def setUp(self) -> None:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    def test_layernorm_and_add_layernorm_bf16out(self) -> None:
        eps = 1e-5
        for f_dim in (384, 512):
            for n in (1, 3, 13, 127):
                a_raw = _unaligned(torch.randn(n, f_dim, device="cuda", dtype=torch.bfloat16))
                b_raw = _unaligned(torch.randn(n, f_dim, device="cuda", dtype=torch.bfloat16))
                w_raw = _unaligned(torch.randn(f_dim, device="cuda", dtype=torch.float32))
                bi_raw = _unaligned(torch.randn(f_dim, device="cuda", dtype=torch.float32))
                dy = torch.randn(n, f_dim, device="cuda", dtype=torch.bfloat16)
                ds = torch.randn(n, f_dim, device="cuda", dtype=torch.bfloat16)

                for x_in in (a_raw, a_raw.clone(), a_raw.float()):
                    xw = _unaligned(x_in, grad=True) if (x_in.data_ptr() & 15) else x_in.clone().requires_grad_(True)
                    ww, bw = _unaligned(w_raw, grad=True), _unaligned(bi_raw, grad=True)
                    yw = _LayerNormBF16OutFn.apply(xw, ww, bw, eps)
                    yw.backward(dy)
                    xr, wr, br = (t.detach().clone().requires_grad_(True) for t in (x_in, w_raw, bi_raw))
                    yr = F.layer_norm(xr.float(), (f_dim,), wr.float(), br.float(), eps).to(torch.bfloat16)
                    yr.backward(dy)
                    torch.testing.assert_close(yw, yr, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(xw.grad.float(), xr.grad.float(), atol=5e-2, rtol=5e-2)
                    torch.testing.assert_close(ww.grad, wr.grad, atol=5e-2, rtol=5e-2)
                    torch.testing.assert_close(bw.grad, br.grad, atol=5e-2, rtol=5e-2)

                aw, bw, ww, biw = (_unaligned(t, grad=True) for t in (a_raw, b_raw, w_raw, bi_raw))
                sw, yw = _AddLayerNormBF16OutFn.apply(aw, bw, ww, biw, eps)
                torch.autograd.backward([sw, yw], [ds, dy])
                ar, br, wr, bir = (t.detach().clone().requires_grad_(True) for t in (a_raw, b_raw, w_raw, bi_raw))
                sr = (ar.float() + br.float()).to(torch.bfloat16)
                yr = F.layer_norm(sr.float(), (f_dim,), wr.float(), bir.float(), eps).to(torch.bfloat16)
                torch.autograd.backward([sr, yr], [ds, dy])
                for got, ref, tol in (
                    (sw, sr, 1e-2), (yw, yr, 2e-2), (aw.grad.float(), ar.grad.float(), 5e-2),
                    (bw.grad.float(), br.grad.float(), 5e-2), (ww.grad, wr.grad, 5e-2), (biw.grad, bir.grad, 5e-2),
                ):
                    torch.testing.assert_close(got, ref, atol=tol, rtol=tol)

                # Shared (d_ab, d_ab) autograd safety when a is b
                xs = torch.randn(n, f_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                ss, ys = _AddLayerNormBF16OutFn.apply(xs, xs, w_raw, bi_raw, eps)
                torch.autograd.backward([ss, ys], [ds, dy])
                xsr = xs.detach().clone().requires_grad_(True)
                ssr = (xsr.float() + xsr.float()).to(torch.bfloat16)
                ysr = F.layer_norm(ssr.float(), (f_dim,), w_raw.float(), bi_raw.float(), eps).to(torch.bfloat16)
                torch.autograd.backward([ssr, ysr], [ds, dy])
                torch.testing.assert_close(xs.grad.float(), xsr.grad.float(), atol=5e-2, rtol=5e-2)

        # no_grad fast paths + grad_out=None with non-contiguous 3D grad_sum
        ln = nn.LayerNorm(384).cuda()
        a = torch.randn(5, 3, 384, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(5, 3, 384, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ng = _fast_layer_norm_bf16out(a, ln)
            s_ng, y2_ng = _fast_add_layer_norm_bf16out(a, b, ln, need_sum=True)
            s_none, y3_ng = _fast_add_layer_norm_bf16out(a, b, ln, need_sum=False)
        self.assertIsNone(s_none)
        y_ref = F.layer_norm(a.float(), (384,), ln.weight.float(), ln.bias.float(), ln.eps).to(torch.bfloat16)
        s_ref = (a.float() + b.float()).to(torch.bfloat16)
        y2_ref = F.layer_norm(s_ref.float(), (384,), ln.weight.float(), ln.bias.float(), ln.eps).to(torch.bfloat16)
        torch.testing.assert_close(y_ng, y_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(s_ng, s_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(y2_ng, y2_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y3_ng, y2_ref, atol=2e-2, rtol=2e-2)

        a3, b3 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
        s3, _ = _AddLayerNormBF16OutFn.apply(a3, b3, ln.weight, ln.bias, ln.eps)
        gs_nc = torch.randn(3, 5, 384, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        self.assertFalse(gs_nc.is_contiguous())
        s3.backward(gs_nc)
        torch.testing.assert_close(a3.grad, gs_nc, atol=0, rtol=0)
        torch.testing.assert_close(b3.grad, gs_nc, atol=0, rtol=0)

    def test_bias_silu_bf16_parity_and_unaligned(self) -> None:
        for f_dim in (384, 512):
            x_raw = _unaligned(torch.randn(127, f_dim, device="cuda", dtype=torch.bfloat16))
            b_raw = _unaligned(torch.randn(f_dim, device="cuda", dtype=torch.float32))
            dy_raw = _unaligned(torch.randn(127, f_dim, device="cuda", dtype=torch.bfloat16))
            xw, bw = _unaligned(x_raw, grad=True), _unaligned(b_raw, grad=True)
            yw = _BiasSiLUFn.apply(xw, bw)
            yw.backward(dy_raw)
            xr, br = x_raw.clone().requires_grad_(True), b_raw.clone().requires_grad_(True)
            yr = F.silu(xr.float() + br.float()).to(torch.bfloat16)
            yr.backward(dy_raw)
            torch.testing.assert_close(yw, yr, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(xw.grad.float(), xr.grad.float(), atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(bw.grad, br.grad, atol=8e-2, rtol=8e-2)

            fc, fc_r = nn.Linear(f_dim, f_dim).cuda(), nn.Linear(f_dim, f_dim).cuda()
            fc_r.load_state_dict(fc.state_dict())
            inp = torch.randn(31, f_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            inp_r = inp.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_w = _fast_linear_bias_silu(inp, fc, nn.SiLU())
                out_r = F.silu(F.linear(inp_r, fc_r.weight, fc_r.bias))
            out_w.backward(dy_raw[:31])
            out_r.backward(dy_raw[:31])
            torch.testing.assert_close(out_w.float(), out_r.float(), atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(fc.bias.grad, fc_r.bias.grad, atol=1e-1, rtol=1e-1)

    def test_hl_gauss_ce_fixed_popart_nan_and_fallback(self) -> None:
        for mode in ("hl_gauss", "hl_gauss_popart"):
            for bins in (201, 208):
                for sigma_ratio in (0.75, 0.95, 1.2):
                    pol = ResMlpPolicy(82, twin_critic=True, critic_loss=mode, critic_bins=bins, critic_sigma_ratio=sigma_ratio).cuda()
                    if mode == "hl_gauss_popart":
                        pol.critic_popart_mean.copy_(torch.tensor([1.5, -2.0], device="cuda"))
                        pol.critic_popart_std.copy_(torch.tensor([3.0, 0.5], device="cuda"))
                    mu = pol.critic_popart_mean if mode == "hl_gauss_popart" else None
                    sd = pol.critic_popart_std if mode == "hl_gauss_popart" else None
                    targets = torch.randn(37, 2, device="cuda", dtype=torch.float32) * 4.0
                    for dtype in (torch.float32, torch.bfloat16):
                        tol = 1e-4 if dtype == torch.float32 else 3e-2
                        zw = torch.randn(37, 2, bins, device="cuda", dtype=dtype, requires_grad=True)
                        zr = zw.detach().clone().requires_grad_(True)
                        lw = pol.critic_loss_from_logits(zw, targets)
                        lr = _eager_hl_gauss(zr, targets, pol.critic_edges, pol.critic_sigma, mu, sd)
                        lw.backward()
                        lr.backward()
                        torch.testing.assert_close(lw.float(), lr.float(), atol=tol, rtol=tol)
                        torch.testing.assert_close(zw.grad.float(), zr.grad.float(), atol=tol, rtol=tol)

        # Single-critic _HLGaussBandedCEFn + NaN target (bf16 & fp32) + tuple twin path
        pol1 = ResMlpPolicy(82, twin_critic=False, critic_loss="hl_gauss_popart", critic_bins=201).cuda()
        pol1.critic_popart_mean.fill_(0.5)
        pol1.critic_popart_std.fill_(2.0)
        t1 = torch.randn(19, device="cuda", dtype=torch.float32)
        t1[5] = float("nan")
        for dtype in (torch.float32, torch.bfloat16):
            z = torch.randn(19, 201, device="cuda", dtype=dtype, requires_grad=True)
            loss = pol1.critic_loss_from_logits(z, t1)
            self.assertTrue(torch.isnan(loss).item())
            loss.backward()
            self.assertTrue(torch.isnan(z.grad[5]).all().item() and torch.isfinite(z.grad[0]).all().item())

        pol2 = ResMlpPolicy(82, twin_critic=True, critic_loss="hl_gauss", critic_bins=208).cuda()
        vs = torch.randn(17, 208, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        vl = torch.randn(17, 208, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        t2 = torch.randn(17, 2, device="cuda", dtype=torch.float32)
        lt = pol2.critic_loss_from_logits((vs, vl), t2)
        lt.backward()
        lr = _eager_hl_gauss(torch.stack([vs.detach(), vl.detach()], dim=1), t2, pol2.critic_edges, pol2.critic_sigma)
        torch.testing.assert_close(lt.float(), lr.float(), atol=3e-2, rtol=3e-2)

    def test_multihead_logp_entropy(self) -> None:
        heads = [4, 3, 2, 2, 2]
        act_base = torch.stack([torch.randint(0, h, (67,), device="cuda") for h in heads], dim=-1)
        for z_dt in (torch.float32, torch.bfloat16):
            tol = 1e-4 if z_dt == torch.float32 else 3e-2
            for a_dt in (torch.int64, torch.int32):
                act = act_base.to(a_dt)
                zw = torch.randn(67, sum(heads), device="cuda", dtype=z_dt, requires_grad=True)
                zr = zw.detach().clone().requires_grad_(True)
                gl, ge = torch.randn(67, device="cuda"), torch.randn(67, device="cuda")
                lpw, ew = _MultiHeadLogpEntFn.apply(zw, act)
                torch.autograd.backward([lpw, ew], [gl, ge])
                lps = [F.log_softmax(p, dim=-1) for p in zr.float().split(heads, dim=-1)]
                lpr = sum(lp.gather(-1, act[:, i : i + 1].long()).squeeze(-1) for i, lp in enumerate(lps))
                er = sum(-(lp.exp() * lp).sum(-1) for lp in lps)
                torch.autograd.backward([lpr, er], [gl, ge])
                torch.testing.assert_close(lpw, lpr, atol=tol, rtol=tol)
                torch.testing.assert_close(ew, er, atol=tol, rtol=tol)
                torch.testing.assert_close(zw.grad.float(), zr.grad.float(), atol=tol, rtol=tol)

                zng, znr = zw.detach().clone().requires_grad_(True), zw.detach().clone().requires_grad_(True)
                _MultiHeadLogpEntFn.apply(zng, act)[0].backward(gl)
                lps_r = [F.log_softmax(p, dim=-1) for p in znr.float().split(heads, dim=-1)]
                sum(lp.gather(-1, act[:, i : i + 1].long()).squeeze(-1) for i, lp in enumerate(lps_r)).backward(gl)
                torch.testing.assert_close(zng.grad.float(), znr.grad.float(), atol=tol, rtol=tol)

    def test_resmlp_update_norm_and_deferred_stats(self) -> None:
        pol = ResMlpPolicy(154, norm_dim=82, dyn_obs_slots=6).cuda()
        clean_view = torch.randn(600, 154, device="cuda")[:, :82]  # strided 154 -> 82 view
        em, ev, ec = _eager_norm_ref(clean_view, pol.obs_mean, pol.obs_var, pol.obs_count)
        pol.update_norm(clean_view)
        torch.testing.assert_close(pol.obs_mean, em, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pol.obs_var, ev, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(pol.obs_count, ec, atol=1e-2, rtol=1e-5)

        dirty = torch.randn(300, 82, device="cuda")
        dirty[10, 3], dirty[200, 7] = float("nan"), float("inf")
        dirty[:, 0] = 1e6 + torch.randn(300, device="cuda")  # cancellation slow path
        em, ev, ec = _eager_norm_ref(dirty, pol.obs_mean, pol.obs_var, pol.obs_count)
        stats = pol.compute_norm_batch_stats(dirty)
        self.assertIsNotNone(stats)
        pol.commit_norm_batch_stats(stats)
        torch.testing.assert_close(pol.obs_mean, em, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(pol.obs_var, ev, atol=1e-2, rtol=1e-3)
        torch.testing.assert_close(pol.obs_count, ec, atol=1e-2, rtol=1e-5)

        before = (pol.obs_mean.clone(), pol.obs_count.clone())
        pol.update_norm(torch.empty(0, 82, device="cuda"))
        self.assertIsNone(pol.compute_norm_batch_stats(torch.empty(0, 82, device="cuda")))
        self.assertTrue(torch.equal(pol.obs_mean, before[0]) and torch.equal(pol.obs_count, before[1]))

    def test_update_popart_stats_scalar_and_twin(self) -> None:
        edges = torch.linspace(-5.0, 5.0, 202, device="cuda")
        for shape in ((), (2,)):
            bufs_w = (torch.zeros(shape, device="cuda"), torch.ones(shape, device="cuda"),
                      torch.ones(shape, device="cuda"), torch.tensor(0.0, device="cuda"))
            bufs_r = tuple(t.clone() for t in bufs_w)
            t = torch.randn((512, *shape), device="cuda") * 3.0
            t[3], t[17] = float("nan"), 100.0
            cr_w = update_popart_stats(*bufs_w, t, beta=0.05, edges=edges)
            with mock.patch.object(pro_model, "_wp", None):
                cr_r = update_popart_stats(*bufs_r, t, beta=0.05, edges=edges)
            for bw, br, tol in zip(bufs_w, bufs_r, (1e-5, 1e-4, 1e-5, 0.0)):
                torch.testing.assert_close(bw, br, atol=tol, rtol=tol)
            torch.testing.assert_close(cr_w, cr_r, atol=1e-6, rtol=1e-6)
            self.assertIsNone(update_popart_stats(*bufs_w, t, beta=0.05, edges=None))

    def test_fallbacks_fp16_wide_heads_and_stat_buffer_guards(self) -> None:
        ln384, ln640 = nn.LayerNorm(384).cuda(), nn.LayerNorm(640).cuda()
        x_big = torch.randn(8, 640, device="cuda", dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y_fp16 = _fast_layer_norm_bf16out(x_big[:, :384], ln384)
            self.assertTrue(torch.equal(y_fp16, ln384(x_big[:, :384])))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            self.assertEqual(_fast_layer_norm_bf16out(x_big, ln640).shape, (8, 640))

        lp, ent = _multihead_logp_entropy(
            torch.randn(10, 12, device="cuda", dtype=torch.bfloat16),
            torch.zeros(10, 5, device="cuda", dtype=torch.int64), [3, 3, 2, 2, 2],
        )
        self.assertEqual(lp.shape, (10,))
        self.assertTrue(torch.isfinite(ent).all().item())

        pol = ResMlpPolicy(82, twin_critic=True, critic_loss="hl_gauss_popart", critic_bins=208).cuda()
        pol.critic_popart_mean = pol.critic_popart_mean.to(torch.float64)
        self.assertTrue(torch.isfinite(pol.critic_loss_from_logits(
            torch.randn(8, 2, 208, device="cuda", dtype=torch.bfloat16), torch.randn(8, 2, device="cuda")
        )).item())

        edges = torch.linspace(-5.0, 5.0, 65, device="cuda")
        mu_nc = torch.zeros(4, device="cuda")[::2]
        self.assertFalse(mu_nc.is_contiguous())
        cr1 = update_popart_stats(mu_nc, torch.ones(2, device="cuda"), torch.ones(2, device="cuda"),
                                  torch.tensor(0.0, device="cuda"), torch.randn(16, 2, device="cuda"), edges=edges)
        cr2 = update_popart_stats(torch.zeros(2, device="cuda"), torch.ones(2, device="cuda"), torch.ones(2, device="cuda"),
                                  torch.tensor(0.0, device="cuda", dtype=torch.float64), torch.randn(16, 2, device="cuda"), edges=edges)
        self.assertEqual((cr1.shape, cr2.shape), ((2,), (2,)))


class TestResMlpCpuFallback(unittest.TestCase):
    def test_cpu_forward_and_norm_path(self) -> None:
        pol = ResMlpPolicy(82, twin_critic=True, critic_loss="hl_gauss_popart", critic_bins=208)
        x = torch.randn(6, 82)
        pol.update_norm(x)
        lp, ent, out = pol.evaluate_with_critic_logits(x, torch.zeros(6, 5, dtype=torch.int64))
        loss = pol.critic_loss_from_logits(out, torch.randn(6, 2))
        (lp.mean() + ent.mean() + loss).backward()
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()

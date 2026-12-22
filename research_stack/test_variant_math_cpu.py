"""CPU math checks for optimizer variants (no GPU, no training loop).

Executes the optimizer sections of variant scripts eagerly (torch.compile
stubbed to identity) and asserts:
  1. cosmos_r0: its update equals the verbatim r32 function called at
     rank_o = rank_u = 0, over several steps and all three block
     orientations; the r32 function at rank 32 differs materially (the
     check is not vacuous).
  2. qrk{2,4,8}: with do_qr=True every step, update and O/U/S/R state are
     bit-identical to r32; with do_qr=False the subspace state carries
     over unchanged; the optimizer class refreshes on steps 1, 1+k, ...
  3. sink{5,3,1}: forced back to 10 iterations the update is bit-identical
     to r32; at the file's own count it is finite.
  4. specns6: on a condition-number-30 input, spectral-start NS6 output is
     near-orthogonal while the Frobenius-start NS6 baseline is not.
  5. Every variant of the 2026-11-22 batch differs from its base script
     only in the lines it is meant to change (seed copies: the two seed
     lines).
  6. nonormuon (cosmos r0 / r32 / r512, sinksoap): with the switch back on
     the update and all state are bit-identical to the base; with it off
     the square case is unchanged, momentum and subspace state are
     unchanged, second_momentum stays zero, the update keeps the Muon-level
     norm, and re-applying the NorMuon step outside the function gives the
     base update back. r0 without NorMuon is Muon's update times a scalar.
  7. rank placement (sq512 / short512 / long512): with all three ranks at
     32 the optimizer is bit-identical to r32; O/U get the intended rank
     on each side for all three matrix orientations.
  8. Every variant of the 2026-11-25 batch differs from its base script
     only in the lines it is meant to change.
  9. cosmos_r0_norescale: with the switch back on, bit-identical to the
     rank-0 control; with it off, the update is muon_update bit-for-bit on
     square matrices and muon_update followed by the NorMuon step on
     rectangular ones. On a rank-deficient input the control's update has
     the full nominal norm and the variant's has Muon's short one, same
     direction.
 10. Curvature-window SinkSOAP (off250 / off500 / off1250 / on1250): the
     step outside the window is cosmos_r0_norescale's update bit-for-bit;
     stepping the optimizer class reproduces, bit-for-bit, a reference
     that calls the base SinkSOAP update inside the window and the
     no-rescale control's update outside it, including Gram warm-up before
     a late window; with the window always open the class is bit-identical
     to the base SinkSOAP class.
 11. Rescale probe: update and state bit-identical to cosmos_r0_norescale
     under both switch settings; the logged factor is nominal norm over
     actual NS12 norm.
 12. Every variant of the 2026-11-28 batch differs from its base script
     only in the lines it is meant to change: the lr variants in the lr of
     the block-matrix optimizer, sinksoap_on500 in the window constant.
 13. Lazy eigenbasis refresh (sinksoap_on500_lazy10 / lazy50): with
     REFRESH_EVERY = 1 the optimizer class is bit-identical to
     sinksoap_on500 for several windows; with REFRESH_EVERY = k it
     reproduces, bit-for-bit, a reference written out from the base
     SinkSOAP primitives that recomputes the eigenbases only on steps
     FROM, FROM + k, ... and keeps updating the Gram EMAs in between; that
     reference at k = 1 is the base SinkSOAP class bit-for-bit; the number
     of eigendecompositions is 2 per matrix per refresh step; a lazy
     refresh changes the trajectory (the checks are not vacuous).

Usage (repo root, in the container, PYTHONPATH=repo):
    python research_stack/test_variant_math_cpu.py
"""
import difflib
import hashlib

import torch

torch.compile = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)

# Rank-0 states make QR inputs with zero columns; the factorization is the
# empty matrix. Route those through a trivial answer in case LAPACK rejects
# empty inputs; non-empty calls are passed through untouched.
_native_qr = torch.linalg.qr


def _qr(A, mode="reduced"):
    if A.size(-1) == 0:
        return A, A.new_zeros(*A.shape[:-2], 0, 0)
    return _native_qr(A, mode=mode)


torch.linalg.qr = _qr

SETUP_MARKER = ("########################################\n"
                "#                Setup                 #\n"
                "########################################\n")
V = "variants/train_gpt_"
SHAPES = [(64, 64), (192, 48), (48, 192)]
FN = "cosmos_normuon_update"


def load(path):
    # Same contract as profile/profile_optimizers.py: exec the head
    # (imports/arch/Muon) plus the def-only optimizer block after the Setup
    # marker, stopping before the dist setup line.
    src = open(path).read()
    parts = src.split(SETUP_MARKER)
    assert len(parts) == 2, path
    ns = {}
    exec(compile(parts[0], path, "exec"), ns)
    exec(compile(parts[1].split("\ndevice = torch.device")[0], path, "exec"), ns)
    return ns


def fresh_state(m, n, r, seed=0):
    gen = torch.Generator().manual_seed(seed)
    O0, _, Vh0 = torch.linalg.svd(torch.randn(m, n, generator=gen), full_matrices=False)
    return dict(
        momentum=torch.zeros(m, n),
        second_momentum=torch.zeros(m, 1) if m >= n else torch.zeros(1, n),
        U=Vh0.mT[:, :r].contiguous(),
        O=O0[:, :r].contiguous(),
        S=torch.zeros(r, r),
        R=torch.zeros(r, r),
        step=torch.zeros(()),
    )


def clone_state(s):
    return {k: v.clone() for k, v in s.items()}


def grads(m, n, steps, seed):
    # Low-rank signal plus noise with a decaying scale, like real gradients.
    gen = torch.Generator().manual_seed(seed)
    out = []
    for t in range(steps):
        a = torch.randn(m, 4, generator=gen)
        b = torch.randn(4, n, generator=gen)
        out.append((a @ b + 0.3 * torch.randn(m, n, generator=gen)) * 0.7 ** t)
    return out


def call(fn, g, s, **kw):
    return fn(g.clone(), s["momentum"], s["second_momentum"],
              s["U"], s["O"], s["S"], s["R"], s["step"], **kw)


def rel(a, b):
    return ((a.float() - b.float()).norm() / a.float().norm()).item()


def test_r0_equals_rank0_limit(r32, r0):
    for m, n in SHAPES:
        s_ref = fresh_state(m, n, 0)
        assert s_ref["U"].shape == (n, 0) and s_ref["O"].shape == (m, 0)
        s_r32 = fresh_state(m, n, 32)
        mom = torch.zeros(m, n)
        sm = s_ref["second_momentum"].clone()
        worst, gap32 = 0.0, 0.0
        for g in grads(m, n, 6, seed=m + n):
            u_ref = call(r32[FN], g, s_ref)
            u_new = r0["cosmos_r0_update"](g.clone(), mom, sm)
            u_r32 = call(r32[FN], g, s_r32)
            assert u_ref.dtype == u_new.dtype == torch.bfloat16
            assert u_ref.shape == u_new.shape == (m, n)
            assert torch.equal(s_ref["momentum"], mom), (m, n)
            if m != n:
                assert torch.allclose(s_ref["second_momentum"], sm, rtol=1e-4, atol=0), (m, n)
            else:
                assert float(sm.abs().sum()) == 0.0
            worst = max(worst, rel(u_ref, u_new))
            gap32 = max(gap32, rel(u_r32, u_new))
        print(f"r0 vs verbatim rank-0 {m}x{n}: max rel diff {worst:.2e} (rank-32 differs by {gap32:.2e})")
        assert worst < 2e-3, (m, n, worst)
        assert gap32 > 1e-2, (m, n, gap32)


def test_qrk(r32, qrk, k):
    assert qrk["QR_EVERY"] == k
    for m, n in SHAPES:
        base = fresh_state(m, n, 32)
        s_a, s_b = clone_state(base), clone_state(base)
        for g in grads(m, n, 5, seed=1 + m):
            u_a = call(r32[FN], g, s_a)
            u_b = call(qrk[FN], g, s_b, do_qr=True)
            assert torch.equal(u_a, u_b), (k, m, n)
            for key in s_a:
                assert torch.equal(s_a[key], s_b[key]), (k, m, n, key)
        before = clone_state(s_b)
        u = call(qrk[FN], grads(m, n, 1, seed=99)[0], s_b, do_qr=False)
        assert torch.isfinite(u.float()).all()
        for key in ("U", "O", "S", "R"):
            assert torch.equal(before[key], s_b[key]), (k, m, n, key)
        assert not torch.equal(before["momentum"], s_b["momentum"])
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(64, 64)),
              torch.nn.Parameter(torch.randn(192, 48))]
    opt = qrk["COSMOS"](params, lr=0.02, weight_decay=0.0)
    prev, refreshed = None, []
    for t in range(1, 2 * k + 3):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
        cur = [opt.state[p]["U"].clone() for p in params]
        if prev is not None:
            changed = [not torch.equal(a, b) for a, b in zip(prev, cur)]
            assert all(changed) or not any(changed), (k, t, changed)
            if changed[0]:
                refreshed.append(t)
        prev = cur
    expect = [t for t in range(2, 2 * k + 3) if (t - 1) % k == 0]
    assert refreshed == expect, (k, refreshed, expect)
    print(f"qrk{k}: do_qr=True bit-identical to r32; refresh steps after step 1: {refreshed}")


def test_sink(r32, sink, k):
    assert sink["SINK_STEPS"] == k
    worst = 0.0
    for m, n in SHAPES:
        base = fresh_state(m, n, 32)
        sink["SINK_STEPS"] = 10
        s_a, s_b = clone_state(base), clone_state(base)
        for g in grads(m, n, 4, seed=2 + m):
            assert torch.equal(call(r32[FN], g, s_a), call(sink[FN], g, s_b)), (k, m, n)
        sink["SINK_STEPS"] = k
        s_a, s_b = clone_state(base), clone_state(base)
        for g in grads(m, n, 4, seed=2 + m):
            u_a, u_b = call(r32[FN], g, s_a), call(sink[FN], g, s_b)
            assert torch.isfinite(u_b.float()).all(), (k, m, n)
            worst = max(worst, rel(u_a, u_b))
    if k == 1:
        assert worst > 0, k
    print(f"sink{k}: bit-identical to r32 at 10 iters; at {k} iters max rel diff vs r32 {worst:.2e}")


def test_specns6(spec, frob):
    gen = torch.Generator().manual_seed(0)
    for m, n in SHAPES:
        k = min(m, n)
        q1, _ = _native_qr(torch.randn(m, k, generator=gen))
        q2, _ = _native_qr(torch.randn(n, k, generator=gen))
        G = (q1 * torch.logspace(0, -1.5, k)) @ q2.mT * 37.0
        sv_spec = torch.linalg.svdvals(spec["zeropower_via_newtonschulz5"](G.clone()).float())
        sv_frob = torch.linalg.svdvals(frob["zeropower_via_newtonschulz5"](G.clone()).float())
        print(f"specns6 {m}x{n}: spectral-start NS6 sv in [{sv_spec.min():.3f}, {sv_spec.max():.3f}]; "
              f"Frobenius-start NS6 sv in [{sv_frob.min():.3f}, {sv_frob.max():.3f}]")
        assert torch.isfinite(sv_spec).all()
        assert sv_spec.min() > 0.9 and sv_spec.max() < 1.15, (m, n)
        assert sv_frob.min() < 0.85, (m, n)


def code_changes(base_path, var_path):
    """(removed, added) non-comment lines between two scripts, stripped."""
    a = open(base_path).read().splitlines()
    b = open(var_path).read().splitlines()
    rem, add = [], []
    for line in difflib.unified_diff(a, b, n=0, lineterm=""):
        if line.startswith(("---", "+++", "@@")):
            continue
        body = line[1:].strip()
        if body.startswith("#"):
            continue
        (rem if line[0] == "-" else add).append(body)
    return rem, add


def seed_lines(s):
    return [f"torch.manual_seed({s})", f"torch.cuda.manual_seed_all({s})"]


GATE_OLD, GATE_NEW = ["if m != n:"], ["APPLY_NORMUON = False", "if APPLY_NORMUON and m != n:"]
SINK_OLD = ["lr=0.04, weight_decay=0.025)"]
SINK_NEW = ["lr=0.04, weight_decay=0.025, apply_normuon=False)"]
PLACE_OLD = ['rank_o = min(group["rank_o"], m)', 'rank_u = min(group["rank_u"], n)']
PLACE_NEW = ["if m == n:", "rank_o = rank_u = RANK_SQ", "elif m > n:",
             "rank_o, rank_u = RANK_LONG, RANK_SHORT", "else:",
             "rank_o, rank_u = RANK_SHORT, RANK_LONG",
             "rank_o = min(rank_o, m)", "rank_u = min(rank_u, n)"]
PLACEMENTS = {"sq512": (512, 32, 32), "short512": (32, 512, 32), "long512": (32, 32, 512)}


def test_sources():
    """Each new script = its base plus exactly the intended lines."""
    families = [  # (base seed0, family, seeds, removed, added) for the family's seed0
        ("cosmos_r512", "cosmos_r512", (1, 2), None, None),
        ("sinksoap", "sinksoap", (1, 2), None, None),
        ("cosmos_r0", "cosmos_r0_nonormuon", (0, 1, 2), GATE_OLD, GATE_NEW),
        ("cosmos_r32", "cosmos_r32_nonormuon", (0, 1, 2), GATE_OLD, GATE_NEW),
        ("cosmos_r512", "cosmos_r512_nonormuon", (0, 1, 2), GATE_OLD, GATE_NEW),
        ("sinksoap", "sinksoap_nonormuon", (0, 1, 2), SINK_OLD, SINK_NEW),
    ]
    for name, (sq, short, long_) in PLACEMENTS.items():
        const = [f"RANK_SQ, RANK_SHORT, RANK_LONG = {sq}, {short}, {long_}"]
        families.append(("cosmos_r32", f"cosmos_r32_{name}", (0, 1), PLACE_OLD, const + PLACE_NEW))
    n = 0
    for base, fam, seeds, rem, add in families:
        for s in seeds:
            if s == 0:
                got = code_changes(f"{V}{base}_seed0.py", f"{V}{fam}_seed0.py")
                assert got == (rem, add), (fam, got)
            else:
                got = code_changes(f"{V}{fam}_seed0.py", f"{V}{fam}_seed{s}.py")
                assert got == (seed_lines(0), seed_lines(s)), (fam, s, got)
            n += 1
    print(f"sources: {n} new scripts differ from their base only in the intended lines")


def normuon_post(u, sm, beta2=0.95, eps=1e-10):
    # The step APPLY_NORMUON gates, restated outside the variant code.
    u = u.float()
    m, n = u.shape
    norm = u.norm()
    v = (u * u).mean(dim=-1, keepdim=True) if m >= n else (u * u).mean(dim=-2, keepdim=True)
    sm.lerp_(v, 1 - beta2)
    u = u / sm.sqrt().clamp_min(eps)
    return u * (norm / u.norm().clamp_min(eps))


def call_any(ns, g, s):
    if FN in ns:
        return call(ns[FN], g, s)
    return ns["cosmos_r0_update"](g.clone(), s["momentum"], s["second_momentum"])


def test_nonormuon(base, var, r, tag):
    assert var["APPLY_NORMUON"] is False
    for m, n in SHAPES:
        s0 = fresh_state(m, n, r)
        var["APPLY_NORMUON"] = True
        s_a, s_b = clone_state(s0), clone_state(s0)
        for g in grads(m, n, 4, seed=3 + m):
            assert torch.equal(call_any(base, g, s_a), call_any(var, g, s_b)), (tag, m, n)
            for key in s_a:
                assert torch.equal(s_a[key], s_b[key]), (tag, m, n, key)
        var["APPLY_NORMUON"] = False
        s_a, s_b = clone_state(s0), clone_state(s0)
        sm_ext = s0["second_momentum"].clone()
        target = (max(1.0, m / n) * min(m, n)) ** 0.5
        gap, post = 0.0, 0.0
        for g in grads(m, n, 6, seed=3 + m):
            u_a, u_b = call_any(base, g, s_a), call_any(var, g, s_b)
            assert u_b.dtype == torch.bfloat16 and torch.isfinite(u_b.float()).all(), (tag, m, n)
            for key in ("momentum", "U", "O", "S", "R"):
                assert torch.equal(s_a[key], s_b[key]), (tag, m, n, key)
            assert float(s_b["second_momentum"].abs().sum()) == 0.0, (tag, m, n)
            assert abs(u_b.float().norm().item() / target - 1) < 1e-2, (tag, m, n)
            if m == n:
                assert torch.equal(u_a, u_b), (tag, m, n)
            else:
                gap = max(gap, rel(u_a, u_b))
                post = max(post, rel(u_a, normuon_post(u_b, sm_ext)))
        if m != n:
            print(f"{tag} nonormuon {m}x{n}: differs from base by {gap:.2e}; "
                  f"base recovered by external NorMuon step to {post:.2e}")
            assert gap > 1e-2, (tag, m, n, gap)
            assert post < 1e-2, (tag, m, n, post)
    print(f"{tag} nonormuon: switch on bit-identical to base; off leaves square case, momentum and subspace state unchanged")


def test_r0_nonormuon_vs_muon(var):
    for m, n in SHAPES:
        mom_a, mom_b = torch.zeros(m, n), torch.zeros(m, n)
        sm = torch.zeros(m, 1) if m >= n else torch.zeros(1, n)
        lo, hi, cmin = float("inf"), 0.0, 1.0
        for g in grads(m, n, 6, seed=5 + m):
            u_muon = var["muon_update"](g.clone(), mom_a).float()
            u_r0 = var["cosmos_r0_update"](g.clone(), mom_b, sm).float()
            assert torch.equal(mom_a, mom_b), (m, n)
            cmin = min(cmin, ((u_muon * u_r0).sum() / (u_muon.norm() * u_r0.norm())).item())
            c = (u_r0.norm() / u_muon.norm()).item()
            lo, hi = min(lo, c), max(hi, c)
        print(f"r0 nonormuon vs muon_update {m}x{n}: cosine >= {cmin:.6f}, step scale {lo:.3f}-{hi:.3f}x Muon")
        assert cmin > 0.9999, (m, n, cmin)


def test_sinksoap_nonormuon(base, var):
    fn_a, fn_b = base["gram_sinkhorn_normuon_update"], var["gram_sinkhorn_normuon_update"]
    for m, n in SHAPES:
        def state():
            return dict(momentum=torch.zeros(m, n), left_gram=torch.zeros(m, m),
                        right_gram=torch.zeros(n, n),
                        second_momentum=torch.zeros(m, 1) if m >= n else torch.zeros(1, n))
        s_on, s_chk, s_off = state(), state(), state()
        sm_ext = s_off["second_momentum"].clone()
        target = (max(1.0, m / n) * min(m, n)) ** 0.5
        gap, post = 0.0, 0.0
        for g in grads(m, n, 5, seed=7 + m):
            u_on = fn_a(g.clone(), **s_on)
            assert torch.equal(u_on, fn_b(g.clone(), **s_chk, apply_normuon=True)), (m, n)
            u_off = fn_b(g.clone(), **s_off, apply_normuon=False)
            assert torch.isfinite(u_off).all(), (m, n)
            for key in ("momentum", "left_gram", "right_gram"):
                assert torch.equal(s_on[key], s_off[key]), (m, n, key)
            assert float(s_off["second_momentum"].abs().sum()) == 0.0, (m, n)
            assert abs(u_off.norm().item() / target - 1) < 1e-3, (m, n)
            if m == n:
                assert torch.equal(u_on, u_off), (m, n)
            else:
                gap = max(gap, rel(u_on, u_off))
                post = max(post, rel(u_on, normuon_post(u_off, sm_ext)))
        if m != n:
            print(f"sinksoap nonormuon {m}x{n}: differs from base by {gap:.2e}; "
                  f"base recovered by external NorMuon step to {post:.2e}")
            assert gap > 1e-2 and post < 1e-4, (m, n, gap, post)
    print("sinksoap nonormuon: same function as base; apply_normuon=False leaves square case and Gram state unchanged")


def test_placement(r32, var, name):
    assert (var["RANK_SQ"], var["RANK_SHORT"], var["RANK_LONG"]) == PLACEMENTS[name], name

    def run(ns, steps):
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(m, n)) for m, n in SHAPES]
        opt = ns["COSMOS"](params, lr=0.02, weight_decay=0.01)
        gen = torch.Generator().manual_seed(7)
        for _ in range(steps):
            for p in params:
                p.grad = torch.randn(p.shape, generator=gen)
            opt.step()
        return params, opt

    var["RANK_SQ"], var["RANK_SHORT"], var["RANK_LONG"] = 32, 32, 32
    for a, b in zip(run(r32, 4)[0], run(var, 4)[0]):
        assert torch.equal(a, b), (name, tuple(a.shape))
    var["RANK_SQ"], var["RANK_SHORT"], var["RANK_LONG"] = 8, 12, 20
    params, opt = run(var, 5)
    want = {(64, 64): (8, 8), (192, 48): (20, 12), (48, 192): (12, 20)}  # (rank_o, rank_u)
    for p in params:
        m, n = p.shape
        st, (ro, ru) = opt.state[p], want[(m, n)]
        assert st["O"].shape == (m, ro) and st["U"].shape == (n, ru), (name, m, n)
        assert st["R"].shape == (ro, ro) and st["S"].shape == (ru, ru), (name, m, n)
        for q in (st["O"], st["U"]):
            assert (q.mT @ q - torch.eye(q.size(1))).abs().max() < 1e-4, (name, m, n)
        assert torch.isfinite(p).all(), (name, m, n)
    var["RANK_SQ"], var["RANK_SHORT"], var["RANK_LONG"] = PLACEMENTS[name]
    print(f"{name}: all-32 bit-identical to r32; sides get (square, short, long) ranks as set; unequal ranks run finite")


RESC_OLD = ["update = update * (", "muon_norm / update.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)", ")"]
RESC_NEW = (["RESCALE_TO_MUON_NORM = False", "if RESCALE_TO_MUON_NORM:"] + RESC_OLD
            + ["else:", "update = update * max(1.0, m / n) ** 0.5"])
WINDOWS = {"off250": "0, 250", "off500": "0, 500", "off1250": "0, 1250", "on1250": "1250, 10**9"}
# Frozen digests of the removed / added non-comment lines (window constant excluded).
WINDOW_REM_SHA, WINDOW_ADD_SHA = "8cdf7444041e14ab", "25c98c9751cd094a"
PROBE_REM = ["return update", "update = cosmos_r0_update(", "if step == train_steps or step % val_step_freq == 0:"]
PROBE_ADD_SHA, DUMP_ADD_SHA = "c086d683e87434d5", "ab97162d15a18c64"
STEPS_OLD, STEPS_NEW = ["train_steps = 3250"], ["train_steps = 6500"]


def sha(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def test_sources_1125():
    """2026-11-25 batch: each new script = its base plus exactly the intended lines."""
    n = 0
    for s in (0, 1, 2):
        got = code_changes(f"{V}cosmos_r0_seed{s}.py", f"{V}cosmos_r0_norescale_seed{s}.py")
        assert got == (RESC_OLD, RESC_NEW), (s, got)
        n += 1
    for tag, win in WINDOWS.items():
        for s in (0, 1):
            rem, add = code_changes(f"{V}sinksoap_seed{s}.py", f"{V}sinksoap_{tag}_seed{s}.py")
            const = f"CURVATURE_FROM, CURVATURE_UNTIL = {win}"
            assert add.count(const) == 1, (tag, s)
            rest = [x for x in add if x != const]
            assert sha(rem) == WINDOW_REM_SHA and sha(rest) == WINDOW_ADD_SHA, (tag, s, sha(rem), sha(rest))
            # the original SinkSOAP call survives verbatim inside the window branch
            assert rem[0] == "update = gram_sinkhorn_normuon_update(" and all(x in add for x in rem), (tag, s)
            n += 1
    for base, fam in (("baseline", "baseline_6500"), ("cosmos_r0_norescale", "cosmos_r0_norescale_6500"),
                      ("sinksoap", "sinksoap_6500")):
        for s in (0, 1):
            got = code_changes(f"{V}{base}_seed{s}.py", f"{V}{fam}_seed{s}.py")
            assert got == (STEPS_OLD, STEPS_NEW), (fam, s, got)
            n += 1
    rem, add = code_changes(f"{V}cosmos_r0_norescale_seed0.py", f"{V}cosmos_r0_rescaleprobe_seed0.py")
    assert rem == PROBE_REM and sha(add) == PROBE_ADD_SHA, (rem, sha(add))
    rem, add = code_changes(f"{V}sinksoap_seed0.py", f"{V}sinksoap_earlydump_seed0.py")
    assert rem == [] and sha(add) == DUMP_ADD_SHA, (rem, sha(add))
    print(f"sources (2026-11-25 batch): {n + 2} new scripts differ from their base only in the intended lines")


def r0_state(m, n):
    return torch.zeros(m, n), (torch.zeros(m, 1) if m >= n else torch.zeros(1, n))


def block_input(m, n, k, seed):
    # Exact zeros outside a k x k block: rank k survives the bf16 cast inside NS.
    g = torch.zeros(m, n)
    g[:k, :k] = torch.randn(k, k, generator=torch.Generator().manual_seed(seed))
    return g


def test_norescale(base, var):
    """Control without the fixed-norm rescale = Muon, plus the NorMuon step on rectangular matrices."""
    assert var["RESCALE_TO_MUON_NORM"] is False
    fa, fb = base["cosmos_r0_update"], var["cosmos_r0_update"]
    k = 12
    for m, n in SHAPES:
        var["RESCALE_TO_MUON_NORM"] = True
        (ma, sa), (mb, sb) = r0_state(m, n), r0_state(m, n)
        for g in grads(m, n, 4, seed=7 + m):
            assert torch.equal(fa(g.clone(), ma, sa), fb(g.clone(), mb, sb)), (m, n)
            assert torch.equal(ma, mb) and torch.equal(sa, sb), (m, n)
        var["RESCALE_TO_MUON_NORM"] = False
        (ma, _), (mb, sb) = r0_state(m, n), r0_state(m, n)
        sm_ext, worst = sb.clone(), 0.0
        for g in grads(m, n, 6, seed=7 + m):
            u_muon = var["muon_update"](g.clone(), ma)
            u = fb(g.clone(), mb, sb)
            assert torch.equal(ma, mb), (m, n)
            assert u.dtype == torch.bfloat16 and torch.isfinite(u.float()).all(), (m, n)
            if m == n:
                assert torch.equal(u, u_muon), (m, n)
                assert float(sb.abs().sum()) == 0.0, (m, n)
            else:
                worst = max(worst, rel(normuon_post(u_muon, sm_ext), u))
                assert torch.allclose(sm_ext, sb, rtol=1e-5, atol=0.0), (m, n)
        assert worst < 1e-2, (m, n, worst)
        g = block_input(m, n, k, seed=11 + m)
        target = (max(1.0, m / n) * min(m, n)) ** 0.5
        var["RESCALE_TO_MUON_NORM"] = True
        u_on = fb(g.clone(), *r0_state(m, n)).float()
        var["RESCALE_TO_MUON_NORM"] = False
        u_off = fb(g.clone(), *r0_state(m, n)).float()
        ratio = (u_off.norm() / u_on.norm()).item()
        cosine = ((u_on * u_off).sum() / (u_on.norm() * u_off.norm())).item()
        print(f"norescale {m}x{n}: rank-{k} input, update norm {ratio:.3f}x the control's "
              f"(sqrt(k/min) = {(k / min(m, n)) ** 0.5:.3f}), cosine {cosine:.6f}"
              + ("" if m == n else f"; full-rank inputs match muon_update + NorMuon step to {worst:.2e}"))
        assert abs(u_on.norm().item() / target - 1) < 2e-2, (m, n)
        assert abs(ratio / (k / min(m, n)) ** 0.5 - 1) < 0.08, (m, n, ratio)
        assert cosine > 0.999, (m, n, cosine)
    print("norescale: switch on bit-identical to the control; off = muon_update (bit-identical, square) "
          "or muon_update + NorMuon step (rectangular)")


def test_window(base, var, ctl, tag):
    """Curvature-window SinkSOAP: SinkSOAP inside the window, the no-rescale control outside."""
    assert ctl["RESCALE_TO_MUON_NORM"] is False
    fa, fb = ctl["cosmos_r0_update"], var["muon_normuon_update"]
    for m, n in SHAPES:
        (ma, sa), (mb, sb) = r0_state(m, n), r0_state(m, n)
        for g in grads(m, n, 5, seed=9 + m):
            assert torch.equal(fa(g.clone(), ma, sa), fb(g.clone(), mb, sb)), (tag, m, n)
            assert torch.equal(ma, mb) and torch.equal(sa, sb), (tag, m, n)
    shapes = [(96, 24), (48, 48), (24, 96)]
    lr, wd, T = 0.04, 0.025, 7
    gen = torch.Generator().manual_seed(21)
    init = [0.1 * torch.randn(m, n, generator=gen) for m, n in shapes]
    G = [[grads(m, n, 1, seed=100 * t + m)[0] for m, n in shapes] for t in range(T)]

    def reference(FROM, UNTIL, WARM):
        ps = [w.clone() for w in init]
        st = [dict(momentum=torch.zeros(m, n), left_gram=torch.zeros(m, m), right_gram=torch.zeros(n, n),
                   second_momentum=torch.zeros(m, 1) if m >= n else torch.zeros(1, n)) for m, n in shapes]
        for t in range(T):
            for i in range(len(shapes)):
                g, s = G[t][i], st[i]
                if FROM <= t < UNTIL:
                    u = base["gram_sinkhorn_normuon_update"](grad=g.clone(), **s)
                else:
                    if FROM - WARM <= t < FROM:
                        s["left_gram"].lerp_(g @ g.T, 1.0 - 0.95)
                        s["right_gram"].lerp_(g.T @ g, 1.0 - 0.95)
                    u = fa(g.clone(), s["momentum"], s["second_momentum"])
                ps[i].mul_(1.0 - lr * wd)
                ps[i].add_(u, alpha=-lr)
        return ps, st

    def through_class(ns):
        params = [torch.nn.Parameter(w.clone()) for w in init]
        opt = ns["SinkSOAP"](list(params), lr=lr, weight_decay=wd)
        for t in range(T):
            for p, g in zip(params, G[t]):
                p.grad = g.clone()
            opt.step()
        return [p.detach() for p in params], [opt.state[p] for p in params]

    keep = (var["CURVATURE_FROM"], var["CURVATURE_UNTIL"], var["GRAM_WARMUP"])
    assert f"{keep[0]}, {keep[1]}" == WINDOWS[tag].replace("10**9", str(10**9)) and keep[2] == 200, (tag, keep)
    cases = {"always on": (0, 10**9, 200), "off at 3": (0, 3, 200),
             "on at 4, warm-up 2": (4, 10**9, 2), "window 2-5, warm-up 1": (2, 5, 1)}
    for name, (FROM, UNTIL, WARM) in cases.items():
        var["CURVATURE_FROM"], var["CURVATURE_UNTIL"], var["GRAM_WARMUP"] = FROM, UNTIL, WARM
        ps, st = through_class(var)
        ref_ps, ref_st = reference(FROM, UNTIL, WARM)
        for i in range(len(shapes)):
            assert torch.equal(ps[i], ref_ps[i]), (tag, name, shapes[i])
            for key in ("momentum", "left_gram", "right_gram", "second_momentum"):
                assert torch.equal(st[i][key], ref_st[i][key]), (tag, name, shapes[i], key)
    var["CURVATURE_FROM"], var["CURVATURE_UNTIL"], var["GRAM_WARMUP"] = 0, 10**9, 200
    ps_on, base_ps = through_class(var)[0], through_class(base)[0]
    assert all(torch.equal(a, b) for a, b in zip(ps_on, base_ps)), tag
    var["CURVATURE_FROM"], var["CURVATURE_UNTIL"] = 0, 3
    moved = max(rel(a, b) for a, b in zip(base_ps, through_class(var)[0]))
    assert moved > 1e-3, (tag, moved)       # the hand-off changes the trajectory: the checks are not vacuous
    var["CURVATURE_FROM"], var["CURVATURE_UNTIL"], var["GRAM_WARMUP"] = keep
    print(f"window {tag}: outside-window step = cosmos_r0_norescale bit-for-bit; class = reference bit-for-bit "
          f"for {len(cases)} windows; always-on = base SinkSOAP class; hand-off at step 3 moves weights by {moved:.2e}")


def test_probe(ctl, probe):
    k = 12
    for flag in (True, False):
        ctl["RESCALE_TO_MUON_NORM"] = probe["RESCALE_TO_MUON_NORM"] = flag
        for m, n in SHAPES:
            (ma, sa), (mb, sb) = r0_state(m, n), r0_state(m, n)
            for g in grads(m, n, 3, seed=13 + m):
                u = ctl["cosmos_r0_update"](g.clone(), ma, sa)
                u2, f = probe["cosmos_r0_update"](g.clone(), mb, sb)
                assert torch.equal(u, u2) and torch.equal(ma, mb) and torch.equal(sa, sb), (flag, m, n)
                assert f.numel() == 1 and 0.95 < float(f) < 1.1, (flag, m, n, float(f))
            _, f = probe["cosmos_r0_update"](block_input(m, n, k, seed=11 + m), *r0_state(m, n))
            assert abs(float(f) / (min(m, n) / k) ** 0.5 - 1) < 0.08, (flag, m, n, float(f))
    ctl["RESCALE_TO_MUON_NORM"] = probe["RESCALE_TO_MUON_NORM"] = False
    print("rescale probe: update and state bit-identical to cosmos_r0_norescale under both settings; "
          "factor = nominal / actual NS12 norm")


# ---------------------------------------------------------------------------
# 2026-11-28 batch: lr check, SinkSOAP from step 500, lazy eigenbasis refresh.
# ---------------------------------------------------------------------------
LR_OLD = ["lr=0.04, weight_decay=0.025)"]
LAZY_REM = ["U = gram_eigenbasis(left_gram, eps=eps)", "V = gram_eigenbasis(right_gram, eps=eps)"]
LAZY_ADD_SHA = "f09f243aa7bd07f0"       # added non-comment lines, REFRESH_EVERY constant excluded
LAZY = (10, 50)


def test_sources_1128():
    """2026-11-28 batch: each new script = its base plus exactly the intended lines."""
    n = 0
    for base in ("cosmos_r0_norescale", "sinksoap"):
        for tag, lr in (("lr028", "0.028"), ("lr056", "0.056")):
            for s in (0, 1):
                got = code_changes(f"{V}{base}_seed{s}.py", f"{V}{base}_{tag}_seed{s}.py")
                assert got == (LR_OLD, [f"lr={lr}, weight_decay=0.025)"]), (base, tag, s, got)
                n += 1
    for s in (0, 1):
        got = code_changes(f"{V}sinksoap_on1250_seed{s}.py", f"{V}sinksoap_on500_seed{s}.py")
        assert got == (["CURVATURE_FROM, CURVATURE_UNTIL = 1250, 10**9"],
                       ["CURVATURE_FROM, CURVATURE_UNTIL = 500, 10**9"]), (s, got)
        n += 1
        for k in LAZY:
            rem, add = code_changes(f"{V}sinksoap_on500_seed{s}.py", f"{V}sinksoap_on500_lazy{k}_seed{s}.py")
            const = f"REFRESH_EVERY = {k}"
            assert add.count(const) == 1, (k, s)
            rest = [x for x in add if x != const]
            assert rem == LAZY_REM and sha(rest) == LAZY_ADD_SHA, (k, s, rem, sha(rest))
            # the two eigendecompositions survive verbatim inside the refresh branch
            assert all(x in add for x in rem), (k, s)
            n += 1
    print(f"sources (2026-11-28 batch): {n} new scripts differ from their base only in the intended lines")


def test_sources_1130():
    """2026-11-30: lr 0.08 for the control and SinkSOAP, the grid step rule R8 calls for (runs 130-133)."""
    n = 0
    for base in ("cosmos_r0_norescale", "sinksoap"):
        for s in (0, 1):
            got = code_changes(f"{V}{base}_seed{s}.py", f"{V}{base}_lr080_seed{s}.py")
            assert got == (LR_OLD, ["lr=0.08, weight_decay=0.025)"]), (base, s, got)
            n += 1
    print(f"sources (2026-11-30 batch): {n} new scripts differ from their base only in the block-matrix lr")


# ---------------------------------------------------------------------------
# 2026-12-10 batch (runs 135-160): Muon at two more lrs and two more weight
# decays; the control and SinkSOAP at two more weight decays; SinkSOAP
# switched off at step 1250 at two more weight decays and three more lrs.
# Constants only.
# ---------------------------------------------------------------------------
MUON_OLD = ["lr=0.025, weight_decay=0.05)"]
WD_NEW = {"wd0125": "lr=0.04, weight_decay=0.0125)", "wd050": "lr=0.04, weight_decay=0.05)"}
NEW_1210 = {
    "baseline": {"lr0175": "lr=0.0175, weight_decay=0.05)", "lr035": "lr=0.035, weight_decay=0.05)",
                 "wd025": "lr=0.025, weight_decay=0.025)", "wd100": "lr=0.025, weight_decay=0.1)"},
    "cosmos_r0_norescale": WD_NEW,
    "sinksoap": WD_NEW,
    "sinksoap_off1250": dict(WD_NEW, lr028="lr=0.028, weight_decay=0.025)", lr056="lr=0.056, weight_decay=0.025)",
                             lr080="lr=0.08, weight_decay=0.025)"),
}


def test_sources_1210():
    """2026-12-10 batch: each new script = its base with the one optimizer-constant line changed."""
    n = 0
    for base, tags in NEW_1210.items():
        old = MUON_OLD if base == "baseline" else LR_OLD
        for tag, new in tags.items():
            for s in (0, 1):
                got = code_changes(f"{V}{base}_seed{s}.py", f"{V}{base}_{tag}_seed{s}.py")
                assert got == (old, [new]), (base, tag, s, got)
                n += 1
    assert n == 26, n
    # the switch-off scripts at another lr carry the same optimizer line as the reference runs at that lr
    for tag in ("lr028", "lr056", "lr080"):
        for s in (0, 1):
            ref = code_changes(f"{V}sinksoap_seed{s}.py", f"{V}sinksoap_{tag}_seed{s}.py")
            got = code_changes(f"{V}sinksoap_off1250_seed{s}.py", f"{V}sinksoap_off1250_{tag}_seed{s}.py")
            assert ref == got, (tag, s, ref, got)
    print(f"sources (2026-12-10 batch): {n} new scripts differ from their base only in the block-matrix lr or weight decay")


# ---------------------------------------------------------------------------
# Rank-512 tuning (runs 161-170): the track-3 COSMOS variant at rank 512 over
# the same lr / weight-decay cross as the control and SinkSOAP. Constants only.
# ---------------------------------------------------------------------------
NEW_R512 = dict(WD_NEW, lr028="lr=0.028, weight_decay=0.025)", lr056="lr=0.056, weight_decay=0.025)",
                lr080="lr=0.08, weight_decay=0.025)")


def test_sources_r512():
    """Rank-512 tuning: each new script = cosmos_r512 with the one optimizer-constant line changed."""
    n = 0
    for tag, new in NEW_R512.items():
        for s in (0, 1):
            got = code_changes(f"{V}cosmos_r512_seed{s}.py", f"{V}cosmos_r512_{tag}_seed{s}.py")
            assert got == (LR_OLD, [new]), (tag, s, got)
            # the same optimizer line as SinkSOAP's script at that lr / weight decay
            ref = code_changes(f"{V}sinksoap_seed{s}.py", f"{V}sinksoap_{tag}_seed{s}.py")
            assert ref == got, (tag, s, ref, got)
            n += 1
    assert n == 10, n
    print(f"sources (rank-512 tuning): {n} new scripts differ from cosmos_r512 only in the block-matrix lr or weight decay")


# ---------------------------------------------------------------------------
# Larger model (24 layers x 1024 wide): each script is a tuned 12 x 768 script
# with the model line changed and nothing else. The optimizer code, its
# constants, the schedule, the batch and the seeds are those of the base.
# ---------------------------------------------------------------------------
MODEL_OLD = ["model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()"]
MODEL_M24 = ["model = GPT(vocab_size=50304, num_layers=24, model_dim=1024).cuda()"]
M24_BASES = ["baseline", "baseline_lr0175", "baseline_lr035",
             "cosmos_r0_norescale", "cosmos_r0_norescale_lr056", "cosmos_r0_norescale_lr080",
             "cosmos_r512_lr028", "cosmos_r512", "cosmos_r512_lr056",
             "sinksoap", "sinksoap_lr056", "sinksoap_lr080",
             "sinksoap_on500_lazy10", "sinksoap_on500_lazy10_lr056"]


def test_sources_m24x1024():
    """24 x 1024 scripts: each = its 12 x 768 base with the one model line changed."""
    n = 0
    for base in M24_BASES:
        for s in (0, 1):
            got = code_changes(f"{V}{base}_seed{s}.py", f"{V}{base}_m24x1024_seed{s}.py")
            assert got == (MODEL_OLD, MODEL_M24), (base, s, got)
            n += 1
    assert n == 2 * len(M24_BASES), n
    print(f"sources (24 x 1024): {n} new scripts differ from their 12 x 768 base only in the model line")


# ---------------------------------------------------------------------------
# Fresh seeds at the chosen cells (rule R17): each script is the seed-0 script
# of its cell with the two seed lines changed.
# ---------------------------------------------------------------------------
FRESH_SEEDS = [("cosmos_r0_norescale_lr056", (2, 3, 4)), ("sinksoap_lr056", (2, 3, 4)), ("cosmos_r512", (3, 4))]


def test_sources_fresh_seeds():
    """Fresh-seed scripts: each = the seed-0 script of its cell with the two seed lines changed."""
    n = 0
    for base, seeds in FRESH_SEEDS:
        for s in seeds:
            got = code_changes(f"{V}{base}_seed0.py", f"{V}{base}_seed{s}.py")
            assert got == (seed_lines(0), seed_lines(s)), (base, s, got)
            n += 1
    # rank 512's seed 2 at its own setting is run 72 (2026-11-23); the rule reads it as a fresh seed
    got = code_changes(f"{V}cosmos_r512_seed0.py", f"{V}cosmos_r512_seed2.py")
    assert got == (seed_lines(0), seed_lines(2)), got
    print(f"sources (fresh seeds): {n} new scripts differ from the seed-0 script of their cell only in the two seed lines")


# ---------------------------------------------------------------------------
# The lazy arm at lr 0.056 (rule R18): the lazy script with the block-matrix lr
# changed, the same change that takes sinksoap to sinksoap_lr056.
# ---------------------------------------------------------------------------
def test_sources_lazy_lr056():
    """Lazy arm at lr 0.056: each script = sinksoap_on500_lazy10 with the one optimizer-constant line changed."""
    n = 0
    for s in (0, 1):
        got = code_changes(f"{V}sinksoap_on500_lazy10_seed{s}.py", f"{V}sinksoap_on500_lazy10_lr056_seed{s}.py")
        assert got == (LR_OLD, ["lr=0.056, weight_decay=0.025)"]), (s, got)
        ref = code_changes(f"{V}sinksoap_seed{s}.py", f"{V}sinksoap_lr056_seed{s}.py")
        assert ref == got, (s, ref, got)
        n += 1
    print(f"sources (lazy arm, lr 0.056): {n} new scripts differ from sinksoap_on500_lazy10 only in the block-matrix lr")


def test_lazy(sink, on500, lazy, k_file, ctl):
    """Lazy refresh: eigenbases recomputed every REFRESH_EVERY steps of the window, reused in between."""
    keys = ("CURVATURE_FROM", "CURVATURE_UNTIL", "GRAM_WARMUP")
    keep = tuple(lazy[k] for k in keys) + (lazy["REFRESH_EVERY"],)
    assert keep == (500, 10**9, 200, k_file), keep
    assert tuple(on500[k] for k in keys) == (500, 10**9, 200)
    assert ctl["RESCALE_TO_MUON_NORM"] is False
    fa = ctl["cosmos_r0_update"]
    shapes = [(96, 24), (48, 48), (24, 96)]
    lr, wd, T = 0.04, 0.025, 11
    gen = torch.Generator().manual_seed(33)
    init = [0.1 * torch.randn(m, n, generator=gen) for m, n in shapes]
    G = [[grads(m, n, 1, seed=200 * t + m)[0] for m, n in shapes] for t in range(T)]
    state_keys = ("momentum", "left_gram", "right_gram", "second_momentum")

    def reference(FROM, UNTIL, WARM, K):
        """The base update written out step by step, with the eigenbases taken from the last refresh."""
        ps = [w.clone() for w in init]
        st = [dict(momentum=torch.zeros(m, n), left_gram=torch.zeros(m, m), right_gram=torch.zeros(n, n),
                   second_momentum=torch.zeros(m, 1) if m >= n else torch.zeros(1, n)) for m, n in shapes]
        cache, refreshes = [None] * len(shapes), 0
        for t in range(T):
            for i, (m, n) in enumerate(shapes):
                g, s = G[t][i].clone(), st[i]
                if FROM <= t < UNTIL:
                    Gf = g.float()
                    s["momentum"].lerp_(g, 1.0 - 0.95)
                    M = g.float().lerp(s["momentum"].float(), 0.95)
                    s["left_gram"].lerp_(Gf @ Gf.T, 1.0 - 0.95)
                    s["right_gram"].lerp_(Gf.T @ Gf, 1.0 - 0.95)
                    if (t - FROM) % K == 0:
                        cache[i] = (sink["gram_eigenbasis"](s["left_gram"], eps=1e-8),
                                    sink["gram_eigenbasis"](s["right_gram"], eps=1e-8))
                        refreshes += 1
                    U, Vb = cache[i]
                    A = U.T @ M @ Vb
                    A_bal = sink["sinkhorn_energy_balance_rect_no_scale"](A, steps=10, eps=1e-8).float()
                    u = sink["scale_update_like_muon"](U @ A_bal @ Vb.T, eps=1e-8)
                    if m != n:
                        u = sink["normuon_postcondition_update"](u, second_momentum=s["second_momentum"],
                                                                  beta=0.95, eps=1e-10)
                    u = u.to(g.dtype)
                else:
                    if FROM - WARM <= t < FROM:
                        s["left_gram"].lerp_(g @ g.T, 1.0 - 0.95)
                        s["right_gram"].lerp_(g.T @ g, 1.0 - 0.95)
                    u = fa(g.clone(), s["momentum"], s["second_momentum"])
                ps[i].mul_(1.0 - lr * wd)
                ps[i].add_(u, alpha=-lr)
        return ps, st, refreshes

    def through_class(ns):
        params = [torch.nn.Parameter(w.clone()) for w in init]
        opt = ns["SinkSOAP"](list(params), lr=lr, weight_decay=wd)
        for t in range(T):
            for p_, g in zip(params, G[t]):
                p_.grad = g.clone()
            opt.step()
        return [p_.detach() for p_ in params], [opt.state[p_] for p_ in params]

    def set_window(ns, FROM, UNTIL, WARM):
        ns["CURVATURE_FROM"], ns["CURVATURE_UNTIL"], ns["GRAM_WARMUP"] = FROM, UNTIL, WARM

    def same(a, b, what):
        (pa, sa), (pb, sb) = a, b
        for i in range(len(shapes)):
            assert torch.equal(pa[i], pb[i]), (k_file, what, shapes[i])
            for key in state_keys:
                assert torch.equal(sa[i][key], sb[i][key]), (k_file, what, shapes[i], key)

    # 1. REFRESH_EVERY = 1 is sinksoap_on500, whatever the window.
    lazy["REFRESH_EVERY"] = 1
    for FROM, UNTIL, WARM in ((0, 10**9, 200), (2, 10**9, 1), (0, 4, 200), (3, 7, 2)):
        set_window(lazy, FROM, UNTIL, WARM)
        set_window(on500, FROM, UNTIL, WARM)
        same(through_class(lazy), through_class(on500), ("k=1", FROM, UNTIL, WARM))
    # 2. The written-out reference at k = 1 is the base SinkSOAP class.
    ref_ps, ref_st, _ = reference(0, 10**9, 200, 1)
    same((ref_ps, ref_st), through_class(sink), "reference at k=1 vs base class")
    # 3. REFRESH_EVERY = k: class = reference, and the eigendecompositions are counted.
    calls, native = [], lazy["gram_eigenbasis"]

    def counting(C, eps=1e-6):
        calls.append(C.shape[0])
        return native(C, eps=eps)

    lazy["gram_eigenbasis"] = counting
    cases = ((2, 10**9, 1, 3), (0, 10**9, 200, 4), (1, 8, 1, 2), (3, 10**9, 2, 50), (0, 10**9, 200, k_file))
    for FROM, UNTIL, WARM, K in cases:
        set_window(lazy, FROM, UNTIL, WARM)
        lazy["REFRESH_EVERY"] = K
        del calls[:]
        got = through_class(lazy)
        ref_ps, ref_st, refreshes = reference(FROM, UNTIL, WARM, K)
        same(got, (ref_ps, ref_st), ("lazy", FROM, UNTIL, WARM, K))
        steps = len([t for t in range(max(FROM, 0), min(UNTIL, T)) if (t - FROM) % K == 0])
        assert refreshes == steps * len(shapes) and len(calls) == 2 * refreshes, (K, refreshes, steps, len(calls))
        for i in range(len(shapes)):        # the cache holds the bases of the last refresh, nothing newer
            assert ("U" in got[1][i]) == (steps > 0), (K, i)
    lazy["gram_eigenbasis"] = native
    # 4. Not vacuous: a lazy refresh moves the trajectory; so does leaving the window closed.
    set_window(lazy, 2, 10**9, 1)
    lazy["REFRESH_EVERY"] = 1
    fresh = through_class(lazy)[0]
    lazy["REFRESH_EVERY"] = 3
    moved = max(rel(a, b) for a, b in zip(fresh, through_class(lazy)[0]))
    assert moved > 1e-4, (k_file, moved)
    set_window(lazy, *keep[:3])
    set_window(on500, 500, 10**9, 200)
    lazy["REFRESH_EVERY"] = keep[3]
    print(f"lazy{k_file}: REFRESH_EVERY=1 = sinksoap_on500 class bit-for-bit (4 windows); class = written-out reference "
          f"bit-for-bit for {len(cases)} (window, k) cases with 2 eigh per matrix per refresh step; "
          f"k=3 moves weights by {moved:.2e}")


def test_sources_constlr():
    pairs = [
        ("cosmos_r0_norescale_seed0.py", "cosmos_r0_norescale_constlr_seed0.py", None),
        ("cosmos_r0_norescale_seed1.py", "cosmos_r0_norescale_constlr_seed1.py", None),
        ("cosmos_r0_norescale_seed2.py", "cosmos_r0_norescale_constlr_seed2.py", None),
        ("sinksoap_seed0.py", "sinksoap_constlr_seed0.py", None),
        ("sinksoap_seed1.py", "sinksoap_constlr_seed1.py", None),
        ("sinksoap_seed2.py", "sinksoap_constlr_seed2.py", None),
        ("sinksoap_off1250_seed0.py", "sinksoap_off1250_constlr_seed0.py", None),
        ("sinksoap_off1250_seed1.py", "sinksoap_off1250_constlr_seed1.py", None),
        ("sinksoap_off1250_seed0.py", "sinksoap_off1250_constlr_seed2.py", 2),
        ("sinksoap_on1250_seed0.py", "sinksoap_on1250_constlr_seed0.py", None),
        ("sinksoap_on1250_seed1.py", "sinksoap_on1250_constlr_seed1.py", None),
        ("sinksoap_on1250_seed0.py", "sinksoap_on1250_constlr_seed2.py", 2),
    ]
    for base, new, s in pairs:
        b = open(V + base).read()
        n = open(V + new).read()
        exp = b.replace("    def set_hparams(step, cooldown_frac=0.7):", "    def set_hparams(step, cooldown_frac=0.0):", 1)
        if s is not None:
            exp = exp.replace(
                "    torch.manual_seed(0)\n    torch.cuda.manual_seed_all(0)",
                f"    torch.manual_seed({s})\n    torch.cuda.manual_seed_all({s})",
                1,
            )
        assert n == exp, f"constlr diff mismatch: {new}"
    print(f"sources (const-lr): {len(pairs)} new scripts differ from their base only in cooldown_frac=0.0 (and seed=2 for s2)")


def test_sources_ns5():
    pairs = [
        ("baseline_lr0175_seed0.py", "baseline_ns5_lr0175_seed0.py"),
        ("baseline_lr0175_seed1.py", "baseline_ns5_lr0175_seed1.py"),
        ("baseline_seed0.py", "baseline_ns5_seed0.py"),
        ("baseline_seed1.py", "baseline_ns5_seed1.py"),
        ("baseline_lr035_seed0.py", "baseline_ns5_lr035_seed0.py"),
        ("baseline_lr035_seed1.py", "baseline_ns5_lr035_seed1.py"),
        ("cosmos_r0_norescale_seed0.py", "cosmos_r0_norescale_ns5_seed0.py"),
        ("cosmos_r0_norescale_seed1.py", "cosmos_r0_norescale_ns5_seed1.py"),
        ("cosmos_r0_norescale_lr056_seed0.py", "cosmos_r0_norescale_ns5_lr056_seed0.py"),
        ("cosmos_r0_norescale_lr056_seed1.py", "cosmos_r0_norescale_ns5_lr056_seed1.py"),
        ("cosmos_r0_norescale_lr080_seed0.py", "cosmos_r0_norescale_ns5_lr080_seed0.py"),
        ("cosmos_r0_norescale_lr080_seed1.py", "cosmos_r0_norescale_ns5_lr080_seed1.py"),
        ("baseline_lr0175_m24x1024_seed0.py", "baseline_ns5_lr0175_m24x1024_seed0.py"),
        ("baseline_lr0175_m24x1024_seed1.py", "baseline_ns5_lr0175_m24x1024_seed1.py"),
        ("baseline_m24x1024_seed0.py", "baseline_ns5_m24x1024_seed0.py"),
        ("baseline_m24x1024_seed1.py", "baseline_ns5_m24x1024_seed1.py"),
        ("cosmos_r0_norescale_m24x1024_seed0.py", "cosmos_r0_norescale_ns5_m24x1024_seed0.py"),
        ("cosmos_r0_norescale_m24x1024_seed1.py", "cosmos_r0_norescale_ns5_m24x1024_seed1.py"),
        ("cosmos_r0_norescale_lr056_m24x1024_seed0.py", "cosmos_r0_norescale_ns5_lr056_m24x1024_seed0.py"),
        ("cosmos_r0_norescale_lr056_m24x1024_seed1.py", "cosmos_r0_norescale_ns5_lr056_m24x1024_seed1.py"),
    ]
    old = "    a, b, c = 2, -1.5, 0.5\n    for _ in range(12):"
    new_s = "    a, b, c = (3.4445, -4.7750, 2.0315)\n    for _ in range(5):"
    for base, new in pairs:
        b = open(V + base).read()
        n = open(V + new).read()
        assert n == b.replace(old, new_s, 1), f"ns5 diff mismatch: {new}"
    print(f"sources (stock NS5): {len(pairs)} new scripts differ from their NS12 base only in (3.4445,-4.7750,2.0315) and 5 iterations")


def main():
    torch.set_num_threads(4)
    r32 = load(V + "cosmos_r32_seed0.py")
    test_r0_equals_rank0_limit(r32, load(V + "cosmos_r0_seed0.py"))
    for k in (2, 4, 8):
        test_qrk(r32, load(V + f"cosmos_r32_qrk{k}_seed0.py"), k)
    for k in (5, 3, 1):
        test_sink(r32, load(V + f"cosmos_r32_sink{k}_seed0.py"), k)
    test_specns6(load(V + "baseline_specns6_seed0.py"), load(V + "baseline_ns6_seed0.py"))
    test_sources()
    r0_off = load(V + "cosmos_r0_nonormuon_seed0.py")
    test_nonormuon(load(V + "cosmos_r0_seed0.py"), r0_off, 0, "r0")
    test_r0_nonormuon_vs_muon(r0_off)
    test_nonormuon(r32, load(V + "cosmos_r32_nonormuon_seed0.py"), 32, "r32")
    test_nonormuon(load(V + "cosmos_r512_seed0.py"), load(V + "cosmos_r512_nonormuon_seed0.py"), 40, "r512-code@40")
    test_sinksoap_nonormuon(load(V + "sinksoap_seed0.py"), load(V + "sinksoap_nonormuon_seed0.py"))
    for name in PLACEMENTS:
        test_placement(r32, load(V + f"cosmos_r32_{name}_seed0.py"), name)
    test_sources_1125()
    ctl = load(V + "cosmos_r0_norescale_seed0.py")
    test_norescale(load(V + "cosmos_r0_seed0.py"), ctl)
    sink = load(V + "sinksoap_seed0.py")
    for tag in WINDOWS:
        test_window(sink, load(V + f"sinksoap_{tag}_seed0.py"), ctl, tag)
    test_probe(ctl, load(V + "cosmos_r0_rescaleprobe_seed0.py"))
    test_sources_1128()
    on500 = load(V + "sinksoap_on500_seed0.py")
    for k in LAZY:
        test_lazy(sink, on500, load(V + f"sinksoap_on500_lazy{k}_seed0.py"), k, ctl)
    test_sources_1130()
    test_sources_1210()
    test_sources_r512()
    test_sources_m24x1024()
    test_sources_fresh_seeds()
    test_sources_lazy_lr056()
    test_sources_constlr()
    test_sources_ns5()
    print("VARIANT_MATH_OK")


if __name__ == "__main__":
    main()

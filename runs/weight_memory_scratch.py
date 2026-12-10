"""How much of the block weights at step K is still in the weights at step t? (CPU, prints only.)

With decoupled weight decay each block matrix follows
    W <- (1 - lr_t * wd) W - lr_t * U_t,
so W_t = k(K, t) W_K + (what the updates of steps K..t-1 wrote), with
    k(K, t) = prod_{s=K}^{t-1} (1 - lr_s * wd).
This script reads checkpoints of one run and prints, for all block
matrices and per matrix family (means over matrices),
  norm     Frobenius norm
  rho      <W_t, W_K> / <W_K, W_K>         equals k(K, t) if the updates
                                           after K were orthogonal to W_K
  cos      <W_t, W_K> / (|W_t| |W_K|)      the share of W_t that lies along W_K
  passive  k(K, t) |W_K| / |W_t|           what cos would be if the updates
                                           after K were orthogonal to W_K
for every pair K < t, next to k(K, t) for the lr schedule of the
variants (flat to step 0.3 T, then linear to zero at T). cos above
passive: later updates re-supplied what decay removed from W_K. cos below
passive: later updates wrote against W_K.

Descriptive. It measures the weights, not the loss: whether an
optimizer's gain is forgotten on the same clock is what runs 147-156 test
(rule R14, runs/forgetting_stats.py). The checkpoint named ckpt_SSSSS holds
the weights after S steps (the next step to run is S).

Usage: python runs/weight_memory_scratch.py LR WD T ckpt1.pt ckpt2.pt ...
"""
import math, sys, torch

LR, WD, T = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
PATHS = sys.argv[4:]
COOLDOWN = 0.7
FAMS = ("all", "attention", "mlp_fc", "mlp_proj")


def eta(step):
    p = step / T
    return 1.0 if p < 1 - COOLDOWN else (1 - p) / COOLDOWN


def kernel(K, t):
    return math.exp(sum(math.log1p(-LR * eta(s) * WD) for s in range(K, t)))


def family(shape):
    m, n = shape
    return "attention" if m == n else ("mlp_fc" if m > n else "mlp_proj")


def in_family(w, f):
    return f == "all" or family(w.shape) == f


def matrices(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for name, w in ck["model"].items():
        name = name.replace("_orig_mod.", "")
        if "blocks" not in name or w.ndim < 2:
            continue
        w = w.double()
        if w.ndim == 2:
            out[name] = w
        else:
            for i in range(w.shape[0]):
                out[f"{name}[{i}]"] = w[i]
    return ck["step"], out


mean = lambda xs: sum(xs) / len(xs)
states = sorted((matrices(p) for p in PATHS), key=lambda x: x[0])
print(f"lr {LR} wd {WD} T {T}; checkpoints at steps {[s for s, _ in states]}; "
      f"{len(states[0][1])} block matrices: "
      + ", ".join(f"{sum(family(w.shape) == f for w in states[0][1].values())} {f}" for f in FAMS[1:]))

print("\nmean Frobenius norm")
print("  step   " + "  ".join(f"{f:>10}" for f in FAMS))
for step, mats in states:
    print(f"  {step:>5}  " + "  ".join(f"{mean([w.norm().item() for w in mats.values() if in_family(w, f)]):10.3f}" for f in FAMS))

print("\npairs K < t: k(K,t) from the schedule, then rho / cos / passive (mean over matrices)")
print("      K      t   k(K,t)   " + "   ".join(f"{f + ': rho':>15} {'cos':>6} {'pass':>6}" for f in FAMS))
for i, (K, mk) in enumerate(states):
    for t, mt in states[i + 1:]:
        k, cells = kernel(K, t), []
        for f in FAMS:
            rho, cos, pas = [], [], []
            for name, wk in mk.items():
                if not in_family(wk, f):
                    continue
                wt = mt[name]
                ip, nk, nt = (wk * wt).sum().item(), wk.norm().item(), wt.norm().item()
                if nk > 0 and nt > 0:
                    rho.append(ip / nk ** 2)
                    cos.append(ip / (nk * nt))
                    pas.append(k * nk / nt)
            cells.append(f"{mean(rho):15.3f} {mean(cos):6.3f} {mean(pas):6.3f}" if rho else f"{'-':>15} {'-':>6} {'-':>6}")
        print(f"  {K:>5}  {t:>5}   {k:6.3f}   " + "   ".join(cells))
print("WEIGHT_MEMORY_DONE")

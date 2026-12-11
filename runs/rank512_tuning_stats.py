"""Pre-set rule R15 for the rank-512 tuning runs (runs 161-170). Prints only.

The rule and the predictions were written to runs/predictions.md and this
file was committed before any of the ten runs was submitted. Runs that
have not finished print as pending. All runs: 8 GPUs, 3250 steps, seeds
0/1.

Why. Two arms are candidates for a larger model: the track-3 COSMOS
variant at rank 512 (with its NorMuon step) and SinkSOAP. SinkSOAP and the
control have been run, or are queued, over a cross of six lr / weight-
decay cells (runs/forgetting_stats.py, rules R11-R12). Rank 512 has only
its base cell. These runs give it the same cross, so that the three arms
and Muon are compared each at its best cell.

Cells (block-matrix lr, weight decay); R rank 512, D control, S SinkSOAP:
    (0.04, 0.025)   R 70/71    D 105/106  S 73/74    (before this batch)
    (0.028, 0.025)  R 161/162  D 116/117  S 120/121
    (0.056, 0.025)  R 163/164  D 118/119  S 122/123
    (0.08, 0.025)   R 165/166  D 130/131  S 132/133  (D, S queued 2026-12-10)
    (0.04, 0.0125)  R 167/168  D 139/140  S 143/144  (D, S queued 2026-12-10)
    (0.04, 0.05)    R 169/170  D 141/142  S 145/146  (D, S queued 2026-12-10)
Muon's six cells are those of rule R11.

R15 Rank 512 at its best cell.
    R*, D*, S*, M*: the lowest seed-mean final of rank 512, the control,
    SinkSOAP and Muon, each over its six cells. Rank 512's brackets are
    read as the other arms' are: its wd bracket is CLOSED if its best wd at
    lr 0.04 is 0.025 or the best edge beats 0.025 by less than 0.0010; its
    lr bracket is OPEN only if 0.08 is its best lr at wd 0.025 and beats
    0.056 by 0.0010 or more.
    a) T_RM = M* - R*, t_s the same difference per seed at the two chosen
       cells (before this batch, each arm at its own setting: 0.0078):
         RANK 512 BEATS TUNED MUON  T_RM >= 0.0040 and t_s >= 0.0020 at both seeds
         NO GAIN                    T_RM <= 0.0010
         otherwise REDUCED.
    b) T_C = R* - S*, positive if SinkSOAP ends lower (before this batch,
       at the base cell: 0.0027 on seeds 0/1, 0.0025 on three seeds):
         SINKSOAP AHEAD   T_C >= 0.0015 and t_s > 0 at both seeds
         RANK 512 AHEAD   T_C <= -0.0015 and t_s < 0 at both seeds
         LEVEL            |T_C| <= 0.0008
         otherwise UNCLEAR.
    c) T_R = D* - R*, rank 512's gain over the control (before this batch,
       at the base cell: 0.0043 on seeds 0/1, 0.0044 on three seeds):
         GAIN SURVIVES    T_R >= 0.0030 and t_s >= 0.0015 at both seeds
         GAIN IS TUNING   T_R <= 0.0015
         otherwise REDUCED.
    Each verdict is provisional while a bracket it rests on is open.
    Limits known in advance. The best of six two-seed cells is biased low,
    about equally in each arm. Rank 512 carries the fixed-norm rescale of
    the track-3 code and the control here does not: at the base cell the
    control ends 0.0008 lower without it (3 seeds, within noise), and at
    the other cells that difference has not been measured, so c) is the
    weakest of the three. The paired gap per seed has an sd of about 0.0006
    for D - R and 0.0013 for R - S (three seeds at the base cell).
Printed without a verdict: D - R and R - S at every cell, next to the
steady-rate model of analysis.md Sec. 2.10 (gain proportional to
1 - k(0)); every run's steady step time and node.
"""
import math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

T, COOLDOWN = 3250, 0.7
BASE = (0.04, 0.025)
WD_LO, WD_HI, LR_LO, LR_MID, LR_HI = (0.04, 0.0125), (0.04, 0.05), (0.028, 0.025), (0.056, 0.025), (0.08, 0.025)
ORDER = [LR_LO, BASE, LR_MID, LR_HI, WD_LO, WD_HI]
R = {BASE: [70, 71], LR_LO: [161, 162], LR_MID: [163, 164], LR_HI: [165, 166], WD_LO: [167, 168], WD_HI: [169, 170]}
D = {BASE: [105, 106], LR_LO: [116, 117], LR_MID: [118, 119], LR_HI: [130, 131], WD_LO: [139, 140], WD_HI: [141, 142]}
S = {BASE: [73, 74], LR_LO: [120, 121], LR_MID: [122, 123], LR_HI: [132, 133], WD_LO: [143, 144], WD_HI: [145, 146]}
MU_OWN = (0.025, 0.05)
MUON = {(0.0175, 0.05): [135, 136], MU_OWN: [22, 24], (0.035, 0.05): [137, 138],
        (0.025, 0.025): [157, 158], (0.025, 0.1): [159, 160], (0.04, 0.025): [39, 40]}
FAILED = []                          # by hand: runs that did not finish or ended in NaN
mean = lambda xs: sum(xs) / len(xs)


def eta(step):
    p = step / T
    return 1.0 if p < 1 - COOLDOWN else (1 - p) / COOLDOWN


def kernel(a, b, lr, wd):
    """Weight left at step b of what the block weights held at step a."""
    return math.exp(sum(math.log1p(-lr * eta(s) * wd) for s in range(a, b)))


def get(n):
    if n in FAILED:
        return None
    try:
        r = parse(n)
    except Exception:
        return None
    ok = r and r.get("last") == r.get("steps") and r["final"] == r["final"] and r["final"] < 20
    return r if ok else None


def fin(runs):
    rs = [get(n) for n in runs]
    return None if any(r is None for r in rs) else [r["final"] for r in rs]


def name(c):
    return f"lr {c[0]:g} wd {c[1]:g}"


def two(xs):
    return " ".join(f"{x:+.5f}" for x in xs)


def wd_closed(m):
    """The wd bracket at lr 0.04: (best cell, closed?)."""
    best = min((WD_LO, BASE, WD_HI), key=m.get)
    return best, best == BASE or m[BASE] - min(m[WD_LO], m[WD_HI]) < 0.0010


def lr_open(m):
    """The lr bracket at wd 0.025, as rule R8b: open only if 0.08 is best and beats 0.056 by 0.0010 or more."""
    return min((LR_LO, BASE, LR_MID, LR_HI), key=m.get) == LR_HI and m[LR_MID] - m[LR_HI] >= 0.0010


print("== runs of the batch ==")
for c in ORDER:
    for n in R[c]:
        if n < 161:
            continue
        r = get(n)
        if r is None:
            print(f"  run{n:<4} rank 512 {name(c):<18} " + ("FAILED (entered by hand)" if n in FAILED else "pending"))
        else:
            clean = r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"]
            print(f"  run{n:<4} rank 512 {name(c):<18} final {r['final']:.5f} cross {r['cross']} train {r['train_time']:.0f}s "
                  f"steady {r['steady'] * 1e3:.1f}ms node {str(r.get('node'))[-8:]}"
                  + ("" if clean else f"  CHECK: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}"))

print("\n== final val loss by cell, seeds 0/1 ==")
arms = {"rank 512": {c: fin(R[c]) for c in ORDER}, "control ": {c: fin(D[c]) for c in ORDER}, "SinkSOAP": {c: fin(S[c]) for c in ORDER}}
mu = {c: fin(MUON[c]) for c in MUON}
for label, arm in arms.items():
    for c in ORDER:
        print(f"  {label} {name(c):<18} " + ("pending" if arm[c] is None else " ".join(f"{x:.5f}" for x in arm[c]) + f"  (mean {mean(arm[c]):.5f})"))
for c in MUON:
    print(f"  Muon     {name(c):<18} " + ("pending" if mu[c] is None else " ".join(f"{x:.5f}" for x in mu[c]) + f"  (mean {mean(mu[c]):.5f})"))
s2 = get(72)
if s2 is not None:
    print(f"  rank 512 at the base cell, seed 2 (run 72, not used by the rule): {s2['final']:.5f}")

print("\n== R15: rank 512 at its best cell ==")
r_, d_, s_ = arms["rank 512"], arms["control "], arms["SinkSOAP"]
if any(v is None for v in r_.values()):
    print("  pending (rank 512)")
else:
    rm = {c: mean(r_[c]) for c in ORDER}
    rstar = min(ORDER, key=rm.get)
    (bwd, cwd), r_lr_open = wd_closed(rm), lr_open(rm)
    best_lr = min((LR_LO, BASE, LR_MID, LR_HI), key=rm.get)
    print(f"  rank 512: best lr at wd 0.025 is {best_lr[0]:g}, lr bracket {'OPEN' if r_lr_open else 'CLOSED'}; "
          f"best wd at lr 0.04 is {bwd[1]:g}, wd bracket {'CLOSED' if cwd else 'OPEN'};  R* {rm[rstar]:.5f} at {name(rstar)}")
    r_prov = [w for w, bad in (("rank 512's lr bracket open", r_lr_open), ("rank 512's wd bracket open", not cwd)) if bad]

    def other(arm, label):
        """(best cell, seed means, reasons the arm's optimum is provisional) or None while pending."""
        if any(v is None for v in arm.values()):
            return None
        m = {c: mean(arm[c]) for c in arm}
        star = min(m, key=m.get)
        return star, m, [w for w, bad in ((f"{label}'s lr bracket open", lr_open(m)), (f"{label}'s wd bracket open", not wd_closed(m)[1])) if bad]

    # a) against tuned Muon
    if any(v is None for v in mu.values()):
        print("  a) T_RM pending (Muon's cells)")
    else:
        mm = {c: mean(mu[c]) for c in MUON}
        mstar = min(MUON, key=mm.get)
        lr_ok = min(((0.0175, 0.05), MU_OWN, (0.035, 0.05)), key=mm.get) == MU_OWN or mm[MU_OWN] - min(mm[(0.0175, 0.05)], mm[(0.035, 0.05)]) < 0.0010
        wd_ok = min(((0.025, 0.025), MU_OWN, (0.025, 0.1)), key=mm.get) == MU_OWN or mm[MU_OWN] - min(mm[(0.025, 0.025)], mm[(0.025, 0.1)]) < 0.0010
        ts = [a - b for a, b in zip(mu[mstar], r_[rstar])]
        t = mean(ts)
        v = "RANK 512 BEATS TUNED MUON" if t >= 0.0040 and min(ts) >= 0.0020 else "NO GAIN" if t <= 0.0010 else "REDUCED"
        prov = r_prov + ([] if lr_ok and wd_ok else ["a Muon bracket open"])
        print(f"  a) M* {mm[mstar]:.5f} at {name(mstar)};  T_RM = M* - R* = {t:+.5f} (per seed {two(ts)}) -> {v}"
              + (f"  PROVISIONAL ({'; '.join(prov)})" if prov else ""))
    # b) against SinkSOAP
    o = other(s_, "SinkSOAP")
    if o is None:
        print("  b) T_C pending (SinkSOAP's cells)")
    else:
        sstar, sm, s_prov = o
        ts = [a - b for a, b in zip(r_[rstar], s_[sstar])]
        t = mean(ts)
        v = ("SINKSOAP AHEAD" if t >= 0.0015 and min(ts) > 0 else "RANK 512 AHEAD" if t <= -0.0015 and max(ts) < 0
             else "LEVEL" if abs(t) <= 0.0008 else "UNCLEAR")
        prov = r_prov + s_prov
        print(f"  b) S* {sm[sstar]:.5f} at {name(sstar)};  T_C = R* - S* = {t:+.5f} (per seed {two(ts)}) -> {v}"
              + (f"  PROVISIONAL ({'; '.join(prov)})" if prov else ""))
    # c) against the control
    o = other(d_, "control")
    if o is None:
        print("  c) T_R pending (the control's cells)")
    else:
        dstar, dm, d_prov = o
        ts = [a - b for a, b in zip(d_[dstar], r_[rstar])]
        t = mean(ts)
        v = "GAIN SURVIVES" if t >= 0.0030 and min(ts) >= 0.0015 else "GAIN IS TUNING" if t <= 0.0015 else "REDUCED"
        prov = r_prov + d_prov
        print(f"  c) D* {dm[dstar]:.5f} at {name(dstar)};  T_R = D* - R* = {t:+.5f} (per seed {two(ts)}) -> {v}"
              + (f"  PROVISIONAL ({'; '.join(prov)})" if prov else ""))

print("\n== same-cell differences, no verdict ==")
k0 = {c: 1 - kernel(0, T, *c) for c in ORDER}
for c in ORDER:
    line = f"  {name(c):<18} (1 - k(0)) relative to the base cell {k0[c] / k0[BASE]:.2f}   "
    if r_[c] is None or d_[c] is None:
        line += "D - R pending   "
    else:
        g = [a - b for a, b in zip(d_[c], r_[c])]
        line += f"D - R {mean(g):+.5f} ({two(g)})   "
    if r_[c] is None or s_[c] is None:
        line += "R - S pending"
    else:
        g = [a - b for a, b in zip(r_[c], s_[c])]
        line += f"R - S {mean(g):+.5f} ({two(g)})"
    print(line)

print("\n== steady step time by node (ms), no verdict: compare within one node only ==")
by_node = {}
for label, cells in (("rank 512", R), ("control", D), ("SinkSOAP", S)):
    for c in ORDER:
        for n in cells[c]:
            r = get(n)
            if r is not None and r.get("node"):
                by_node.setdefault(str(r["node"]), {}).setdefault(label, []).append(r["steady"] * 1e3)
for node in sorted(by_node):
    parts = [f"{label} {mean(v):.1f} (n={len(v)}, {min(v):.1f}-{max(v):.1f})" for label, v in by_node[node].items()]
    print(f"  {node[-10:]}: " + "; ".join(parts))
if not by_node:
    print("  no finished run carries a node name")

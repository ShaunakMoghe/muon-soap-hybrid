"""Pre-set rules R11-R14 for the 2026-12-10 batch (runs 135-160). Prints only.

Rules and predictions were written to runs/predictions.md and this file
was committed before any run of the batch was submitted. Runs that have
not finished print as pending. All runs: 8 GPUs, 3250 steps, seeds 0/1.

Where the batch comes from (found after runs 97-129, so descriptive for
them; the last section of the output). With decoupled weight decay a block
matrix follows W <- (1 - lr_t wd) W - lr_t U_t, so what the updates before
step K wrote is still in the final weights with weight
    k(K) = prod_{t >= K} (1 - lr_t wd)  ~  exp(-wd * sum_{t >= K} lr_t).
That identity is published (the weights as a moving average of the updates
with time scale 1 / (lr wd)); what is tested here is whether an optimizer's
gain is forgotten on that clock. At lr 0.04 / wd 0.025, k(1250) = 0.415.
SinkSOAP switched off at step 1250 kept 0.36 of its gain, switched on at
step 1250 it earned 0.68 (1 - k = 0.585), and the two add up at every
checkpoint. Is that the clock, or a coincidence at one setting? k depends
on lr * wd only, so the test is to move lr and wd and see whether the
share kept moves with them.

Cells (block-matrix lr, weight decay); D control, S SinkSOAP, A SinkSOAP
to step 1250 and the control's update afterwards:
    (0.04, 0.025)   D 105/106  S 73/74    A 101/102   (before this batch)
    (0.04, 0.0125)  D 139/140  S 143/144  A 147/148
    (0.04, 0.05)    D 141/142  S 145/146  A 149/150
    (0.028, 0.025)  D 116/117  S 120/121  A 151/152
    (0.056, 0.025)  D 118/119  S 122/123  A 153/154
    (0.08, 0.025)   D 130/131  S 132/133  A 155/156   (references queued 2026-12-10)
Muon (its own setting is lr 0.025 / wd 0.05, runs 22/24):
    lr 0.0175 135/136, lr 0.035 137/138 (wd 0.05); wd 0.025 157/158,
    wd 0.1 159/160 (lr 0.025); at the control's setting (0.04, 0.025) 39/40.
Every arm is then tuned over the same cross: lr at 0.7x, 1x, 1.4x and wd at
0.5x, 1x, 2x of its own setting (the control and SinkSOAP also at lr 2x,
because their best lr was at the grid edge, rule R8).

R11 Muon's brackets. The lr bracket is CLOSED if the best lr at wd 0.05
    (seed mean) is 0.025, or the best edge beats 0.025 by less than 0.0010;
    the wd bracket likewise at lr 0.025. Otherwise OPEN, and tuned
    statements about Muon stay provisional (a further grid step would be a
    new decision). M* = the lowest seed-mean final over Muon's six cells.
R12 Tuned comparisons over every cell run so far.
    D* and S*: lowest seed-mean final of the control and of SinkSOAP over
    their six cells. An arm's wd bracket is CLOSED if its best wd at lr
    0.04 is 0.025 or the best edge beats 0.025 by less than 0.0010. Its lr
    bracket is read as in rule R8b: OPEN only if 0.08 is its best lr at wd
    0.025 and beats 0.056 by 0.0010 or more.
    T2 = D* - S*, t_s the same difference per seed at the two chosen cells:
      GAIN SURVIVES  T2 >= 0.0050 and t_s >= 0.0030 at both seeds
      GAIN IS TUNING T2 <= 0.0020
      otherwise REDUCED.                       (R8's thresholds)
    T_M = M* - D*, per seed likewise:
      CONTROL BEATS TUNED MUON  T_M >= 0.0020 and >= 0.0010 at both seeds
      NO GAIN                   T_M <= 0.0005
      otherwise REDUCED.
    Each verdict is provisional while a bracket it rests on is open.
    Known limit: the best of six two-seed cells is biased low; the bias is
    about the same in each arm because each arm has six cells.
R13 The gain against weight decay. G(w) = mean_s D(w)_s - S(w)_s at lr
    0.04. If the gain is stored in the weights at a rate that does not
    depend on wd and forgotten with k, G is proportional to
    (1 - k(0)) / wd: 1.48 : 1 : 0.56 for wd 0.0125 : 0.025 : 0.05, a ratio
    rho = G(0.0125) / G(0.05) of 2.65.
      GAIN FOLLOWS 1/WD  rho >= 1.8 and G(0.0125) > G(0.025) > G(0.05)
      GAIN FLAT          0.8 <= rho <= 1.25
      otherwise IN BETWEEN (rho < 0.8 is reported as reversed).
    rho is formed only if G(0.05) >= 0.0015 and D - S > 0 at both seeds
    in both cells.
R14 The forgetting clock.
    share(c) = (mean_s D_s - mean_s A_s) / (mean_s D_s - mean_s S_s) at
    cell c. A cell is VOID if the seed-mean D - S is below 0.0030 or a run
    of it failed (FAILED, by hand). Predictions for the five new cells, in
    the order above:
      kernel   k(1250)                                   0.644 0.172 0.540 0.292 0.172
      strict   k(1250) (1 - k(0,1250)) / (1 - k(0))      0.455 0.160 0.405 0.253 0.160
               (the gain still building at the switch)
      phase    the share depends on the step only        0.36 in every cell
    Contrasts: d_wd = share(wd 0.0125) - share(wd 0.05)  (kernel +0.47, strict +0.30)
               d_lr = share(lr 0.028) - share(lr 0.08)   (kernel +0.37, strict +0.24)
    If an outer cell of a contrast is void, the contrast is formed with the
    next cell inward (the base cell, share 0.36 before this batch, for a
    wd cell; lr 0.056 for lr 0.08; the base cell for lr 0.028) and its
    thresholds below are multiplied by the kernel's contrast ratio, 1/2 for
    wd and 2/3 for lr; a verdict that rests on such a contrast is labeled
    WEAK. If both outer cells of a contrast are void: UNRESOLVED.
      WEIGHT-DECAY CLOCK  d_wd >= 0.20 and d_lr >= 0.15
      PHASE CLOCK         |d_wd| <= 0.10 and |d_lr| <= 0.10
      LR ONLY             d_lr >= 0.15 and d_wd <= 0.10
      WD ONLY             d_wd >= 0.20 and d_lr <= 0.10
      otherwise UNRESOLVED.
    Also printed, no verdict attached: the share at the two cells with the
    same lr * wd, (0.08, 0.025) and (0.04, 0.05); the number of new cells
    within 0.15 of each prediction; the share over training.
    Power, stated in advance. The paired gap between two arms has an sd of
    about 0.0008 per seed, so a two-seed share has an sd of about 0.09 at a
    gain of 0.007, more where the gain is smaller, and each contrast an sd
    of 0.13-0.17. If the kernel is right the first verdict comes out in
    about nine of ten repeats; under the strict prediction in a little over
    half; if the share does not move at all, in about two of a hundred,
    and PHASE CLOCK in only about one of four (mostly UNRESOLVED). So the
    batch can show the clock; it cannot by itself show its absence.
    Second look, allowed in advance: after UNRESOLVED a third seed may be
    added to every cell; the same thresholds then apply to the three-seed
    means and both readings are reported.
Sanity (a flag, not a gate): before step 1250 an A run is SinkSOAP at its
cell, so its val loss at steps 250-1250 should be within 0.012 of S at the
same seed (twice the largest difference in the four existing pairs).
"""
import math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

T, COOLDOWN, KSW = 3250, 0.7, 1250
CELLS = {  # (lr, wd): D, S, A
    (0.04, 0.025): ([105, 106], [73, 74], [101, 102]),
    (0.04, 0.0125): ([139, 140], [143, 144], [147, 148]),
    (0.04, 0.05): ([141, 142], [145, 146], [149, 150]),
    (0.028, 0.025): ([116, 117], [120, 121], [151, 152]),
    (0.056, 0.025): ([118, 119], [122, 123], [153, 154]),
    (0.08, 0.025): ([130, 131], [132, 133], [155, 156]),
}
BASE = (0.04, 0.025)
WD_LO, WD_HI, LR_LO, LR_MID, LR_HI = (0.04, 0.0125), (0.04, 0.05), (0.028, 0.025), (0.056, 0.025), (0.08, 0.025)
NEW = [WD_LO, WD_HI, LR_LO, LR_MID, LR_HI]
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


def strict(lr, wd, K=KSW):
    return kernel(K, T, lr, wd) * (1 - kernel(0, K, lr, wd)) / (1 - kernel(0, T, lr, wd))


def get(n):
    if n in FAILED:
        return None
    try:
        r = parse(n)
    except Exception:
        return None
    ok = r and r.get("last") == r.get("steps") and r["final"] == r["final"] and r["final"] < 20
    return r if ok else None


def have(runs):
    rs = [get(n) for n in runs]
    return None if any(r is None for r in rs) else rs


def fin(runs):
    rs = have(runs)
    return None if rs is None else [r["final"] for r in rs]


def name(c):
    return f"lr {c[0]:g} wd {c[1]:g}"


def two(xs):
    return " ".join(f"{x:+.5f}" for x in xs)


def bracket(means, lo, mid, hi):
    """(best cell, closed?) for a three-point bracket around mid."""
    best = min((lo, mid, hi), key=means.get)
    return best, best == mid or means[mid] - min(means[lo], means[hi]) < 0.0010


print("== runs of the batch ==")
LABELS = ([(f"Muon {name(c)}", MUON[c]) for c in MUON if MUON[c][0] >= 130]
          + [(f"{arm} {name(c)}", CELLS[c][i]) for c in NEW for i, arm in enumerate("DSA") if CELLS[c][i][0] >= 130])
for label, runs in LABELS:
    for n in runs:
        r = get(n)
        if r is None:
            print(f"  run{n:<4} {label:<22} " + ("FAILED (entered by hand)" if n in FAILED else "pending"))
        else:
            clean = r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"]
            print(f"  run{n:<4} {label:<22} final {r['final']:.5f} cross {r['cross']} train {r['train_time']:.0f}s "
                  f"steady {r['steady'] * 1e3:.1f}ms node {str(r.get('node'))[-8:]}"
                  + ("" if clean else f"  CHECK: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}"))

print("\n== R11: Muon's brackets, final val loss, seeds 0/1 ==")
mu = {c: fin(MUON[c]) for c in MUON}
for c in MUON:
    print(f"  {name(c):<18} " + ("pending" if mu[c] is None else " ".join(f"{x:.5f}" for x in mu[c]) + f"  (mean {mean(mu[c]):.5f})"))
m_star, mu_closed = None, None
if all(v is not None for v in mu.values()):
    mm = {c: mean(mu[c]) for c in MUON}
    blr, clr = bracket(mm, (0.0175, 0.05), MU_OWN, (0.035, 0.05))
    bwd, cwd = bracket(mm, (0.025, 0.025), MU_OWN, (0.025, 0.1))
    mu_closed = clr and cwd
    m_star = min(MUON, key=mm.get)
    print(f"  lr bracket (wd 0.05): best lr {blr[0]:g}, edges minus 0.025: {mm[(0.0175, 0.05)] - mm[MU_OWN]:+.5f} {mm[(0.035, 0.05)] - mm[MU_OWN]:+.5f} -> {'CLOSED' if clr else 'OPEN'}")
    print(f"  wd bracket (lr 0.025): best wd {bwd[1]:g}, edges minus 0.05: {mm[(0.025, 0.025)] - mm[MU_OWN]:+.5f} {mm[(0.025, 0.1)] - mm[MU_OWN]:+.5f} -> {'CLOSED' if cwd else 'OPEN'}")
    print(f"  M* = {mm[m_star]:.5f} at {name(m_star)}")
else:
    print("  pending")

print("\n== R12: tuned comparisons over the six cells, final val loss, seeds 0/1 ==")
d = {c: fin(CELLS[c][0]) for c in CELLS}
s = {c: fin(CELLS[c][1]) for c in CELLS}
for label, arm in (("control ", d), ("SinkSOAP", s)):
    for c in CELLS:
        print(f"  {label} {name(c):<18} " + ("pending" if arm[c] is None else " ".join(f"{x:.5f}" for x in arm[c]) + f"  (mean {mean(arm[c]):.5f})"))
if any(d[c] is None or s[c] is None for c in CELLS):
    print("  pending")
else:
    dm, sm = {c: mean(d[c]) for c in CELLS}, {c: mean(s[c]) for c in CELLS}
    (bd, cd), (bs, cs) = bracket(dm, WD_LO, BASE, WD_HI), bracket(sm, WD_LO, BASE, WD_HI)
    print(f"  wd bracket at lr 0.04: control best wd {bd[1]:g} {'CLOSED' if cd else 'OPEN'}; SinkSOAP best wd {bs[1]:g} {'CLOSED' if cs else 'OPEN'}")
    dstar, sstar = min(CELLS, key=dm.get), min(CELLS, key=sm.get)
    ts = [a - b for a, b in zip(d[dstar], s[sstar])]
    T2 = mean(ts)
    v = "GAIN SURVIVES" if T2 >= 0.0050 and min(ts) >= 0.0030 else "GAIN IS TUNING" if T2 <= 0.0020 else "REDUCED"
    lr_open = lambda m: min((LR_LO, BASE, LR_MID, LR_HI), key=m.get) == LR_HI and m[LR_MID] - m[LR_HI] >= 0.0010
    od, os_ = lr_open(dm), lr_open(sm)
    print(f"  lr bracket at wd 0.025 (as R8b): control {'OPEN' if od else 'CLOSED'}; SinkSOAP {'OPEN' if os_ else 'CLOSED'}")
    prov = [w for w, bad in (("control's wd bracket open", not cd), ("SinkSOAP's wd bracket open", not cs),
                             ("control's lr bracket open", od), ("SinkSOAP's lr bracket open", os_)) if bad]
    print(f"  D* {dm[dstar]:.5f} at {name(dstar)};  S* {sm[sstar]:.5f} at {name(sstar)};  T2 {T2:+.5f} (per seed {two(ts)}) -> {v}"
          + (f"  PROVISIONAL ({'; '.join(prov)})" if prov else ""))
    if m_star is not None:
        tm = [a - b for a, b in zip(mu[m_star], d[dstar])]
        TM = mean(tm)
        v = "CONTROL BEATS TUNED MUON" if TM >= 0.0020 and min(tm) >= 0.0010 else "NO GAIN" if TM <= 0.0005 else "REDUCED"
        prov = [w for w, bad in (("a Muon bracket open", not mu_closed), ("control's wd bracket open", not cd),
                                 ("control's lr bracket open", od)) if bad]
        print(f"  T_M = M* - D* = {TM:+.5f} (per seed {two(tm)}) -> {v}" + (f"  PROVISIONAL ({'; '.join(prov)})" if prov else ""))
        tms = [a - b for a, b in zip(mu[m_star], s[sstar])]
        print(f"  M* - S* = {mean(tms):+.5f} (per seed {two(tms)})")

print("\n== R13: the gain against weight decay at lr 0.04, G(w) = D - S ==")
G = {}
for c in (WD_LO, BASE, WD_HI):
    rel = ((1 - kernel(0, T, *c)) / c[1]) / ((1 - kernel(0, T, *BASE)) / BASE[1])
    if d[c] is None or s[c] is None:
        print(f"  wd {c[1]:<7g} pending   model (1 - k(0)) / wd relative to wd 0.025: {rel:.2f}")
        continue
    G[c] = [a - b for a, b in zip(d[c], s[c])]
    print(f"  wd {c[1]:<7g} G {mean(G[c]):+.5f} (per seed {two(G[c])})   model (1 - k(0)) / wd relative to wd 0.025: {rel:.2f}")
if len(G) == 3:
    lo, hi = G[WD_LO], G[WD_HI]
    if mean(hi) >= 0.0015 and min(lo + hi) > 0:
        rho = mean(lo) / mean(hi)
        mono = mean(lo) > mean(G[BASE]) > mean(hi)
        v = "GAIN FOLLOWS 1/WD" if rho >= 1.8 and mono else "GAIN FLAT" if 0.8 <= rho <= 1.25 else "IN BETWEEN" + (" (reversed)" if rho < 0.8 else "")
        print(f"  rho = G(0.0125) / G(0.05) = {rho:.2f}  (model 2.65, flat 1.00) -> {v}")
    else:
        print("  rho not formed: G(0.05) below 0.0015 or a seed with D - S <= 0")

print("\n== R14: share of the SinkSOAP gain kept when it is switched off at step 1250 ==")
share, void = {}, set()
for c in CELLS:
    k, st = kernel(KSW, T, *c), strict(*c)
    D_, S_, A_ = (fin(CELLS[c][i]) for i in range(3))
    head = f"  {name(c):<18} kernel {k:.3f} strict {st:.3f}   "
    if any(n in FAILED for g in CELLS[c] for n in g):
        void.add(c)
        print(head + "VOID (a run failed)")
    elif D_ is None or S_ is None or A_ is None:
        print(head + "pending")
    elif mean(D_) - mean(S_) < 0.0030:
        void.add(c)
        print(head + f"VOID (D - S {two([a - b for a, b in zip(D_, S_)])}, seed mean below 0.0030)")
    else:
        share[c] = (mean(D_) - mean(A_)) / (mean(D_) - mean(S_))
        per = [(a - x) / (a - b) for a, b, x in zip(D_, S_, A_)]
        print(head + f"share {share[c]:+.2f} (per seed {per[0]:+.2f} {per[1]:+.2f})   D - S {mean(D_) - mean(S_):+.5f}" + ("  (before this batch)" if c == BASE else ""))
        runsS, runsA = have(CELLS[c][1]), have(CELLS[c][2])
        worst = max(abs(ra["vals"][t] - rs["vals"][t]) for ra, rs in zip(runsA, runsS) for t in range(250, KSW + 1, 125))
        print(f"      before the switch, max |A - S| at steps 250-1250: {worst:.4f}" + ("  FLAG (band 0.012)" if worst > 0.012 else ""))


def contrast(hi_cell, lo_cell, inner_for_hi, inner_for_lo, f_fallback):
    """share(hi_cell) - share(lo_cell); a void outer cell is replaced by the next cell inward."""
    a, b, f = hi_cell, lo_cell, 1.0
    if a in void and b in void:
        return "void", None, None
    if a in void:
        a, f = inner_for_hi, f_fallback
    if b in void:
        b, f = inner_for_lo, f_fallback
    if a not in share or b not in share:
        return "pending", None, None
    return share[a] - share[b], f, f"{name(a)} minus {name(b)}"


d_wd, f_wd, used_wd = contrast(WD_LO, WD_HI, BASE, BASE, 1 / 2)
d_lr, f_lr, used_lr = contrast(LR_LO, LR_HI, BASE, LR_MID, 2 / 3)
if "pending" in (d_wd, d_lr):
    left = [c for c in NEW if c not in share and c not in void]
    print("  verdict pending" + (f" (cells without a share: {', '.join(name(c) for c in left)})" if left else ""))
elif "void" in (d_wd, d_lr):
    print("  both outer cells of a contrast are void -> UNRESOLVED")
else:
    if d_wd >= 0.20 * f_wd and d_lr >= 0.15 * f_lr:
        v = "WEIGHT-DECAY CLOCK"
    elif abs(d_wd) <= 0.10 * f_wd and abs(d_lr) <= 0.10 * f_lr:
        v = "PHASE CLOCK"
    elif d_lr >= 0.15 * f_lr and d_wd <= 0.10 * f_wd:
        v = "LR ONLY"
    elif d_wd >= 0.20 * f_wd and d_lr <= 0.10 * f_lr:
        v = "WD ONLY"
    else:
        v = "UNRESOLVED"
    weak = "" if f_wd == 1 and f_lr == 1 else "  WEAK (a fallback contrast; thresholds scaled)"
    print(f"  d_wd = {d_wd:+.2f} [{used_wd}; kernel +0.47, strict +0.30 at full contrast]")
    print(f"  d_lr = {d_lr:+.2f} [{used_lr}; kernel +0.37, strict +0.24 at full contrast]  -> {v}{weak}")
    got = [c for c in NEW if c in share]
    for label, pred in (("kernel", lambda c: kernel(KSW, T, *c)), ("strict", lambda c: strict(*c)), ("phase 0.36", lambda c: 0.36)):
        print(f"  new cells within 0.15 of {label}: {sum(abs(share[c] - pred(c)) <= 0.15 for c in got)} of {len(got)}")
    if LR_HI in share and WD_HI in share:
        print(f"  same lr * wd: share at (0.08, 0.025) {share[LR_HI]:+.2f}, at (0.04, 0.05) {share[WD_HI]:+.2f}")

print("\n== share over training: (A - D) / (S - D) at the same step, seed mean of the gaps, next to the kernel ==")
steps = [1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250]
print("  step".ljust(22) + "".join(f"{t:>7}" for t in steps))
for c in CELLS:
    rs = [have(CELLS[c][i]) for i in range(3)]
    if any(r is None for r in rs):
        continue
    Dr, Sr, Ar = rs
    row = [mean([a["vals"][t] - x["vals"][t] for a, x in zip(Ar, Dr)]) / mean([b["vals"][t] - x["vals"][t] for b, x in zip(Sr, Dr)]) for t in steps]
    print(f"  {name(c):<20}" + "".join(f"{x:7.2f}" for x in row))
    print(f"  {'  kernel':<20}" + "".join(f"{kernel(KSW, t, *c):7.2f}" for t in steps))

print("\n== found before this batch (descriptive): the earlier switches against the kernel at lr 0.04 / wd 0.025 ==")
Dr, Sr = have([105, 106]), have([73, 74])
for label, runs, kind, K in (("off at 250", [97, 98], "off", 250), ("off at 500", [99, 100], "off", 500), ("off at 1250", [101, 102], "off", 1250),
                             ("on at 1250", [103, 104], "on", 1250), ("on at 500", [124, 125], "on", 500)):
    Ar = have(runs)
    sh = [(x["final"] - a["final"]) / (x["final"] - b["final"]) for a, b, x in zip(Ar, Sr, Dr)]
    k = kernel(K, T, *BASE)
    print(f"  {label:<12} share {sh[0]:+.2f} {sh[1]:+.2f} mean {mean(sh):+.2f}   kernel {'k' if kind == 'off' else '1 - k'} = {k if kind == 'off' else 1 - k:.3f}")
print("  off at 1250 + on at 1250 against SinkSOAP throughout, gaps to the control at the same step (seed mean):")
Ar, Br = have([101, 102]), have([103, 104])
gap = lambda rs, t: mean([r["vals"][t] - x["vals"][t] for r, x in zip(rs, Dr)])
for t in steps:
    print(f"    step {t:>4}  off {gap(Ar, t):+.4f}  on {gap(Br, t):+.4f}  sum {gap(Ar, t) + gap(Br, t):+.4f}  SinkSOAP {gap(Sr, t):+.4f}  sum - SinkSOAP {gap(Ar, t) + gap(Br, t) - gap(Sr, t):+.4f}")
print("  the early switches go faster than the kernel: share of the SinkSOAP gap at the same step, off at 500 / on at 500, next to k / 1 - k:")
A5, O5 = have([99, 100]), have([124, 125])
for t in (625, 750, 1000, 1250, 1500, 2000, 3250):
    k = kernel(500, t, *BASE)
    print(f"    step {t:>4}  off {gap(A5, t) / gap(Sr, t):+.2f} (k {k:.2f})   on {gap(O5, t) / gap(Sr, t):+.2f} (1 - k {1 - k:.2f})")
print("  same-lr gain against the share of the run's updates still in the final weights, 1 - k(0):")
for c in (LR_LO, BASE, LR_MID, LR_HI):
    if d[c] is None or s[c] is None:
        print(f"    {name(c):<18} pending   1 - k(0) = {1 - kernel(0, T, *c):.3f}")
        continue
    g = mean([a - b for a, b in zip(d[c], s[c])])
    print(f"    {name(c):<18} gain {g:+.5f}   1 - k(0) = {1 - kernel(0, T, *c):.3f}   gain / (1 - k(0)) = {g / (1 - kernel(0, T, *c)):.5f}")

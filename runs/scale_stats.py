"""Pre-set rule R16 for the larger-model batch (runs 171-198, 24 x 1024). Prints only.

The rule and the predictions were written to runs/predictions.md and this
file was committed before any of the runs was submitted. Runs that have
not finished print as pending. All runs: 8 GPUs, 3250 steps, seeds 0/1,
and the batch, schedule, data order and seeds of the 12 x 768 runs. Each
script is a 12 x 768 script with the model line changed and nothing else
(research_stack/test_variant_math_cpu.py, test_sources_m24x1024).

Why. Every result so far is at one model size, 12 layers x 768 wide. There,
with each arm at its best cell of a six-cell lr / weight-decay cross,
SinkSOAP ends 0.0070 below the control (rank 0: the NorMuon step alone),
the control 0.0051 below Muon, and rank 512 0.0026 below the control and
0.0044 above SinkSOAP. This batch asks whether those gains hold at 24
layers x 1024 wide (the shape usually called 350M: 302M parameters in the
block matrices against 85M), and what a step costs there on 8 GPUs.

Cells. Block-matrix lr at 0.7, 1 and 1.4 times each arm's best lr at
12 x 768; weight decay at its best value there, not varied:
    M Muon      lr 0.0175 179/180   0.025  171/172   0.035  187/188   (wd 0.05)
    D control   lr 0.04   181/182   0.056  173/174   0.08   189/190   (wd 0.025)
    R rank 512  lr 0.028  183/184   0.04   175/176   0.056  191/192   (wd 0.025)
    S SinkSOAP  lr 0.04   185/186   0.056  177/178   0.08   193/194   (wd 0.025)
    Z lazy      lr 0.04   195/196   0.056  197/198                      (wd 0.025)
The middle column is submitted first. Rank 512's best lr at 12 x 768 is
0.04 (rule R15), one grid step below the control's and SinkSOAP's, so its
three lrs are one step below theirs. Z is the control's update to step
500, then SinkSOAP with the two eigenbases of each matrix recomputed every
10 steps and reused in between (analysis.md Sec. 2.9). It is run at the lr
it had at 12 x 768 (0.04), where it kept 0.71 of SinkSOAP's gain for 8% of
added step time, and at SinkSOAP's best lr there (0.056); it has no cell
at lr 0.08.

R16 a) Brackets. A cell's value is the mean final val loss of its two
       seeds. An arm's lr bracket is CLOSED if its best lr of the three is
       the middle one, or the best edge beats the middle by less than
       0.0010; otherwise OPEN, and every verdict below that rests on that
       arm is provisional (a further grid step would be a new decision).
       M*, D*, R*, S*: each arm at its best lr; t_s is a difference per
       seed at the two chosen cells.
    b) Tuned comparisons, with the thresholds the same comparisons had at
       12 x 768 (rules R12 and R15):
         G_S = D* - S*   GAIN HOLDS  G_S >= 0.0050 and t_s >= 0.0030 at both seeds
                         GAIN GONE   G_S <= 0.0020
                         otherwise REDUCED
         G_R = D* - R*   GAIN HOLDS  G_R >= 0.0030 and t_s >= 0.0015 at both seeds
                         GAIN GONE   G_R <= 0.0015
                         otherwise REDUCED
         G_M = M* - D*   CONTROL BEATS TUNED MUON  G_M >= 0.0020 and t_s >= 0.0010 at both seeds
                         NO GAIN                   G_M <= 0.0005
                         otherwise REDUCED
         G_C = R* - S*   SINKSOAP AHEAD  G_C >= 0.0015 and t_s > 0 at both seeds
                         RANK 512 AHEAD  G_C <= -0.0015 and t_s < 0 at both seeds
                         LEVEL           |G_C| <= 0.0008
                         otherwise UNCLEAR
    c) Size. For G_S, G_R and G_M, the ratio to the same tuned gain at
       12 x 768 on seeds 0/1 (0.0070, 0.0026 and 0.0051; recomputed here
       from the runs):
         GROWS  ratio >= 1.3     SHRINKS  ratio <= 0.7     otherwise ABOUT THE SAME.
       A ratio is formed only if the 24 x 1024 gain is positive at both
       seeds. A two-seed tuned gain has a standard error of about 0.0006 at
       12 x 768, so a ratio near 1 is uncertain by 0.1 to 0.2 for G_S and
       G_M and by more for G_R: these verdicts are coarse.
    d) Cost. steady = slope of train time over steps 1000-3250. An arm's
       overhead is the mean over its runs of steady over the steady time
       of the control's runs on the same node, minus 1 (Muon's runs stand
       in on a node where no control run of this batch ran; a run on a
       node with neither is left out). Time to the control's loss: for
       arm X at its best lr and seed s, c_s = the first validated step at
       which X is at or below the control's final loss (best lr, same
       seed), and
         rho_s = c_s * (1 + overhead of X) / (3250 * (1 + overhead of the control))
         PAYS   rho_s <= 0.98 at both seeds
         COSTS  rho_s >= 1.02 at both seeds (a seed at which X never gets there counts)
         otherwise TIE.
       For the control against Muon the same, with Muon's final loss as
       the target and Muon's step as the unit. Validation is every 125
       steps and every 25 in the last tenth, so c_s is coarse before step
       2925; and a run reaches a given loss later inside a longer schedule
       than a run planned to end there would, so this measure is biased
       against the arm that is ahead.
    e) The lazy arm, at each of its two lrs against the control and
       SinkSOAP at the same lr (lr 0.04: runs 181/182 and 185/186; lr
       0.056: runs 173/174 and 177/178), with the thresholds of rules R9
       and R10:
         share_s = (D_s - Z_s) / (D_s - S_s)
         KEEPS  mean share >= 0.8 and both seeds >= 0.6
         LOST   mean share <= 0.3 and both seeds <= 0.5
         otherwise PARTIAL    (at 12 x 768, lr 0.04: 0.60 / 0.82, partial).
       VOID at an lr where D - S is below 0.0030 in the seed mean or not
       positive at both seeds. Cost as in d) against the control at the
       same lr and seed, the first 500 steps counted at the control's
       step, the lazy arm's overhead taken over its runs at both lrs:
         rho_s = (500 + (c_s - 500) (1 + overhead of Z)) / 3250.
       The share and the cost to quote are those at the control's best
       lr. If that is 0.08, where the lazy arm is not run, neither lr is
       singled out and both are reported.
    A run that ends in NaN or stops on a non-finite loss is entered in
    DIVERGED by hand and gives its cell the value +infinity (that lr is
    not usable for that arm). A run that fails for a reason outside the
    training code (node, time limit) is resubmitted, and the rule waits
    for it.
Limits known in advance. Two seeds per cell. The weight decay is each
arm's best at 12 x 768 and is not varied; the lr grid has three points a
factor of 1.4 apart. One length, 3250 steps, so per parameter the larger
model sees fewer tokens than the smaller one did. The best of three
two-seed cells is biased low, about equally in each arm. Rank 512 is half
of the short side of a 1024-wide matrix and two thirds of a 768-wide one,
so a smaller gain for it here could be the rank and not the model size.
Rank 512 carries the fixed-norm rescale of the track-3 code and the
control does not (analysis.md Sec. 2.4). Gains are compared in loss, and
the loss level differs between the two sizes. The embedding, the output
projection and the parameters with fewer than two dimensions keep the
AdamW learning rates of the 12 x 768 scripts in every arm; only the
block-matrix lr is varied. Step time depends on the node, so overheads
are formed within a node.
Printed without a verdict: every cell's finals; the first validated step
at or below 3.28; each arm's loss against the control at the same step;
steady step time, node and peak memory of every run.
"""
import math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

T = 3250
M = {0.0175: [179, 180], 0.025: [171, 172], 0.035: [187, 188]}
D = {0.04: [181, 182], 0.056: [173, 174], 0.08: [189, 190]}
R = {0.028: [183, 184], 0.04: [175, 176], 0.056: [191, 192]}
S = {0.04: [185, 186], 0.056: [177, 178], 0.08: [193, 194]}
Z = {0.04: [195, 196], 0.056: [197, 198]}
ARMS = {"Muon": M, "control": D, "rank 512": R, "SinkSOAP": S}
# The same arms at 12 x 768, each at its best cell of the six-cell cross (rules R11, R12 and R15), seeds 0/1.
SMALL = {"Muon": [22, 24], "control": [118, 119], "rank 512": [70, 71], "SinkSOAP": [122, 123]}
# The lazy arm at 12 x 768: lr 0.04 (rule R10) and lr 0.056 (rule R18, runs 207/208 of this batch).
SMALL_LAZY = {0.04: {"D": [105, 106], "S": [73, 74], "Z": [126, 127]},
              0.056: {"D": [118, 119], "S": [122, 123], "Z": [207, 208]}}
DIVERGED = []                         # by hand: runs that ended in NaN or stopped on a non-finite loss
mean = lambda xs: sum(xs) / len(xs)


def get(n):
    """Parsed run if it reached its last step with a finite loss, else None."""
    try:
        r = parse(n)
    except Exception:
        return None
    ok = r and r.get("last") == r.get("steps") and r["final"] == r["final"] and r["final"] < 20
    return r if ok else None


def cell(runs):
    """The two parsed runs of a cell, or None while one is missing (or diverged)."""
    rs = [None if n in DIVERGED else get(n) for n in runs]
    return None if any(r is None for r in rs) else rs


def two(xs):
    return " ".join(f"{x:+.5f}" for x in xs)


print("== runs of the batch ==")
for label, arm in ARMS.items():
    for lr in sorted(arm):
        for n in arm[lr]:
            r = None if n in DIVERGED else get(n)
            if r is None:
                print(f"  run{n:<4} {label:<9} lr {lr:<7g} " + ("DIVERGED (entered by hand)" if n in DIVERGED else "pending"))
                continue
            clean = r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"]
            print(f"  run{n:<4} {label:<9} lr {lr:<7g} final {r['final']:.5f} at or below 3.28 from step {r['cross']} train {r['train_time']:.0f}s "
                  f"steady {r['steady'] * 1e3:.1f}ms mem {r['mem']}GB node {str(r.get('node'))[-8:]}"
                  + ("" if clean else f"  CHECK: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}"))

print("\n== R16 a): final val loss by cell, seeds 0/1, and the lr brackets ==")
best, closed, fins = {}, {}, {}
for label, arm in ARMS.items():
    lrs = sorted(arm)
    lo, mid, hi = lrs
    val = {}
    fins[label] = {}
    for lr in lrs:
        if any(n in DIVERGED for n in arm[lr]):
            val[lr] = math.inf
            print(f"  {label:<9} lr {lr:<7g} diverged")
            continue
        rs = cell(arm[lr])
        if rs is None:
            print(f"  {label:<9} lr {lr:<7g} pending")
            continue
        fins[label][lr] = [r["final"] for r in rs]
        val[lr] = mean(fins[label][lr])
        print(f"  {label:<9} lr {lr:<7g} " + " ".join(f"{x:.5f}" for x in fins[label][lr]) + f"  (mean {val[lr]:.5f})")
    if len(val) < 3 or min(val.values()) == math.inf:
        print(f"  {label:<9} bracket pending")
        continue
    b = min(lrs, key=val.get)
    best[label], closed[label] = b, b == mid or val[mid] - val[b] < 0.0010
    print(f"  {label:<9} best lr {b:g} ({val[b]:.5f}); bracket {'CLOSED' if closed[label] else 'OPEN'}"
          + ("" if b == mid else f" (middle minus best {val[mid] - val[b]:+.5f})"))


def prov(*labels):
    bad = [f"{x}'s bracket open" for x in labels if not closed[x]]
    return f"  PROVISIONAL ({'; '.join(bad)})" if bad else ""


def diff(a, b):
    """Per-seed finals of arm a minus arm b, each at its best lr; None while either is pending."""
    if a not in best or b not in best:
        return None
    return [x - y for x, y in zip(fins[a][best[a]], fins[b][best[b]])]


def small_gain(a, b):
    """The same difference at 12 x 768, seed mean; None if a run is missing."""
    ra, rb = [get(n) for n in SMALL[a]], [get(n) for n in SMALL[b]]
    if any(r is None for r in ra + rb):
        return None
    return mean([x["final"] - y["final"] for x, y in zip(ra, rb)])


print("\n== R16 b) and c): tuned comparisons at 24 x 1024, and their size against 12 x 768 ==")
RULES = [("G_S = D* - S*", "control", "SinkSOAP", 0.0050, 0.0030, 0.0020, "GAIN HOLDS", "GAIN GONE"),
         ("G_R = D* - R*", "control", "rank 512", 0.0030, 0.0015, 0.0015, "GAIN HOLDS", "GAIN GONE"),
         ("G_M = M* - D*", "Muon", "control", 0.0020, 0.0010, 0.0005, "CONTROL BEATS TUNED MUON", "NO GAIN")]
for tag, a, b, hi_mean, hi_seed, lo_mean, yes, no in RULES:
    ts = diff(a, b)
    if ts is None:
        print(f"  {tag}: pending")
        continue
    g = mean(ts)
    v = yes if g >= hi_mean and min(ts) >= hi_seed else no if g <= lo_mean else "REDUCED"
    line = f"  {tag} = {g:+.5f} (per seed {two(ts)}) -> {v}{prov(a, b)}"
    g0 = small_gain(a, b)
    if g0 is None:
        line += ";  12 x 768: missing"
    elif min(ts) > 0 and g0 > 0:
        ratio = g / g0
        line += f";  12 x 768: {g0:+.5f}, ratio {ratio:.2f} -> {'GROWS' if ratio >= 1.3 else 'SHRINKS' if ratio <= 0.7 else 'ABOUT THE SAME'}"
    else:
        line += f";  12 x 768: {g0:+.5f}, ratio not formed"
    print(line)
ts = diff("rank 512", "SinkSOAP")
if ts is None:
    print("  G_C = R* - S*: pending")
else:
    g = mean(ts)
    v = ("SINKSOAP AHEAD" if g >= 0.0015 and min(ts) > 0 else "RANK 512 AHEAD" if g <= -0.0015 and max(ts) < 0
         else "LEVEL" if abs(g) <= 0.0008 else "UNCLEAR")
    print(f"  G_C = R* - S* = {g:+.5f} (per seed {two(ts)}) -> {v}{prov('rank 512', 'SinkSOAP')}")

print("\n== R16 d): cost ==")
runs_of = {label: [r for lr in arm for r in (get(n) for n in arm[lr] if n not in DIVERGED) if r is not None] for label, arm in ARMS.items()}
by_node = {}
for label in ("control", "Muon"):
    for r in runs_of[label]:
        by_node.setdefault(r.get("node"), {}).setdefault(label, []).append(r["steady"])


def unit(node):
    """Steady step time of the control on this node (Muon's stands in), or None."""
    d = by_node.get(node, {})
    return mean(d["control"]) if "control" in d else mean(d["Muon"]) if "Muon" in d else None


over = {}
for label in ARMS:
    rs = [r for r in runs_of[label] if unit(r.get("node"))]
    if not rs:
        print(f"  {label:<9} pending")
        continue
    xs = [r["steady"] / unit(r.get("node")) - 1 for r in rs]
    over[label] = mean(xs)
    st = [r["steady"] for r in runs_of[label]]
    print(f"  {label:<9} steady {min(st) * 1e3:.1f}-{max(st) * 1e3:.1f} ms over {len(st)} runs on node(s) "
          f"{', '.join(sorted({str(r.get('node'))[-8:] for r in runs_of[label]}))}; against the control's step on the same node "
          f"{over[label] * 100:+.1f}% ({min(xs) * 100:+.1f}% to {max(xs) * 100:+.1f}%, {len(xs)} runs)")


def first_below(r, target):
    return next((s for s in sorted(r["vals"]) if r["vals"][s] <= target), None)


for x, ref in (("rank 512", "control"), ("SinkSOAP", "control"), ("control", "Muon")):
    if x not in best or ref not in best or x not in over or ref not in over:
        print(f"  time for {x} to reach the final loss of {ref}: pending")
        continue
    xr, rr = cell(ARMS[x][best[x]]), cell(ARMS[ref][best[ref]])
    rel = (1 + over[x]) / (1 + over[ref])
    cs = [first_below(a, b["final"]) for a, b in zip(xr, rr)]
    rhos = [math.inf if c is None else c * rel / T for c in cs]
    v = "PAYS" if max(rhos) <= 0.98 else "COSTS" if min(rhos) >= 1.02 else "TIE"
    print(f"  {x} reaches the final loss of {ref} at step " + " / ".join("never" if c is None else str(c) for c in cs)
          + f"; a step costs {rel:.3f} of {ref}'s; rho " + " / ".join("-" if q == math.inf else f"{q:.3f}" for q in rhos) + f" -> {v}{prov(x, ref)}")

print("\n== R16 e): the lazy arm ==")
zdone = []
for zlr in sorted(Z):
    for n in Z[zlr]:
        r = None if n in DIVERGED else get(n)
        if r is None:
            print(f"  run{n:<4} lazy      lr {zlr:<7g} " + ("DIVERGED (entered by hand)" if n in DIVERGED else "pending"))
        else:
            zdone.append(r)
            clean = r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"]
            print(f"  run{n:<4} lazy      lr {zlr:<7g} final {r['final']:.5f} train {r['train_time']:.0f}s steady {r['steady'] * 1e3:.1f}ms mem {r['mem']}GB node {str(r.get('node'))[-8:]}"
                  + ("" if clean else f"  CHECK: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}"))
xs = [r["steady"] / unit(r.get("node")) - 1 for r in zdone if unit(r.get("node"))]
oz = mean(xs) if xs else None
if zdone:
    st = " / ".join("%.1f" % (r["steady"] * 1e3) for r in zdone)
    print(f"  steady {st} ms; " + ("overhead pending (no control or Muon run on the lazy runs' node)" if oz is None
                                    else f"{oz * 100:+.1f}% against the control's step on the same node ({len(xs)} runs)"))
quote = best.get("control")
for zlr in sorted(Z):
    tag = f"  lr {zlr:g}" + (" (the control's best lr)" if quote == zlr else "")
    if any(n in DIVERGED for n in Z[zlr]):
        print(f"{tag}: the lazy arm diverged at this lr")
        continue
    zr, zd, zs = cell(Z[zlr]), cell(D[zlr]), cell(S[zlr])
    if zr is None or zd is None or zs is None:
        print(f"{tag}: pending")
        continue
    gain = [d["final"] - s_["final"] for d, s_ in zip(zd, zs)]
    kept = [d["final"] - z["final"] for d, z in zip(zd, zr)]
    if mean(gain) < 0.0030 or min(gain) <= 0:
        print(f"{tag}: D - S {two(gain)}; D - Z {two(kept)} -> VOID")
    else:
        sh = [k / g for k, g in zip(kept, gain)]
        m = mean(sh)
        v = "KEEPS" if m >= 0.8 and min(sh) >= 0.6 else "LOST" if m <= 0.3 and max(sh) <= 0.5 else "PARTIAL"
        line = f"{tag}: D - S {two(gain)}; D - Z {two(kept)}; share {sh[0]:+.2f} {sh[1]:+.2f} mean {m:+.2f} -> {v}"
        sm = {k: [get(n) for n in v_] for k, v_ in SMALL_LAZY[zlr].items()}
        if all(r is not None for rs in sm.values() for r in rs):
            sh0 = [(d["final"] - z["final"]) / (d["final"] - s_["final"]) for d, s_, z in zip(sm["D"], sm["S"], sm["Z"])]
            line += f";  12 x 768: {sh0[0]:+.2f} {sh0[1]:+.2f} mean {mean(sh0):+.2f}"
        print(line)
    if oz is None:
        print(f"{tag}: cost pending")
    else:
        cs = [first_below(z, d["final"]) for z, d in zip(zr, zd)]
        rhos = [math.inf if c is None else (min(c, 500) + max(c - 500, 0) * (1 + oz)) / T for c in cs]
        v = "PAYS" if max(rhos) <= 0.98 else "COSTS" if min(rhos) >= 1.02 else "TIE"
        print(f"{tag}: reaches the control's final loss at step " + " / ".join("never" if c is None else str(c) for c in cs)
              + "; rho " + " / ".join("-" if q == math.inf else f"{q:.3f}" for q in rhos) + f" -> {v}")
if quote is not None and quote not in Z:
    print(f"  the control's best lr is {quote:g}, where the lazy arm was not run: neither lr is singled out")

print("\n== each arm minus the control at the same step, each at its best lr, seed mean ==")
if "control" in best:
    dr = cell(D[best["control"]])
    steps = [125, 250, 500, 1000, 1500, 2000, 2500, 3000, 3250]
    print("  step      " + " ".join(f"{s:>8}" for s in steps))
    for label, arm in ARMS.items():
        if label == "control" or label not in best:
            continue
        xr = cell(arm[best[label]])
        print(f"  {label:<9} " + " ".join(f"{mean([a['vals'][s] - b['vals'][s] for a, b in zip(xr, dr)]):+8.4f}" for s in steps))
else:
    print("  pending")

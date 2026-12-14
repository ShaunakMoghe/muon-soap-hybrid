"""Pre-set rules R17 and R18 for the 12 x 768 runs of the larger-model batch (runs 199-208). Prints only.

The rules and the predictions were written to runs/predictions.md and this
file was committed before any of the runs was submitted. Runs that have
not finished print as pending. All runs: 8 GPUs, 3250 steps. Each script
is a script that has run before with the two seed lines changed (runs
199-206) or with the block-matrix lr changed (runs 207/208); source checks
in research_stack/test_variant_math_cpu.py, test_sources_fresh_seeds and
test_sources_lazy_lr056.

Why R17. Each arm's cell (block-matrix lr, weight decay) was chosen as the
best of six on seeds 0/1 (rules R11, R12 and R15), and the tuned
comparisons are differences between those best cells. The best of six
two-seed means is biased low, and two seeds leave a wide interval. Seeds 2,
3 and 4 at the chosen cells took no part in the choice:
    M Muon      (0.025, 0.05)   61/62/63      run 2026-11-15, before any tuning
    D control   (0.056, 0.025)  199/200/201
    S SinkSOAP  (0.056, 0.025)  202/203/204
    R rank 512  (0.04, 0.025)   72/205/206    run 72: 2026-11-23, before any tuning
Muon's and rank 512's chosen cells are their own settings, so Muon's three
runs and rank 512's seed 2 were on disk.

R17 On seeds 2-4 only. f_s is a difference at seed s (seed s of one arm
    against seed s of the other: the same seed gives the same initial
    weights), F its mean over the three seeds. Each comparison keeps the
    thresholds of its tuned rule, read at all three seeds:
      F_S  = D - S  GAIN SURVIVES  F >= 0.0050 and f_s >= 0.0030
                    GAIN IS TUNING F <= 0.0020            otherwise REDUCED
      F_M  = M - D  CONTROL BEATS TUNED MUON  F >= 0.0020 and f_s >= 0.0010
                    NO GAIN        F <= 0.0005            otherwise REDUCED
      F_R  = D - R  GAIN SURVIVES  F >= 0.0030 and f_s >= 0.0015
                    GAIN IS TUNING F <= 0.0015            otherwise REDUCED
      F_C  = R - S  SINKSOAP AHEAD F >= 0.0015 and f_s > 0
                    RANK 512 AHEAD F <= -0.0015 and f_s < 0
                    LEVEL          |F| <= 0.0008          otherwise UNCLEAR
      F_RM = M - R  RANK 512 BEATS TUNED MUON  F >= 0.0040 and f_s >= 0.0020
                    NO GAIN        F <= 0.0010            otherwise REDUCED
    A comparison is CONFIRMED if its verdict on seeds 2-4 is the verdict it
    had on seeds 0/1 (printed next to it), NOT CONFIRMED otherwise. On
    seeds 0/1 they were: gain survives (0.0070), control beats tuned Muon
    (0.0051), reduced (0.0026), SinkSOAP ahead (0.0044), rank 512 beats
    tuned Muon (0.0078).
    A run that ends in NaN or does not finish for a reason inside the
    training code is entered in FAILED by hand; the comparisons that use
    its arm are then formed on the seeds that remain and marked so. A run
    that fails for an outside reason (node, time limit) is resubmitted.
Printed without a verdict, as the numbers to quote afterwards: for each
comparison the mean and the standard error of the paired differences over
seeds 0-4, and each arm's five finals.
Limits known in advance. Three fresh seeds. A seed sets the initial weights
only; the data order is the same in every run. Muon's seeds 2-4 and rank
512's seed 2 were run and seen before this rule was written; they were not
used to choose a cell. The cells themselves stay those chosen on seeds 0/1:
a different best cell on other seeds is not looked for. For F_R the
seeds-0/1 verdict, reduced, is a band between two thresholds (0.0015 to
0.0030), so it is the comparison most likely to come out NOT CONFIRMED by
noise alone.

Why R18. The lazy arm Z (the control's update to step 500, then SinkSOAP
with the two eigenbases of each matrix recomputed every 10 steps;
analysis.md Sec. 2.9) has run at lr 0.04 only (runs 126/127). There it kept
0.71 of SinkSOAP's gain (0.60 / 0.82) for 8% of added step time, and ended
0.0005 below rank 512 at the same cell (0.0009 / 0.0002), which adds 14%.
The control and SinkSOAP are best at lr 0.056 and rank 512 at lr 0.04
(rules R12 and R15). Runs 207/208 are the lazy arm at lr 0.056, seeds 0/1,
so that it can be set against the tuned arms.

R18 a) share_s = (D_s - Z_s) / (D_s - S_s) at lr 0.056 (D runs 118/119, S
       runs 122/123, Z runs 207/208), with the thresholds of rule R10:
         KEEPS  mean share >= 0.8 and both seeds >= 0.6
         LOST   mean share <= 0.3 and both seeds <= 0.5
         otherwise PARTIAL            (at lr 0.04: 0.60 / 0.82, partial).
    b) Z* is the lazy arm at the lr, of 0.04 and 0.056, with the lower
       seed-mean final. T_Z = R* - Z*, rank 512 at its best cell (runs
       70/71) minus the lazy arm, t_s the same per seed, with the
       thresholds T_C has in rule R15:
         LAZY AHEAD      T_Z >= 0.0015 and t_s > 0 at both seeds
         RANK 512 AHEAD  T_Z <= -0.0015 and t_s < 0 at both seeds
         LEVEL           |T_Z| <= 0.0008
         otherwise UNCLEAR.           (both at lr 0.04: 0.0005, level)
    c) Cost at lr 0.056, as in rule R10. steady = slope of train time over
       steps 1000-3250; the control's step is the mean steady of the
       control-path runs on the lazy run's node. Time to 3.28:
         est_s = 500 * control's step + (cross_s - 500) * steady of the lazy run
       against cross_s of the control at lr 0.056 and the same seed (runs
       118/119) times the control's step.
         PAYS  est lower by >= 2% at both seeds    COSTS  higher by >= 2% at both
         otherwise TIE.               (at lr 0.04: +5%, costs)
       A seed at which the lazy run never reaches 3.28 counts as higher.
    A run that ends in NaN or stops for a reason inside the training code
    is entered in FAILED; R18 is then not formed. An outside failure is
    resubmitted.
Printed without a verdict: D* - Z*, the lazy arm against the tuned control.
Limits known in advance (R18). Two seeds. The lazy arm has two lr cells and
no weight-decay cell, against six cells for each other arm, so Z* is less
tuned than R*, D* and S*. The lazy arm and rank 512 differ in more than
rank and refresh (start step, the fixed-norm rescale, how the basis is
kept; analysis.md Sec. 2.9), and their state and communication are not
compared. Step time depends on the node.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

# seeds 0, 1 (the choice) and 2, 3, 4 (fresh) at each arm's chosen cell
ARMS = {"M": [22, 24, 61, 62, 63],
        "D": [118, 119, 199, 200, 201],
        "S": [122, 123, 202, 203, 204],
        "R": [70, 71, 72, 205, 206]}
NEW = range(199, 209)                # the runs of this batch
# R18: the lazy arm at lr 0.04 (rule R10) and at lr 0.056 (this batch), seeds 0/1
Z = {0.04: [126, 127], 0.056: [207, 208]}
Z_D, Z_S, R_BEST = [118, 119], [122, 123], [70, 71]       # the control and SinkSOAP at lr 0.056; rank 512 at its best cell
CONTROL_PATH = [105, 106, 107, 116, 117, 118, 119, 130, 131, 139, 140, 141, 142, 199, 200, 201]   # runs whose step is the control's
NAMES = {"M": "Muon", "D": "control", "S": "SinkSOAP", "R": "rank 512"}
FAILED = []                          # by hand: runs that ended in NaN or did not finish
mean = lambda xs: sum(xs) / len(xs)


def get(n):
    if n in FAILED:
        return None
    try:
        r = parse(n)
    except Exception:
        return None
    ok = r and r.get("last") == r.get("steps") and r["final"] == r["final"] and r["final"] < 20
    return r if ok else None


def three(xs):
    return " ".join("   -    " if x is None else f"{x:+.5f}" for x in xs)


def v_s(F, f):
    return "GAIN SURVIVES" if F >= 0.0050 and min(f) >= 0.0030 else "GAIN IS TUNING" if F <= 0.0020 else "REDUCED"


def v_m(F, f):
    return "CONTROL BEATS TUNED MUON" if F >= 0.0020 and min(f) >= 0.0010 else "NO GAIN" if F <= 0.0005 else "REDUCED"


def v_r(F, f):
    return "GAIN SURVIVES" if F >= 0.0030 and min(f) >= 0.0015 else "GAIN IS TUNING" if F <= 0.0015 else "REDUCED"


def v_c(F, f):
    return ("SINKSOAP AHEAD" if F >= 0.0015 and min(f) > 0 else "RANK 512 AHEAD" if F <= -0.0015 and max(f) < 0
            else "LEVEL" if abs(F) <= 0.0008 else "UNCLEAR")


def v_rm(F, f):
    return "RANK 512 BEATS TUNED MUON" if F >= 0.0040 and min(f) >= 0.0020 else "NO GAIN" if F <= 0.0010 else "REDUCED"


print("== finals at each arm's chosen cell, seeds 0-4 ==")
fin = {}
for k, runs in ARMS.items():
    rs = [get(n) for n in runs]
    fin[k] = [None if r is None else r["final"] for r in rs]
    cells = " ".join(("FAILED " if n in FAILED else "pending") if f is None else f"{f:.5f}" for n, f in zip(runs, fin[k]))
    have = [f for f in fin[k] if f is not None]
    print(f"  {NAMES[k]:<9} runs {'/'.join(map(str, runs)):<24} {cells}" + (f"   mean {mean(have):.5f} (n={len(have)})" if have else ""))
    for n, r in zip(runs, rs):
        if r is not None and n in NEW and not (r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"]):
            print(f"    CHECK run{n}: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}")

print("\n== R17: seeds 2-4 against the verdict on seeds 0/1 ==")
RULES = [("F_S  = D - S", "D", "S", v_s), ("F_M  = M - D", "M", "D", v_m), ("F_R  = D - R", "D", "R", v_r),
         ("F_C  = R - S", "R", "S", v_c), ("F_RM = M - R", "M", "R", v_rm)]
pending = lambda k: any(f is None and n not in FAILED for n, f in zip(ARMS[k][2:], fin[k][2:]))
for tag, a, b, verdict in RULES:
    old = [x - y for x, y in zip(fin[a][:2], fin[b][:2])]
    v_old = verdict(mean(old), old)
    if pending(a) or pending(b):
        print(f"  {tag}: pending   (seeds 0/1: {mean(old):+.5f} -> {v_old})")
        continue
    new = [None if x is None or y is None else x - y for x, y in zip(fin[a][2:], fin[b][2:])]
    have = [d for d in new if d is not None]
    if not have:
        print(f"  {tag}: no fresh seed left   (seeds 0/1: {mean(old):+.5f} -> {v_old})")
        continue
    F = mean(have)
    v_new = verdict(F, have)
    note = "" if len(have) == 3 else f"  [{len(have)} of 3 seeds: a run failed]"
    print(f"  {tag} = {F:+.5f} (seeds 2-4: {three(new)}) -> {v_new};  seeds 0/1: {mean(old):+.5f} -> {v_old};  "
          f"{'CONFIRMED' if v_new == v_old else 'NOT CONFIRMED'}{note}")

print("\n== paired differences over seeds 0-4, no verdict ==")
for tag, a, b, _ in RULES:
    d = [x - y for x, y in zip(fin[a], fin[b]) if x is not None and y is not None]
    if len(d) < 3:
        print(f"  {tag[7:]}: {len(d)} seeds so far")
        continue
    m = mean(d)
    sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
    print(f"  {tag[7:]}: mean {m:+.5f}  sd {sd:.5f}  se {sd / len(d) ** 0.5:.5f}  n={len(d)}  ({' '.join(f'{x:+.5f}' for x in d)})")

print("\n== R18: the lazy arm at lr 0.056 (runs 207/208) ==")
zr = {lr: [get(n) for n in runs] for lr, runs in Z.items()}
for lr in sorted(Z):
    for n, r in zip(Z[lr], zr[lr]):
        if r is None:
            print(f"  run{n:<4} lazy lr {lr:<6g} " + ("FAILED (entered by hand)" if n in FAILED else "pending"))
        else:
            bad = n in NEW and not (r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"])
            print(f"  run{n:<4} lazy lr {lr:<6g} final {r['final']:.5f} at or below 3.28 from step {r['cross']} steady {r['steady'] * 1e3:.1f}ms node {str(r.get('node'))[-8:]}"
                  + (f"  CHECK: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}" if bad else ""))
d56, s56, rb = [get(n) for n in Z_D], [get(n) for n in Z_S], [get(n) for n in R_BEST]
if any(n in FAILED for n in Z[0.056]):
    print("  a run of the lazy arm at lr 0.056 failed: R18 is not formed")
elif any(r is None for r in zr[0.056] + zr[0.04] + d56 + s56 + rb):
    print("  pending")
else:
    two = lambda xs: " ".join(f"{x:+.5f}" for x in xs)
    gain = [d["final"] - x["final"] for d, x in zip(d56, s56)]
    kept = [d["final"] - z["final"] for d, z in zip(d56, zr[0.056])]
    sh = [k / g for k, g in zip(kept, gain)]
    m = mean(sh)
    v = "KEEPS" if m >= 0.8 and min(sh) >= 0.6 else "LOST" if m <= 0.3 and max(sh) <= 0.5 else "PARTIAL"
    print(f"  a) lr 0.056: D - S {two(gain)}; D - Z {two(kept)}; share {sh[0]:+.2f} {sh[1]:+.2f} mean {m:+.2f} -> {v}")
    zmean = {lr: mean([r["final"] for r in zr[lr]]) for lr in Z}
    zbest = min(Z, key=zmean.get)
    ts = [r["final"] - z["final"] for r, z in zip(rb, zr[zbest])]
    T = mean(ts)
    v = ("LAZY AHEAD" if T >= 0.0015 and min(ts) > 0 else "RANK 512 AHEAD" if T <= -0.0015 and max(ts) < 0
         else "LEVEL" if abs(T) <= 0.0008 else "UNCLEAR")
    print(f"  b) lazy arm: lr 0.04 {zmean[0.04]:.5f}, lr 0.056 {zmean[0.056]:.5f}; Z* at lr {zbest:g};  T_Z = R* - Z* = {T:+.5f} (per seed {two(ts)}) -> {v}")
    dz = [d["final"] - z["final"] for d, z in zip(d56, zr[zbest])]
    print(f"     D* - Z* = {mean(dz):+.5f} (per seed {two(dz)}), no verdict")
    ctl = [r for r in map(get, CONTROL_PATH) if r is not None]
    out, rel = [], []
    for z, d in zip(zr[0.056], d56):
        same = [r["steady"] for r in ctl if r.get("node") == z.get("node")]
        if not same:
            out.append(f"steady {z['steady'] * 1e3:.1f}ms, no control-path run on node {str(z.get('node'))[-8:]}")
            rel.append(None)
            continue
        sc = mean(same)
        over = z["steady"] / sc - 1
        if d["cross"] is None:
            out.append(f"steady {z['steady'] * 1e3:.1f}ms ({over:+.1%}), the control did not reach 3.28")
            rel.append(None)
            continue
        ref = d["cross"] * sc
        if z["cross"] is None:
            out.append(f"steady {z['steady'] * 1e3:.1f}ms ({over:+.1%}), never at or below 3.28")
            rel.append(float("inf"))
            continue
        est = 500 * sc + (z["cross"] - 500) * z["steady"]
        rel.append(est / ref - 1)
        out.append(f"steady {z['steady'] * 1e3:.1f}ms ({over:+.1%} over {sc * 1e3:.1f}ms, {len(same)} control-path runs), "
                   f"cross {z['cross']} vs {d['cross']}, est {est:.0f}s vs {ref:.0f}s ({est / ref - 1:+.1%})")
    v = "n/a" if None in rel else "PAYS" if max(rel) <= -0.02 else "COSTS" if min(rel) >= 0.02 else "TIE"
    print(f"  c) cost at lr 0.056 -> {v}")
    for o in out:
        print(f"       {o}")

"""Pre-set rules R8-R10 for the lr / late-and-lazy batch (runs 116-129). Prints only.

Rules and predictions were written to runs/predictions.md before the runs
were submitted (2026-11-28); this script was committed before any 8-GPU
run of the batch had started. Runs that have not finished print as
pending. All runs: 8 GPUs, 3250 steps, seeds 0/1, weight decay 0.025.
  D(l) no-rescale control at block-matrix lr l    S(l) SinkSOAP at lr l
       l = 0.028: 116/117   0.04: 105/106   0.056: 118/119
       l = 0.028: 120/121   0.04: 73/74     0.056: 122/123
  ON500 control's update to step 500, then SinkSOAP (124/125)
  Z10 / Z50  the same with the eigenbases refreshed every 10 / 50 steps
             (126/127, 128/129)

R8  tuned gain T = min_l mean_s D(l) - min_l mean_s S(l); t_s the same
    difference per seed at the two chosen lrs.
      GAIN SURVIVES  T >= 0.0050 and t_s >= 0.0030 at both seeds
      GAIN IS LR     T <= 0.0020
      otherwise REDUCED.
    An arm's bracket is CLOSED if its best lr is 0.04 or the best edge
    beats 0.04 by less than 0.0010; otherwise OPEN, and the verdict is
    provisional until that arm has run one grid step further.
R9  share_s = (D_s - arm_s) / (D_s - S_s) at lr 0.04, arm = ON500.
      KEEPS  mean >= 0.8 and both seeds >= 0.6
      LOST   mean <= 0.3 and both seeds <= 0.5
      otherwise PARTIAL.           (the thresholds of R5)
R10 the same statistic and thresholds for Z10 and Z50.
    Cost: steady = slope of train time over steps 1000-3250 (all inside
    the window); overhead = steady / steady of control-path runs on the
    same node - 1. Time to 3.28, compile noise removed:
      est = 500 * steady_control + (cross - 500) * steady_arm
    against cross_D * steady_control for the control at the same seed.
      PAYS  est lower by >= 2% at both seeds    COSTS  higher by >= 2% at both
      otherwise TIE.
Sanity (a flag, not a gate): before step 500 the arms 124-129 run the
control's code, so their val loss at steps 125-500 should be within
0.015 of the control's at the same seed.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

LRS = (0.028, 0.04, 0.056)
D = {0.028: [116, 117], 0.04: [105, 106], 0.056: [118, 119]}
S = {0.028: [120, 121], 0.04: [73, 74], 0.056: [122, 123]}
ON500, Z10, Z50 = [124, 125], [126, 127], [128, 129]
CONTROL_PATH = [105, 106, 107, 116, 117, 118, 119]       # runs whose step is the control's, at any lr
mean = lambda xs: sum(xs) / len(xs)


def get(n):
    """Parsed run if it reached its last step with a finite loss, else None."""
    try:
        r = parse(n)
    except Exception:
        return None
    ok = r and r.get("last") == r.get("steps") and r["final"] == r["final"] and r["final"] < 20
    return r if ok else None


def have(*groups):
    runs = [get(n) for g in groups for n in g]
    return None if any(r is None for r in runs) else runs


def fmt(xs, p=5):
    return " ".join(f"{x:+.{p}f}" for x in xs)


print("== runs of the batch ==")
LABELS = ([(f"D lr {l}", D[l]) for l in (0.028, 0.056)] + [(f"S lr {l}", S[l]) for l in (0.028, 0.056)]
          + [("ON500", ON500), ("Z10", Z10), ("Z50", Z50)])
for label, runs in LABELS:
    for n in runs:
        r = get(n)
        if r is None:
            print(f"  run{n:<4} {label:<10} pending")
        else:
            print(f"  run{n:<4} {label:<10} final {r['final']:.5f} cross {r['cross']} train {r['train_time']:.0f}s "
                  f"steady {r['steady'] * 1e3:.1f}ms node {str(r.get('node'))[-8:]}"
                  + ("" if r.get("code_ok") and r.get("preflight") and r.get("done_marker") and not r["flags"]
                     else f"  CHECK: code {r.get('code_ok')} preflight {r.get('preflight')} done {r.get('done_marker')} flags {r['flags']}"))

print("\n== R8: learning-rate check, final val loss, seeds 0/1 ==")
d = {l: have(D[l]) for l in LRS}
s = {l: have(S[l]) for l in LRS}
for label, arm in (("control ", d), ("SinkSOAP", s)):
    print(f"  {label} " + "   ".join(f"lr {l}: " + ("pending" if arm[l] is None else
                                                      " ".join(f"{r['final']:.5f}" for r in arm[l]) + f" (mean {mean([r['final'] for r in arm[l]]):.5f})")
                                     for l in LRS))
if any(d[l] is None or s[l] is None for l in LRS):
    print("  pending")
else:
    db = {l: mean([r["final"] for r in d[l]]) for l in LRS}
    sb = {l: mean([r["final"] for r in s[l]]) for l in LRS}
    lD, lS = min(LRS, key=db.get), min(LRS, key=sb.get)
    T = db[lD] - sb[lS]
    ts = [x["final"] - y["final"] for x, y in zip(d[lD], s[lS])]
    v = "GAIN SURVIVES" if T >= 0.0050 and min(ts) >= 0.0030 else "GAIN IS LR" if T <= 0.0020 else "REDUCED"

    def bracket(b):
        best = min(LRS, key=b.get)
        return "CLOSED" if best == 0.04 or b[0.04] - b[best] < 0.0010 else f"OPEN at {best}"

    bD, bS = bracket(db), bracket(sb)
    print(f"  best lr: control {lD}, SinkSOAP {lS}   tuned gain T {T:+.5f} (per seed {fmt(ts)}) -> {v}"
          + ("" if bD == bS == "CLOSED" else "  PROVISIONAL"))
    print(f"  bracket: control {bD} (edges minus 0.04: {db[0.028] - db[0.04]:+.5f} {db[0.056] - db[0.04]:+.5f}); "
          f"SinkSOAP {bS} ({sb[0.028] - sb[0.04]:+.5f} {sb[0.056] - sb[0.04]:+.5f})")
    print("  gain at the same lr, D(l) - S(l): " + "   ".join(
        f"lr {l}: {fmt([x['final'] - y['final'] for x, y in zip(d[l], s[l])])} (mean {db[l] - sb[l]:+.5f})" for l in LRS))

print("\n== R9 / R10: SinkSOAP from step 500, every step and lazy; share = (D - arm) / (D - S), seeds 0/1 ==")
base = have(D[0.04], S[0.04])
shares = {}
if base is None:
    print("  pending (reference runs missing)")
else:
    d0, s0 = base[:2], base[2:]
    gain = [x["final"] - y["final"] for x, y in zip(d0, s0)]
    print(f"  D - S at lr 0.04: {fmt(gain)}")
    for rule, label, grp in (("R9 ", "ON500", ON500), ("R10", "Z10", Z10), ("R10", "Z50", Z50)):
        g = have(grp)
        if g is None:
            print(f"  {rule} {label:<6} pending")
            continue
        sh = [(x["final"] - y["final"]) / gn for x, y, gn in zip(d0, g, gain)]
        m = mean(sh)
        v = "KEEPS" if m >= 0.8 and min(sh) >= 0.6 else "LOST" if m <= 0.3 and max(sh) <= 0.5 else "PARTIAL"
        sane = max(abs(x["vals"][t] - y["vals"][t]) for x, y in zip(g, d0) for t in (125, 250, 375, 500))
        shares[label] = m
        finals = " ".join("%.5f" % r["final"] for r in g)
        print(f"  {rule} {label:<6} final {finals}  share {fmt(sh, 2)} mean {m:+.2f} -> {v}"
              f"; max |arm - D| at steps 125-500: {sane:.4f} (band 0.015)")
    if "ON500" in shares and shares["ON500"] >= 0.5:
        for label in ("Z10", "Z50"):
            if label in shares:
                print(f"  {label}: share kept relative to ON500 (seed means): {shares[label] / shares['ON500']:.2f}")

    print("\n== R10 cost: steady step time and time to 3.28 ==")
    ctl = [r for r in map(get, CONTROL_PATH) if r is not None]
    for label, grp in (("ON500", ON500), ("Z10", Z10), ("Z50", Z50)):
        g = have(grp)
        if g is None:
            print(f"  {label:<6} pending")
            continue
        out, verdicts = [], []
        for x, dd in zip(g, d0):
            same = [r["steady"] for r in ctl if r.get("node") == x.get("node")]
            if not same:
                out.append(f"steady {x['steady'] * 1e3:.1f}ms, no control-path run on node {str(x.get('node'))[-8:]}")
                verdicts.append(None)
                continue
            sc = mean(same)
            over = x["steady"] / sc - 1
            if x["cross"] is None or dd["cross"] is None:
                out.append(f"steady {x['steady'] * 1e3:.1f}ms ({over:+.1%}), no crossing")
                verdicts.append(None)
                continue
            est = 500 * sc + (x["cross"] - 500) * x["steady"]
            ref = dd["cross"] * sc
            verdicts.append(est / ref - 1)
            out.append(f"steady {x['steady'] * 1e3:.1f}ms ({over:+.1%} over {sc * 1e3:.1f}ms, {len(same)} control-path runs), "
                       f"cross {x['cross']} vs {dd['cross']}, est {est:.0f}s vs {ref:.0f}s ({est / ref - 1:+.1%})")
        v = ("n/a" if None in verdicts else "PAYS" if max(verdicts) <= -0.02 else "COSTS" if min(verdicts) >= 0.02 else "TIE")
        print(f"  {label:<6} -> {v}")
        for o in out:
            print(f"         {o}")

"""Pre-set rules R4-R7 for the head-start batch (runs 97-113). Prints only.

Rules and predictions were written to runs/predictions.md before the runs
were submitted (2026-11-25); this script was committed before any 8-GPU
run of the batch had started. Runs that have not finished print as
pending. Notation, final val loss at seed s:
  C old control (57/58/64)      D control without the rescale (105-107)
  S SinkSOAP (73/74/75)         A_K SinkSOAP to step K, then D's update
  B D's update to step 1250, then SinkSOAP
Lead L(t) of an arm over a reference: lead_over_training_scratch.py.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse
from lead_over_training_scratch import lead

C, D, S = [57, 58, 64], [105, 106, 107], [73, 74, 75]
A = {250: [97, 98], 500: [99, 100], 1250: [101, 102]}
B = [103, 104]
M2, D2, S2 = [108, 109], [110, 111], [112, 113]
MUON = [22, 24, 61]
mean = lambda xs: sum(xs) / len(xs)


def get(n):
    """Parsed run if it reached its last step, else None."""
    try:
        r = parse(n)
    except Exception:
        return None
    return r if r and r.get("last") == r.get("steps") else None


def have(*groups):
    runs = [get(n) for g in groups for n in g]
    return None if any(r is None for r in runs) else runs


def fmt(xs, p=5):
    return " ".join(f"{x:+.{p}f}" for x in xs)


def end_lead(arms, refs):
    """Mean lead over checkpoints with 0.85 T <= t <= 0.95 T, per seed pair; skips checkpoints
    where the reference never reaches the arm's loss."""
    out = []
    for a, r in zip(arms, refs):
        T = a["steps"]
        ls = [lead(a, r, t) for t in sorted(a["vals"]) if 0.85 * T <= t <= 0.95 * T]
        ls = [l for l in ls if l is not None]
        out.append(mean(ls) if ls else None)
    return out


def t90(arms, refs, target):
    """First checkpoint where the seed-mean lead reaches 0.9 x target."""
    for t in sorted(arms[0]["vals"]):
        if t == 0:
            continue
        ls = [lead(a, r, t) for a, r in zip(arms, refs)]
        if all(l is not None for l in ls) and mean(ls) >= 0.9 * target:
            return t
    return None


print("== runs of the batch ==")
for label, runs in (("A250", A[250]), ("A500", A[500]), ("A1250", A[1250]), ("B1250", B), ("D", D), ("Muon 6500", M2),
                    ("D 6500", D2), ("S 6500", S2)):
    for n in runs:
        r = get(n)
        print(f"  run{n:<4} {label:<10} " + ("pending" if r is None else
              f"final {r['final']:.5f} cross {r['cross']} train {r['train_time']:.0f}s steady {r['steady']*1e3:.1f}ms node {str(r.get('node'))[-8:]}"))

print("\n== R4: baseline repair, delta = C - D (3 seeds) ==")
runs = have(C, D)
if runs is None:
    print("  pending")
else:
    c, d = runs[:3], runs[3:]
    delta = [x["final"] - y["final"] for x, y in zip(c, d)]
    m = mean(delta)
    v = ("REPAIR HELPS" if m >= 0.0015 and min(delta) > 0 else "NO EFFECT" if abs(m) < 0.001 else
         "REPAIR HURTS" if m <= -0.0015 and max(delta) < 0 else "UNRESOLVED")
    print(f"  delta {fmt(delta)}  mean {m:+.5f} -> {v}")
    at125 = [r["vals"][125] for r in d[:2]]
    print(f"  D at step 125 (s0, s1): {at125[0]:.4f} {at125[1]:.4f}  in [4.60, 4.69]: {all(4.60 <= x <= 4.69 for x in at125)}")

print("\n== R5: switch-off, retained(K) = (D - A_K) / (D - S), seeds 0/1 ==")
base = have(D[:2], S[:2])
if base is None:
    print("  pending (needs D)")
else:
    d, s = base[:2], base[2:]
    gain = [x["final"] - y["final"] for x, y in zip(d, s)]
    ok = min(gain) >= 0.003
    print(f"  precondition D - S {fmt(gain)}  " + ("MET" if ok else "NOT MET (R5 and R6 not read)"))
    Lend = end_lead(s, d)
    print("  lead of S over D, end (0.85T-0.95T): " + " ".join("n/a" if l is None else f"{l:.0f}" for l in Lend))
    for K, runs in A.items():
        a = have(runs)
        if a is None:
            print(f"  K={K}: pending")
            continue
        ret = [(x["final"] - y["final"]) / g for x, y, g in zip(d, a, gain)]
        m = mean(ret)
        v = "HEAD START" if m >= 0.8 and min(ret) >= 0.6 else "LOST" if m <= 0.3 and max(ret) <= 0.5 else "PARTIAL"
        LK = [lead(x, y, K) for x, y in zip(s, d)]
        pred = [None if (l is None or e in (None, 0)) else l / e for l, e in zip(LK, Lend)]
        sane = max(abs(x["vals"][t] - y["vals"][t]) for x, y in zip(a, s) for t in x["vals"] if 0 < t <= K)
        print(f"  K={K}: retained {fmt(ret, 2)} mean {m:+.2f} -> {v}{'' if ok else ' (precondition not met)'};"
              f" head-start prediction L(K)/L(end) " + " ".join("n/a" if q is None else f"{q:.2f}" for q in pred)
              + f"; max |A - S| up to step {K}: {sane:.4f} (band 0.01)")

print("\n== R6: switch-on at 1250, gain_late = (D - B) / (D - S), seeds 0/1 ==")
b = have(B)
if base is None or b is None:
    print("  pending")
else:
    gl = [(x["final"] - y["final"]) / g for x, y, g in zip(d, b, gain)]
    m = mean(gl)
    v = "LATE GAIN" if m >= 0.6 and min(gl) >= 0.4 else "NO LATE GAIN" if m <= 0.2 and max(gl) <= 0.35 else "PARTIAL"
    sane = max(abs(x["vals"][t] - y["vals"][t]) for x, y in zip(b, d) for t in x["vals"] if 0 < t <= 1250)
    print(f"  gain_late {fmt(gl, 2)} mean {m:+.2f} -> {v}; max |B - D| up to step 1250: {sane:.4f} (band 0.005)")

print("\n== R7: twice the steps, lead of SinkSOAP over D, seeds 0/1 ==")
long_, short = have(S2, D2), have(S[:2], D[:2])
if long_ is None or short is None:
    print("  pending")
else:
    e2, e1 = end_lead(long_[:2], long_[2:]), end_lead(short[:2], short[2:])
    if any(x is None for x in e2 + e1):
        print(f"  end lead undefined at some seed: 6500 {e2}  3250 {e1}")
    else:
        rho = mean(e2) / mean(e1)
        v = "FIXED HEAD START" if rho <= 1.3 else "SUSTAINED" if rho >= 1.7 else "IN BETWEEN"
        ta, tb = t90(long_[:2], long_[2:], mean(e2)), t90(short[:2], short[2:], mean(e1))
        lock = ("n/a" if not ta or not tb else "PHASE-LOCKED" if ta / tb >= 1.6 else "TIME-LOCKED" if ta / tb <= 1.25 else "UNCLEAR")
        print(f"  end lead 6500: {e2[0]:.0f} {e2[1]:.0f}   3250: {e1[0]:.0f} {e1[1]:.0f}   rho {rho:.2f} -> {v}")
        print(f"  t90 6500: {ta}   3250: {tb}   -> {lock}")
        print("  final D - S at 6500: " + fmt([x["final"] - y["final"] for x, y in zip(long_[2:], long_[:2])])
              + "   at 3250: " + fmt([x["final"] - y["final"] for x, y in zip(short[2:], short[:2])]))
m2 = have(M2)
if m2 is not None:
    for label, grp in (("D", D2), ("SinkSOAP", S2)):
        g = have(grp)
        if g is not None:
            print(f"  6500 steps, {label} over Muon: end lead " + " ".join("n/a" if l is None else f"{l:.0f}" for l in end_lead(g, m2))
                  + "  final Muon - arm " + fmt([x["final"] - y["final"] for x, y in zip(m2, g)]))
    print("  Muon final at 6500: " + " ".join(f"{r['final']:.5f}" for r in m2) + "  (predicted 3.215-3.245)")

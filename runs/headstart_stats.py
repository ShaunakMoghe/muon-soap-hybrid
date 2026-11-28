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

# ---------------------------------------------------------------------------
# Added 2026-11-28, after runs 97-107 and 110/111 had finished. Descriptive:
# nothing below was fixed in advance, and no verdict above depends on it.
# ---------------------------------------------------------------------------
import contextlib, io, re

with contextlib.redirect_stdout(io.StringIO()):          # the module prints its own tables on import
    from rank_normuon_stats import stats, ARMS
CPS = (125, 250, 375, 500, 625, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250)
MCH = [39, 40]                                           # Muon at the same lr/wd, seeds 0/1

if base is not None and b is not None and have(A[1250]) is not None:
    a1250 = have(A[1250])
    ret = [(x["final"] - y["final"]) / g for x, y, g in zip(d, a1250, gain)]
    print("\n== added after the runs: do the two halves add? retained(1250) + gain_late, seeds 0/1 ==")
    print("  " + " ".join(f"{r + g_:+.2f}" for r, g_ in zip(ret, gl)) + f"   mean {mean(ret) + mean(gl):+.2f}")

if base is not None:
    print("\n== added after the runs: val loss minus D at the same step, mean of seeds 0/1 ==")
    print("  step      " + " ".join(f"{t:>7}" for t in CPS))
    for label, grp in (("S", S[:2]), ("A250", A[250]), ("A500", A[500]), ("A1250", A[1250]), ("B1250", B), ("C", C[:2])):
        g = have(grp)
        if g is not None:
            print(f"  {label:<9} " + " ".join(f"{mean([x['vals'][t] - y['vals'][t] for x, y in zip(g, d)]):+7.4f}" for t in CPS))
    print("\n== added after the runs: lead in steps over D, mean of seeds 0/1 ==")
    LT = (250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000)
    print("  step      " + " ".join(f"{t:>7}" for t in LT))
    for label, grp in (("S", S[:2]), ("r512", ARMS["r512"][:2]), ("A250", A[250]), ("A500", A[500]), ("A1250", A[1250]), ("B1250", B), ("C", C[:2])):
        g = have(grp)
        if g is not None:
            ls = [[lead(x, y, t) for x, y in zip(g, d)] for t in LT]
            print(f"  {label:<9} " + " ".join("      -" if None in l else f"{mean(l):7.0f}" for l in ls))

d3 = have(D)
if d3 is not None:
    print("\n== added after the runs: gains against D, 3 seeds (R1's statistic; R1 itself was set against C) ==")
    fd = [r["final"] for r in d3]
    for label, grp in (("r32", ARMS["r32"]), ("r256", ARMS["r256"]), ("r512", ARMS["r512"]), ("SinkSOAP", S), ("C", C), ("Muon own lr/wd", MUON)):
        x = [r["final"] for r in have(grp)]
        dd = [p - q for p, q in zip(fd, x)]
        m, sd, se, t, p, (lo, hi) = stats(dd)
        print(f"  D - {label:<15} {fmt(dd)}  mean {m:+.5f}  t {t:+6.2f}  p {p:.4f}  95% CI [{lo:+.5f}, {hi:+.5f}]")
    mu = [r["final"] for r in have(MCH)]
    n0 = [p - q for p, q in zip(mu, fd[:2])]
    print("\n== added after the runs: NorMuon's gain by rank with repaired rank-0 cells, seeds 0/1 ==")
    print("   (rank 0, NorMuon off = Muon at the same lr/wd; rank 0, NorMuon on = D)")
    print(f"  N(0)    = Muon - D          {fmt(n0)}  mean {mean(n0):+.5f}")
    for r, on, off in (("32", "r32", "r32_off"), ("512", "r512", "r512_off"), ("full", "sink", "sink_off")):
        nr = [have([a_])[0]["final"] - have([b_])[0]["final"] for a_, b_ in zip(ARMS[off][:2], ARMS[on][:2])]
        inter = [p - q for p, q in zip(n0, nr)]
        print(f"  N({r:<4}) = {off:<9}- {on:<6} {fmt(nr)}  mean {mean(nr):+.5f}   I({r}) = N(0) - N({r}) {fmt(inter)}  mean {mean(inter):+.5f}")

VALRE = re.compile(r"^step:(\d+)/(\d+) val_loss:([\d.]+) train_time:([\d.]+)s", re.M)
d2 = have(D2)
if d2 is not None and have(S2) is None:
    first = []
    for n, name in ((112, "run112_sinksoap_6500_s0"), (113, "run113_sinksoap_6500_s1")):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name, "stdout_attempt1_step3800.log")
        vals = {int(m[1]): float(m[3]) for m in VALRE.finditer(open(path, errors="replace").read())} if os.path.exists(path) else {}
        first.append({"vals": vals, "steps": 6500})
    if all(f["vals"] for f in first):
        LT = (250, 500, 1000, 1250, 1500, 2000, 2500, 3000, 3250, 3500, 3750)
        print("\n== added after the runs, PARTIAL: SinkSOAP at 6500 steps from the first attempts (stopped at step 3800) over D ==")
        print("  step               " + " ".join(f"{t:>7}" for t in LT))
        ls = [[lead(x, y, t) for x, y in zip(first, d2)] for t in LT]
        print("  lead in steps      " + " ".join("      -" if None in l else f"{mean(l):7.0f}" for l in ls))
        print("  loss gap D - S     " + " ".join(f"{mean([y['vals'][t] - x['vals'][t] for x, y in zip(first, d2)]):+7.4f}" for t in LT))
        if base is not None:
            LS = tuple(t for t in LT if t <= 3250)
            print("  3250 steps: gap    " + " ".join(f"{mean([y['vals'][t] - x['vals'][t] for x, y in zip(s, d)]):+7.4f}" for t in LS))

# ---------------------------------------------------------------------------
# Added 2026-11-28, after runs 108, 109, 112, 113 had finished. Descriptive:
# nothing below was fixed in advance, and no verdict above depends on it.
# ---------------------------------------------------------------------------
long_, short, m2, m1 = have(S2, D2), have(S[:2], D[:2]), have(M2), have(MUON[:2])
if long_ is not None and short is not None:
    s2, dl, s1, ds = long_[:2], long_[2:], short[:2], short[2:]
    e2, e1 = end_lead(s2, dl), end_lead(s1, ds)
    print("\n== added after the runs: R7 in detail, SinkSOAP over D, seeds 0/1 ==")
    print(f"  rho per seed {e2[0] / e1[0]:.2f} {e2[1] / e1[1]:.2f}   ratio of seed means {mean(e2) / mean(e1):.3f}"
          f"   end lead as a share of the run: {100 * mean(e1) / 3250:.2f}% -> {100 * mean(e2) / 6500:.2f}%")

    def grid_lead(arms, refs):
        """End lead on the 125-step checkpoints only. The last tenth of a run is validated every
        25 steps, so the pre-set window gives 0.90-0.95 T most of the weight."""
        out = []
        for a, r in zip(arms, refs):
            T = a["steps"]
            out.append(mean([lead(a, r, t) for t in sorted(a["vals"]) if 0.85 * T <= t <= 0.95 * T and t % 125 == 0]))
        return out

    g2, g1 = grid_lead(s2, dl), grid_lead(s1, ds)
    print(f"  on the 125-step checkpoints only: end lead 6500: {g2[0]:.0f} {g2[1]:.0f}   3250: {g1[0]:.0f} {g1[1]:.0f}"
          f"   rho {mean(g2) / mean(g1):.2f}   t90 6500: {t90(s2, dl, mean(g2))}   3250: {t90(s1, ds, mean(g1))}")
    print("  the 3250-step lead around its t90 (0.9 x end lead = " + f"{0.9 * mean(e1):.1f}): "
          + " ".join(f"{t}:{mean([lead(a, r, t) for a, r in zip(s1, ds)]):.1f}" for t in (1250, 1500, 1625, 1750, 2000, 2125, 2250)))
    WIN = ((250, 500), (625, 875), (1000, 1875), (2000, 2750), (2875, 3250), (3375, 4750), (4875, 5750), (5875, 6250))
    print("  mean over the 125-step checkpoints of a window: loss gap D - SinkSOAP (seed 0, seed 1, mean) and lead in steps")
    print("  (lead: checkpoints up to 0.95 T only; the cooldown starts at step 1950 / 975)")
    print("  steps         6500-step runs                      3250-step runs")
    for lo, hi in WIN:
        cells = []
        for arms, refs in ((s2, dl), (s1, ds)):
            T = arms[0]["steps"]
            cps = [t for t in range(lo, hi + 1, 125) if t <= T]
            if not cps:
                cells.append("")
                continue
            gaps = [mean([r["vals"][t] - a["vals"][t] for t in cps]) for a, r in zip(arms, refs)]
            ls = [lead(a, r, t) for t in cps if t <= 0.95 * T for a, r in zip(arms, refs)]
            ls = [l for l in ls if l is not None]
            cells.append(f"{gaps[0]:+.4f} {gaps[1]:+.4f} {mean(gaps):+.4f}  " + (f"{mean(ls):4.0f}" if ls else "   -"))
        print(f"  {lo:>4}-{hi:<6}  " + "       ".join(cells))
    print("  final         " + "       ".join(
        " ".join(f"{r['final'] - a['final']:+.4f}" for a, r in zip(arms, refs)) + f" {mean([r['final'] - a['final'] for a, r in zip(arms, refs)]):+.4f}     -"
        for arms, refs in ((s2, dl), (s1, ds))))
    if m2 is not None and m1 is not None:
        print("  final val loss differences, seeds 0/1 (Muon at its own lr/wd):")
        print("                       3250 steps                          6500 steps")
        for label, (a1, b1), (a2, b2) in (("Muon - D", (m1, ds), (m2, dl)), ("D - SinkSOAP", (ds, s1), (dl, s2)),
                                          ("Muon - SinkSOAP", (m1, s1), (m2, s2))):
            x1 = [p["final"] - q["final"] for p, q in zip(a1, b1)]
            x2 = [p["final"] - q["final"] for p, q in zip(a2, b2)]
            print(f"    {label:<16} {fmt(x1)}  mean {mean(x1):+.5f}     {fmt(x2)}  mean {mean(x2):+.5f}")
        for label, a1, a2 in (("D", ds, dl), ("SinkSOAP", s1, s2)):
            x1, x2 = end_lead(a1, m1), end_lead(a2, m2)
            print(f"    end lead over Muon, {label:<9} 3250: {x1[0]:.0f} {x1[1]:.0f}   6500: {x2[0]:.0f} {x2[1]:.0f}"
                  f"   ratio of seed means {mean(x2) / mean(x1):.2f}")
        mean_f = lambda g: mean([r["final"] for r in g])
        print(f"    mean final, seeds 0/1: Muon {mean_f(m1):.4f} -> {mean_f(m2):.4f}   D {mean_f(ds):.4f} -> {mean_f(dl):.4f}"
              f"   SinkSOAP {mean_f(s1):.4f} -> {mean_f(s2):.4f}")

    print("\n== added after the runs: how well a run repeats (val loss, same script and seed) ==")
    print("  first attempts (stopped at step 3800) against the reruns, max |difference| at steps 125-875 / 1000-3750:")
    for n, name in ((108, "run108_muon_6500_s0"), (109, "run109_muon_6500_s1"), (112, "run112_sinksoap_6500_s0"), (113, "run113_sinksoap_6500_s1")):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name, "stdout_attempt1_step3800.log")
        r = get(n)
        if r is None or not os.path.exists(path):
            continue
        a = {int(m[1]): float(m[3]) for m in VALRE.finditer(open(path, errors="replace").read())}
        dif = {t: abs(r["vals"][t] - a[t]) for t in a if t in r["vals"] and t > 0}
        late = [v for t, v in dif.items() if t >= 1000]
        print(f"    run{n}: {max(v for t, v in dif.items() if t < 1000):.4f} / {max(late):.4f}   (rms from step 1000: {(sum(v * v for v in late) / len(late)) ** 0.5:.4f})")
    print("  3250-step against 6500-step run of the same arm and seed, same lr up to step 975: max |difference| at steps 125-875:")
    pairs = (("Muon", MUON[:2], M2), ("D", D[:2], D2), ("SinkSOAP", S[:2], S2))
    print("    " + "   ".join(f"{label} " + " ".join(f"{max(abs(get(q)['vals'][t] - get(p)['vals'][t]) for t in range(125, 876, 125)):.4f}"
                                                   for p, q in zip(sh, lg)) for label, sh, lg in pairs if have(sh, lg) is not None))

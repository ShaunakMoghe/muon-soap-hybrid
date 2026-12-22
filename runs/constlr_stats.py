"""Pre-set rule R19 for the constant-lr switch test (runs 209-220, 12 x 768). Prints only.

This rule file is committed before submission; personal predictions are kept in
gitignored working notes (runs/predictions.md). All runs: 8 GPUs, 3250 steps,
seeds 0/1/2, block-matrix lr 0.04 / wd 0.025, identical to runs 101-107 and
73-75 except cooldown_frac=0.0 (flat lr throughout instead of linear cooldown
from step 975). Source check: research_stack/test_variant_math_cpu.py
(test_sources_constlr).

Why R19. Under the Track-3 schedule (cooldown from step 975), switching SinkSOAP
off at step 500 keeps 0% of the gain, off at step 1250 keeps 36%, and on at step
1250 earns 68% (Sec. 2.6). Because the lr cools from step 975, "late" largely
coincides with cooldown. Running the exact same step-1250 switches at constant lr
separates non-persistence ("curvature is rented, not bought") from a cooldown-only
effect.

Arms (seeds 0, 1, 2):
    D   control (no-rescale) const-lr           209, 210, 211
    S   SinkSOAP const-lr                       212, 213, 214
    Off SinkSOAP to step 1250, then control     215, 216, 217
    On  control to step 1250, then SinkSOAP     218, 219, 220

Primary endpoint L(arm, s): mean val_loss over the 11 validation checkpoints in
steps [3000, 3250] (every 25 steps), to average out single-step oscillation at
constant lr. Single-step val_loss at step 3250 is printed alongside as a check.

R19 a) Precondition: mean(D - S) >= 0.0040 and D_s - S_s > 0 at all three seeds;
       otherwise VOID (no full-rank gain at constant lr to partition).
    b) Shares per seed s:
         share_off_s = (D_s - Off_s) / (D_s - S_s)
         share_on_s  = (D_s - On_s)  / (D_s - S_s)
       Off@1250 thresholds (matching R5, all three seeds):
         HEAD START  mean >= 0.80 and min >= 0.60
         LOST        mean <= 0.30 and max <= 0.50
         else PARTIAL    (under cooldown: 0.36, partial).
       On@1250 thresholds (matching R6, all three seeds):
         LATE GAIN    mean >= 0.60 and min >= 0.40
         NO LATE GAIN mean <= 0.25 and max <= 0.40
         else PARTIAL    (under cooldown: 0.68, late gain).
    c) Joint reading:
         RENTED AT CONSTANT LR       mean share_off <= 0.50 and On@1250 is LATE GAIN
         PERSISTENT AT CONSTANT LR   Off@1250 is HEAD START
         COOLDOWN-SPECIFIC           VOID or On@1250 is NO LATE GAIN
         else MIXED
    d) Pre-switch sanity check (steps 250-1250):
         |Off - S| <= 0.015 and |On - D| <= 0.015 per seed.
    e) Strict node check: every parsed run must report a non-None node (no silent
       cross-node pooling).
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

ARMS = {
    "D":   [209, 210, 211],
    "S":   [212, 213, 214],
    "Off": [215, 216, 217],
    "On":  [218, 219, 220],
}
WINDOW = list(range(3000, 3251, 25))
FAILED = []
mean = lambda xs: sum(xs) / len(xs)


def get(n):
    if n in FAILED:
        return None
    try:
        r = parse(n)
    except Exception:
        return None
    ok = r and r.get("last") == r.get("steps") == 3250 and r["final"] == r["final"] and r["final"] < 20
    return r if ok else None


def tail_mean(r):
    vals = [r["vals"][s] for s in WINDOW if s in r["vals"]]
    assert len(vals) == len(WINDOW), f"run {r['run']} missing tail checkpoints: {len(vals)}/{len(WINDOW)}"
    return mean(vals)


def evaluate(data):
    """Evaluate R19 from dict arm -> [L_s0, L_s1, L_s2]."""
    D, S, Off, On = data["D"], data["S"], data["Off"], data["On"]
    gaps = [d - s for d, s in zip(D, S)]
    g_mean = mean(gaps)
    if g_mean < 0.0040 or min(gaps) <= 0:
        return dict(gaps=gaps, g_mean=g_mean, void=True, v_off="VOID", v_on="VOID",
                    joint="COOLDOWN-SPECIFIC", sh_off=None, sh_on=None)
    sh_off = [(d - o) / g for d, o, g in zip(D, Off, gaps)]
    sh_on = [(d - o) / g for d, o, g in zip(D, On, gaps)]
    mo, mn = mean(sh_off), mean(sh_on)
    v_off = ("HEAD START" if mo >= 0.80 and min(sh_off) >= 0.60
             else "LOST" if mo <= 0.30 and max(sh_off) <= 0.50 else "PARTIAL")
    v_on = ("LATE GAIN" if mn >= 0.60 and min(sh_on) >= 0.40
            else "NO LATE GAIN" if mn <= 0.25 and max(sh_on) <= 0.40 else "PARTIAL")
    if v_off == "HEAD START":
        joint = "PERSISTENT AT CONSTANT LR"
    elif v_on == "NO LATE GAIN":
        joint = "COOLDOWN-SPECIFIC"
    elif mo <= 0.50 and v_on == "LATE GAIN":
        joint = "RENTED AT CONSTANT LR"
    else:
        joint = "MIXED"
    return dict(gaps=gaps, g_mean=g_mean, void=False, sh_off=sh_off, sh_on=sh_on,
                mo=mo, mn=mn, v_off=v_off, v_on=v_on, joint=joint)


def main():
    runs = {k: [get(n) for n in ns] for k, ns in ARMS.items()}
    print("== R19 runs (12 x 768, constant lr 0.04, wd 0.025) ==")
    for k in ("D", "S", "Off", "On"):
        for s, (n, r) in enumerate(zip(ARMS[k], runs[k])):
            if r is None:
                print(f"  run{n}  {k:<3} s{s}  pending")
            else:
                assert r.get("node") is not None, f"run{n} missing node"
                tm = tail_mean(r)
                print(f"  run{n}  {k:<3} s{s}  tail3000-3250 {tm:.5f}  val3250 {r['final']:.5f}  steady {r['steady']*1e3:.1f}ms  node {r['node'][-8:]}")
    if any(r is None for rs in runs.values() for r in rs):
        print("\n== R19 verdict: pending ==")
        return

    for label, metric in (("PRIMARY (mean steps 3000-3250)", tail_mean),
                          ("CHECK (single step 3250)", lambda r: r["final"])):
        data = {k: [metric(r) for r in rs] for k, rs in runs.items()}
        res = evaluate(data)
        print(f"\n== R19 {label} ==")
        for k in ("D", "S", "Off", "On"):
            xs = data[k]
            print(f"  {k:<3}: {' '.join(f'{x:.5f}' for x in xs)}  (mean {mean(xs):.5f})")
        print(f"  D - S: {' '.join(f'{x:+.5f}' for x in res['gaps'])}  (mean {res['g_mean']:+.5f})")
        if res["void"]:
            print(f"  VOID -> joint: {res['joint']}")
        else:
            print(f"  Off@1250 share: {' '.join(f'{x:+.2f}' for x in res['sh_off'])}  (mean {res['mo']:+.2f}) -> {res['v_off']}")
            print(f"  On@1250  share: {' '.join(f'{x:+.2f}' for x in res['sh_on'])}  (mean {res['mn']:+.2f}) -> {res['v_on']}")
            print(f"  Sum of shares:  {res['mo'] + res['mn']:+.2f}")
            print(f"  JOINT VERDICT:  {res['joint']}")

    print("\n== Pre-switch sanity (max |diff| over steps 250-1250, band 0.015) ==")
    pre = [250, 375, 500, 625, 750, 875, 1000, 1125, 1250]
    for s in range(3):
        doff = max(abs(runs["Off"][s]["vals"][t] - runs["S"][s]["vals"][t]) for t in pre if t in runs["Off"][s]["vals"])
        don = max(abs(runs["On"][s]["vals"][t] - runs["D"][s]["vals"][t]) for t in pre if t in runs["On"][s]["vals"])
        print(f"  s{s}: max|Off - S| = {doff:.5f} ({'OK' if doff <= 0.015 else 'CHECK'}),  max|On - D| = {don:.5f} ({'OK' if don <= 0.015 else 'CHECK'})")

    print("\n== Trajectory: arm - D (seed mean) ==")
    steps = [125, 250, 500, 1000, 1250, 1500, 2000, 2500, 3000, 3250]
    print("  step  " + " ".join(f"{t:>7d}" for t in steps))
    for k in ("S", "Off", "On"):
        row = [mean([runs[k][s]["vals"][t] - runs["D"][s]["vals"][t] for s in range(3)]) for t in steps]
        print(f"  {k:<4}  " + " ".join(f"{x:+7.4f}" for x in row))


if __name__ == "__main__":
    main()

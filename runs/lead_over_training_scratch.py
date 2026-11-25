"""When is an arm's lead over a reference built? (prints only; reads logs via parse_results.py)

Lead in steps at step t = (step at which the reference curve reaches the
arm's val loss at t) - t, by linear interpolation between validation
checkpoints, averaged over paired seeds. A flat lead means the arm has
stopped gaining on the reference.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

CPS = [125, 250, 500, 750, 1000, 1250, 1500, 2000, 2500, 2875, 3000]
PAIRS = [  # label, arm runs, reference runs (paired by seed)
    ("SinkSOAP vs Muon, same lr/wd", [73, 74], [39, 40]),
    ("rank 512 vs Muon, same lr/wd", [70, 71], [39, 40]),
    ("control vs Muon, same lr/wd", [57, 58], [39, 40]),
    ("SinkSOAP vs Muon, own lr/wd", [73, 74, 75], [22, 24, 61]),
    ("SinkSOAP vs control", [73, 74, 75], [57, 58, 64]),
    ("rank 512 vs control", [70, 71, 72], [57, 58, 64]),
    ("rank 256 vs control", [76, 77, 78], [57, 58, 64]),
    ("rank 32 vs control", [23, 25, 67], [57, 58, 64]),
]
ONE_GPU = [  # seed 0, reference run5 (Muon): same late-phase algorithm, different early phase
    (13, "SinkSOAP, eigh every step to 200 then every 10"),
    (8, "SinkSOAP, eigh every 10 from step 0 (T=1)"),
    (12, "SinkSOAP, eigh every 10 from step 0 (T=10)"),
]


def step_at_loss(ref, loss):
    v = ref["vals"]
    ss = sorted(v)
    for a, b in zip(ss, ss[1:]):
        if v[a] >= loss >= v[b] and v[a] != v[b]:
            return a + (b - a) * (v[a] - loss) / (v[a] - v[b])
    return None


def lead(arm, ref, t):
    s = step_at_loss(ref, arm["vals"][t]) if t in arm["vals"] else None
    return None if s is None else s - t


def row(pairs):
    out = []
    for t in CPS:
        ls = [lead(a, r, t) for a, r in pairs]
        out.append("   n/a" if any(l is None for l in ls) else f"{sum(ls) / len(ls):6.0f}")
    return " ".join(out)


if __name__ == "__main__":
    print(f"{'lead in steps':<34}" + " ".join(f"{t:>6}" for t in CPS))
    for label, xs, rs in PAIRS:
        print(f"{label:<34}" + row([(parse(a), parse(b)) for a, b in zip(xs, rs)]))
    ref = parse(5)
    print("\n1 GPU, seed 0, lead over Muon (run5):")
    for n, label in ONE_GPU:
        x = parse(n)
        print(f"{'run' + str(n) + ' ' + label:<52}"[:52].ljust(52) + row([(x, ref)]) + f"  final {x['final']:.5f}")

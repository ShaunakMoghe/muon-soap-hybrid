"""Pre-set rule R20 for stock 5-step Muon and NS5 control (runs 221-240). Prints only.

This rule file is committed before submission; personal predictions are kept in
gitignored working notes (runs/predictions.md). All runs: 8 GPUs, 3250 steps,
seeds 0/1. Each script differs from its Track-3 NS12 base only in replacing
zeropower_via_newtonschulz5's Track-3 polynomial (a,b,c = 2,-1.5,0.5; 12 steps)
with canonical stock Muon (a,b,c = 3.4445,-4.7750,2.0315; 5 steps). Source check:
research_stack/test_variant_math_cpu.py (test_sources_ns5).

Why R20. The Track-3 baseline uses 12 Newton-Schulz steps with (2,-1.5,0.5),
whereas standard Muon uses 5 steps with (3.4445,-4.7750,2.0315). Because finite
NS5 introduces implicit small-singular-value damping, a reviewer may ask whether
our NorMuon and SinkSOAP gains depend on the Track-3 NS12 baseline.

Cells (seeds 0/1):
  R20a (12 x 768, 124M):
    M5  stock NS5 Muon (wd 0.05)     lr 0.0175: 221/222, 0.025: 223/224, 0.035: 225/226
    D5  stock NS5 control (wd 0.025) lr 0.04:   227/228, 0.056: 229/230, 0.08:  231/232
    References (same seeds 0/1): M* = 22/24, D* = 118/119, S* = 122/123.
  R20b (24 x 1024, 350M):
    M5  stock NS5 Muon (wd 0.05)     lr 0.0175: 233/234, 0.025: 235/236
    D5  stock NS5 control (wd 0.025) lr 0.04:   237/238, 0.056: 239/240
    References (same seeds 0/1): M* = 179/180, D* = 173/174, S* = 185/186.

R20 verdicts (applied independently at 124M and 350M):
  - Brackets (124M 3-point): CLOSED if best lr is middle or beats middle by < 0.0010, else OPEN.
  - Baseline shift vs NS12 (M* - M5*, D* - D5*):
      NS5 BETTER  >= +0.0015 and positive at both seeds
      NS5 WORSE   <= -0.0015 and negative at both seeds
      LEVEL       |diff| <= 0.0010      else UNCLEAR
  - NorMuon gain under stock NS5 (G_M5 = M5* - D5*):
      CONTROL BEATS STOCK MUON  >= 0.0020 and >= 0.0010 at both seeds
      NO GAIN                   <= 0.0005      else REDUCED
  - SinkSOAP gain over stock NS5 control (G_S5 = D5* - S*):
      GAIN SURVIVES     >= 0.0050 and >= 0.0030 at both seeds
      SHRUNK BELOW BAR  <  0.0035  (pre-set kill bar for full-rank headline)
      else REDUCED
  - Step time: within-node comparison against NS12 runs on the same node; asserts node is not None.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_results import parse

SCALES = {
    "124M (12 x 768)": {
        "M5": {0.0175: [221, 222], 0.025: [223, 224], 0.035: [225, 226]},
        "D5": {0.04: [227, 228], 0.056: [229, 230], 0.08: [231, 232]},
        "M12": [22, 24], "D12": [118, 119], "S12": [122, 123],
        "ns12_timing": [22, 24, 61, 62, 63, 105, 106, 107, 116, 117, 118, 119, 130, 131, 199, 200, 201],
        "mid": {"M5": 0.025, "D5": 0.056},
    },
    "350M (24 x 1024)": {
        "M5": {0.0175: [233, 234], 0.025: [235, 236]},
        "D5": {0.04: [237, 238], 0.056: [239, 240]},
        "M12": [179, 180], "D12": [173, 174], "S12": [185, 186],
        "ns12_timing": [171, 172, 173, 174, 179, 180, 181, 182, 187, 188, 189, 190],
        "mid": None,
    },
}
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


def v_shift(xs):
    m = mean(xs)
    if m >= 0.0015 and min(xs) > 0:
        return "NS5 BETTER"
    if m <= -0.0015 and max(xs) < 0:
        return "NS5 WORSE"
    if abs(m) <= 0.0010:
        return "LEVEL"
    return "UNCLEAR"


def v_gm(xs):
    m = mean(xs)
    if m >= 0.0020 and min(xs) >= 0.0010:
        return "CONTROL BEATS STOCK MUON"
    if m <= 0.0005:
        return "NO GAIN"
    return "REDUCED"


def v_gs(xs):
    m = mean(xs)
    if m >= 0.0050 and min(xs) >= 0.0030:
        return "GAIN SURVIVES"
    if m < 0.0035:
        return "SHRUNK BELOW BAR"
    return "REDUCED"


def run_scale(label, cfg):
    print(f"================ {label} ================")
    loaded = {}
    all_done = True
    for arm in ("M5", "D5"):
        loaded[arm] = {}
        for lr, ns in cfg[arm].items():
            rs = [get(n) for n in ns]
            loaded[arm][lr] = rs
            for s, (n, r) in enumerate(zip(ns, rs)):
                if r is None:
                    all_done = False
                    print(f"  run{n}  {arm} lr {lr:<6} s{s}  pending")
                else:
                    assert r.get("node") is not None, f"run{n} missing node"
                    print(f"  run{n}  {arm} lr {lr:<6} s{s}  final {r['final']:.5f}  cross {str(r['cross']):>4}  steady {r['steady']*1e3:.1f}ms  node {r['node'][-8:]}")

    if not all_done:
        print("  -> verdicts pending\n")
        return

    best = {}
    for arm in ("M5", "D5"):
        cells = {lr: [r["final"] for r in rs] for lr, rs in loaded[arm].items()}
        best_lr = min(cells, key=lambda lr: mean(cells[lr]))
        best[arm] = (best_lr, cells[best_lr])
        bstr = ""
        if cfg["mid"]:
            mid_lr = cfg["mid"][arm]
            gap = mean(cells[mid_lr]) - mean(cells[best_lr])
            bstr = f"  bracket {'CLOSED' if best_lr == mid_lr or gap < 0.0010 else 'OPEN'} (mid-best {gap:+.5f})"
        print(f"  {arm}* best lr {best_lr}: {cells[best_lr][0]:.5f} / {cells[best_lr][1]:.5f} (mean {mean(cells[best_lr]):.5f}){bstr}")

    refs = {k: [get(n)["final"] for n in cfg[k]] for k in ("M12", "D12", "S12")}
    m5, d5 = best["M5"][1], best["D5"][1]
    sh_m = [a - b for a, b in zip(refs["M12"], m5)]
    sh_d = [a - b for a, b in zip(refs["D12"], d5)]
    gm5 = [a - b for a, b in zip(m5, d5)]
    gs5 = [a - b for a, b in zip(d5, refs["S12"])]

    print(f"  M12* - M5* = {mean(sh_m):+.5f} ({sh_m[0]:+.5f} / {sh_m[1]:+.5f}) -> {v_shift(sh_m)}")
    print(f"  D12* - D5* = {mean(sh_d):+.5f} ({sh_d[0]:+.5f} / {sh_d[1]:+.5f}) -> {v_shift(sh_d)}")
    print(f"  G_M5 (M5* - D5*)  = {mean(gm5):+.5f} ({gm5[0]:+.5f} / {gm5[1]:+.5f}) -> {v_gm(gm5)}")
    print(f"  G_S5 (D5* - S12*) = {mean(gs5):+.5f} ({gs5[0]:+.5f} / {gs5[1]:+.5f}) -> {v_gs(gs5)}")

    # Within-node steady step time comparison vs NS12
    ref_by_node = {}
    for n in cfg["ns12_timing"]:
        r = get(n)
        if r:
            assert r.get("node") is not None, f"ref run{n} missing node"
            ref_by_node.setdefault(r["node"], []).append(r["steady"] * 1e3)
    for arm in ("M5", "D5"):
        ratios = []
        for rs in loaded[arm].values():
            for r in rs:
                if r["node"] in ref_by_node:
                    ratios.append(r["steady"] * 1e3 / mean(ref_by_node[r["node"]]) - 1.0)
        if ratios:
            print(f"  {arm} step time vs same-node NS12: {mean(ratios)*100:+.2f}% (n={len(ratios)})")
    print()


def main():
    for label, cfg in SCALES.items():
        run_scale(label, cfg)


if __name__ == "__main__":
    main()

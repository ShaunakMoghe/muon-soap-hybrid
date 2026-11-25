"""Update geometry over training: one table from the update_geometry logs.

Reads the logs written by runs/update_geometry_scratch.py (run 115 states
at steps 12-1000, and the run 13 checkpoint at step 2750) and prints, per
matrix type and step, the layer means used in runs/analysis.md Sec. 2.5.
Prints only. "Share of the way" at rank r is
1 - mean ||rank-r - SinkSOAP|| / mean ||Muon - SinkSOAP||  (all updates
are scaled to the same norm, so both distances are in the same units).
The three matrix types hold the same number of parameters (28.3M each),
so "all" is the plain mean of the three.
Also tabulated, when their logs exist: the split of the difference in the
momentum's singular basis (same logs), what cheaper constructions cover
(runs/update_geometry_parts_scratch.py) and the subspace-choice control
(runs/update_geometry_subset_scratch.py).
"""
import os, re

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = [(s, f"update_geometry_run115_sinksoap_earlydump_ckpt_{s:05d}.log") for s in (12, 50, 125, 250, 500, 1000)]
LOGS.append((2750, "update_geometry_run.log"))          # run 13, a different run
TYPES = ("mlp.fc 3072x768", "mlp.proj 768x3072", "attn 768x768")
RANKS = (32, 128, 256, 512, 768)
BANDS = ("0-32", "32-128", "128-256", "256-512", "512-768")


def read(path):
    out, typ = {}, None
    for line in open(path):
        m = re.match(r"-- (.+?) \(n=(\d+)\)", line)
        if m:
            typ = m[1]
            out[typ] = {"n": int(m[2])}
            continue
        m = re.match(r"\s+(\S+)\s+mean\s+(\S+)\s+min\s+(\S+)\s+max\s+(\S+)", line)
        if m and typ:
            out[typ][m[1]] = (float(m[2]), float(m[3]), float(m[4]))
    return out


def load(name_of):
    out = {}
    for s, f in LOGS:
        path = os.path.join(ROOT, name_of(s, f))
        if os.path.exists(path) and "_OK" in open(path).read()[-200:]:
            out[s] = read(path)
    return out


def other(kind):       # log name of the parts / subset analysis for the same state
    return lambda s, f: (f.replace("update_geometry_", f"update_geometry_{kind}_") if s != 2750
                         else f"update_geometry_{kind}_run13_warmstart_ckpt_02750.log")


D = load(lambda s, f: f)
STEPS = sorted(D)


def row(label, fn, fmt="{:8.3f}", src=None):
    src = D if src is None else src
    cells = []
    for s in STEPS:
        try:
            cells.append(fmt.format(fn(src[s])))
        except (KeyError, ValueError):
            cells.append(f"{'-':>8}")
    print(f"{label:<34}" + " ".join(cells))


def share(d, typ, r):
    return 1 - d[typ][f"r{r}_rel_to_sink"][0] / d[typ]["rel_sink_muon"][0]


print("steps: " + " ".join(str(s) for s in STEPS) + "   (2750 is run 13; the others are run 115)")
for s in STEPS:
    extra = {k: v["n"] for k, v in D[s].items() if k not in TYPES}
    print(f"  step {s:>5}: matrices per type " + " ".join(f"{D[s][t]['n']}" for t in TYPES if t in D[s]) + (f"  skipped {extra}" if extra else ""))

for typ in TYPES:
    print(f"\n== {typ} ==")
    print(f"{'step':<34}" + " ".join(f"{s:>8}" for s in STEPS))
    row("cosine SinkSOAP vs Muon", lambda d: d[typ]["cos_sink_muon"][0])
    row("  min over layers", lambda d: d[typ]["cos_sink_muon"][1])
    row("  max over layers", lambda d: d[typ]["cos_sink_muon"][2])
    row("distance / norm", lambda d: d[typ]["rel_sink_muon"][0])
    for r in RANKS:
        row(f"share of the way, rank {r}", lambda d, r=r: 100 * share(d, typ, r), "{:7.0f}%")
    for r in RANKS:
        row(f"rank {r} distance to Muon", lambda d, r=r: d[typ][f"r{r}_rel_to_muon"][0])
    for b in BANDS:
        row(f"step on momentum sv {b}", lambda d, b=b: d[typ][f"step_on_sv{b}"][0])
    row("off-diagonal energy", lambda d: d[typ]["offdiag_energy"][0])
    for q in ("q05", "q25", "q50", "q75", "q95", "max"):
        row(f"SinkSOAP update sv {q} (Muon = 1)", lambda d, q=q: d[typ][f"sink_sv_{q}"][0])
    for k in (32, 512):
        row(f"top-{k} block: energy Muon", lambda d, k=k: d[typ][f"k{k}_energy_muon"][0])
        row(f"top-{k} block: energy SinkSOAP", lambda d, k=k: d[typ][f"k{k}_energy_sink"][0])
        row(f"top-{k} block: diagonal share", lambda d, k=k: d[typ][f"k{k}_diagdom"][0])
    row("momentum Frobenius norm", lambda d: d[typ]["mom_fro"][0], "{:8.1f}")

print("\n== all block matrices (equal parameter count per type) ==")
print(f"{'step':<34}" + " ".join(f"{s:>8}" for s in STEPS))
row("cosine SinkSOAP vs Muon", lambda d: sum(d[t]["cos_sink_muon"][0] for t in TYPES) / 3)
for r in RANKS:
    row(f"share of the way, rank {r}", lambda d, r=r: 100 * sum(share(d, t, r) for t in TYPES) / 3, "{:7.0f}%")

PCT = "{:7.0f}%"
print("\n== what the difference is made of: shares of ||SinkSOAP - Muon||^2 in the momentum's singular basis ==")
for typ in TYPES:
    print(f"-- {typ}")
    print(f"{'step':<34}" + " ".join(f"{s:>8}" for s in STEPS))
    row("step sizes on Muon's directions", lambda d: 100 * d[typ]["diff_spectral"][0], PCT)
    row("mixing between those directions", lambda d: 100 * d[typ]["diff_rotation"][0], PCT)
    row("outside the momentum's span", lambda d: 100 * d[typ]["diff_outside"][0], PCT)
    row("way: own step profile", lambda d: 100 * d[typ]["own_profile_way"][0], PCT)
    row("way: step-1000 profile, fixed", lambda d: 100 * d[typ]["fixed_profile_way"][0], PCT)
    row("way: best power of sv", lambda d: 100 * max(d[typ][k][0] for k in d[typ] if k.startswith("pow")), PCT)
    row("fitted exponent (Muon = 0)", lambda d: d[typ]["sv_exponent"][0])

P = load(other("parts"))
if P:
    print("\n== share of the way from Muon to SinkSOAP of cheaper constructions (parts analysis) ==")
    for typ in TYPES:
        print(f"-- {typ}")
        print(f"{'step':<34}" + " ".join(f"{s:>8}" for s in STEPS))
        row("damped Muon, tau fitted", lambda d: 100 * d[typ]["shrink_fit_way"][0], PCT, P)
        row("  fitted tau / rms sv", lambda d: d[typ]["shrink_tau_fit"][0], src=P)
        row("  R^2 of the fit", lambda d: d[typ]["shrink_fit_r2"][0], src=P)
        for t in ("0.1", "0.25", "0.5", "1.0"):
            row(f"damped Muon, tau = {t} rms", lambda d, t=t: 100 * d[typ][f"shrink{t}_way"][0], PCT, P)
        row("rows rescaled", lambda d: 100 * d[typ]["rows_way"][0], PCT, P)
        row("  least-squares bound", lambda d: 100 * d[typ]["rows_bound"][0], PCT, P)
        row("columns rescaled", lambda d: 100 * d[typ]["cols_way"][0], PCT, P)
        row("  least-squares bound", lambda d: 100 * d[typ]["cols_bound"][0], PCT, P)
        row("rows and columns rescaled", lambda d: 100 * d[typ]["rowcol_way"][0], PCT, P)
        row("  least-squares bound", lambda d: 100 * d[typ]["rowcol_bound"][0], PCT, P)
        row("Sinkhorn in the neuron basis", lambda d: 100 * d[typ]["neuron_sink_way"][0], PCT, P)
        row("SinkSOAP directions, flat sv", lambda d: 100 * d[typ]["flat_way"][0], PCT, P)
        row("  its cosine with Muon", lambda d: d[typ]["flat_cos_muon"][0], src=P)
        row("own basis: distance to Muon", lambda d: d[typ]["own_basis_rel_to_muon"][0], src=P)
        row("own basis: directions off by 1%", lambda d: 100 * d[typ]["own_basis_dirs_off_1pct"][0], PCT, P)

S = load(other("subset"))
if S:
    print("\n== subspace choice: share of the way with r top / random / bottom Gram eigenvectors ==")
    for typ in TYPES:
        print(f"-- {typ}")
        print(f"{'step':<34}" + " ".join(f"{s:>8}" for s in STEPS))
        for r in (32, 256, 512):
            for kind in ("top", "random", "bottom"):
                row(f"rank {r} {kind}", lambda d, r=r, kind=kind: 100 * d[typ][f"r{r}_{kind}"][0], "{:7.1f}%", S)

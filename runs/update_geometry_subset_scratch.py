"""Does the choice of subspace matter for a rank-r update? (CPU, prints only.)

Control for runs/update_geometry_scratch.py. For every block matrix in a
saved SinkSOAP state, the four-block rank-r update is built with r of the
Gram eigenvectors as its subspace, chosen three ways:
  top     the r largest-eigenvalue directions on each side (what a
          subspace tracker aims for)
  bottom  the r smallest
  random  r eigenvectors drawn at random on each side (mean of two draws)
and the share of the way from Muon to SinkSOAP is reported for each:
1 - ||rank-r - SinkSOAP|| / ||Muon - SinkSOAP||. If the difference between
the two updates were held in the leading directions, top would cover far
more than random; if it is spread evenly, all three are about r/768 on
the square matrices.
"""
import sys, time, torch
from update_geometry_scratch import eigbasis, sinkhorn, polar, to_norm, cosmos

CKPT = sys.argv[1]
RANKS = (32, 256, 512)
DRAWS = 2


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    st = ck["optims"][1]["state"]
    print(f"ckpt {CKPT} step={ck['step']} n_params={len(st)}", flush=True)
    gen = torch.Generator().manual_seed(0)
    agg = {}
    for i in sorted(st):
        s = st[i]
        M = s["momentum"].double()
        if "grad" in s:
            M = 0.05 * s["grad"].double() + 0.95 * M
        m, n = M.shape
        if M.norm() == 0:
            continue
        typ = "mlp.fc 3072x768" if m > n else "mlp.proj 768x3072" if m < n else "attn 768x768"
        _, QL = eigbasis(s["left_gram"])
        _, QR = eigbasis(s["right_gram"])
        Xs = to_norm(QL @ sinkhorn(QL.T @ M @ QR) @ QR.T, m, n)
        Xm = to_norm(polar(M)[0], m, n)
        base = (Xm - Xs).norm()
        d = {}
        for r in RANKS:
            way = lambda L, R: 1 - ((cosmos(M, L, R, r) - Xs).norm() / base).item()
            d[f"r{r}_top"] = way(QL, QR)
            d[f"r{r}_bottom"] = way(QL.flip(1), QR.flip(1))
            rnd = 0.0
            for _ in range(DRAWS):
                pl = torch.randperm(m, generator=gen)
                pr = torch.randperm(n, generator=gen)
                rnd += way(QL[:, pl], QR[:, pr]) / DRAWS
            d[f"r{r}_random"] = rnd
        agg.setdefault(typ, []).append(d)
        if i % 12 == 0:
            print(f"  param {i:>2} {typ:<18} " + " ".join(f"{k} {v:.3f}" for k, v in d.items()) + f" [{time.time()-t0:.0f}s]", flush=True)
    print("\n== share of the way from Muon to SinkSOAP, means over layers ==")
    for typ, ds in agg.items():
        print(f"\n-- {typ} (n={len(ds)})")
        for key in ds[0]:
            vals = [x[key] for x in ds]
            print(f"   {key:<14} mean {sum(vals)/len(vals):8.4f}   min {min(vals):8.4f}   max {max(vals):8.4f}")
    print(f"\nSUBSET_GEOMETRY_OK {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

"""What could a cheaper method capture of the Muon-to-SinkSOAP difference?
(CPU analysis, prints only.)

For every block matrix in a saved SinkSOAP state, with the Muon update
Xm = U V^T (momentum M = U S V^T) and the SinkSOAP update Xs built as in
update_geometry_scratch.py, this reports the share of the way from Muon to
SinkSOAP, 1 - ||X - Xs|| / ||Xm - Xs||, of updates a cheaper method could
form without the Gram eigenbases:
  shrink<t>     U diag(s / sqrt(s^2 + tau^2)) V^T, tau = t x rms(s): Muon
                with its small singular directions damped (the top block of
                the polar factor of [M; tau I])
  shrink_fit    the same, tau fitted per matrix to SinkSOAP's own steps
                along the momentum's singular directions (R^2 of that fit
                and tau / rms(s) are printed)
  rows / cols   Muon's update with the best diagonal rescaling of its rows /
                of its columns (least squares, then scaled to the Muon norm;
                "_bound" is the unscaled least-squares optimum). On the MLP
                matrices the 3072-wide side is the hidden-neuron side, the
                side the NorMuon step rescales.
  rowcol        best two-sided diagonal rescaling D1 Xm D2 (alternating
                least squares, 20 rounds)
  neuron_sink   the momentum Sinkhorn-balanced in the neuron basis (the
                SinkSOAP balance with no rotation), scaled to the Muon norm
  flat          the polar factor of the SinkSOAP update: SinkSOAP's
                directions with every singular value set to 1 (needs the
                eigenbases; the opposite corner to shrink, which keeps
                Muon's directions and changes only the step sizes)
and, on square matrices, how far SinkSOAP built in the momentum's own
singular basis is from Muon (own_basis_*: zero up to the eps floor).
"""
import sys, time, torch
from update_geometry_scratch import eigbasis, sinkhorn, polar, to_norm, cos

CKPT = sys.argv[1]
SHRINKS = (0.1, 0.25, 0.5, 1.0)


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    st = ck["optims"][1]["state"]
    print(f"ckpt {CKPT} step={ck['step']} n_params={len(st)}", flush=True)
    grid = torch.logspace(-2, 0.7, 80, dtype=torch.float64)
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
        P, U, S, Vh = polar(M)
        Xm = to_norm(P, m, n)
        unit = max(1.0, m / n) ** 0.5
        base = (Xm - Xs).norm()
        way = lambda X: 1 - ((X - Xs).norm() / base).item()
        dg = ((U.T @ Xs @ Vh.T) / unit).diagonal()
        rms = S.square().mean().sqrt()
        d = {}
        for t in SHRINKS:
            d[f"shrink{t}_way"] = way(to_norm((U * (S / (S.square() + (t * rms) ** 2).sqrt())) @ Vh, m, n))
        G = S[None, :] / (S[None, :].square() + (grid[:, None] * rms) ** 2).sqrt()      # [taus, k]
        c = (G * dg).sum(1) / G.square().sum(1)
        err = (c[:, None] * G - dg).square().sum(1) / (dg - dg.mean()).square().sum()
        j = int(err.argmin())
        d["shrink_tau_fit"], d["shrink_fit_r2"] = grid[j].item(), 1 - err[j].item()
        d["shrink_fit_way"] = way(to_norm((U * G[j]) @ Vh, m, n))
        r = (Xm * Xs).sum(1) / Xm.square().sum(1).clamp_min(1e-300)
        q = (Xm * Xs).sum(0) / Xm.square().sum(0).clamp_min(1e-300)
        d["rows_bound"], d["rows_way"] = way(r[:, None] * Xm), way(to_norm(r[:, None] * Xm, m, n))
        d["cols_bound"], d["cols_way"] = way(Xm * q[None, :]), way(to_norm(Xm * q[None, :], m, n))
        d["rows_spread"] = (r.std() / r.mean()).item()          # how uneven the fitted factors are
        d["cols_spread"] = (q.std() / q.mean()).item()
        a, b = torch.ones(m, dtype=torch.float64), torch.ones(n, dtype=torch.float64)
        for _ in range(20):
            Y = Xm * b[None, :]
            a = (Y * Xs).sum(1) / Y.square().sum(1).clamp_min(1e-300)
            Y = a[:, None] * Xm
            b = (Y * Xs).sum(0) / Y.square().sum(0).clamp_min(1e-300)
        RC = a[:, None] * Xm * b[None, :]
        d["rowcol_bound"], d["rowcol_way"] = way(RC), way(to_norm(RC, m, n))
        NS = to_norm(sinkhorn(M), m, n)
        d["neuron_sink_way"], d["neuron_sink_cos_sink"], d["neuron_sink_cos_muon"] = way(NS), cos(NS, Xs), cos(NS, Xm)
        Pf = to_norm(polar(Xs)[0], m, n)
        d["flat_way"], d["flat_cos_sink"], d["flat_cos_muon"] = way(Pf), cos(Pf, Xs), cos(Pf, Xm)
        if m == n:
            D = sinkhorn(torch.diag(S)).diagonal()
            D = D / D.square().mean().sqrt()
            d["own_basis_rel_to_muon"] = ((D - 1).norm() / n ** 0.5).item()
            d["own_basis_dirs_off_1pct"] = ((D / D.median() - 1).abs() > 0.01).double().mean().item()
        agg.setdefault(typ, []).append(d)
        if i % 12 == 0:
            print(f"  param {i:>2} {typ:<18} shrink_fit {d['shrink_fit_way']:.3f} (tau {d['shrink_tau_fit']:.2f}, R2 {d['shrink_fit_r2']:.2f}) "
                  f"rows {d['rows_way']:.3f} cols {d['cols_way']:.3f} rowcol {d['rowcol_way']:.3f} [{time.time()-t0:.0f}s]", flush=True)
    print("\n== means over layers, by matrix type ==")
    for typ, ds in agg.items():
        print(f"\n-- {typ} (n={len(ds)})")
        for key in ds[0]:
            vals = [x[key] for x in ds]
            print(f"   {key:<26} mean {sum(vals)/len(vals):9.4f}   min {min(vals):9.4f}   max {max(vals):9.4f}")
    print(f"\nPARTS_GEOMETRY_OK {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

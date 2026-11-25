"""Where do the Muon and SinkSOAP updates differ? (CPU analysis, prints only.)

For every 2D block parameter in a SinkSOAP-family checkpoint (momentum
buffer + EMA Gram matrices), build three updates from the SAME momentum:
  Muon      exact polar factor of the momentum (NS12 is converged late in
            training, runs/nsnorm_run.log)
  SinkSOAP  rotate into the Gram eigenbases, Sinkhorn-balance, rotate back
            (same eps and iteration count as variants/train_gpt_sinksoap_*)
  COSMOS(r) the four-block rank-r update with the top-r Gram eigenvectors
            as the subspace (an idealized tracker), NS replaced by polar
All in fp64, before the NorMuon step, scaled to the Muon Frobenius norm.
Momentum buffer stands in for the Nesterov momentum, as in
deflation_spectra_scratch.py, unless the state also holds the step's
gradient (run 115 dumps): then the exact Nesterov momentum is rebuilt.

The difference between the two updates is also split in the momentum's
own singular basis M = U S V^T, in units where Muon is U V^T. With
B = U^T X_sink V:
  diff_spectral  sum_i (B_ii - 1)^2      step sizes along Muon's own directions
  diff_rotation  sum_{i != j} B_ij^2     mixing between those directions
  diff_outside   ||X_sink - U B V^T||^2  outside the momentum's row/column space
                                         (rectangular matrices only)
as shares of ||X_sink - Muon||^2 (the three add to 1). "..._way" keys are
the share of the way from Muon to SinkSOAP, 1 - ||X - SinkSOAP|| /
||Muon - SinkSOAP||, of an update with Muon's singular vectors and a
changed step profile: SinkSOAP's own diagonal (own_profile), a power of
the momentum's singular values (pow<a>: U S^a V^T, a = 0 is Muon), or a
fixed profile by rank position read from --profile-in=<json>
(--profile-out=<json> writes the layer-mean diagonal per matrix type).
"""
import json, sys, time, torch

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPTS = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
CKPT = ARGS[0] if ARGS else "runs/run13_warmstart/checkpoints/ckpt_02750.pt"
PROFILE_IN, PROFILE_OUT = OPTS.get("profile-in"), OPTS.get("profile-out")
NB = 24                                   # bands of the printed step profile
POWERS = (0.05, 0.1, 0.15, 0.2, 0.3)
RANKS = (32, 128, 256, 512, 768)
KS = (32, 128, 256, 512)
BANDS = ((0, 32), (32, 128), (128, 256), (256, 512), (512, 768))
EPS = 1e-8


def eigbasis(C):
    C = C.double()
    C = 0.5 * (C + C.T) + EPS * torch.eye(C.shape[0], dtype=torch.float64)
    ev, Q = torch.linalg.eigh(C)
    idx = torch.argsort(ev, descending=True)
    return ev[idx], Q[:, idx]


def sinkhorn(A, steps=10, eps=EPS):
    m, n = A.shape
    B = A.square() + eps
    tr = torch.full((m,), 1.0 / m, dtype=A.dtype)
    tc = torch.full((n,), 1.0 / n, dtype=A.dtype)
    r = torch.ones(m, dtype=A.dtype)
    c = torch.ones(n, dtype=A.dtype)
    for _ in range(steps):
        r = tr / (B @ c + eps)
        c = tc / (B.T @ r + eps)
    return r.sqrt()[:, None] * A * c.sqrt()[None, :]


def compressed(A11, s12, s21, S22, m, n, steps=10, eps=1e-10):
    ro, ru = A11.shape
    top = torch.cat([A11.square(), s12[:, None]], dim=1)
    bottom = torch.cat([s21[None, :], S22.reshape(1, 1)], dim=1)
    C = torch.cat([top, bottom], dim=0).clamp_min(eps)
    a = torch.full((ro + 1,), 1.0 / m, dtype=A11.dtype); a[ro] = max(m - ro, 0) / m
    b = torch.full((ru + 1,), 1.0 / n, dtype=A11.dtype); b[ru] = max(n - ru, 0) / n
    x = torch.ones(ro + 1, dtype=A11.dtype); y = torch.ones(ru + 1, dtype=A11.dtype)
    for _ in range(steps):
        x = a / (C @ y + eps)
        y = b / (C.T @ x + eps)
    x = x.clamp_min(eps).sqrt(); y = y.clamp_min(eps).sqrt()
    return x[:ro], y[:ru], x[ro], y[ru]


def polar(M, tol=1e-9):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = S > tol * S.max()
    return U[:, keep] @ Vh[keep, :], U, S, Vh


def to_norm(X, m, n):
    return X * ((max(1.0, m / n) * min(m, n)) ** 0.5 / X.norm().clamp_min(1e-300))


def cosmos(M, QL, QR, r):
    m, n = M.shape
    O, U = QL[:, :min(r, m)], QR[:, :min(r, n)]
    MU = M @ U
    OMU = O.T @ MU
    YU = MU - O @ OMU
    OM = O.T @ M
    A12 = OM - OMU @ U.T
    M22 = M - O @ OM - MU @ U.T + O @ OMU @ U.T
    S22 = M22.square().sum()
    rt, ct, r0, c0 = compressed(OMU, A12.square().sum(1), YU.square().sum(0), S22, m, n)
    upd = O @ (rt[:, None] * OMU * ct[None, :]) @ U.T + O @ (rt[:, None] * A12 * c0) + (r0 * YU * ct[None, :]) @ U.T
    if S22 > 1e-200 and min(m - O.shape[1], n - U.shape[1]) > 0:
        P22 = polar(M22)[0]
        upd = upd + P22 * (M22.norm() / P22.norm().clamp_min(1e-300)) * r0 * c0
    return to_norm(upd, m, n)


def cos(a, b):
    return ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300)).item()


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    st = ck["optims"][1]["state"]
    print(f"ckpt {CKPT} step={ck['step']} n_params={len(st)} keys={sorted(st[0].keys())}", flush=True)
    agg, vecs, full = {}, {}, {}
    prof_in = json.load(open(PROFILE_IN))["profiles"] if PROFILE_IN else None
    for i in sorted(st):
        s = st[i]
        M = s["momentum"].double()
        if "grad" in s:                      # exact Nesterov momentum of that step (mu = 0.95)
            M = 0.05 * s["grad"].double() + 0.95 * M
        m, n = M.shape
        if M.norm() == 0:                    # no gradient has reached this matrix yet
            agg.setdefault("zero-momentum matrices (skipped)", []).append({"count": 1.0})
            continue
        typ = "mlp.fc 3072x768" if m > n else "mlp.proj 768x3072" if m < n else "attn 768x768"
        _, QL = eigbasis(s["left_gram"])
        _, QR = eigbasis(s["right_gram"])
        A = QL.T @ M @ QR
        Xs = to_norm(QL @ sinkhorn(A) @ QR.T, m, n)
        P, UM, SM, VMh = polar(M)
        Xm = to_norm(P, m, n)
        unit = max(1.0, m / n) ** 0.5            # Muon's singular values in these units
        d = {"cos_sink_muon": cos(Xs, Xm), "rel_sink_muon": rel(Xs, Xm),
             "share_A2_below_eps": (A.square() < EPS).double().mean().item(),
             "mom_fro": M.norm().item()}
        sv = torch.linalg.svdvals(Xs) / unit
        for q in (0.05, 0.25, 0.5, 0.75, 0.95):
            d[f"sink_sv_q{int(q*100):02d}"] = sv.quantile(q).item()
        d["sink_sv_max"] = sv.max().item()
        Am, As = QL.T @ Xm @ QR, QL.T @ Xs @ QR
        for k in KS:
            d[f"k{k}_energy_muon"] = (Am[:k, :k].norm() ** 2 / Xm.norm() ** 2).item()
            d[f"k{k}_energy_sink"] = (As[:k, :k].norm() ** 2 / Xs.norm() ** 2).item()
            d[f"k{k}_cos_top"] = cos(Am[:k, :k], As[:k, :k])
            d[f"k{k}_cos_rest"] = cos(Am[k:, k:], As[k:, k:])
            d[f"k{k}_diagdom"] = (A[:k, :k].diagonal().square().sum() / A[:k, :k].square().sum()).item()
        B = (UM.T @ Xs @ VMh.T) / unit           # SinkSOAP update in the momentum's singular basis
        dg = B.diagonal()
        for a, b in BANDS:
            d[f"step_on_sv{a}-{b}"] = dg[a:b].mean().item()
        d["offdiag_energy"] = 1 - (dg.square().sum() / B.square().sum()).item()
        k = dg.numel()
        tot = ((Xs - Xm).norm() / unit).square().item()
        spec = (dg - 1).square().sum().item()
        rot = (B.square().sum() - dg.square().sum()).item()
        outside = (Xs / unit - UM @ B @ VMh).square().sum().item()
        d["diff_spectral"], d["diff_rotation"], d["diff_outside"] = spec / tot, rot / tot, outside / tot
        d["diff_parts_sum"] = (spec + rot + outside) / tot      # 1 unless the momentum is rank deficient
        pos = (dg > 0) & (SM > 0)
        d["step_negative_share"] = 1 - pos.double().mean().item()
        x, y = SM[pos].log(), dg[pos].log()
        xc, yc = x - x.mean(), y - y.mean()
        d["sv_exponent"] = ((xc * yc).sum() / xc.square().sum()).item()      # fit B_ii ~ S_i^a
        d["sv_exponent_r2"] = ((xc * yc).sum() ** 2 / (xc.square().sum() * yc.square().sum())).item()

        def way(X):                              # share of the way from Muon to SinkSOAP
            return 1 - ((X - Xs).norm() / (Xm - Xs).norm()).item()

        d["own_profile_way"] = way(to_norm((UM * dg.clamp_min(0)) @ VMh, m, n))
        for a in POWERS:
            d[f"pow{a}_way"] = way(to_norm((UM * (SM / SM.max()) ** a) @ VMh, m, n))
        if prof_in:
            Xf = to_norm((UM * torch.tensor(prof_in[typ], dtype=torch.float64)) @ VMh, m, n)
            d["fixed_profile_way"], d["fixed_profile_cos_sink"] = way(Xf), cos(Xf, Xs)
            d["fixed_profile_rel_to_muon"] = rel(Xf, Xm)
        if m == n:                               # SinkSOAP in the momentum's own singular basis is Muon
            D = sinkhorn(torch.diag(SM)).diagonal()
            d["own_basis_max_dev"] = (D / D.mean() - 1).abs().max().item()
        sn = SM / SM.square().mean().sqrt()
        vecs.setdefault(typ, []).append({
            "profile": [dg[j * k // NB:(j + 1) * k // NB].mean().item() for j in range(NB)],
            "sigma": [sn[j * k // NB:(j + 1) * k // NB].mean().item() for j in range(NB)]})
        full.setdefault(typ, []).append(dg.clone())
        for r in RANKS:
            C = cosmos(M, QL, QR, r)
            d[f"r{r}_rel_to_muon"] = rel(C, Xm)
            d[f"r{r}_rel_to_sink"] = rel(C, Xs)
        agg.setdefault(typ, []).append(d)
        if i % 12 == 0:
            print(f"  param {i:>2} {typ:<18} cos(sink,muon)={d['cos_sink_muon']:.3f} "
                  f"r32->muon {d['r32_rel_to_muon']:.3f} r512->muon {d['r512_rel_to_muon']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    print("\n== means over layers, by matrix type ==")
    for typ, ds in agg.items():
        print(f"\n-- {typ} (n={len(ds)})")
        for key in ds[0]:
            vals = [x[key] for x in ds]
            print(f"   {key:<26} mean {sum(vals)/len(vals):9.4f}   min {min(vals):9.4f}   max {max(vals):9.4f}")
    print(f"\n== step along the momentum's singular directions (profile, Muon = 1) and the momentum's"
          f" singular values over their rms (sigma): {NB} bands of equal width, largest first, layer means ==")
    for typ, vs in vecs.items():
        for key in ("profile", "sigma"):
            print(f"   {typ:<18} {key:<8} " + " ".join(f"{sum(v[key][j] for v in vs) / len(vs):.3f}" for j in range(NB)))
    if PROFILE_OUT:
        json.dump({"source": CKPT, "step": ck["step"],
                   "profiles": {t: torch.stack(v).mean(0).tolist() for t, v in full.items()}}, open(PROFILE_OUT, "w"))
        print(f"profile written: {PROFILE_OUT}")
    print(f"\nUPDATE_GEOMETRY_OK {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

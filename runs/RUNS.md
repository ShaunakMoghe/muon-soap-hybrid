# Run ledger — Muon vs SOAP optimizer tradeoffs

One row per training run. Log file from the script is `logs/<uuid>.txt`
inside the repo checkout the run was launched from (it logs the full
script + `step:... val_loss:... train_time:... step_avg:...` lines).

Columns: run_id,date,variant,script,git_hash,steps,val@328_step,val_final,wallclock_s,log_uuid,notes

- `variant`: baseline-muon | sinksoap | soap | sinkhorn-embed | hybrid-...
- `script`: path to the exact script used (copy per-variant scripts to `variants/` so the
  logged code stays reproducible even if the checkout moves on)
- `steps`: train_steps used; `val@328_step`: first step where val_loss <= 3.28 (empty if never)
- `val_final`: val loss at final step; `wallclock_s`: train_time at final step

## Experiments

| experiment | runs | question |
|---|---|---|
| pilots | 1, 2 | unseeded Muon vs SinkSOAP baselines |
| Muon seeds | 5, 16, 17 | seeded Muon 3-seed spread (controls) |
| COSMOS seeds | 6, 9, 10 | COSMOS-256 3-seed edge over Muon |
| rank sweep | 14, 15, 18, 19 | quality vs rank (64/128/32/512) |
| amortized SinkSOAP | 8, 12, 13 | cached eigenbases; cold-start staleness |
| SOAP recipes | 3, 4, 11 | QR recipe, killed draw, reference recipe |
| Newton-Muon port | 7 | ported v2 run (no crossing) |
| 8-GPU pairs | 20–26 | paired seeds; 1v8 check; SinkSOAP cost probe |
| warmup | 27, 28 | 150 Muon steps then COSMOS |
| NS sweep | 29–36 | NS iterations 12/8/6 × Muon/COSMOS |
| hyper-swap | 39–42 | attribution: hyperparameters vs method |
| square NorMuon | 37, 38 | NorMuon extended to square matrices (no effect) |
| QR cadence | 43–48 | subspace refresh every 2/4/8 steps (0 to +0.0023 final vs every-step, not monotonic in k) |
| Sinkhorn iterations | 49–54 | 5/3/1 iterations instead of 10 (5 and 3 within noise; 1 costs +0.0024 and 25 steps at both seeds) |
| spectral-norm NS6 | 55, 56 | is Muon's NS6 collapse a normalization artifact? (13–15% of the gap recovered at step 125; the planned step-500 comparison is invalid — 500-step schedule) |
| NorMuon-only control | 57–60, 64–66 | COSMOS with the subspace removed: does the subspace add anything? (no detectable effect on final loss at rank 32: r0 − r32 = +0.0003, 95% CI −0.0006 to +0.0012, 5 seeds) |
| extra seeds | 61–63, 67–69 | Muon and COSMOS-r32 seeds 2–4 at 8 GPUs (Muon − r32 = +0.0026 final, 25–50 steps, 5/5 seeds) |
| rank against the control | 70–78 | COSMOS-r512, SinkSOAP and COSMOS-r256 at 8 GPUs, seeds 0–2: does a higher rank beat the rank-0 control, and at what step cost? (all three beat it: −0.0021 / −0.0052 / −0.0078 final for r256 / r512 / SinkSOAP, at +5.5% / +10.9% / +64% step time) |
| NorMuon off | 79–90 | rank 0 / 32 / 512 / SinkSOAP with the NorMuon step switched off, seeds 0–2: what the subspace and NorMuon each contribute, and whether the gains add (NorMuon's gain is 0.0051 at r32, 0.0038 at r512 and 0.0011 at full rank, so it overlaps with SinkSOAP; below full rank the overlap is not established, because the rank-0-off sanity gate failed: 0.004 worse than Muon at the same lr/wd, a gap that opens in the first 12 steps) |
| rank placement | 91–96 | rank 32 with rank 512 on one group of sides — attention matrices, MLP 768-wide side, MLP 3072-wide side — seeds 0–1: where the rank is needed (no group carries it alone; the 768-wide side recovers 37% of the r512 gain at +3.6% step time) |
| baseline repair | 105–107 | rank-0 control with the fixed-norm rescale replaced by Muon's own scaling, seeds 0–2: does the control's final loss carry its slow start, and does the slow start go away? (the slow start goes away, 4.60 / 4.60 / 4.56 at step 125 against 4.76; the final loss does not move: old − new = +0.0008, pre-set verdict no effect. Against the new control rank 256 / rank 512 / SinkSOAP gain 0.0013 / 0.0044 / 0.0070) |
| curvature window | 97–104 | SinkSOAP until step 250 / 500 / 1250, then the no-rescale control; and the no-rescale control until step 1250, then SinkSOAP; seeds 0–1: is the SinkSOAP gain a head start that survives switching the curvature off, or does it belong to the optimizer running at the end? (not a head start: share of the gain kept is 0% after a switch-off at step 250 or 500, 36% at step 1250; switching on at step 1250 earns 68%; pre-set verdicts lost / lost / partial / late gain) |
| twice the steps | 108–113 | Muon, the no-rescale control and SinkSOAP at 6500 steps, seeds 0–1: does SinkSOAP's lead in steps stay fixed or grow with training length? (it grows by less than a third when the steps double: end lead over the control 57 steps at 3250 steps and 75 at 6500, rho 1.30, pre-set verdict in between, 0.004 over the bar for a fixed head start; build-up time-locked; final loss gap 0.0070 → 0.0052. Finals at 6500 steps: Muon 3.19406 / 3.19431, control 3.18978 / 3.18931, SinkSOAP 3.18363 / 3.18503. The Muon and SinkSOAP runs are reruns: the first attempts stopped at step 3800, out of training data, see incidents) |
| lr check | 116–123 | the no-rescale control and SinkSOAP at block-matrix lr 0.028 and 0.056 (0.04 in every earlier run of these arms; weight decay unchanged), seeds 0–1: does SinkSOAP's gain over the control survive tuning each arm's lr? (rule R8 fixed before submission, `runs/lr_lazy_stats.py`. Done 2026-11-30. The gain at the same lr is 0.0061 / 0.0070 / 0.0070 at lr 0.028 / 0.04 / 0.056. Both arms end lowest at 0.056, by 0.0017 against 0.04, so the grid does not bracket either optimum: pre-set verdict "gain survives" with a tuned gain of 0.0070, provisional at the time and made final by lr 0.08 (runs 130–133, two rows down). Finals, seeds 0 / 1: control 3.27691 / 3.27888 at 0.028 and 3.27339 / 3.27405 at 0.056; SinkSOAP 3.27043 / 3.27325 and 3.26717 / 3.26626) |
| late and lazy SinkSOAP | 124–129 | the no-rescale control's update to step 500, then SinkSOAP with its Gram eigenbases refreshed every step / every 10 steps / every 50 steps, seeds 0–1: are the first 500 steps of curvature needed, and how stale can the eigenbasis be before the gain goes? (rules R9 and R10 fixed before submission; the lazy runs were held behind a 12-step smoke, which passed. Done 2026-11-30. Share of the SinkSOAP gain kept: 98% from step 500 with a refresh every step (0.85 / 1.11; pre-set verdict keeps), 71% with a refresh every 10 steps (0.60 / 0.82; partial), 13% every 50 steps (0.11 / 0.15; lost). Steady step time against the control on the same node: +86.5% / +8.2% / +1.3%. Time to 3.28 by the pre-set estimate: +69% / +5% / +1%, verdicts costs / costs / tie; no arm pays) |
| lr check, one grid step further | 130–133 | the no-rescale control and SinkSOAP at block-matrix lr 0.08 (weight decay unchanged), seeds 0–1: the step rule R8 calls for, since both arms ended lowest at lr 0.056, the edge of the grid. Is each arm's optimum inside the grid now, and what is the tuned gain? (rule R8b fixed 2026-11-30, before submission, `runs/lr_lazy_stats.py`. Done 2026-12-13, jobs 16907489–16907492, node 014-23-0. Both arms end higher at lr 0.08 than at 0.056, the control by 0.0025 and SinkSOAP by 0.0031, so both brackets are closed with the best lr at 0.056: pre-set verdict "gain survives", final, with a tuned gain of 0.0070 (0.0062 / 0.0078). The gain at lr 0.08 is 0.0065. Finals, seeds 0 / 1: control 3.27641 / 3.27610; SinkSOAP 3.26951 / 3.27008) |
| tuning brackets and the weight-decay clock | 135–160 | seeds 0–1, each script its base with one optimizer constant changed. Muon at block-matrix lr 0.0175 and 0.035 (135–138) and at weight decay 0.025 and 0.1 (157–160): is Muon's own setting, lr 0.025 / wd 0.05, inside a bracket (rule R11)? The no-rescale control (139–142) and SinkSOAP (143–146) at weight decay 0.0125 and 0.05, lr 0.04: tuned comparisons over every cell (R12), and how the gain changes with weight decay (R13). SinkSOAP to step 1250, then the control's update, at weight decay 0.0125 and 0.05 (147–150) and at lr 0.028, 0.056 and 0.08 (151–156): does the share of the gain kept move with lr × wd as the weight-decay kernel says (0.64 / 0.17 and 0.54 / 0.29 / 0.17), or stay at the 0.36 measured at lr 0.04 / wd 0.025 (R14)? (rules R11–R14 fixed before submission, `runs/forgetting_stats.py`; analysis.md Sec. 2.10 and 2.11. Submitted 2026-12-10, done 2026-12-13, jobs 16908000–16908025, node 014-23-0, all 26 complete. R11: Muon's own setting is its best cell, both brackets closed; finals, seeds 0 / 1: lr 0.0175 3.28177 / 3.28297, lr 0.035 3.28085 / 3.28170, wd 0.025 3.28074 / 3.28308, wd 0.1 3.28499 / 3.28704, against 3.27790 / 3.27978 at its own setting. R12: the control and SinkSOAP are best at wd 0.025, brackets closed; control 3.27929 / 3.28029 at wd 0.0125 and 3.27759 / 3.27898 at wd 0.05, SinkSOAP 3.27267 / 3.27476 and 3.26997 / 3.27172. Best cell against best cell: control − SinkSOAP 0.0070, verdict "gain survives"; Muon − control 0.0051, verdict "control beats tuned Muon"; Muon − SinkSOAP 0.0121. R13: the gain is 0.0061 / 0.0070 / 0.0074 at wd 0.0125 / 0.025 / 0.05, ratio 0.82, verdict "gain flat". R14: share kept 0.22 / 0.41 at wd 0.0125 / 0.05 and 0.42 / 0.47 / 0.43 at lr 0.028 / 0.056 / 0.08; d_wd −0.19, d_lr 0.00, verdict "unresolved", and far from the kernel's +0.47 and +0.37. Switch-off finals: 3.27718 / 3.27973 and 3.27437 / 3.27612 at wd 0.0125 and 0.05; 3.27413 / 3.27652, 3.27082 / 3.27002 and 3.27375 / 3.27325 at lr 0.028, 0.056 and 0.08) |
| rank 512 over the same cross | 161–170 | seeds 0–1, each script `cosmos_r512` with one optimizer constant changed: the track-3 COSMOS variant at rank 512 at block-matrix lr 0.028, 0.056 and 0.08 (161–166, wd 0.025) and at weight decay 0.0125 and 0.05 (167–170, lr 0.04). With runs 70/71 this gives rank 512 the six cells the control and SinkSOAP have, so that the arms are compared each at its best cell: rank 512 against tuned Muon, against SinkSOAP and against the control (rule R15, fixed before submission, `runs/rank512_tuning_stats.py`). Rank 512 carries the fixed-norm rescale; the control in this cross does not. (Submitted 2026-12-10, done 2026-12-13, jobs 16955298–16955304 and 16955306–16955308, node 014-23-0, all ten complete. Rank 512's own setting, lr 0.04 / wd 0.025, is its best cell and both brackets are closed; finals, seeds 0 / 1: lr 0.028 3.27452 / 3.27555, lr 0.056 3.27282 / 3.27005, lr 0.08 3.27150 / 3.27386, wd 0.0125 3.27560 / 3.27565, wd 0.05 3.27479 / 3.27241, against 3.27102 / 3.27115 at its own setting. Best cell against best cell: Muon − rank 512 0.0078, verdict "rank 512 beats tuned Muon"; rank 512 − SinkSOAP 0.0044, verdict "SinkSOAP ahead"; control − rank 512 0.0026, verdict "reduced" (0.0043 with both at lr 0.04). At the same cell rank 512 is 0.0023 to 0.0047 below the control and 0.0019 to 0.0047 above SinkSOAP in all six cells. Steady step 339 ms against 297 ms for the control on the same node. analysis.md Sec. 2.12) |
| larger model, 8-GPU 60-step smoke | job 17248985 (no run number) | Muon, the no-rescale control, rank 512, SinkSOAP and lazy SinkSOAP (`on500_lazy10`) at 24 × 1024 (350M) on 8 GPUs (`runs/sbatch/smoke/scale8_smoke.sbatch`, logs `runs/sbatch/smoke/scale8_smoke_<arm>_run.log`): 60 steps each, writes per-arm pass markers (`runs/sbatch/smoke/scale8_ok_<arm>`) that gate runs 171–198 (`--dependency=afterok:17248985`). (Done 2026-12-17, node 020-2-0, 12 minutes, all five pass. Step time over steps 30–60: 1065.9 / 1066.5 / 1160.1 / 1721.6 / 1127.2 ms; peak mem 68.2–69.2 GB; val@60 5.317–5.421. analysis.md Sec. 2.14, 3 and 4) |
| larger model (350M, 24 × 1024) | 171–198 | seeds 0–1, 8 GPUs, 3250 steps: Muon (lr 0.0175 / 0.025 / 0.035, wd 0.05), the no-rescale control (lr 0.04 / 0.056 / 0.08, wd 0.025), rank 512 (lr 0.028 / 0.04 / 0.056, wd 0.025) and SinkSOAP (lr 0.04 / 0.056 / 0.08, wd 0.025), plus lazy SinkSOAP (`on500_lazy10`) at lr 0.04 and 0.056 (195–198). (rule R16 fixed before submission in `runs/scale_stats.py`. Submitted 2026-12-16, done 2026-12-18/19, jobs 17248986–17249030, all 28 on node 020-2-0. All four lr brackets CLOSED: Muon best at lr 0.0175 (3.11782), control at 0.056 (3.10659), rank 512 at 0.04 (3.10292), SinkSOAP at 0.04 (3.09942). Tuned verdicts: G_M = +0.01123 (CONTROL BEATS TUNED MUON, 2.19× GROWS; control PAYS vs Muon at rho 0.969); G_S = +0.00718 (GAIN HOLDS, 1.02× ABOUT THE SAME; COSTS at +67.4% step / rho 1.622); G_R = +0.00367 (GAIN HOLDS, 1.39× GROWS; COSTS at +7.7% step / rho 1.056); G_C = +0.00351 (SINKSOAP AHEAD). Lazy arm: 3.10248 at lr 0.04 (share 0.61, PARTIAL, rho 1.022 COSTS) and 3.10190 at lr 0.056 (share 0.71, PARTIAL, rho 1.030 COSTS) at +5.5% step time, descriptively -0.00102 below tuned rank 512 (+0.00168/+0.00038, no pre-set rule) at lower step cost. Peak mem 68.2–69.2 GB. analysis.md Sec. 2.14) |
| 124M fresh seeds & tuned lazy | 199–208 | 12 × 768, 8 GPUs, 3250 steps: fresh confirmation seeds 2–4 at each arm's chosen cell from rules R11/R12/R15 — control lr 0.056 (199–201), SinkSOAP lr 0.056 (202–204), rank 512 lr 0.04 seeds 3–4 (205–206; seed 2 is run 72; Muon seeds 2–4 are runs 61–63) — plus lazy SinkSOAP (`on500_lazy10`) at lr 0.056, seeds 0–1 (207–208). (rules R17 and R18 fixed before submission in `runs/confirm_stats.py`. Submitted 2026-12-16, done 2026-12-17/18, jobs 17249031–17249040, all 10 on node 020-2-0. R17: ALL FIVE CONFIRMED on fresh seeds 2–4; 5-seed means Muon 3.27884, control 3.27368, rank 512 3.27090, SinkSOAP 3.26655 (paired D−S +0.00713±0.00028, M−D +0.00517±0.00037, D−R +0.00278±0.00033, R−S +0.00435±0.00038, M−R +0.00795±0.00046). R18: lazy lr 0.056 finals 3.26875 / 3.26921 (mean 3.26898; share 0.68 PARTIAL; D*−Z* +0.00474), T_Z = R*−Z* = +0.00211 -> LAZY AHEAD of tuned rank 512 at +7.0% step time (+4.2% wall-clock, COSTS). analysis.md Sec. 2.13) |
| weight snapshots, 1 GPU | 134 | the unchanged no-rescale control, seed 0, with a checkpoint every 250 steps and every checkpoint kept: norms of the block matrices and the overlap of the weights at step K with the weights at step t, next to the weight-decay kernel (`runs/weight_memory_scratch.py`, CPU job 16907960 follows the run). Diagnostic, no loss claim. (Done 2026-12-10, job 16907654: final 3.27462, within 0.006 of the 8-GPU run of the same script at every validation step from 250; 1.965 s/step. The weights outlast the kernel: cosine between the weights at step K and at step 3000 is 0.358 / 0.508 / 0.765 for K = 250 / 500 / 1250, against 0.126 / 0.207 / 0.514 if later updates were orthogonal to them; early weights are not overwritten faster than later ones; the mean norm peaks at step 1250. Checkpoints at steps 250–3000, 16 GB, kept on disk and not in git; analysis.md Sec. 2.10) |
| larger shapes, 1 GPU, 30 steps | job 16955511 (no run number) | Muon, the no-rescale control, rank 512 and SinkSOAP, each seed-0 script with only the model shape changed, at 24 × 1024 and 16 × 1024 (`runs/sbatch/smoke/scale_smoke.sbatch`, logs `runs/sbatch/smoke/scale_smoke_<arm>_<shape>_run.log`): does each arm run at that size, what does a step cost, and what is the peak memory? No training result. (Done 2026-12-13, node 020-2-0, 29 minutes, all eight pass. Seconds per step over steps 20–30, Muon / control / rank 512 / SinkSOAP: 5.22 / 5.24 / 5.94 / 10.33 at 24 × 1024 and 3.68 / 3.70 / 4.16 / 7.08 at 16 × 1024, so rank 512 adds 13% and SinkSOAP 92–97% against the control at both. Peak memory 70.8 / 70.8 / 72.0 / 75.0 GB and 50.0 / 50.0 / 50.8 / 52.8 GB. analysis.md Sec. 3 and 4) |
| diagnostics, 1 GPU | 114, 115 | the factor the rescale applies over the first 150 steps (rescale off and on); SinkSOAP optimizer-state dumps at steps 12–1000 for the update-geometry analysis (114 done: the rescale alone costs 0.14–0.17 val loss over steps 12–125 and lengthens early attention updates by 1.6–2.05x. 115 done: the SinkSOAP and Muon updates differ most in the first 125 steps and their relation is fixed from step 250; a rank-r update covers 4% / 27% / 50% of the difference at rank 32 / 256 / 512 from step 50 on; on attention half of the difference is step size, on the MLP matrices it is mostly direction; analysis.md Sec. 2.5) |

## Incidents

Operational failures with no scientific content. Rows stay factual;
details live here.

- run4b (2026-09-28): accidental duplicate launch. The leg-1 shell
  wrapper executed a stale pre-edit image after run4A completed,
  relaunching the same seed0 SOAP script. Killed; partial curve
  discarded.
- run30 attempt 1 (2026-11-03, job 14820476): failed at 71s with a
  stale NFS file handle inside Triton compile — transient
  infrastructure (the variant differs from healthy run29 by seed
  only). Log preserved as `stdout_attempt1_14820476.log`; resubmitted
  as job 15003180.
- runs 43–56 attempt 1 (2026-11-11, jobs 15331274–15331289): all 14
  failed in 12–20s each with `CUDA-capable device(s) is/are busy or
  unavailable` at `torch.cuda.set_device`, always local rank 7, always
  node `atl1-1-03-020-6-0` — before any model or optimizer code ran,
  for both script families (COSMOS and Muon). One faulty GPU slot
  drained the whole batch in 3.5 minutes after a ~78h queue wait
  (each fast failure freed the node for the next job). No scientific
  content. Logs preserved as `stdout_attempt1_<job>.log`. Other
  users' pending jobs have excluded that node since 2026-11-10.
  Resubmitted 2026-11-13 with the node excluded and a GPU preflight
  in every 8-GPU batch script (`method_notes.md` §7).
- runs 108, 109, 112, 113 attempt 1 (2026-11-27, jobs 16125558–61):
  the 6500-step runs stopped at step 3800 with `StopIteration` in the
  data loader. The loader reads each training shard once, a shard
  feeds 190 steps of 524,288 tokens, and 20 shards were on disk
  (enough for every 3250-step run, which use 18). A planning error:
  the data supply was not checked when the doubled-length runs were
  designed. Shards 21–35 were added the same day (sha256 checked
  against the host's hash; shards 1–20 and their order are unchanged,
  so earlier runs are unaffected), the 8-GPU batch scripts now check
  the shard count before the run starts, and the four runs were
  resubmitted as jobs 16236371–74. Logs of the first attempts are kept
  as `stdout_attempt1_step3800.log`; their curves are valid to step
  3750 and were seen before the reruns. Runs 110 and 111 had not
  started. The reruns finished clean on 2026-11-28. Against them the
  first attempts' val losses differ by up to 0.009 before step 1000
  and by up to 0.004 from step 1000 to 3750 (same script and seed).

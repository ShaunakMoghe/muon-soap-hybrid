# muon-soap-hybrid

Can curvature information buy step-efficiency for LLM pre-training at
Muon-like compute and communication cost? This repo characterizes
Muon-family vs SOAP-family optimizers on modded-NanoGPT Track 3 (124M
parameters, 3250 steps) to find out, and to identify concrete hybrid
ingredients.

Headline findings (runs 1–240; caveats in `runs/analysis.md`):

- The COSMOS track-3 variant beats Muon by a small, well-resolved
  margin: 0.0026 lower final loss and 25–50 fewer steps to 3.28 on all
  five paired seeds at 8 GPUs (paired t, one-sided p = 0.0006), at
  +1.4% step time for rank 32.
- That edge comes from the variant's NorMuon update, not from the
  tracked subspace. With the subspace removed (rank 0: no QR, no
  Sinkhorn) the final loss is the same within noise (+0.0003, 95% CI
  −0.0006 to +0.0012, 5 seeds) at Muon's step time. Rank 32 does lead
  the control early (0.10 in loss at step 125, gone by step 2500), but
  that is the rank-0 code path starting slow: Muon at the same lr/wd
  is level with rank 32 at step 125. The null holds at rank 32 only
  (next point).
- Higher ranks do add to NorMuon. Against the rank-0 control (3 paired
  seeds, 8 GPUs), final loss is lower by 0.0021 at rank 256, 0.0052 at
  rank 512 and 0.0078 at full rank (SinkSOAP), all p < 0.01. Against
  the same control without its fixed-norm rescale, which slowed its
  start, the gains are 0.0013, 0.0044 and 0.0070: rank 512 and SinkSOAP
  hold, rank 256 falls below the pre-set 0.0015 bar. At this scale
  each costs more step time than it saves: +5.5%, +10.9% and +64% per
  step, and none reaches 3.28 sooner in wall-clock than Muon or the
  control (same node). NorMuon overlaps with the full-rank method: it
  adds 0.0011 on top of SinkSOAP against 0.0038 at rank 512 and about
  0.005 at ranks 0 and 32.
  Raising only the 768-wide side of the MLP matrices to rank 512
  recovers 37% of the rank-512 gain at +3.6% step time (2 seeds).
- The full-rank gain is not a head start (pre-set rules, 2 seeds).
  With SinkSOAP switched off at step 250 or 500 the run ends level
  with the control: the early lead is forgotten within a few hundred
  steps. Switched off at step 1250 it keeps 36% of the gain; switched
  on at step 1250, with 62% of the steps left, it reaches 68%, and the
  two add up to the whole. From step 1000 on SinkSOAP sits a
  near-constant 0.007–0.010 in loss below the control. Switching it on
  late does not make it cheaper per unit of gain.
- How much of the gain is kept after a switch-off is not set by
  weight decay (pre-set rule, 2 seeds, verdict unresolved). The 36%
  and 68% above are close to what decoupled weight decay alone leaves
  of the weights written before step 1250 and after it (42% and 58%),
  which suggested that a gain is forgotten on the 1/(lr × wd) clock.
  At five other lr / weight-decay settings it is not: where that
  clock says 64% and 17% are kept (weight decay 0.0125 and 0.05) the
  run keeps 22% and 41%, and where it says 54%, 29% and 17% (lr 0.028,
  0.056, 0.08) it keeps 42%, 47% and 43%. The two contrasts fixed in
  advance came out at −0.19 and 0.00 against +0.47 and +0.37 for the
  clock. The verdict is "unresolved" and not "same share everywhere",
  because the share at weight decay 0.0125 is lower than the rest and
  its two seeds disagree (32% and 10%).
- The full-rank gain does not scale with the length of the run
  (pre-set rule, 2 seeds). At 6500 steps SinkSOAP's lead over the
  control is 75 steps against 57 at 3250 steps: 1.30 times for twice
  the steps, a smaller share of the run (1.1% against 1.8%). The
  pre-set verdict is "in between", 0.004 over the bar for "fixed head
  start" (1.3; "sustained" needed 1.7). The loss gap at the end is
  0.0052 against 0.0070, lower at both seeds. The control's gain over
  Muon grows instead, from 0.0034 to 0.0046, so SinkSOAP's gain over
  Muon is the same at both lengths (0.010), with more of it coming
  from the cheap part: the NorMuon step and the lr/wd. No arm's lr/wd
  was retuned for the longer schedule.
- The full-rank gain survives tuning the learning rate and the weight
  decay of each arm, and the control beats tuned Muon (pre-set rules,
  2 seeds). Each arm has a cross of six cells: its lr at 0.7, 1 and
  1.4 times its own setting and its weight decay at 0.5, 1 and 2
  times (the control and SinkSOAP also at twice the lr). Muon's own
  setting, lr 0.025 / wd 0.05, is its best cell: the others end 0.0015
  to 0.0072 higher. The control and SinkSOAP are both best at lr 0.056
  of the four lrs run at weight decay 0.025 (0.0017 below lr 0.04,
  the lr of every earlier run, and 0.0025 and 0.0031 below lr 0.08),
  and at weight decay 0.025 of the three run at lr 0.04 (the two
  others end 0.0024 to 0.0053 higher). Best cell against best cell,
  SinkSOAP ends 0.0070 below the control, the control 0.0051 below
  Muon and SinkSOAP 0.0121 below Muon. At the same cell SinkSOAP's
  gain over the control is 0.0061 to 0.0074 in all six, no more
  spread than two seeds give. The early lead does depend on the lr
  (0.076 ahead at step 125 at lr 0.028, none at lr 0.056, 0.045 behind
  at lr 0.08); the final gain does not. The weight decay was varied
  at lr 0.04 and not at the best lr.
- Rank 512 keeps part of its gain over the control when each arm is
  tuned (pre-set rule, 2 seeds). Over the same six cells its best is
  its own setting, lr 0.04 / wd 0.025: at lr 0.056, where the control
  and SinkSOAP end 0.0017 lower, it ends 0.0003 higher. Best cell
  against best cell rank 512 ends 0.0026 below the control (pre-set
  verdict "reduced"; 0.0043 with both at lr 0.04), 0.0044 above
  SinkSOAP and 0.0078 below Muon. At the same cell it is below the
  control in all six cells, by 0.0023 to 0.0047, and above SinkSOAP
  in all six, by 0.0019 to 0.0047. It adds 14% to a step on the same
  node and does not reach 3.28 sooner in wall-clock. Rank 512 carries
  the fixed-norm rescale and the control does not, so this is not a
  comparison of rank alone.
- SinkSOAP is not needed for the first 500 steps, and its eigenbasis
  has to be fresh (pre-set rules, 2 seeds). The control's update to
  step 500 and SinkSOAP afterwards keeps 98% of the gain. With the
  eigenbases refreshed every 10 steps it keeps 71% for 24 ms added
  per step; every 50 steps, 13% for 4 ms. These runs were on the
  faster of the two nodes (297 ms per control step), so in percent
  that is +8.2% and +1.3%, against +7.4% for rank 256 and +14.4% for
  rank 512 on the same node. None reaches 3.28 sooner in wall-clock
  than the control. On the same two seeds the every-10 version gains
  0.0049 over the control; rank 256, which adds 21–22 ms, gains
  0.0010, and rank 512, which adds 43 ms, gains 0.0043. That
  comparison is descriptive: the arms differ in more than rank and
  refresh, and state and communication are not compared.
- Unseen initialization seeds (2–4, same data order) confirm all five
  124M tuned verdicts (`runs/analysis.md` Sec. 2.13, rule R17):
  five-seed means are Muon 3.27884, control 3.27368, rank 512 3.27090,
  SinkSOAP 3.26655 (paired D − S = +0.00713 ± 0.00028, M − D =
  +0.00517 ± 0.00037, D − R = +0.00278 ± 0.00033). Tuned to lr 0.056,
  delayed lazy SinkSOAP (`on500_lazy10`) hits 3.26898 (68% share,
  +7.0% step time), beating tuned rank 512 by +0.00211 (pre-set verdict
  LAZY AHEAD) at roughly half its step overhead (rule R18).
- Scaling to 350M (`24 × 1024`, 8 GPUs, 28 runs all on one node; Sec.
  2.14, rule R16) closes all four lr brackets on the first pass and
  preserves the hierarchy. The control's free gain over tuned Muon more
  than doubles (+0.01123 vs +0.00512, 2.19×, GROWS) and PAYS under R16d's
  crossing-step metric (rho 0.969 inside the 3250-step schedule).
  SinkSOAP's gain over the control holds invariant (+0.00718, 1.02×) at
  +67.4% step time (COSTS, rho 1.622). Rank 512 grows (+0.00367, 1.39×)
  and drops to +7.7% step overhead (COSTS, rho 1.056); delayed lazy
  SinkSOAP at lr 0.056 ends numerically lower on both seeds (3.10190 vs
  3.10292, −0.00102, unclear under R18's 0.0015 bar; 71% share) at
  lower step cost (+5.5%, rho 1.030 COSTS).
- Non-persistence holds without cooldown (`runs/analysis.md` Sec. 2.15,
  rule R19, 3 seeds, constant lr 0.04, `cooldown_frac=0.0`): switching
  SinkSOAP off at step 1250 loses 100% of its gain (tail 3000–3250
  share −0.09, LOST), while switching it on at step 1250 earns 106%
  (LATE GAIN; sum 0.97; joint verdict RENTED AT CONSTANT LR). Curvature
  is rented, not bought; linear cooldown in Sec. 2.6 merely freezes
  relaxation mid-way at ~36%.
- Every headline holds against canonical stock 5-step Muon
  `(3.4445, −4.7750, 2.0315)` at both 124M and 350M (`runs/analysis.md`
  Sec. 2.16, rule R20, 2 seeds): at 124M (both brackets CLOSED), stock
  NS5 Muon (3.27897) and NS5 control (3.27419) are LEVEL with Track-3
  NS12 (`G_M5 = +0.00479`, `G_S5 = +0.00747`, GAIN SURVIVES); at 350M,
  `G_M5 = +0.01155` (2.41×, CONTROL BEATS STOCK MUON) and `G_S5 =
  +0.00611` (GAIN SURVIVES), while NS5 saves 0.5–1.2% per step.
- Every arm's lead over Muon is built early. Measured in steps along
  the reference curve, SinkSOAP is 61 steps ahead of Muon (same lr/wd)
  at step 500, 101 at step 1250 and 98 at step 3000; rank 512 and the
  control show the same shape. Building the Muon, rank-r and SinkSOAP
  updates from saved optimizer states (steps 12 to 2750): the two
  updates differ most in the first 125 steps and their relation is
  fixed from step 250 on, so the lead does not stop growing because the
  updates become alike. The rank-r update covers 4% / 27% / 50% of the
  Muon-to-SinkSOAP difference at rank 32 / 256 / 512 from step 50 on,
  in line with the loss gains. The leading curvature directions are the
  right ones to take (a random set of the same size covers at best
  about half as much), but no small set holds the difference. What the
  difference is depends on the matrix: on the attention matrices half
  of it is step size (SinkSOAP damps the momentum's small singular
  directions, which Muon raises to a full step); on the MLP matrices it
  is mostly direction, on the 3072-wide side. A per-neuron rescaling of
  Muon's update covers about a tenth of it at most. All of this is
  descriptive: distances between updates built from one run's saved
  states, not loss; which part carries the loss gain is untested.
- Subspace upkeep can be made cheaper with little or no visible harm
  (QR refresh every 2/4/8 steps: 0 to +0.0023 final loss; Sinkhorn 5
  or 3 iterations: within noise; 1 iteration: +0.0024). The saving is
  under 1% of step time, and the rank-0 result makes it moot at this
  rank.
- COSMOS tolerates 6 Newton-Schulz iterations where Muon collapses (no
  crossing, +0.010 loss). Offline spectra support the premise of the
  deflation explanation, but a spectral-norm start recovers only
  13–15% of Muon's early gap, so the cause is still open.
- SinkSOAP reaches 3.28 100–150 steps before Muon (3100–3125 vs
  3225–3250, 3 paired seeds at 8 GPUs) at 1.6x (8 GPUs) to 2x (1 GPU)
  the step time; a warm-started
  amortization recovers the crossing at ~56% of that cost. Plain SOAP
  and a Newton-Muon port did not cross under the tested recipes.
- Against published work (`runs/analysis.md` Sec. 8; every cited
  number checked against the paper, 2026-11-29): no published
  counterpart was found for the rank result or for the switch-off and
  switch-on result; the training-length and update-geometry results
  are partly published. The COSMOS paper's own rank table has rank 32
  ahead of Muon and higher ranks slightly worse. That is for the
  published algorithm, which has no NorMuon step and whose rank-0
  limit (Muon with a norm rescale) shows no gain over Muon; the track-3
  variant with NorMuon off is 0.0020 behind Muon at rank 32 here. The
  published algorithm has not been run in this harness.

## Layout

- `variants/` — single-file training scripts (one optimizer variant each;
  provenance + deviations in file headers). This is the unit of a run.
- `research_stack/` — shared infra: checkpoint/resume (`ckpt.py`),
  determinism tests, optimizer modules (Newton-Muon, Sinkhorn).
- `runs/` — the ledger: `runs.csv` (every run), `RUNS.md` (experiment
  index + incident notes), `analysis.md` (tradeoff write-up),
  `method_notes.md` (protocols), `state_accounting.md`
  (optimizer-state model), `curves.png`, `sbatch/` (batch scripts +
  job outputs; smoke checks under `sbatch/smoke/`), per-run dirs.
  `parse_results.py` reads the 8-GPU logs into one table;
  `rank512_tuning_stats.py` applies the pre-set rule of runs 161–170;
  `attribution_stats.py` and `rank_normuon_stats.py` print the
  seed-paired statistics; `lead_over_training_scratch.py` and the
  `update_geometry_*` scripts are the descriptive analyses of
  `analysis.md` Sec. 2.5 (`update_geometry_table.py` prints their
  tables across saved states); `headstart_stats.py` applies the
  pre-set rules to runs 97–113, `lr_lazy_stats.py` those of runs
  116–133 and `forgetting_stats.py` those of runs 135–160.
- `profile/` — optimizer microbenchmarks (time / memory / noise floor).

## Upstreams (all public)

- `KellerJordan/modded-nanogpt` (Track 3 baseline harness)
- `lliu606/Modded-NanoGPT-Private` (SinkSOAP / COSMOS sources — public
  despite the name; "Private" only distinguishes it from upstream)
- `zhehangdu/Newton-Muon` + Du & Su, arXiv:2604.01472

## Compute

Georgia Tech PACE Phoenix, `gpu-rtxpro-blackwell`, via `sbatch`
(see `runs/sbatch/`): 1-GPU shape is 1 GPU + 8 CPUs + 96GB, 8-GPU shape
is 8 GPUs + 16 CPUs + 400GB. Work from the login node; GPU work only
through queued jobs.

## Status

Measured (runs 1–96, 2026-11-23): the findings above. Muon, the rank-0
control and COSMOS-r32 at five paired seeds on 8 GPUs; COSMOS-r256,
COSMOS-r512 and SinkSOAP at three; rank 0, 32, 512 and SinkSOAP with
the NorMuon update switched off at three; rank 512 on one group of
matrix sides at two. Earlier:
the 1-GPU rank sweep, amortized SinkSOAP (cold start fails, warm start
recovers), SOAP recipes, Newton-Muon port (no-cross footnote), 150-step
Muon warmup and square-matrix NorMuon (no effect), hyperparameter swap,
QR-cadence and Sinkhorn-iteration sweeps.
Measured since (runs 97–113, 2026-11-27 and 11-28, rules fixed before
submission): the rank-0 control without the fixed-norm rescale (3
seeds; the rescale does not change its final loss); SinkSOAP switched
off at step 250 / 500 / 1250 and switched on at step 1250 (2 seeds
each; findings above); Muon, the control and SinkSOAP at 6500 steps (2
seeds each). The Muon and SinkSOAP runs at 6500 steps are reruns:
their first attempts stopped at step 3800 when the training data ran
out (`runs/RUNS.md`, incidents). Two 1-GPU diagnostics (runs 114,
115).
Measured since (runs 116–129, 2026-11-30, rules fixed before
submission): the control and SinkSOAP at lr 0.028 and 0.056 (0.04 in
every earlier run); and SinkSOAP started at step 500, with its
eigenbases refreshed every step, every 10 steps and every 50 steps (2
seeds each; findings above).
Measured 2026-12-13 (runs 130–133, rule R8b in
`runs/lr_lazy_stats.py`, fixed before submission): the control and
SinkSOAP at lr 0.08. Both end higher than at lr 0.056, which closes
the lr bracket of both arms (finding above).
Measured 2026-12-13 (runs 135–160, rules R11–R14 in
`runs/forgetting_stats.py`, fixed before submission; 2 seeds each):
Muon at two more lrs and two more weight decays, the control and
SinkSOAP at two more weight decays, and SinkSOAP switched off at step
1250 at five more lr / weight-decay settings. The first two groups
close the tuning brackets of the three arms; the last tested whether
the share of the gain that survives a switch-off follows the
weight-decay kernel, and it does not (findings above;
`runs/analysis.md` Sec. 2.10 and 2.11).
Measured 2026-12-10 (run 134, the control on one GPU with its weights
saved every 250 steps): the weights at step K stay far more present
in the final weights than weight decay alone would leave (cosine
0.51 / 0.77 from step 500 / 1250 to step 3000, against 0.21 / 0.51),
and early weights are not overwritten faster than later ones.
Measured 2026-12-13 (runs 161–170, rule R15 in
`runs/rank512_tuning_stats.py`, fixed before submission; 2 seeds
each): rank 512 at lr 0.028, 0.056 and 0.08 and at weight decay 0.0125
and 0.05, the cells the control and SinkSOAP have. Its own setting is
its best cell, so against the tuned control its gain is 0.0026 and
not 0.0043 (finding above; `runs/analysis.md` Sec. 2.12).
Measured 2026-12-13 (a 30-step test on one GPU, no training result):
all four arms run at 16 × 1024 and at 24 × 1024, the shape usually
called 350M, with a peak of 71–75 GB per GPU at the larger one. Rank
512 adds 13% to a step and SinkSOAP 92–97% at both shapes, about the
shares they have at 124M on one GPU, so the added cost does not
shrink by itself as the model grows (`runs/analysis.md` Sec. 3).
Measured 2026-12-17/19 (runs 171–208 and `scale8_smoke`, rules R16–R18
in `runs/scale_stats.py` and `runs/confirm_stats.py`, all 39 jobs on
node 020-2-0): at 124M, fresh seeds 2–4 confirm all five tuned verdicts
(R17) and tuned lazy SinkSOAP (`on500_lazy10` at lr 0.056) beats tuned
rank 512 on both loss (+0.00211, LAZY AHEAD) and step time (+7.0% vs
+10.9–14.1%, R18). At 350M (`24 × 1024`), all four lr brackets close
(Muon 0.0175, control 0.056, rank 512 0.04, SinkSOAP 0.04): control −
Muon doubles (+0.01123, PAYS at rho 0.969), SinkSOAP − control holds
(+0.00718, +67.4% step, COSTS), rank 512 grows (+0.00367, +7.7% step,
COSTS), and lazy SinkSOAP (`lr 0.056`, 3.10190, +5.5% step, 71% share,
rho 1.030 COSTS) ends numerically below rank 512 (−0.00102, no
pre-set 350M comparison) at lower step cost
(`runs/analysis.md` Sec. 2.13 and 2.14).
Measured 2026-12-22/23 (runs 209–240 and `batch209_smoke`, rules R19
and R20 in `runs/constlr_stats.py` and `runs/ns5_stats.py`, all 33
jobs on node 020-2-0): constant-lr switching at step 1250 gives −0.09
(LOST) for off@1250 and +1.06 (LATE GAIN) for on@1250 (joint verdict
RENTED AT CONSTANT LR); canonical stock 5-step Muon and NS5 control
leave every headline intact at both 124M (`G_M5 +0.00479`, `G_S5
+0.00747`) and 350M (`G_M5 +0.01155`, `G_S5 +0.00611`, GAIN SURVIVES;
`runs/analysis.md` Sec. 2.15 and 2.16).
Next: experiments complete (240 runs); writing ICML 2027 manuscript and
figures.
Open: the weight decay of the control and SinkSOAP was varied at lr
0.04 and not at their best lr, why rank 512's best lr is lower than
theirs is not known, and no arm was retuned for 6500 steps. Cadences
between a refresh every step and every 10, a slower Gram EMA, and the
state and communication cost of a lazily refreshed full-rank basis.
What the fixed-norm rescale costs the
higher-rank arms, which share it; which steps of training the
curvature pays for, and why the early part is forgotten (not on the
weight-decay clock, `runs/analysis.md` Sec. 2.10); whether the
step-size part or the direction part of the SinkSOAP update carries
its gain. Unequal ranks
on the two sides of the MLP matrices; the rank-0 control at 6
Newton-Schulz iterations; the switches under a constant lr (from the
related-work reading, `runs/analysis.md` Sec. 8). Not planned for the
next round: per-cell lr tuning for the NorMuon-off cells (the NorMuon
step stays on in every arm) and the published one-sided COSMOS
algorithm in this harness.

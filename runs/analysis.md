# Muon vs SOAP-family optimizer tradeoffs (1-GPU and 8-GPU)

Track-3 optimizer comparisons on 1 GPU plus paired 8-GPU experiments
and an analytical distributed-cost model, asking whether curvature
information can buy step-efficiency at Muon-like cost. Rig: RTX PRO
6000 Blackwell 96GB (PACE Phoenix). Run ledger: `runs.csv`. Methods
and provenance: `method_notes.md`. Last updated 2026-12-31 (runs
1–240; related work in Sec. 8).

"COSMOS (track-3 variant)" in this file means the optimizer as adapted
in the upstream fork: 4-block subspace Sinkhorn + Newton-Schulz on the
residual + NorMuon second-moment update — not COSMOS in general. No
"Pareto winner" language: 8-GPU wall-clock is flat and 1-GPU is ~1.5%
slower than Muon; the claim is a step-count edge at ~cost parity.

At rank 32 the variant's edge over Muon is real (five paired seeds)
and comes from the NorMuon update: with the subspace removed, the
final loss is unchanged within noise (Sec. 2.1). Higher ranks do add
to it: at lr 0.04 rank 512 and full-rank SinkSOAP beat the control by
0.0044 and 0.0070 (rank 256 by 0.0013 to 0.0021, depending on the
control), and the gain grows with rank, but at this scale each costs
more step time than it saves. NorMuon adds about 0.005 at ranks 0 and 32, 0.0034 to
0.0038 at rank 512 and 0.001 on top of full-rank SinkSOAP, so the two
overlap at full rank. The original rank-0 control starts slower than
Muon because of its fixed-norm rescale; without the rescale it ends
within 0.001 of where it did (Sec. 2.4).

The full-rank gain is not a head start (Sec. 2.6; pre-set rules, 2
seeds). With SinkSOAP switched off at step 250 or 500 the run ends
level with the control; switched off at step 1250 it keeps 36% of the
gain, and switched on at step 1250 it reaches 68%. From step 1000 on,
SinkSOAP sits a near-constant 0.007–0.010 in loss below the control.
How much is kept is not set by weight decay (Sec. 2.10; pre-set rule,
2 seeds, verdict unresolved). The 36% is close to what decay alone
leaves of the weights written by step 1250 (42%), but at five other
lr / weight-decay settings the same switch-off keeps 22% to 47% where
decay alone would leave 17% to 64%, and the two do not move together.

The gain does not scale with the length of the run (Sec. 2.7; pre-set
rule, 2 seeds). At 6500 steps SinkSOAP's lead over the control is 75
steps against 57 at 3250 steps, 1.30 times for twice the steps, and
the loss gap at the end is smaller, 0.0052 against 0.0070. The
control's own gain over Muon grows instead, from 0.0034 to 0.0046.

The gain survives tuning the learning rate and the weight decay of
each arm, and the control beats tuned Muon (Sec. 2.8 and 2.11; pre-set
rules, 2 seeds, a cross of six lr / weight-decay cells per arm).
Muon's own setting is its best cell. The control and SinkSOAP are both
best at lr 0.056 and weight decay 0.025. Best cell against best cell,
SinkSOAP ends 0.0070 below the control and the control 0.0051 below
Muon. At the same cell SinkSOAP's gain over the control is 0.0061 to
0.0074 in all six, no more spread than two seeds give. The weight
decay was varied at lr 0.04, not at the best lr.

Rank 512 gains nothing from the same tuning (Sec. 2.12; pre-set rule,
2 seeds). Its best cell of six is its own setting, lr 0.04 / wd 0.025:
at lr 0.056, where the control and SinkSOAP end 0.0017 lower, it ends
0.0003 higher. Best cell against best cell it ends 0.0026 below the
control (pre-set verdict: reduced; 0.0043 with both at lr 0.04),
0.0044 above SinkSOAP and 0.0078 below Muon. At the same cell it is
below the control in all six cells, by 0.0023 to 0.0047, and above
SinkSOAP in all six. Rank 512 carries the fixed-norm rescale and the
control does not, so that comparison is not of rank alone.

SinkSOAP is not needed for the first 500 steps, and its eigenbasis has
to be fresh (Sec. 2.9; pre-set rules, 2 seeds). Started at step 500 it
keeps 98% of the gain. With the eigenbases refreshed every 10 steps it
keeps 71% for 24 ms added per step, and every 50 steps 13% for 4 ms.
No version reaches 3.28 sooner in wall-clock than the control. For the
same added step time, the every-10 version gains more than a tracked
low-rank subspace does (descriptive).

Three fresh initialization seeds (2–4, same data order) at each arm's
chosen cell confirm all five 124M tuned verdicts (Sec. 2.13; rule R17,
five-seed means: Muon 3.27884, control 3.27368, rank 512 3.27090,
SinkSOAP 3.26655; D − S = +0.00713 ± 0.00028, M − D = +0.00517 ±
0.00037, D − R = +0.00278 ± 0.00033). Tuned to lr 0.056, delayed lazy
SinkSOAP (`on500_lazy10`) drops to 3.26898 (68% share, +7.0% step
time), beating tuned rank 512 by +0.00211 (pre-set verdict: LAZY
AHEAD) at roughly half its step overhead (rule R18).

At 350M (24 × 1024, 8 GPUs, all 28 runs on one node; Sec. 2.14, rule
R16), all four lr brackets close on the first pass. The control's free
gain over tuned Muon more than doubles (+0.01123 vs +0.00512, 2.19×,
GROWS) and PAYS under R16d's crossing-step metric (rho 0.969, inferred
inside the 3250-step schedule). Full-rank SinkSOAP's gain over the
control holds steady (+0.00718, 1.02×, ABOUT THE SAME) at +67.4% step
time (COSTS, rho 1.622). Rank 512 grows (+0.00367, 1.39×, GROWS) at
+7.7% step time (COSTS, rho 1.056). Delayed lazy SinkSOAP at lr 0.056
ends numerically lower than tuned rank 512 on both seeds (3.10190 vs
3.10292, −0.00102: +0.00168 / +0.00038; 71% share) at lower step cost
(+5.5%, rho 1.030 COSTS), though no pre-set rule covers lazy vs rank
512 at 350M and 0.0010 would be unclear under R18's 0.0015 threshold.

Two final reviewer-proofing controls (Sec. 2.15–2.16; rules R19 and
R20 committed before submission) resolve the two sharpest confounds.
First, at constant learning rate (`cooldown_frac=0.0`, 124M, 3 seeds),
switching SinkSOAP off at step 1250 retains none of its gain (share
−0.09, verdict LOST) while switching it on at step 1250 earns 106% of
the full gain (verdict LATE GAIN; joint verdict RENTED AT CONSTANT
LR). Non-persistence is therefore not a cooldown artifact: linear
cooldown in Sec. 2.6 merely froze relaxation mid-way at 36%, whereas
constant LR lets loss relax completely to the currently active
optimizer within ~1250 steps. Second, replacing Track-3's 12-step
`(2, −1.5, 0.5)` Newton-Schulz baseline with canonical stock 5-step
Muon `(3.4445, −4.7750, 2.0315)` leaves every headline verdict intact
at both 124M (`G_M5 = +0.00479`, `G_S5 = +0.00747`, both NS5 arms
LEVEL with NS12) and 350M (`G_M5 = +0.01155`, `G_S5 = +0.00611`, both
GAIN SURVIVES well above the 0.0035 bar).

Where the full-rank update differs from Muon's, and when, is mapped
from saved optimizer states in Sec. 2.5: no small subspace holds the
difference, and it is step size on the attention matrices and
direction on the MLP matrices. That section is descriptive.

How the findings sit against published work is in Sec. 8. No published
counterpart was found for the rank result or for the switch-off and
switch-on result; the training-length and update-geometry results are
partly published. The COSMOS paper's own rank table has rank 32 ahead
of Muon for the published algorithm, which has no NorMuon step (Sec.
8.1).

## 1. Setup

- Harness: modded-nanoGPT Track 3 (@bc3a0c2), 124M GPT, 3250 steps,
  global batch 524288 tokens (8 microbatches x 64 with grad accumulation;
  exact data-parallel math), stable then linear cooldown
  (cooldown_frac=0.7), validation every 125 steps (every 25 after 2875).
- Protocol: run1/run2 are unseeded pilots. All later runs are seed-paired
  (`torch.manual_seed` + `cuda.manual_seed_all` at trial start) and swap
  ONLY the 2D block-parameter optimizer against the seeded Muon control
  (run5). 8-GPU runs use the same 3250-step protocol and LR schedule,
  except the 500-step probes (runs 20/21/26/55/56): their LR cools
  from step 150, so they compare only with each other, or with longer
  runs before step 150.
- Per-step times are 1-GPU measurements unless marked 8-GPU (Sec. 3
  states the bound this is). 8-GPU wall-clock is compared only within
  one node (Sec. 6).

## 2. Convergence (target val_loss 3.28)

| run | method | seed | first obs <=3.28 | window | final | train | time-to-cross |
|---|---|---|---|---|---|---|---|
| run1 | Muon | unseeded | 3200 | (3175,3200] | 3.27714 | 5952s | 5860s |
| run2 | SinkSOAP | unseeded | 3100 | (3075,3100] | 3.26769 | 12193s | 11628s |
| run5 | Muon | 0 | 3225 | (3200,3225] | 3.27844 | 6034s | 5987s |
| run6 | COSMOS | 0 | 3150 | (3125,3150] | 3.27399 | 6456s | 6258s |
| run8 | amort SinkSOAP (freq=10/T=1) | 0 | — | — | 3.29182 | 6473s | — |
| run4 | SOAP-QR (lr=0.002, no warmup) | 0 | — | — | 3.34559 | 6155s | — |
| run3 | SOAP-QR (killed@968) | 0 | — | — | 3.769@875 | — | — |
| run9/10 | COSMOS-256 | 1/2 | 3150/3175 | — | 3.27373/3.27430 | 6491/6616s | — |
| run12 | amort SinkSOAP (freq=10/T=10) | 0 | — | — | 3.28985 | 6556s | — |
| run13 | amort SinkSOAP (warm-start ≤200) | 0 | 3125 | (3100,3125] | 3.26992 | 6837s | — |
| run11 | SOAP (lr=0.0018 + warmup) | 0 | — | — | 3.30265 | 6106s | — |
| run14/15/18/19 | COSMOS r64/r128/r32/r512 | 0 | 3200/3200/3175/3125 | — | 3.27649/3.27640/3.27517/3.27021 | — | — |
| run16/17 | Muon | 1/2 | 3250/3225 | — | 3.27959/3.27922 | 5924/5904s | — |
| run7 | Newton-Muon port (v2) | 0 | — | — | 3.31761 | 6357s | — |

Best to worst final loss (1-GPU): SinkSOAP 3.26769, warm-start amort
3.26992, COSMOS-512 3.27021, COSMOS-256 ~3.274, COSMOS-32 3.27517,
Muon 3.277–3.280 (3 seeds), amort-SinkSOAP ~3.290, SOAP-ref 3.30265,
Newton-Muon port 3.31761, SOAP-QR 3.34559.
Crossing grid is ±25 steps late; run1/run2 carry unpaired init noise
(Sec. 5 for the noise floor this sits on). Run4 is one high-spread draw.

8-GPU (paired seeds, same 3250-step protocol; node names in `runs.csv`):

| run | method | seed | first obs <=3.28 | final |
|---|---|---|---|---|
| run22/24 | Muon NS12 | 0/1 | 3225/3250 | 3.27790/3.27978 |
| run23/25 | COSMOS-r32 NS12 | 0/1 | 3200/3200 | 3.27635/3.27690 |
| run27/28 | Muon 150 steps then COSMOS | 0/1 | 3175/3200 | 3.27504/3.27673 |
| run29 | Muon NS8 | 0 | 3250 | 3.27939 |
| run30 | Muon NS8 | 1 | — | 3.28071 |
| run31/32 | Muon NS6 | 0/1 | — | 3.29083/3.29012 |
| run33/34 | COSMOS NS8 | 0/1 | 3175/3175 | 3.27500/3.27507 |
| run35/36 | COSMOS NS6 | 0/1 | 3225/3200 | 3.27832/3.27628 |
| run39/40 | Muon at COSMOS hypers | 0/1 | 3225/— | 3.27934/3.28142 |
| run41/42 | COSMOS at Muon hypers | 0/1 | 3225/3200 | 3.27899/3.27610 |
| run37/38 | COSMOS-r32 + NorMuon on square matrices | 0/1 | 3200/3200 | 3.27645/3.27771 |

Reading the 8-GPU rows: the warmup (runs 27/28) lands within Muon seed
spread of the COSMOS baselines — no detectable effect, no harm. At NS8
all four finals stay within 0.002 of their NS12 controls; Muon seed 1
(run30) misses the crossing at 3.28071, +0.0009 above its NS12 run.
NorMuon on the square matrices (runs 37/38) changes nothing
(+0.0001/+0.0008, same crossings). At NS6 they split: COSMOS crosses both seeds (3225/3200, within
+0.002 of NS12), Muon crosses neither (+0.010–0.013). In the
hyperparameter swap, Muon at COSMOS hypers never matches COSMOS (s1 is
worse than Muon at its own hypers), while COSMOS at Muon hypers ties
Muon at s0 and beats it by 50 steps at s1. SinkSOAP 500-step probe:
0.64 s/step (~1.6x Muon-8GPU).

### 2.1 Attribution: subspace vs NorMuon update (runs 57–69)

The COSMOS track-3 variant differs from Muon in two ways at once: the
tracked rank-r subspace (QR + compressed Sinkhorn + NS on the
residual) and the NorMuon second-moment update on the rectangular
(MLP) matrices. The rank-0 control keeps the variant's code path with
the subspace removed: Nesterov momentum, NS12 on the full momentum,
rescale to the Muon-level Frobenius norm (a no-op once NS has
converged), NorMuon on the rectangular matrices. No QR, no Sinkhorn.
`research_stack/test_variant_math_cpu.py` checks it against the
verbatim update called at rank 0.

Three arms, seeds 0–4, 8 GPUs, 3250 steps. Muon runs at lr .025 /
wd .05; the control and COSMOS-r32 at lr .04 / wd .025.

| arm | runs | final val loss, seeds 0–4 | mean | first obs <=3.28 |
|---|---|---|---|---|
| Muon | 22, 24, 61, 62, 63 | 3.27790 3.27978 3.27917 3.27778 3.27959 | 3.27884 | 3225 3250 3225 3225 3250 |
| rank-0 control | 57, 58, 64, 65, 66 | 3.27638 3.27691 3.27531 3.27688 3.27736 | 3.27657 | 3200 3200 3175 3200 3200 |
| COSMOS-r32 | 23, 25, 67, 68, 69 | 3.27635 3.27690 3.27580 3.27553 3.27680 | 3.27628 | 3200 3200 3175 3175 3200 |

Seed-paired differences in final loss (`runs/attribution_stats.py`):

| comparison | mean | se | paired t, one-sided | 95% CI |
|---|---|---|---|---|
| Muon − COSMOS-r32 | +0.00257 | 0.00031 | p = 0.0006 | +0.0017 to +0.0034 |
| Muon − control | +0.00228 | 0.00052 | p = 0.0058 | +0.0008 to +0.0037 |
| control − COSMOS-r32 | +0.00029 | 0.00031 | p = 0.20 | −0.0006 to +0.0012 |

Decision rule, fixed before the runs: the subspace contributes if
control − r32 > 0 at p < 0.05; NorMuon explains the edge if
|control − r32| < 0.001 and the control beats Muon at p < 0.05. The
second branch holds. The control reproduces 89% of the r32 edge; the
subspace's share is 0.0003, with an interval that includes zero and
tops out at 0.0012. With five seeds the exact sign-flip p-value cannot
go below 1/32, which both Muon comparisons reach.

What the subspace does do: it leads the control early, and the lead
decays through training. Mean control − r32 gap: +0.099 at step 125,
+0.017 at 500, +0.005 at 1000, +0.0016 at 2000, +0.0004 at 2500. Muon
leads both at step 125 (by 0.076 over r32) and trails from step 500 on.
This is the control starting slow, not rank 32 starting fast: at the
same lr/wd, Muon is level with rank 32 at step 125 and 0.10 ahead of
the control (Sec. 2.4).

At Muon's hyperparameters (lr .025 / wd .05, seeds 0/1, runs 59/60)
the control crosses at 3175/3200 with finals 3.27439/3.27750: ahead of
Muon by 0.0035/0.0023 and 50 steps at both seeds, so its edge does not
depend on COSMOS's lr/wd. COSMOS-r32 at the same hyperparameters (runs
41/42) finished at 3.27899/3.27610.

Scope: rank 32, 124M parameters, one benchmark. Ranks above 32 and
COSMOS without the NorMuon update were tested afterwards (Sec. 2.4):
higher ranks beat the control. Without NorMuon, rank 32 finishes ahead
of the rank-0 cell but behind plain Muon, so it shows no gain of its
own there either.

### 2.2 Subspace upkeep: QR cadence and Sinkhorn iterations (runs 43–54)

Each cell is first obs <=3.28 / final, with the change against the
seed-paired COSMOS-r32 baseline (QR every step, 10 Sinkhorn
iterations; runs 23/25).

| variant | seed 0 | seed 1 |
|---|---|---|
| QR every 2 steps | 3225 / 3.27810 (+25, +0.0018) | 3225 / 3.27916 (+25, +0.0023) |
| QR every 4 steps | 3225 / 3.27864 (+25, +0.0023) | 3200 / 3.27665 (0, −0.0003) |
| QR every 8 steps | 3200 / 3.27794 (0, +0.0016) | 3200 / 3.27748 (0, +0.0006) |
| Sinkhorn 5 iterations | 3175 / 3.27608 (−25, −0.0003) | 3200 / 3.27756 (0, +0.0007) |
| Sinkhorn 3 iterations | 3200 / 3.27764 (0, +0.0013) | 3200 / 3.27727 (0, +0.0004) |
| Sinkhorn 1 iteration | 3225 / 3.27870 (+25, +0.0024) | 3225 / 3.27928 (+25, +0.0024) |

QR cadence: five of six finals sit above baseline, but the shift is
not ordered in k (every-8 is the closest), so +0.001–0.002 is at the
edge of same-seed rerun noise (runs 37/38 moved +0.0001/+0.0008 with
no real change). A refresh every 8 steps starts behind (step 125:
4.77 vs 4.67) and recovers. Sinkhorn: 5 and 3 iterations are within
noise; 1 iteration costs 0.0024 and 25 steps at both seeds.

Step time on one node: QR every 8 steps 398.7 ms against 401.7 ms
(−0.7%); 1 Sinkhorn iteration 401.0 ms (−0.2%). The whole subspace
path costs 1.4% of step time at rank 32 (Sec. 3), which bounds what
any of these knobs can save. The rank-0 control drops both components
and matches the final loss, so at this rank they do not matter for
cost.

### 2.3 Newton-Schulz tolerance: what the probes say

Runs 31–36: COSMOS-r32 holds at 6 NS iterations where Muon loses
0.010–0.013. Candidate explanation (deflation): removing the dominant
directions shrinks the residual's Frobenius norm, so after Frobenius
normalization the remaining singular values start larger and need
fewer iterations.

Offline check of the premise (`runs/deflation_spectra_scratch.py`,
log `runs/deflspec_run.log`; step-2750 checkpoints, saved momentum
buffer as the proxy for the NS input, fp64 singular-value polynomials):
- Deflation removes exactly 32 directions, shrinks the Frobenius norm
  to 0.57–0.69x, and raises the normalized remaining singular values
  1.3–1.6x (smallest nonzero, 10th percentile and mean; every shape).
- On the nonzero support the residual orthogonalizes better than the
  full momentum at 6 iterations: error 0.19 vs 0.34 (MLP fc), 0.16 vs
  0.34 (MLP proj), 0.53 vs 0.64 (attention).
- The earlier reading that the residual orthogonalizes worse was an
  artifact: the metric counted the 32 exactly-zero deflated directions
  as misses (0.2041 = sqrt(32/768) at NS12).

So the premise holds on this proxy. Whether it explains the end-to-end
split is a separate question. `runs/ns_norm_shape_scratch.py` (log
`runs/nsnorm_run.log`) shows that a spectral-norm start would
orthogonalize Muon's momentum at 6 iterations better than deflation
does for COSMOS: share of directions above 0.9 is 98/95/63%
(fc/proj/attention) against 75/79/50%, with Frobenius-normalized Muon
at 57/65/34%. If input orthogonalization were the whole story, Muon
with a spectral-norm start should recover. Runs 55/56 tested that and
do not settle it:
- They are 500-step runs, so their LR cools from step 150 and their
  step-500 loss is not comparable to the 3250-step NS6/NS12 runs. This
  was a design error in the probe.
- At step 125, where the schedules agree: spectral-norm NS6
  4.758/4.752, Frobenius NS6 4.785/4.779, NS12 4.587/4.599 — 13% and
  15% of the gap recovered.
- Against the one same-schedule reference (500-step NS12 Muon, seed 0,
  run20): +0.035 at step 500.

Reading: little early rescue. Either the late-checkpoint proxy does
not describe early training, where NS6 does most of its damage, or
the tolerance comes from something else the COSMOS path has and Muon
lacks: the fixed-norm rescale (Muon applies the raw NS output, which
at 6 iterations is 9–29% short of nominal norm on this proxy) or the
NorMuon update. The rank-0 control has both and no deflation, so the
control at 6 iterations separates these, and a full-length
spectral-norm run gives the missing final-loss comparison. Neither has
been run.

### 2.4 Rank against the control, and NorMuon switched off (runs 70–96, 105–107)

Seeds 0–2, 8 GPUs, 3250 steps. Every cell runs at lr .04 / wd .025,
not re-tuned per cell. Decision rules were fixed before submission;
numbers from `runs/rank_normuon_stats.py`. "NorMuon off" skips only the
second-moment step on the rectangular matrices (SinkSOAP: its own
`apply_normuon=False`); `research_stack/test_variant_math_cpu.py`
checks each switch against its base script.

Final val loss, mean of seeds 0–2 (first observed step <= 3.28):

| subspace | NorMuon on | NorMuon off |
|---|---|---|
| rank 0 | 3.27620 (3200 3200 3175) | 3.28388 (none) |
| rank 32 | 3.27635 (3200 3200 3175) | 3.28148 (— — 3250) |
| rank 256 | 3.27411 (3175 3175 3150) | not run |
| rank 512 | 3.27098 (3125 3125 3125) | 3.27473 (3175 3175 3175) |
| full (SinkSOAP) | 3.26845 (3100 3125 3100) | 3.26954 (3100 3125 3125) |

Muon at its own lr/wd, seeds 0–2: 3.27895 (3225 3250 3225).

Rank against the control (rule: beats it if control − X ≥ 0.0015 on
average, positive at every seed, paired t one-sided p < 0.05):

| X | control − X per seed | mean | p | 95% CI | verdict |
|---|---|---|---|---|---|
| rank 256 | +0.00222 +0.00230 +0.00175 | +0.0021 | 0.003 | +0.0014 to +0.0028 | beats |
| rank 512 | +0.00536 +0.00576 +0.00454 | +0.0052 | 0.002 | +0.0037 to +0.0068 | beats |
| SinkSOAP | +0.00933 +0.00709 +0.00682 | +0.0078 | 0.005 | +0.0043 to +0.0112 | beats |

The rank-32 null does not extend upward. Quality improves steadily
from rank 256 on, and full rank is best; rank 32 still ties the
control. On 1 GPU, ranks 64 and 128 (single runs) sat at rank 32's
level, which puts the start of the gain between 128 and 256, on thin
evidence.

Subspace and NorMuon together. The rank-0 cell with NorMuon off failed
its check against Muon (below), so the subspace gain and the
interaction are given twice: against that cell (seeds 0–2, the pre-set
rule) and with Muon at the same lr/wd in its place (runs 39/40, seeds
0/1; added after the runs).

| | rank 32 | rank 512 | full |
|---|---|---|---|
| NorMuon's gain, r(off) − r(on) | +0.0051 | +0.0038 | +0.0011 (p = 0.05) |
| subspace gain, NorMuon on (control − r) | −0.0002 | +0.0052 | +0.0078 |
| subspace gain, NorMuon off, against the rank-0 cell | +0.0024 | +0.0091 | +0.0143 |
| interaction, against the rank-0 cell | +0.0025 | +0.0039 | +0.0066 |
| subspace gain, NorMuon off, against Muon | −0.0020 | +0.0059 | +0.0112 |
| interaction, against Muon | −0.0020 | +0.0003 | +0.0030 |

Against the rank-0 cell the interaction is positive at every seed and
rank, which the pre-set rule calls substitutes. That verdict leans on
the failed cell. With Muon in its place the interaction is −0.0020 at
rank 32 (−0.0030 / −0.0010), +0.0003 at rank 512 (−0.0005 / +0.0012)
and +0.0030 at full rank (+0.0018 / +0.0041). Only the full-rank
overlap holds both ways. NorMuon's gain, which needs no rank-0 cell,
says the same: 0.0051 at rank 32, 0.0038 at rank 512, 0.0011 on top of
SinkSOAP. The drop from rank 512 to full is resolved (0.0027, 95% CI
+0.0020 to +0.0034); the drop from 32 to 512 is not (0.0014, CI −0.0027
to +0.0055). At rank 0, NorMuon's gain is 0.0077 against the rank-0
cell and 0.0037 against Muon (seeds 0/1). Without NorMuon, rank 32 is
0.0024 ahead of the rank-0 cell (p = 0.04) and 0.0020 behind Muon, so
it shows no gain of its own.

Sanity gate failed. Rank 0 with NorMuon off was meant to reproduce
Muon at the same lr/wd (runs 39/40). It is 0.0040 / 0.0037 worse at
seeds 0/1 (band ±0.0015) and never reaches 3.28. The scripts differ
only in the update function, and the update functions differ only in
their last step: the COSMOS path rescales every update to the nominal
Muon Frobenius norm, where Muon applies the raw NS output. On CPU the
directions agree (cosine ≥ 0.999999).

The gap opens at the start. After 12 steps the rank-0 path is at 6.496
with or without NorMuon, against 6.33–6.35 for every rank from 32 up
and 6.378 for Muon at its own lr (1-GPU smoke runs on a 12-step
schedule, comparable only with each other; `sbatch/smoke/*_run.log`).
In the full runs, val loss minus Muon at the same lr/wd, mean of seeds
0/1:

| step | 125 | 500 | 1000 | 2000 | 3250 |
|---|---|---|---|---|---|
| rank 0, NorMuon off | +0.129 | +0.026 | +0.014 | +0.007 | +0.0039 |
| rank 0, NorMuon on (control) | +0.100 | +0.003 | −0.002 | −0.004 | −0.0037 |
| rank 32, NorMuon off | +0.065 | +0.008 | +0.004 | +0.003 | +0.0020 |
| rank 32, NorMuon on | +0.004 | −0.013 | −0.008 | −0.005 | −0.0038 |
| rank 512, NorMuon off | +0.015 | −0.012 | −0.009 | −0.007 | −0.0059 |
| rank 512, NorMuon on | −0.041 | −0.027 | −0.014 | −0.011 | −0.0093 |
| SinkSOAP, NorMuon off | −0.072 | −0.031 | −0.018 | −0.014 | −0.0112 |
| SinkSOAP, NorMuon on | −0.095 | −0.033 | −0.020 | −0.014 | −0.0119 |

Late in training the rescale does nothing: at step 2750 the NS12
output is already at 1.000 of nominal norm on the MLP matrices and
0.994–0.996 on attention (`nsnorm_run.log`). So the cost comes from
the first steps.

Run 114 confirms the cause (1 GPU, seed 0: the rank-0 path over the
first 150 steps of the full schedule, with the rescale as the only
switch):

| val loss at step | 12 | 25 | 50 | 125 |
|---|---|---|---|---|
| rescale off (Muon + NorMuon step) | 6.389 | 5.948 | 5.372 | 4.607 |
| rescale on (the control) | 6.543 | 6.071 | 5.547 | 4.744 |
| difference | +0.153 | +0.123 | +0.175 | +0.137 |

The run also logs the factor the rescale multiplies each update by:
nominal norm over the norm of the NS12 output. In the first steps NS12
does not lift the attention momentum fully, and the rescale turns that
shortfall into a longer step.

| factor, mean over matrices, at step | 2 | 3–6 | 12 | 30 | 70 | 150 |
|---|---|---|---|---|---|---|
| attention (768×768), rescale applied | 1.8 (proj only) | 1.85–2.05 | 1.63 | 1.37 | 1.11 | 1.03 |
| attention, rescale not applied | 1.8 (proj only) | 1.78–1.94 | 1.50 | 1.16 | 1.05 | 1.02 |
| MLP proj (768×3072), rescale applied | 1.55 | 1.22–1.25 | 1.17 | 1.03 | 1.00 | 1.00 |
| MLP fc (3072×768), rescale applied | no update | 1.03–1.17 | 1.09 | 1.01 | 1.00 | 1.00 |

Single attention matrices reach 2.7. At step 1 every block update is
zero (the output head starts at zero, so no gradient reaches the
blocks), and at step 2 only the proj matrices move. Muon's shorter
early update on the attention matrices acts as a warmup, and the
rescale removes it. In the 8-GPU runs the early deficit shrinks as
rank grows.

What this changes:
- The NorMuon-off cells are the COSMOS code path with one switch off,
  not plain Muon, and they run at an lr chosen for the NorMuon-on
  version.
- The control starts 0.10 behind Muon and rank 32 starts level with
  it, so the subspace's early lead over the control (Sec. 2.1) is the
  control's slow start. With NorMuon on, that deficit is gone by step
  2500 (control − r32 = +0.0002); with NorMuon off a residue stays.
- Whether the control's final loss still carries any of it was open
  until the control was run without the rescale (next paragraph):
  within the pre-set band it does not.
- All cells share one lr, so the sizes here may move under per-cell
  tuning.

The control without the rescale (runs 105–107, seeds 0–2; pre-set rule
R4, `runs/headstart_stats.py`). It is Muon plus the NorMuon step on
the rectangular matrices: the rank-0 path with Muon's own scaling in
place of the fixed-norm rescale, bit-identical to Muon's update on the
square matrices in the CPU check.

| final val loss | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| old control (with the rescale) | 3.27638 | 3.27691 | 3.27531 | 3.27620 |
| control without the rescale | 3.27481 | 3.27605 | 3.27539 | 3.27542 |
| old − new | +0.00157 | +0.00086 | −0.00008 | +0.00078 |

Rule: the repair helps if old − new is ≥ 0.0015 on average and
positive at every seed; no effect if the mean is within ±0.001.
Verdict: no effect. The slow start is gone (step 125: 4.603 / 4.598 /
4.558 against 4.755–4.763 for the old control), and the gap it left
closes over training: old − new is +0.158 at step 125, +0.010 at step
1000 and +0.0012 at the end (seeds 0/1).

Gains against the new control, same statistic as above (added after
the runs; the pre-set rank rule was against the old control):

| X | new control − X per seed | mean | p | 95% CI |
|---|---|---|---|---|
| rank 32 | −0.00154 −0.00085 −0.00041 | −0.0009 | — | −0.0024 to +0.0005 |
| rank 256 | +0.00065 +0.00144 +0.00183 | +0.0013 | 0.03 | −0.0002 to +0.0028 |
| rank 512 | +0.00379 +0.00490 +0.00462 | +0.0044 | 0.003 | +0.0030 to +0.0059 |
| SinkSOAP | +0.00776 +0.00623 +0.00690 | +0.0070 | 0.002 | +0.0051 to +0.0089 |

Rank 512 and SinkSOAP beat either control. Rank 256 met the 0.0015 bar
against the old control (+0.0021) and does not against the new one
(+0.0013). The rank arms keep the rescale and the new control does
not, so a gain against the new control is the subspace's gain less
whatever the rescale costs that arm; rank 32, which ties the old
control, ends 0.0009 behind the new one (not resolved).

The new control also gives the rank-0 cells that the failed gate
called for (seeds 0/1; added after the runs): rank 0 with NorMuon off
is Muon at the same lr/wd, rank 0 with NorMuon on is the new control.

| seeds 0/1 | rank 0 | rank 32 | rank 512 | full |
|---|---|---|---|---|
| NorMuon's gain | +0.0050 | +0.0057 | +0.0034 | +0.0008 |
| interaction, gain at rank 0 − gain at rank r | | −0.0008 (−0.0015 / −0.0001) | +0.0015 (+0.0011 / +0.0020) | +0.0042 (+0.0034 / +0.0049) |

NorMuon is worth 0.005 at ranks 0 and 32, 0.0034 at rank 512 and
0.0008 on top of SinkSOAP. The overlap is clear at full rank, sits at
the edge of the pre-set bar at rank 512 (+0.0015, positive at both
seeds) and is absent at rank 32.

Where the rank is needed (seeds 0/1, descriptive): rank 32 everywhere
with rank 512 on one group of sides. Precondition met (r32 − r512 =
+0.0053 / +0.0058). Share of the rank-512 gain recovered:

| rank 512 on | finals s0 / s1 | share s0 / s1 | mean share | step time vs Muon-cost reference |
|---|---|---|---|---|
| attention matrices (768×768) | 3.27674 / 3.27496 | −0.07 / +0.34 | 0.13 | +7.1% (node 020-2-0) |
| MLP, 768-wide side | 3.27455 / 3.27457 | +0.34 / +0.41 | 0.37 | +3.6% (node 014-23-0) |
| MLP, 3072-wide side | 3.27583 / 3.27499 | +0.10 / +0.33 | 0.21 | +3.5% / +4.0% (both nodes) |
| all sides (uniform rank 512) | 3.27102 / 3.27115 | 1 | 1 | +10.9% / +14.4% |

No group carries the gain alone (pre-set bar: share ≥ 0.5); the shares
sum to 0.72, at the low edge of the 0.7–1.3 band that reads as "gains
add across groups". The 768-wide side gives the most gain for the least
cost: rank 32 itself costs +1.6% on node 014-23-0, so that side adds
about 2 points of step time for 37% of the gain, against 13 points for
uniform rank 512.

Cost and time to target (8 GPUs, same node only; steady step time over
steps 1000–3250, relative to Muon):

| arm | node 020-2-0 (Muon 396 ms) | node 014-23-0 (rank-0 off, 299 ms) | added ms | s to 3.28, node 020-2-0 |
|---|---|---|---|---|
| Muon | — | — | — | 1309, 1310, 1319 |
| rank-0 control | +0.1% | — | ~0 | 1292, 1302 (1331 cold compile) |
| rank 32 | +1.4% | +1.6% | ~5 | 1310 |
| rank 256 | +5.5% | +7.4% | ~21–22 | 1362, 1396 |
| rank 512 | +10.9% | +14.4% | ~43 | 1408 |
| SinkSOAP | +63.8% | +85.9% | ~253–257 | 2014 |

Node 014-23-0 had no Muon run; rank 0 with NorMuon off runs at Muon's
cost there and serves as the reference. The added milliseconds match
across the two nodes; only the rest of the step differs. At this scale,
no subspace setting reaches 3.28 sooner in wall-clock than Muon or the
control. As a rough break-even, suppose the added milliseconds stayed
fixed while the rest of the step grew. They will not exactly, since QR
and eigh costs grow with width. Rank 512 would overtake the control
once the rest of the step takes about 2 s (here 0.3–0.4 s), and
SinkSOAP at about 9 s.

### 2.5 When the lead is built, and how the updates differ (descriptive)

Nothing in this section is an intervention. Sec. 2.6 tests the
timing; what the difference between the updates is made of has no test
yet.

Lead in steps of an arm over a reference at step t: the step at which
the reference's val curve reaches the arm's loss at t, minus t
(`runs/lead_over_training_scratch.py`; linear interpolation between
validation checkpoints, mean over paired seeds, 8 GPUs).

| lead in steps, at step | 250 | 500 | 1000 | 1250 | 2000 | 3000 |
|---|---|---|---|---|---|---|
| SinkSOAP over Muon, same lr/wd (2 seeds) | 40 | 61 | 88 | 101 | 98 | 98 |
| rank 512 over Muon, same lr/wd (2 seeds) | 29 | 50 | 62 | 78 | 77 | 73 |
| control over Muon, same lr/wd (2 seeds) | −9 | −4 | 10 | 21 | 24 | 25 |
| SinkSOAP over Muon, own lr/wd (3 seeds) | 27 | 55 | 108 | 128 | 144 | 96 |
| SinkSOAP over the old control (3 seeds) | 59 | 64 | 73 | 74 | 70 | 61 |
| rank 512 over the old control (3 seeds) | 48 | 51 | 52 | 49 | 49 | 40 |
| SinkSOAP over the control without the rescale (3 seeds) | 22 | 28 | 38 | 52 | 53 | 53 |
| rank 512 over the control without the rescale (3 seeds) | 9 | 13 | 15 | 25 | 32 | 31 |
| control without the rescale over Muon, same lr/wd (2 seeds) | 19 | 34 | 54 | 53 | 50 | 35 |

No arm gains on Muon after about step 1250, where the lr is at 0.88 of
its peak (the cooldown starts at step 975). Against Muon at the same
lr/wd the SinkSOAP lead is 63% built by step 500 and complete by step
1250. Against Muon at its own lr/wd it peaks at 151 near step 1500 and
falls back to 96. Leads over the old control are inflated early by
its slow start (Sec. 2.4): against the control without the rescale
SinkSOAP is 22 steps ahead at step 250 and about 50 from step 1250 on.
Half of SinkSOAP's lead over Muon at the same lr/wd is this control's
own lead over Muon.

On 1 GPU (seed 0, single runs, lead over Muon run 5): SinkSOAP with an
eigenbasis refreshed every 10 steps from step 0 (runs 8, 12) is 132–133
steps behind at step 750 and 65–76 behind at step 3000; the same
algorithm with a fresh basis for the first 200 steps only (run 13) is
79 ahead at step 3000. So an early difference can last. It need not:
with NorMuon on, the control's early deficit against rank 32 is gone by
step 2500. Whether SinkSOAP's lead is kept once the curvature is
switched off was therefore open. Sec. 2.6 tests it: it is not kept.

Update geometry (`runs/update_geometry_scratch.py`; tables across
states by `runs/update_geometry_table.py`): from the momentum and Gram
EMAs of each of the 72 block matrices of a saved state, in fp64, build
the Muon update (exact polar factor), the SinkSOAP update, and the
four-block rank-r update with the top-r Gram eigenvectors as its
subspace, all at the same norm and before the NorMuon step. The "share
of the way" of an update X is 1 − ‖X − SinkSOAP‖ / ‖Muon − SinkSOAP‖.
States: run 115 (SinkSOAP, 1 GPU, seed 0) at steps 12–1000, where the
saved gradient gives the exact Nesterov momentum, and the run 13
checkpoint at step 2750 (a different run; momentum buffer as the
proxy). The three matrix types hold the same number of parameters, so
"all" is their plain mean.

| step | 12 | 50 | 125 | 250 | 500 | 1000 | 2750 |
|---|---|---|---|---|---|---|---|
| cosine SinkSOAP vs Muon: MLP fc (3072×768) | 0.77 | 0.83 | 0.88 | 0.92 | 0.93 | 0.93 | 0.93 |
| MLP proj (768×3072) | 0.71 | 0.77 | 0.84 | 0.87 | 0.88 | 0.88 | 0.88 |
| attention (768×768) | 0.77 | 0.68 | 0.72 | 0.78 | 0.79 | 0.80 | 0.81 |
| share of the way, all matrices: rank 32 | 1% | 3% | 4% | 4% | 4% | 4% | 4% |
| rank 256 | 17% | 27% | 29% | 28% | 28% | 27% | 27% |
| rank 512 | 36% | 50% | 53% | 51% | 51% | 50% | 50% |
| damping scale τ over the rms singular value, fc / proj / attention (see below) | 0.01 / 0.01 / 0.01 | 0.07 / 0.04 / 0.04 | 0.16 / 0.17 / 0.18 | 0.24 / 0.26 / 0.25 | 0.25 / 0.31 / 0.25 | 0.26 / 0.30 / 0.28 | 0.36 / 0.37 / 0.38 |

When. The two updates differ most in the first 125 steps, and from
step 250 on their relation does not change: every cosine is within
0.03 of its value at step 2750, and the rank shares stay within 3
points from step 50. Over the same stretch the lead over Muon grows
from 40 steps (step 250) to 101 (step 1250) and then stops, with the
lr still at 0.88 of its peak and the two updates differing as before.
So the lead does not stop growing because the updates become alike.

Rank. At every state from step 50 the rank shares are in line with
the loss gains: 3–4% / 27–29% / 50–53% of the way at rank 32 / 256 /
512, against 0% / 27% / 67% of the full-rank loss gain (Sec. 2.4). The leading
eigenvectors are the right ones to take: with r eigenvectors drawn at
random on each side (`runs/update_geometry_subset_scratch.py`, steps
250 and 1000) the share falls to 1–2 / 12–13 / 34–35% on attention
and 1 / 6–8 / 14–16% on MLP fc, and on MLP proj a random or a bottom-r
set covers nothing (−12% to +1%). At step 12 the gap is wider still:
on attention rank 512 covers 63% with the top set and 4% with a random
one. But no small set holds the difference: the best 256 of 768
directions cover a third of the way on attention and a quarter on the
MLP matrices. Rank 32 does move the update (15–42% of its norm away
from Muon), but not towards SinkSOAP.

What the difference is made of. Write the momentum as U S Vᵀ, so that
Muon is U Vᵀ, and let B = Uᵀ X V for the SinkSOAP update X. The squared
difference splits exactly into three parts: Σ (B_ii − 1)², SinkSOAP
taking steps of a different size along Muon's own directions; the
off-diagonal of B, SinkSOAP mixing those directions; and the part of X
outside the momentum's row and column space, which exists only on the
3072-wide (hidden-neuron) side of the MLP matrices. Step 1000 of run
115, with step 2750 of run 13 in brackets; the second block is the
share of the way of updates a cheaper method could form
(`runs/update_geometry_parts_scratch.py`):

| | MLP fc | MLP proj | attention |
|---|---|---|---|
| ‖SinkSOAP − Muon‖ over the update norm | 0.38 [0.37] | 0.49 [0.49] | 0.64 [0.62] |
| of its square: step sizes along Muon's directions | 17% [17%] | 14% [13%] | 51% [53%] |
| mixing between Muon's directions | 40% [36%] | 23% [24%] | 49% [47%] |
| outside the momentum's row/column space | 43% [47%] | 63% [63%] | 0 |
| share of the way: rank 32 / 256 / 512, top eigenvectors | 4 / 25 / 44% | 5 / 24 / 40% | 5 / 33 / 65% |
| the same ranks, random eigenvectors | 1 / 6 / 14% | −1 / −7 / −12% | 1 / 12 / 35% |
| Muon with small singular directions damped, τ = 0.25 rms | 7% [6%] | 3% [3%] | 26% [28%] |
| Muon with the best per-neuron rescaling of rows and columns (least-squares bound) | 6% [5%] | 8% [7%] | 6% [6%] |
| SinkSOAP's directions with every singular value set to 1 | 28% [30%] | 44% [44%] | 9% [8%] |
| the SinkSOAP balance in the neuron basis, no rotation | −96% [−72%] | −50% [−23%] | −39% [−27%] |

- The two matrix families differ. On attention half of the squared
  difference is step size: Muon with damped small singular directions,
  which needs no curvature memory, goes 26–28% of the way, and
  SinkSOAP's own directions with flat singular values only 8–9%. On
  the MLP matrices it is the reverse: step sizes are 13–17% of the
  squared difference, flat singular values in SinkSOAP's directions go
  28–44% of the way, and the largest part (43–63%) lies outside the
  momentum's span on the hidden side, where Muon cannot move at all.
  The split is stable from step 250 on.
- The damping has a simple form. SinkSOAP's step along the momentum's
  i-th singular direction follows c · s_i / sqrt(s_i² + τ²): a full
  step on the large directions and a step in proportion to the singular
  value on the small ones, where Muon takes a full step on every
  direction. R² of this fit is 0.91–0.99 from step 125 on. At each
  state the three families give nearly the same τ (first table), and
  it grows over training from 0.01 of the rms singular value at step
  12 to 0.25 at step 250 and 0.37 at step 2750. At steps 12 and 50
  there is little damping to speak of, and a fixed τ = 0.25 moves Muon
  away from SinkSOAP (−36% to −50% at step 12).
- Early, the MLP difference is almost all direction: at step 12 flat
  singular values in SinkSOAP's directions go 63–64% of the way on both
  MLP matrices, against 24–44% from step 50 on.
- It is not a per-neuron effect. The best diagonal rescaling of the
  rows and columns of Muon's update, the kind of change the NorMuon
  step makes, covers at most 11% of the way at any state (5–8% from
  step 250 on). NorMuon and SinkSOAP overlap in final loss at full
  rank (Sec. 2.4) without making similar changes to the update.
- The rotation is what matters, not the balance alone: the same
  Sinkhorn balance in the neuron basis is further from SinkSOAP than
  Muon is, and on the square matrices SinkSOAP built in the momentum's
  own singular basis is Muon (distance 0.003–0.014 of the norm, from
  the eps floor on the smallest directions). There, all of SinkSOAP's
  difference from Muon comes from the Gram eigenbasis not being the
  momentum's singular basis.

Limits. One run's states to step 1000 (seed 0, 1 GPU) and one
checkpoint of another run. Distances between updates, not loss: which
part carries the loss gain (step sizes or directions, attention or
MLP) is untested. Exact eigenbases, not tracked ones, and the NorMuon
step is left out. Muon is the exact polar factor, which NS12 does not
reach in the first steps (its output is 1.5x short of the nominal norm
on attention at step 12 and within 2% by step 150, Sec. 2.4), so the
columns for steps 12–125 compare SinkSOAP with an idealized Muon.
Damped polar updates, noise-aware polar updates and the polar factor
of a Shampoo-whitened gradient exist as methods in recent work, and
the decomposition and the damping form used above are published (Sec.
8.4, read after this section was written); what is measured here is
how much of a full-rank curvature method's update each kind of change
accounts for.

### 2.6 Is the gain a head start? Curvature switched off and on (runs 97–107)

Seeds 0/1, 8 GPUs, 3250 steps, lr .04 / wd .025. Rules R5 and R6 were
fixed before submission (`runs/predictions.md`), and
`runs/headstart_stats.py` was committed before any of these runs
started. Arms: SinkSOAP until step K, then the control's update (K =
250, 500, 1250); and the control's update until step 1250, then
SinkSOAP, with the Gram EMAs warmed over the 200 steps before the
switch. The control is the one without the rescale (Sec. 2.4), and the
momentum and NorMuon buffers carry across the switch.
`research_stack/test_variant_math_cpu.py` checks the windowed optimizer
bit for bit against a reference built from the two parent updates.

Share of the SinkSOAP gain an arm ends with: (control − arm) /
(control − SinkSOAP), final val loss, per seed. The rules need control
− SinkSOAP ≥ 0.003 at both seeds (0.0078, 0.0062: met).

| arm | final, seed 0 | final, seed 1 | share of the gain | pre-set verdict |
|---|---|---|---|---|
| control | 3.27481 | 3.27605 | 0 | |
| SinkSOAP until step 250 | 3.27478 | 3.27653 | +0.00 / −0.08 | lost |
| SinkSOAP until step 500 | 3.27456 | 3.27623 | +0.03 / −0.03 | lost |
| SinkSOAP until step 1250 | 3.27213 | 3.27370 | +0.35 / +0.38 | partial |
| SinkSOAP from step 1250 | 3.27071 | 3.27087 | +0.53 / +0.83 | late gain |
| SinkSOAP throughout | 3.26705 | 3.26982 | 1 | |

Rules: switched off, "head start" if the mean share is ≥ 0.8 and both
seeds ≥ 0.6, "lost" if the mean is ≤ 0.3 and both ≤ 0.5, else partial;
switched on, "late gain" if the mean is ≥ 0.6 and both ≥ 0.4.

Val loss minus the control at the same step, mean of seeds 0/1:

| step | 125 | 250 | 500 | 750 | 1000 | 1250 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SinkSOAP throughout | −0.036 | −0.030 | −0.014 | −0.013 | −0.008 | −0.010 | −0.008 | −0.007 | −0.007 | −0.007 | −0.0070 |
| until step 250 | −0.031 | −0.027 | −0.004 | +0.000 | +0.002 | +0.003 | +0.002 | +0.002 | +0.001 | +0.000 | +0.0002 |
| until step 500 | −0.030 | −0.027 | −0.012 | −0.008 | −0.002 | −0.001 | −0.000 | +0.001 | +0.001 | +0.000 | −0.0000 |
| until step 1250 | −0.032 | −0.029 | −0.014 | −0.008 | −0.006 | −0.007 | −0.008 | −0.005 | −0.004 | −0.003 | −0.0025 |
| from step 1250 | +0.001 | −0.003 | −0.000 | +0.001 | −0.000 | −0.001 | +0.002 | −0.002 | −0.004 | −0.005 | −0.0046 |

- It is not a head start. If the lead were kept, a run would end with
  the share of the final lead it held at the switch: 0.34 / 0.43, 0.52
  / 0.46 and 0.81 / 0.91 at K = 250, 500 and 1250 (lead in steps at K
  over the end lead, per seed). It ends with 0.00 / −0.08, 0.03 / −0.03
  and 0.35 / 0.38.
- What is built early is forgotten within a few hundred steps. After
  the switch at step 250 the 0.027 lead is gone by step 750, and the
  run then sits 0.002–0.003 behind the control until about step 2000.
  After the switch at step 500 the lead is gone by step 1250.
- Late curvature pays. Switched on at step 1250, with 62% of the steps
  left, SinkSOAP ends with 68% of the full gain. Nothing shows for the
  first 250 steps after the switch; the gap then opens to −0.0045 by
  step 2750.
- The two windows add. Steps 0–1250 alone leave 36% and steps
  1250–3250 alone 68%: 1.04 together (0.87 and 1.21 at the two seeds).
  Steps 0–500 alone leave nothing, so if the windows add, the first
  1250 steps earn their 36% between steps 500 and 1250. It follows
  that SinkSOAP from step 500 should keep the whole gain; Sec. 2.9
  runs that arm, and it keeps 98%.
- From step 1000 on, SinkSOAP throughout sits a near-constant
  0.007–0.010 below the control. The lead in steps is this offset
  divided by the slope of the loss curve.

Reading. The four joint readings fixed in advance paired "head start"
or "lost" at step 1250 with a late gain or none. The outcome, partial
at step 1250 with a late gain, is not one of them. The nearest is that
the gain belongs to the optimizer that is running: it relaxes to that
optimizer's level within a few hundred steps while the lr is at its
peak, and more slowly in the cooldown, which is why a switch at step
1250 leaves a third of it at the end.

Cost (node 020-2-0). SinkSOAP from step 1250 takes 1826 s of train
time, against 1317–1351 s for the control and 2111 s for SinkSOAP
throughout, for 0.0046 of the 0.0070: the gain per added second is the
same as for SinkSOAP throughout. No window arm reaches 3.28 sooner in
wall-clock than the control: 1745 s (from step 1250) and 1590 s (until
step 1250) against 1288–1321 s.

Sanity checks set in advance. Before its switch an arm should track
its parent: within ±0.01 of SinkSOAP for the switch-off arms and
±0.005 of the control for the switch-on arm. Two checkpoints fall
outside: SinkSOAP-until-500 at seed 0 is 0.017 above SinkSOAP at step
125 (0.002 at step 250), and the switch-on arm at seed 0 is 0.0053
from the control at step 875. Four same-seed copies of the SinkSOAP
start differ by up to 0.017 at step 125 (4.559–4.575), so the bands
were tighter than run-to-run noise at the first checkpoint; the code
before the switch is bit-identical to the parent's in the CPU check.

Limits. Two seeds per window arm; one switch point for switching on
here and a second, step 500, in Sec. 2.9; one lr and one schedule
shape. A switch changes the update rule under
running momentum and NorMuon buffers, so a transient of its own cannot
be excluded: the run switched off at step 250 is 0.002–0.003 behind
the control for about a thousand steps afterwards.

### 2.7 Twice the steps (runs 108–113)

Seeds 0/1, 8 GPUs, 6500 steps: Muon at its own lr/wd, the control
without the rescale, and SinkSOAP, each at the lr/wd of its 3250-step
runs. The schedule keeps its shape, so the lr is flat to step 1950
instead of 975, and the two schedules are the same procedure up to
step 975. Rule R7 was fixed with R4–R6 before submission. The Muon and
SinkSOAP runs first stopped at step 3800 for lack of data (`RUNS.md`,
incidents), and those partial curves were seen before the reruns
reported here.

| final val loss, seed 0 / 1 | 3250 steps | 6500 steps |
|---|---|---|
| Muon, own lr/wd | 3.27790 / 3.27978 | 3.19406 / 3.19431 |
| control | 3.27481 / 3.27605 | 3.18978 / 3.18931 |
| SinkSOAP | 3.26705 / 3.26982 | 3.18363 / 3.18503 |
| control − SinkSOAP | 0.00776 / 0.00623 | 0.00615 / 0.00428 |
| Muon − control | 0.00309 / 0.00373 | 0.00428 / 0.00500 |
| Muon − SinkSOAP | 0.01085 / 0.00996 | 0.01043 / 0.00928 |

The rule. End lead: SinkSOAP's lead over the control in steps, averaged
over the checkpoints between 0.85 T and 0.95 T. rho = end lead at 6500
steps over end lead at 3250 steps: "fixed head start" if rho ≤ 1.3,
"sustained" if rho ≥ 1.7, else in between. t90: the first checkpoint
where the seed-mean lead reaches 90% of the end lead; "time-locked" if
t90 at 6500 steps over t90 at 3250 steps is ≤ 1.25, "phase-locked" if
it is ≥ 1.6.

| | 3250 steps | 6500 steps | ratio | pre-set verdict |
|---|---|---|---|---|
| end lead in steps, seed 0 / 1 | 63 / 51 | 88 / 61 | rho 1.30 | in between |
| t90, step | 2250 | 1250 | 0.56 | time-locked |

Control − SinkSOAP in val loss, mean over the 125-step checkpoints of
each window (seeds 0/1), and the lead in steps over the same
checkpoints (up to 0.95 T; later ones lie past the end of the
control's curve):

| steps | 250–500 | 625–875 | 1000–1875 | 2000–2750 | 2875–3250 | 3375–4750 | 4875–5750 | 5875–6250 | final |
|---|---|---|---|---|---|---|---|---|---|
| loss gap, 3250-step runs | 0.0222 | 0.0127 | 0.0085 | 0.0073 | 0.0072 | | | | 0.0070 |
| loss gap, 6500-step runs | 0.0182 | 0.0119 | 0.0092 | 0.0074 | 0.0068 | 0.0064 | 0.0060 | 0.0057 | 0.0052 |
| lead in steps, 3250-step runs | 26 | 42 | 45 | 51 | 51 | | | | |
| lead in steps, 6500-step runs | 20 | 39 | 89 | 90 | 91 | 93 | 79 | 71 | |

- The lead does not scale with the length of the run. Twice the steps
  give 1.30 times the lead in steps (1.39 and 1.19 at the two seeds).
  Unrounded, rho is 1.304, so the verdict is "in between" by 0.004:
  the outcome sits on the edge of "fixed head start". As a share of
  the run the lead falls from 1.8% to 1.1%.
- In loss the gain is smaller after the longer run: 0.0052 against
  0.0070, lower at both seeds (by 0.0016 and 0.0020). The seed-to-seed
  sd of this gap is 0.0008 (three seeds, 3250 steps), so with two seeds
  the drop is suggestive, not settled.
- Up to about step 3000 the loss gap is the same under both schedules
  at the same step, although the learning rates differ by then: at
  step 2750 the lr is at 82% of its peak under the long schedule and
  at 22% under the short one. Under the long schedule the gap then
  drifts down through the rest of the cooldown, from 0.0074 to 0.0052;
  under the short one it is flat through the cooldown (0.0073 to
  0.0070). The current lr alone does not set the size of the gap.
- The lead in steps is larger under the long schedule because its
  loss curve is flatter: over steps 2000–3250 the same 0.007 gap is
  about 50 steps of the short schedule and about 90 of the long one.
- Against Muon the control behaves differently. Its gain over Muon
  (the NorMuon step and its lr/wd) grows with the longer run: 0.0034
  to 0.0046 in loss, up by 0.0012 and 0.0013 at the two seeds, and 44
  to 101 steps in end lead, 2.3 times for twice the steps. SinkSOAP's
  gain over Muon is the same in loss (0.0104 and 0.0099) and 1.7 times
  in steps (100 to 170). So the cheap part of SinkSOAP's gain over
  Muon grows with the run and the full-rank part does not: the
  control accounts for a third of that gain at 3250 steps and nearly
  half at 6500. No rule was set for these two comparisons.
- "Time-locked" says less than it seems. The two schedules are the
  same procedure up to step 975, so a lead that is in place by about
  step 1250 under both has to come out time-locked; what the verdict
  rules out is a build-up that stretches with the schedule. The t90
  values themselves are fragile. In the 3250-step runs the lead
  hovers between 41 and 54 steps from step 1250 to step 3000, around
  the 90% line (51.4), and first crosses it at step 2250. The line is
  that high because the pre-set window takes most of its checkpoints
  from the last tenth of the run, which is validated every 25 steps
  and where the control's curve flattens and the lead in steps rises.
  On the 125-step checkpoints alone the end leads are 56 / 46 and
  86 / 58, rho is 1.41 and t90 is step 1250 under both schedules: the
  same two verdicts.

Cost (node 020-2-0). Train time at 6500 steps: Muon 2602–2604 s, the
control 2605–2609 s, SinkSOAP 4216–4219 s (+62%). For scale, twice
the steps lower each arm's final loss by 0.084–0.086.

Repeatability. The first attempts and the reruns are the same script
and seed. Their val losses differ by up to 0.007–0.009 before step
1000 and by up to 0.003–0.004 from step 1000 to 3750 (rms 0.0015). A
gap between two arms at a single mid-run checkpoint is therefore good
to about ±0.002 per seed, which is why the statements above use
window means and finals. A 3250-step and a 6500-step run of the same
arm and seed agree to within 0.013 over steps 125–875, where they are
the same procedure.

Limits. Two seeds and one doubling. Every arm keeps the lr/wd of its
3250-step runs; none was retuned for the longer schedule. The control
and Muon differ in lr/wd as well as in the NorMuon step, and Muon at
the control's lr/wd was not run at 6500 steps. The reruns were not
blind (the first attempts had been seen to step 3750); the rule and
its thresholds were not changed.

### 2.8 Learning-rate check (runs 116–123 and 130–133)

Seeds 0/1, 8 GPUs, 3250 steps, wd .025. The control without the
rescale and SinkSOAP at block-matrix lr 0.028 and 0.056 (runs 116–123,
2026-11-30) and at lr 0.08 (runs 130–133, 2026-12-13), against 0.04
in every earlier run of these arms (runs 105/106 and 73/74). Only the
lr of the block-matrix optimizer changes: the AdamW groups, the
weight-decay coefficient, the shape of the schedule and the seeds do
not (the decay applied per step does move with the lr; see Limits).
Rule R8 was
fixed before submission (`runs/predictions.md`), and
`runs/lr_lazy_stats.py` was committed before any run of the first
batch started. Rule R8b, for lr 0.08, was added to it on 2026-11-30,
after the first batch, and runs 130–133 were submitted on 2026-12-10.
The twelve new runs ran on node 014-23-0; the references at lr 0.04
ran on node 020-2-0, except SinkSOAP seed 1 (014-23-0).

| final val loss, seed 0 / 1 (mean) | control | SinkSOAP | control − SinkSOAP |
|---|---|---|---|
| lr 0.028 | 3.27691 / 3.27888 (3.27790) | 3.27043 / 3.27325 (3.27184) | 0.00648 / 0.00563 (0.0061) |
| lr 0.04 | 3.27481 / 3.27605 (3.27543) | 3.26705 / 3.26982 (3.26844) | 0.00776 / 0.00623 (0.0070) |
| lr 0.056 | 3.27339 / 3.27405 (3.27372) | 3.26717 / 3.26626 (3.26672) | 0.00622 / 0.00779 (0.0070) |
| lr 0.08 | 3.27641 / 3.27610 (3.27625) | 3.26951 / 3.27008 (3.26980) | 0.00690 / 0.00602 (0.0065) |

The rule. Tuned gain T: the control at its best lr minus SinkSOAP at
its best lr, best by seed mean. "Gain survives" if T ≥ 0.0050 and the
same difference is ≥ 0.0030 at both seeds; "gain is lr" if T ≤ 0.0020;
otherwise reduced. An arm's bracket is closed if its best lr is 0.04
or the best edge beats 0.04 by less than 0.0010; otherwise it is open,
and the verdict is provisional until that arm has run one grid step
further. For that step (R8b) the same T is taken over the four lrs,
and an arm is closed if its best lr is not 0.08 or if 0.08 beats 0.056
by less than 0.0010; with both arms closed the verdict is final.

Outcome: gain survives, final. On the first three lrs both arms ended
lowest at 0.056, the edge of the grid and 0.0017 below 0.04, so both
brackets were open and the verdict was provisional. At lr 0.08 the
control ends 0.0025 above its value at 0.056 (0.0030 / 0.0021 at the
two seeds) and SinkSOAP 0.0031 above (0.0023 / 0.0038). Each arm's
best lr of the four is 0.056, both brackets are closed, and T = 0.0070
(0.0062 / 0.0078), the gain at lr 0.056. This is tuned for the lr
only, on a grid whose steps are a factor of 1.4. The weight decay of
each arm was varied afterwards and leaves the best cell, and T, where
they are (rule R12, Sec. 2.11).

What the runs show without the rule (added after the runs):

- At the same lr the gain is 0.0061, 0.0070, 0.0070 and 0.0065 at lr
  0.028, 0.04, 0.056 and 0.08: no trend over a factor of 2.9 in lr,
  and positive at every seed (0.0056 to 0.0078).
- The two arms move with the lr in the same way. Against lr 0.04, lr
  0.056 ends 0.0017 lower in both; lr 0.028 ends 0.0025 higher for the
  control and 0.0034 for SinkSOAP, and lr 0.08 ends 0.0008 and 0.0014
  higher. So lr 0.04, used in every earlier run, is below the best lr
  of both arms at this length, and 0.08 is above it.
- The higher lr is behind for most of the run and ahead only at the
  end; the lower lr is the reverse (first table below). Both arms
  reach 3.28 no sooner at lr 0.056 than at 0.04 (control 3175 / 3175
  at both; SinkSOAP 3125 / 3100 against 3100 / 3125). At lr 0.08
  neither arm gets ahead of lr 0.056 at all: both trail it at every
  validated step and at both seeds, by 0.02 to 0.03 from step 500 to
  2500 and by 0.0025 and 0.0031 at the end, and reach 3.28 later
  (control 3200 / 3200, SinkSOAP 3150 / 3150).
- The early lead depends on the lr and the final gain does not (second
  table). At step 125 SinkSOAP is 0.076 ahead of the control at lr
  0.028, 0.036 at lr 0.04, 0.006 behind at lr 0.056 and 0.045 behind
  at lr 0.08, where it is ahead at both seeds only from step 500. From
  step 2000 on the gap is 0.006–0.008 at every lr. This fits Sec. 2.6:
  the early lead is not what the final gain is made of.

Val loss at lr l minus the same arm at lr 0.04, mean of seeds 0/1:

| step | 125 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|
| control, lr 0.028 | −0.0319 | −0.0093 | −0.0121 | −0.0140 | −0.0127 | −0.0090 | −0.0013 | +0.0025 |
| control, lr 0.056 | +0.0662 | +0.0153 | +0.0220 | +0.0198 | +0.0178 | +0.0127 | +0.0030 | −0.0017 |
| control, lr 0.08 | +0.1505 | +0.0368 | +0.0471 | +0.0467 | +0.0444 | +0.0332 | +0.0122 | +0.0008 |
| SinkSOAP, lr 0.028 | −0.0717 | −0.0124 | −0.0165 | −0.0161 | −0.0131 | −0.0085 | −0.0002 | +0.0034 |
| SinkSOAP, lr 0.056 | +0.1078 | +0.0178 | +0.0197 | +0.0187 | +0.0170 | +0.0123 | +0.0031 | −0.0017 |
| SinkSOAP, lr 0.08 | +0.2315 | +0.0465 | +0.0491 | +0.0488 | +0.0443 | +0.0335 | +0.0127 | +0.0014 |

Control − SinkSOAP at the same lr, mean of seeds 0/1:

| step | 125 | 250 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|
| lr 0.028 | +0.0755 | +0.0356 | +0.0174 | +0.0121 | +0.0096 | +0.0075 | +0.0066 | +0.0062 | +0.0061 |
| lr 0.04 | +0.0357 | +0.0301 | +0.0144 | +0.0077 | +0.0075 | +0.0071 | +0.0071 | +0.0073 | +0.0070 |
| lr 0.056 | −0.0058 | +0.0194 | +0.0119 | +0.0100 | +0.0086 | +0.0078 | +0.0075 | +0.0072 | +0.0070 |
| lr 0.08 | −0.0452 | −0.0018 | +0.0047 | +0.0057 | +0.0054 | +0.0072 | +0.0069 | +0.0068 | +0.0065 |

Against Muon at its own lr/wd the control at lr 0.056 is 0.0051 ahead
(0.0034 at lr 0.04) and SinkSOAP 0.0121 (0.0104). Muon's lr and weight
decay had not been varied when these runs were made. They have been
since, and its own setting is its best cell, so these are the tuned
comparisons (Sec. 2.11).

Limits. Two seeds per cell. Four lrs a factor of 1.4 apart: each
arm's best lr is known only to lie between 0.04 and 0.08, and the best
cell is picked on the same two seeds that give T. The weight-decay
coefficient is fixed, and the update multiplies the weights by
1 − lr × wd, so the decay applied per step moves with the lr (0.0007,
0.0010, 0.0014 and 0.0020 at the peak lr of the four settings): the
check does not separate step size from decay (the weight decay is
varied in Sec. 2.11). The 6500-step runs of Sec. 2.7 were not
retuned. A single checkpoint of one run is good to about ±0.002 (Sec.
2.7), so the tables over training show shape, not small differences.

### 2.9 SinkSOAP from step 500, and a lazily refreshed eigenbasis (runs 124–129)

Seeds 0/1, 8 GPUs, 3250 steps, lr .04 / wd .025, all on node 014-23-0.
Arms: the control's update to step 500, then SinkSOAP with its Gram
EMAs warmed over steps 300–499 (runs 124/125); and the same with the
two Gram eigenbases of each matrix recomputed every 10 steps of the
window (runs 126/127) or every 50 (runs 128/129) and reused in
between. In the lazy arms the Gram EMAs are still updated every step,
and the projection, the Sinkhorn balance (10 iterations), the rescale
and the NorMuon step run every step in the cached bases. Rules R9 and
R10 were fixed before submission with R8.
`research_stack/test_variant_math_cpu.py` checks that the lazy variant
with a refresh every step reproduces runs 124/125's update bit for
bit, and a 12-step smoke gated the lazy runs.

Share of the SinkSOAP gain an arm ends with, (control − arm) / (control
− SinkSOAP), final val loss, per seed; control and SinkSOAP at lr 0.04
as in Sec. 2.6. Step time is the steady slope over steps 1000–3250
against the control-path runs on the same node (runs 116–119, 297.3
ms).

| arm | final, seed 0 | final, seed 1 | share of the gain | pre-set verdict | step time |
|---|---|---|---|---|---|
| control | 3.27481 | 3.27605 | 0 | | 297.3 ms |
| SinkSOAP from step 500, refresh every step | 3.26823 | 3.26916 | +0.85 / +1.11 | keeps | 554.5 ms (+86.5%) |
| refresh every 10 steps | 3.27014 | 3.27094 | +0.60 / +0.82 | partial | 321.7 ms (+8.2%) |
| refresh every 50 steps | 3.27393 | 3.27513 | +0.11 / +0.15 | lost | 301.3 ms (+1.3%) |
| SinkSOAP throughout | 3.26705 | 3.26982 | 1 | | 553.7–555.3 ms (+86%) |

Rules: "keeps" if the mean share is ≥ 0.8 and both seeds ≥ 0.6, "lost"
if the mean is ≤ 0.3 and both ≤ 0.5, else partial (the thresholds of
Sec. 2.6). Mean shares: 0.98, 0.71 and 0.13.

Val loss minus the control at the same step, mean of seeds 0/1:

| step | 500 | 625 | 750 | 1000 | 1250 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|---|
| from step 500, every step | +0.0008 | −0.0009 | −0.0037 | −0.0048 | −0.0067 | −0.0074 | −0.0069 | −0.0075 | −0.0071 | −0.0067 |
| every 10 steps | −0.0011 | −0.0034 | +0.0009 | −0.0043 | −0.0035 | −0.0055 | −0.0046 | −0.0055 | −0.0053 | −0.0049 |
| every 50 steps | +0.0008 | +0.0042 | +0.0076 | +0.0063 | +0.0040 | +0.0024 | +0.0020 | −0.0002 | −0.0008 | −0.0009 |
| SinkSOAP throughout | −0.0144 | −0.0131 | −0.0126 | −0.0077 | −0.0098 | −0.0075 | −0.0071 | −0.0071 | −0.0073 | −0.0070 |

- The first 500 steps of curvature are not needed. Started at step
  500, SinkSOAP ends with 98% of the gain of SinkSOAP throughout. This
  is what the windows of Sec. 2.6 predicted if they add (steps 0–500
  leave nothing, steps 0–1250 leave 0.36, steps 1250–3250 earn 0.68),
  and the prediction was written down with the rule. The saving is
  small: 1706–1709 s of train time against 1798–1804 s for SinkSOAP
  throughout on the same node.
- The offset builds within about 750 steps of the switch: −0.004 at
  step 750, −0.007 at step 1250, and from step 1500 on the run is
  level with SinkSOAP throughout. Switched on at step 1250 instead
  (Sec. 2.6), nothing showed for 250 steps and the gap reached −0.0045
  only by step 2750. The offset builds faster while the lr is high.
- The eigenbasis has to be fresh. Refreshed every 10 steps the run
  keeps 71% of the gain; every 50 steps, 13%. The every-50 run falls
  behind the control after the switch, by 0.004 at step 625 and 0.008
  at step 750, is still 0.002 behind at step 2000 and ends 0.0009
  ahead. A late start does not make a stale basis safe.
- The Gram EMAs have a memory of 20 steps (β 0.95). A basis that is
  4.5 steps old on average loses a quarter of the gain, and one that
  is 24.5 steps old loses nearly all of it. So the part of the
  eigenbasis that pays changes about as fast as the EMA itself; a
  basis that held slowly varying structure would have survived a
  50-step refresh. This is a reading: β and the cadence were not
  varied together.
- Cost. The overhead is the eigendecomposition and nothing else: 257
  ms per step when refreshed every step, 24 ms every 10 steps, 4 ms
  every 50, on a 297 ms step. A SinkSOAP step in cached bases costs
  what a control step costs, within 1 ms. Time to 3.28 by the pre-set
  estimate (500 control steps, then the arm's steady step time to its
  crossing step, against the control's crossing at step 3175): +69%
  for every step, +5% for every 10, +1% for every 50; pre-set verdicts
  costs, costs, tie. Crossing steps: 3100 / 3125, 3125 / 3125 and 3150
  / 3175. No arm pays.

Refresh against rank (added after the runs; no rule was set). Gain
over the control in final loss, seeds 0/1, and the time an arm adds to
a step, which is the same on both nodes (Sec. 2.4):

| arm | added per step | on node 014-23-0 | gain over the control |
|---|---|---|---|
| rank 32, tracked every step | 5 ms | +1.6% | −0.0012 |
| full rank from step 500, refresh every 50 | 4 ms | +1.3% | +0.0009 |
| rank 512 on the 768-wide side of the MLP matrices | 11 ms | +3.6% | +0.0009 |
| rank 256, tracked every step | 21–22 ms | +7.4% | +0.0010 |
| full rank from step 500, refresh every 10 | 24 ms | +8.2% | +0.0049 |
| rank 512, tracked every step | 43 ms | +14.4% | +0.0043 |
| full rank from step 500, refresh every step | 257 ms | +86.5% | +0.0067 |
| SinkSOAP throughout | 253–257 ms | +86% | +0.0070 |

For the time rank 256 adds, a full-rank basis refreshed every 10 steps
gains five times as much (0.0049 against 0.0010, the difference 0.0040
and 0.0037 at the two seeds). It gains as much as rank 512 (0.0049
against 0.0043, not resolved apart) for about half the added time. At
this scale, giving up freshness is a cheaper way to buy curvature than
giving up rank. The comparison is not clean. The rank arms run from
step 0, carry the fixed-norm rescale, whose cost to them is unmeasured
(Sec. 2.4), and track their subspaces with one QR step per update, so
they do not hold the exact top eigenvectors. The lazy arms start at
step 500 and hold two full eigenbases per matrix (logged peak memory
30.39 GB against 30.24 for SinkSOAP and 30.09 for the control). State
and communication, the reasons to prefer a low rank, are not compared
here.

Sanity check set in advance. Before step 500 these arms run the
control's code, so their val loss at steps 125–500 should be within
0.015 of the control's at the same seed: the largest differences are
0.0029, 0.0069 and 0.0073 for the three arms.

Limits. Two seeds per arm; one start step and two cadences; one lr;
all matrices refresh on the same step. The control and SinkSOAP
references at seed 0 ran on the other node, which changes step time
and not the procedure.

### 2.10 Are the switch results a weight-decay clock? (found after the fact; tested by runs 139–156)

Found on 2026-12-10, after runs 97–129 were analysed: at the base
setting the switch results sit close to the weight-decay kernel. That
part was not predicted. The rules for the runs that test it (R13 and
R14, `runs/forgetting_stats.py`) were committed before those runs
were submitted, and every number below is printed by that script. The
test, done on 2026-12-13, came out against the clock: the share kept
after the step-1250 switch-off does not move with lr × wd as the
kernel says, and the gain does not grow as the weight decay falls
("The test" below).

The identity. Every arm updates a block matrix as
W ← (1 − lr_t·wd)·W − lr_t·U_t, with lr_t the scheduled lr (flat to
step 975, then linear to zero at step 3250). The final weights are
therefore

    W_T = k(K)·W_K − Σ_{t≥K} k(t+1)·lr_t·U_t,    k(K) = Π_{t≥K} (1 − lr_t·wd),

exactly and for any optimizer: what the run had written by step K is
in the final weights with weight k(K). At lr 0.04 and wd 0.025, k is
0.12 / 0.16 / 0.20 / 0.42 / 0.71 at K = 0 / 250 / 500 / 1250 / 2000.
This is the published picture of decoupled weight decay as a moving
average over the updates, with time scale 1/(lr·wd) (Sec. 8.8). The
question here is narrower: is the loss gain of the full-rank method
forgotten on the same clock?

What matches at the base setting, lr 0.04 and wd 0.025, with no
fitted number (two seeds per arm, per-seed values in brackets):

| | share of the SinkSOAP gain | kernel |
|---|---|---|
| switched off at step 1250: kept | 0.36 (0.35 / 0.38) | k = 0.415 |
| switched on at step 1250: earned | 0.68 (0.53 / 0.83) | 1 − k = 0.585 |
| switched on at step 500: earned | 0.98 (0.85 / 1.11) | 1 − k = 0.801 |

- The two windows add up during training, not only at the end. From
  step 1250 on, the gaps to the control of "off at 1250" and "on at
  1250" sum to the gap of SinkSOAP throughout (about 0.0075) within
  0.0018 at each of the 28 validation checkpoints, and within 0.0006
  at the 22 from step 2000. These are seed means; at a single seed
  the sum is off by up to 0.0035, +0.0010 on average at seed 0 and
  −0.0010 at seed 1.
- After the switch-off the run's share of the SinkSOAP gap falls
  along the kernel: 0.76 / 0.68 / 0.57 / 0.52 / 0.42 / 0.38 / 0.36 at
  steps 1750 to 3250 against k(1250, t) = 0.68 / 0.59 / 0.52 / 0.47 /
  0.44 / 0.42 / 0.41. A share at a single checkpoint is uncertain by
  about 0.2.
- The gain at the same lr, divided by the part of the final weights
  written during the run, 1 − k(0), is level across the first three
  lrs: 0.0078 / 0.0080 / 0.0074 at lr 0.028 / 0.04 / 0.056 (gains
  0.0061 / 0.0070 / 0.0070; 1 − k(0) = 0.77 / 0.88 / 0.95). The
  fourth lr, run later, does not continue it (below).

What does not match at the base setting:

- The early switches. Switched off at step 250 or 500 the run keeps
  nothing (−0.04 and 0.00) where the kernel says 0.16 and 0.20. After
  the step-500 switch the share falls about three times faster than
  the kernel: 0.64 / 0.24 / 0.09 / 0.03 at steps 750 / 1000 / 1250 /
  1500 against 0.78 / 0.61 / 0.48 / 0.39. Switched on at step 500 the
  run has the whole gain by step 1500.
- Twice the steps. A gain built at a steady rate and forgotten on
  this clock would be about a tenth larger at 6500 steps (0.0078); it
  is smaller (0.0052, Sec. 2.7).
- The fourth lr. The level ratio put the gain at lr 0.08 at 0.0076
  (1 − k(0) = 0.985; written 2026-12-10, after runs 130–133 were
  submitted and before any had started). It is 0.0065 (0.0069 /
  0.0060), a ratio of 0.0066. The miss, 0.0011, is a little under two
  standard errors of a two-seed gain (about 0.0006, from the spread
  between seeds in the four cells), and lr 0.08 is past the best lr of
  both arms.

The reading that was tested. Past the first several hundred steps,
what an optimizer gained before step K is worth about k(K) of itself
at the end, so a costly optimizer is paid for its last 1/(lr·wd) or
so steps. One lr and one weight decay cannot tell this from a
coincidence, or from a clock set by where training is. The kernel
depends on lr·wd only, so moving them moves the prediction. For the
step-1250 switch-off it is 0.64 at wd 0.0125 and 0.17 at wd 0.05 (lr
0.04), and 0.54 / 0.29 / 0.17 at lr 0.028 / 0.056 / 0.08 (wd 0.025);
if the step alone sets the share, it is 0.36 in every cell. A
stricter form, in which the gain is still building at the switch,
says 0.45 and 0.16, and 0.40 / 0.25 / 0.16.

The test (runs 147–156, 2026-12-13, node 014-23-0). These five cells,
two seeds each: SinkSOAP to step 1250 and the control's update
afterwards, with the control and SinkSOAP at the same cell as
references (runs 139–146 at the two new weight decays, Sec. 2.11;
runs 116–123 and 130–133 at the lrs, Sec. 2.8). The share kept is the
control minus the switch-off run, over the control minus SinkSOAP,
on seed-mean final losses. Rule R14, fixed in advance: with d_wd the
share at wd 0.0125 minus the share at wd 0.05, and d_lr the share at
lr 0.028 minus the share at lr 0.08, "weight-decay clock" needs d_wd
≥ 0.20 and d_lr ≥ 0.15, and "phase clock" needs both within ±0.10.
The rule also states its power in advance: a contrast has a standard
deviation of 0.13 to 0.17 with two seeds, so the batch could show the
clock (in about nine of ten repeats if the kernel holds as written, a
little over half under the stricter form) and could not by itself
show its absence.

| cell (lr, wd) | control − SinkSOAP | control − switch-off run | share kept (seed 0 / 1) | kernel | stricter form |
|---|---|---|---|---|---|
| 0.04, 0.025 (runs 101/102, earlier) | 0.0070 | 0.0025 | 0.36 (0.35 / 0.38) | 0.42 | 0.33 |
| 0.04, 0.0125 | 0.0061 | 0.0013 | 0.22 (0.32 / 0.10) | 0.64 | 0.45 |
| 0.04, 0.05 | 0.0074 | 0.0030 | 0.41 (0.42 / 0.39) | 0.17 | 0.16 |
| 0.028, 0.025 | 0.0061 | 0.0026 | 0.42 (0.43 / 0.42) | 0.54 | 0.40 |
| 0.056, 0.025 | 0.0070 | 0.0033 | 0.47 (0.41 / 0.52) | 0.29 | 0.25 |
| 0.08, 0.025 | 0.0065 | 0.0028 | 0.43 (0.39 / 0.47) | 0.17 | 0.16 |

Outcome: unresolved by the rule, and against the clock. d_wd = −0.19,
where the kernel says +0.47 and the stricter form +0.30; d_lr = 0.00,
where they say +0.37 and +0.24. "Weight-decay clock" is not met by
either contrast. "Phase clock" is not met either, because d_wd lies
outside ±0.10, so the pre-set verdict is "unresolved". No cell is
void (every control − SinkSOAP gap is above 0.0030), and every
switch-off run passes the check set in advance: before the switch it
is within 0.0076 of the SinkSOAP run of its seed at steps 250–1250
(band 0.012).

What the numbers say beyond the verdict (added after the runs):

- The kernel's contrasts are far off. In the standard deviations
  stated in advance, d_wd is 3.9 to 5.1 from the kernel's value and
  2.8 to 3.7 from the stricter form's; d_lr is 2.2 to 2.8 and 1.5 to
  1.9. One of the five new cells is within 0.15 of the kernel's share
  and one of the stricter form's (lr 0.028 both times); all five are
  within 0.15 of 0.36.
- The share does not track lr·wd. The two cells with the same lr·wd,
  (0.08, 0.025) and (0.04, 0.05), agree at 0.43 and 0.41, but so do
  the cells at lr 0.028 and 0.08 (0.42 and 0.43), whose lr·wd differs
  by a factor of 2.9.
- In loss, the switch-off run ends 0.0025 to 0.0033 below the control
  in five cells and 0.0013 below at wd 0.0125, where the seeds
  disagree (0.0021 / 0.0006). The one cell that stands apart moves
  the opposite way from the clock: with half the weight decay, less
  of the gain is kept. With two seeds this is not established: d_wd
  is 1.1 to 1.5 of the standard deviations stated in advance from
  zero. The six seed pairs themselves, this cell's included, spread
  less than that (about 0.05 for a two-seed share), which would put
  it at 2.5.
- Over training the share falls in the same way in every cell (table
  below): by step 2750 it is 0.26 to 0.51, where the kernel runs from
  0.19 to 0.66. A share at a single checkpoint is uncertain by about
  0.2.

Share of SinkSOAP's gap to the control at the same step, seed mean,
with the kernel k(1250, t) in brackets:

| cell (lr, wd) | step 1750 | 2250 | 2750 | 3250 |
|---|---|---|---|---|
| 0.04, 0.025 | 0.76 (0.68) | 0.57 (0.52) | 0.42 (0.44) | 0.36 (0.41) |
| 0.04, 0.0125 | 0.82 (0.82) | 0.55 (0.72) | 0.33 (0.66) | 0.22 (0.64) |
| 0.04, 0.05 | 0.68 (0.46) | 0.49 (0.27) | 0.35 (0.19) | 0.41 (0.17) |
| 0.028, 0.025 | 0.92 (0.76) | 0.75 (0.63) | 0.51 (0.56) | 0.42 (0.54) |
| 0.056, 0.025 | 0.61 (0.58) | 0.61 (0.40) | 0.43 (0.32) | 0.47 (0.29) |
| 0.08, 0.025 | 0.49 (0.46) | 0.45 (0.27) | 0.26 (0.19) | 0.43 (0.17) |

The gain against weight decay (rule R13, runs 139–146). A gain stored
at a steady rate and forgotten with k would scale as (1 − k(0)) / wd:
1.48 : 1 : 0.56 at wd 0.0125 : 0.025 : 0.05, a ratio rho of 2.65
between the outer two. "Gain follows 1/wd" needed rho ≥ 1.8 with the
gain falling as wd rises, and "gain flat" 0.8 ≤ rho ≤ 1.25. The gain
is 0.0061 / 0.0070 / 0.0074 (Sec. 2.11) and rho = 0.82: gain flat.

A third seed in every cell, which the rule allows after "unresolved",
has not been run. It could turn the verdict into "phase clock" and
hardly into "weight-decay clock": for that the third seed would have
to show contrasts of about +1.0 and +0.45 by itself.

The weights themselves (run 134, done 2026-12-10). The early mismatch
had a candidate cause that can be measured apart from the loss: early
weights might be overwritten faster than decay alone removes them.
Run 134 is the unchanged control on one GPU, seed 0, with the weights
saved every 250 steps (final loss 3.27462; the 8-GPU run of the same
script ended at 3.27481, and the two are within 0.006 at every
validation step from 250). `runs/weight_memory_scratch.py` compares each of the 72
block matrices at step K with the same matrix at step t
(`runs/weight_memory_run134_control_wmem.log`; means over matrices;
the three matrix families are within 0.03 of the mean in cosine).
To step 3000, the last checkpoint:

| K | k(K, 3000) | cosine if passive | cosine measured | projection ρ |
|---|---|---|---|---|
| 250 | 0.157 | 0.126 | 0.358 | 0.450 |
| 500 | 0.202 | 0.207 | 0.508 | 0.496 |
| 1250 | 0.421 | 0.514 | 0.765 | 0.626 |
| 2000 | 0.719 | 0.822 | 0.913 | 0.798 |

"Passive" is the cosine between W_K and W_3000 if the updates after
step K were orthogonal to W_K (k times the ratio of the norms). ρ is
⟨W_3000, W_K⟩ / ⟨W_K, W_K⟩, which would equal k in that case.

- The weights outlast the kernel. In all 66 pairs of checkpoints the
  measured cosine is above the passive one and ρ is above k, by 0.21
  to 0.29 for K up to 1250 and t = 3000: the updates after step K
  keep writing along what was already there. The kernel is what
  decay alone would leave, not a description of how the weights turn
  over.
- Early weights are not overwritten faster. Measured to step 3000,
  the cosine exceeds the kernel by a factor of 2.5 at K = 500 and 1.8
  at K = 1250. Interval by interval, the direction of the weights
  turns over 1.3 times as fast as the kernel's clock in steps 250–500
  and 0.8 times as fast in steps 500–750, then more and more slowly
  (0.5 times in steps 1250–1500, 0.2 times in steps 2750–3000). So in
  the window after the step-500 switch, where the gain goes about
  three times faster than the kernel, the control's weights turn
  over more slowly than the kernel.
- The mean norm of the block matrices peaks at step 1250 (135.2). It
  is 65% of the peak at step 250, 84% at step 500 and 82% at step
  3000.

Two readings follow. The early switches keep nothing because the
control catches up by learning, not because the early weights are
gone. And "forgotten on the weight-decay clock" cannot mean that the
weights forget on it: they do not. Rule R14 was run after this
measurement and did not confirm the clock for the gain either. The
run is the control throughout, one seed, and measures the weights of
no switch run. Written before the run (`runs/predictions.md`): the
weights would outlast the kernel (55%), which held, and the early
weights would be overwritten faster (60%), which did not.

Where this leaves the section. The match at lr 0.04 and wd 0.025 does
not carry over to other settings, so it is read as a coincidence of
that setting: an optimizer's gain is not forgotten on the weight-decay
clock, and "a costly optimizer is paid for its last 1/(lr·wd) steps"
is not supported. What the six cells do share is the size of the two
parts. SinkSOAP to step 1250 leaves 0.0013 to 0.0033 at the end, and
SinkSOAP throughout ends another 0.0035 to 0.0047 lower. That the two
parts add up was measured at the base setting only. What sets how
much of an early gain is kept is open again (Sec. 10).

Limits. Two seeds per cell, and a verdict of "unresolved": the runs
put the kernel's contrasts far from what was measured (the stricter
form's lr contrast less clearly) and do not show that the share is
the same in every cell. One switch step (1250), one model, 3250
steps. The kernel is an identity for the weights; applying it to a
loss gain assumed that the gain is carried, linearly, by what each
update wrote.

### 2.11 Weight decay, and Muon's own brackets: each arm at its best cell (runs 135–146 and 157–160)

Seeds 0/1, 8 GPUs, 3250 steps, node 014-23-0, 2026-12-13. Each script
is its base with one optimizer constant changed (source check in
`research_stack/test_variant_math_cpu.py`). The control and SinkSOAP
at weight decay 0.0125 and 0.05 (lr 0.04; runs 139–146), and Muon at
lr 0.0175 and 0.035 (wd 0.05; runs 135–138) and at weight decay 0.025
and 0.1 (lr 0.025; runs 157–160). With Sec. 2.8 each arm now has a
cross of six cells: its lr at 0.7, 1 and 1.4 times its own setting
and its weight decay at 0.5, 1 and 2 times, the control and SinkSOAP
also at twice their lr; Muon's sixth cell is the control's setting
(runs 39/40). Rules R11 and R12 were fixed before submission
(`runs/forgetting_stats.py`, committed 2026-12-10).

| final val loss, seed 0 / 1 (mean) | control | SinkSOAP | control − SinkSOAP |
|---|---|---|---|
| lr 0.04, wd 0.0125 | 3.27929 / 3.28029 (3.27979) | 3.27267 / 3.27476 (3.27372) | 0.00662 / 0.00553 (0.0061) |
| lr 0.04, wd 0.025 | 3.27481 / 3.27605 (3.27543) | 3.26705 / 3.26982 (3.26844) | 0.00776 / 0.00623 (0.0070) |
| lr 0.04, wd 0.05 | 3.27759 / 3.27898 (3.27828) | 3.26997 / 3.27172 (3.27085) | 0.00762 / 0.00726 (0.0074) |

The three other lrs, at wd 0.025, are in the table of Sec. 2.8.

| Muon, final val loss, seed 0 / 1 (mean) | | minus its own setting |
|---|---|---|
| lr 0.0175, wd 0.05 | 3.28177 / 3.28297 (3.28237) | +0.0035 |
| lr 0.025, wd 0.05 (its own; runs 22/24) | 3.27790 / 3.27978 (3.27884) | |
| lr 0.035, wd 0.05 | 3.28085 / 3.28170 (3.28127) | +0.0024 |
| lr 0.025, wd 0.025 | 3.28074 / 3.28308 (3.28191) | +0.0031 |
| lr 0.025, wd 0.1 | 3.28499 / 3.28704 (3.28601) | +0.0072 |
| lr 0.04, wd 0.025 (the control's; runs 39/40) | 3.27934 / 3.28142 (3.28038) | +0.0015 |

The rules. R11: Muon's lr bracket is closed if its best lr of three
at wd 0.05 is 0.025, or the best edge beats 0.025 by less than
0.0010; its weight-decay bracket likewise at lr 0.025. M* is Muon's
lowest seed-mean final over its six cells. R12: D* and S* are the
lowest seed-mean finals of the control and of SinkSOAP over their six
cells; an arm's weight-decay bracket is closed if its best wd at lr
0.04 is 0.025 or the best edge beats 0.025 by less than 0.0010, and
its lr bracket is read as in rule R8b. T2 = D* − S*, with the
thresholds of rule R8 ("gain survives" if T2 ≥ 0.0050 and the same
difference is ≥ 0.0030 at both seeds; "gain is tuning" if T2 ≤
0.0020). T_M = M* − D*: "control beats tuned Muon" if T_M ≥ 0.0020
and ≥ 0.0010 at both seeds; "no gain" if T_M ≤ 0.0005. A verdict is
provisional while a bracket it rests on is open.

Outcome. Every bracket is closed, and both verdicts stand:

- Muon's own setting is its best cell. Each of its four neighbours
  ends 0.0024 to 0.0072 higher, and the control's setting 0.0015
  higher. M* = 3.27884.
- The control and SinkSOAP are both best at weight decay 0.025 of the
  three: half of it costs 0.0044 and 0.0053, twice it 0.0029 and
  0.0024. Their best cell of six is lr 0.056 / wd 0.025 for both: D*
  = 3.27372, S* = 3.26672.
- T2 = 0.0070 (0.0062 / 0.0078 at the two seeds): gain survives. The
  best cells are those of Sec. 2.8, so the number is the same.
- T_M = 0.0051 (0.0045 / 0.0057): control beats tuned Muon. Muon's
  best against SinkSOAP's best is 0.0121 (0.0107 / 0.0135), printed
  by the rule without a verdict.

What the runs show without the rule (added after the runs):

- The gain does not depend on the cell. At the same lr and weight
  decay SinkSOAP ends 0.0061 to 0.0074 below the control in all six
  cells, and lower at each of the 12 seed pairs (0.0055 to 0.0078).
  The six cell gains have a standard deviation of 0.0006, which is
  what the seed pairs give for one cell's two-seed gain (0.0006).
  Over the same cells the control's own final loss moves by 0.0061
  and SinkSOAP's by 0.0070.
- Over training, less weight decay acts like a lower lr (table
  below): the run is ahead for most of its length, by 0.02 from step
  1000 to 2000, and behind at the end. With more weight decay it is
  0.04 behind mid-run and ends 0.0024 to 0.0029 behind. Both arms
  move alike.
- Muon reaches 3.28 in none of its eight new runs. The control
  reaches it at step 3225 at wd 0.05 (both seeds) and at one seed of
  wd 0.0125 (3225; the other ends at 3.28029), against 3175 / 3175 at
  wd 0.025; SinkSOAP at 3125 / 3150 at wd 0.0125 and 3150 / 3175 at
  wd 0.05, against 3100 / 3125 at wd 0.025.

Val loss at weight decay w minus the same arm at wd 0.025 (lr 0.04;
for Muon, the cell minus its own setting), mean of seeds 0/1:

| step | 125 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|
| control, wd 0.0125 | −0.0016 | −0.0099 | −0.0182 | −0.0216 | −0.0194 | −0.0136 | −0.0014 | +0.0044 |
| control, wd 0.05 | −0.0085 | +0.0206 | +0.0426 | +0.0434 | +0.0411 | +0.0318 | +0.0129 | +0.0029 |
| SinkSOAP, wd 0.0125 | +0.0050 | −0.0073 | −0.0192 | −0.0212 | −0.0195 | −0.0133 | −0.0005 | +0.0053 |
| SinkSOAP, wd 0.05 | −0.0102 | +0.0230 | +0.0392 | +0.0426 | +0.0404 | +0.0313 | +0.0125 | +0.0024 |
| Muon, lr 0.0175 | −0.0087 | −0.0090 | −0.0153 | −0.0149 | −0.0145 | −0.0097 | −0.0009 | +0.0035 |
| Muon, lr 0.035 | +0.0355 | +0.0163 | +0.0276 | +0.0256 | +0.0233 | +0.0176 | +0.0079 | +0.0024 |
| Muon, wd 0.025 | +0.0094 | −0.0126 | −0.0228 | −0.0263 | −0.0248 | −0.0179 | −0.0036 | +0.0031 |
| Muon, wd 0.1 | −0.0089 | +0.0282 | +0.0508 | +0.0488 | +0.0465 | +0.0380 | +0.0185 | +0.0072 |

Control − SinkSOAP at the same weight decay (lr 0.04), mean of seeds
0/1:

| step | 125 | 250 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|
| wd 0.0125 | +0.0292 | +0.0253 | +0.0118 | +0.0086 | +0.0072 | +0.0071 | +0.0068 | +0.0064 | +0.0061 |
| wd 0.025 | +0.0357 | +0.0301 | +0.0144 | +0.0077 | +0.0075 | +0.0071 | +0.0071 | +0.0073 | +0.0070 |
| wd 0.05 | +0.0374 | +0.0307 | +0.0120 | +0.0111 | +0.0083 | +0.0078 | +0.0076 | +0.0076 | +0.0074 |

Limits. Two seeds per cell. A cross, not a grid: the lr was varied at
one weight decay and the weight decay at one lr. For Muon the best
cell is the centre of its cross. For the control and SinkSOAP it is
not: their best lr is 0.056 and their weight decay was varied at lr
0.04, so the cells next to the best one in weight decay have not been
run. A parabola through the three weight decays at lr 0.04 has its
minimum at 0.027 (control) and 0.028 (SinkSOAP), less than 0.0002
below the value at 0.025. If the best weight decay moved in
proportion to 1/lr, wd 0.025 at lr 0.056 would be about 0.0005
(control) and 0.0003 (SinkSOAP) above the best; that is an
extrapolation, not a measurement. The best cell is picked on the
same two seeds that give T2 and T_M, and the lowest of six two-seed
cells is biased low, by about the same amount in each arm. Rank 512's
cross is in Sec. 2.12. No arm was retuned for 6500 steps. Step sizes
of the grid: a factor of 1.4 in lr and 2 in weight decay.

### 2.12 Rank 512 over the same cross (runs 161–170)

Seeds 0/1, 8 GPUs, 3250 steps, node 014-23-0, 2026-12-13. Each script
is `cosmos_r512` with one optimizer constant changed (source check in
`research_stack/test_variant_math_cpu.py`): the track-3 COSMOS variant
at rank 512, NorMuon step on, at block-matrix lr 0.028, 0.056 and 0.08
(wd 0.025; runs 161–166) and at weight decay 0.0125 and 0.05 (lr 0.04;
runs 167–170). With runs 70/71 rank 512 has the six cells the control
and SinkSOAP have (Sec. 2.8 and 2.11). Rule R15 was fixed before
submission (`runs/rank512_tuning_stats.py`, committed 2026-12-10).

| final val loss, seed 0 / 1 (mean) | rank 512 | control − rank 512 | rank 512 − SinkSOAP |
|---|---|---|---|
| lr 0.028, wd 0.025 | 3.27452 / 3.27555 (3.27503) | 0.00239 / 0.00333 (0.0029) | 0.00409 / 0.00230 (0.0032) |
| lr 0.04, wd 0.025 (runs 70/71) | 3.27102 / 3.27115 (3.27109) | 0.00379 / 0.00490 (0.0043) | 0.00397 / 0.00133 (0.0027) |
| lr 0.056, wd 0.025 | 3.27282 / 3.27005 (3.27143) | 0.00057 / 0.00400 (0.0023) | 0.00565 / 0.00379 (0.0047) |
| lr 0.08, wd 0.025 | 3.27150 / 3.27386 (3.27268) | 0.00491 / 0.00224 (0.0036) | 0.00199 / 0.00378 (0.0029) |
| lr 0.04, wd 0.0125 | 3.27560 / 3.27565 (3.27562) | 0.00369 / 0.00464 (0.0042) | 0.00293 / 0.00089 (0.0019) |
| lr 0.04, wd 0.05 | 3.27479 / 3.27241 (3.27360) | 0.00280 / 0.00657 (0.0047) | 0.00482 / 0.00069 (0.0028) |

The control's and SinkSOAP's finals in the same cells are in the
tables of Sec. 2.8 and 2.11.

The rule (R15). Rank 512's brackets are read as the other arms' are:
its weight-decay bracket is closed if its best wd at lr 0.04 is 0.025
or the best edge beats 0.025 by less than 0.0010, and its lr bracket
is open only if 0.08 is its best lr at wd 0.025 and beats 0.056 by
0.0010 or more. R* is rank 512's lowest seed-mean final over its six
cells; M*, D* and S* are those of Sec. 2.11. T_RM = M* − R*: "rank
512 beats tuned Muon" if T_RM ≥ 0.0040 and the same difference is ≥
0.0020 at both seeds; "no gain" if T_RM ≤ 0.0010. T_C = R* − S*:
"SinkSOAP ahead" if T_C ≥ 0.0015 and it is positive at both seeds;
"rank 512 ahead" if T_C ≤ −0.0015 and it is negative at both; "level"
if |T_C| ≤ 0.0008; otherwise unclear. T_R = D* − R*: "gain survives"
if T_R ≥ 0.0030 and ≥ 0.0015 at both seeds; "gain is tuning" if T_R ≤
0.0015; otherwise "reduced". A verdict is provisional while a bracket
it rests on is open.

Outcome. Both brackets are closed, and the three verdicts are final:

- Rank 512's own setting, lr 0.04 / wd 0.025, is its best cell: R* =
  3.27109. The other lrs end 0.0003 (lr 0.056), 0.0016 (0.08) and
  0.0039 (0.028) higher, and the other weight decays 0.0045 (wd
  0.0125) and 0.0025 (0.05).
- T_RM = 0.0078 (0.0069 / 0.0086 at the two seeds): rank 512 beats
  tuned Muon.
- T_C = 0.0044 (0.0039 / 0.0049): SinkSOAP ahead.
- T_R = 0.0026 (0.0024 / 0.0029): reduced. With both arms at lr 0.04
  / wd 0.025 the gain was 0.0043 on these two seeds (0.0044 on three,
  Sec. 2.4). Tuning lowers the control by 0.0017, since its best lr
  is 0.056, and rank 512 by nothing.

What the runs show without the rule (added after the runs):

- At the same cell rank 512 ends below the control in all six cells,
  by 0.0023 to 0.0047 (mean 0.0037), and at each of the 12 seed pairs
  (0.0006 to 0.0066). The six cell gains have a standard deviation of
  0.0009, no more than the seed pairs give for one cell's two-seed
  gain (0.0012), so no dependence of the gain on the cell is
  resolved. The tuned gain is below the same-cell mean because the
  two best cells differ: it sets rank 512 at lr 0.04 against the
  control at lr 0.056.
- SinkSOAP ends below rank 512 in all six cells, by 0.0019 to 0.0047
  (mean 0.0030), and at each of the 12 seed pairs (0.0007 to 0.0057).
  At the same cell rank 512 covers 55% of the way from the control to
  SinkSOAP (0.0037 of 0.0067, means over the cells); best cell
  against best cell, 38% (0.0026 of 0.0070).
- What differs between the arms is the response to the lr. From lr
  0.04 to 0.056 the control and SinkSOAP both end 0.0017 lower; rank
  512 ends 0.0003 higher (+0.0018 / −0.0011 at the two seeds). Rank
  512's change minus the control's is +0.0021, positive at both seeds
  (+0.0032 / +0.0009). The response to the weight decay is the same
  in the three arms: half of it costs rank 512 0.0045 (control
  0.0044, SinkSOAP 0.0053) and twice it 0.0025 (0.0029, 0.0024).
- At a higher lr rank 512 starts slower against the control. Control
  − rank 512 at step 125 is +0.040 at lr 0.028, −0.018 at 0.04,
  −0.058 at 0.056 and −0.081 at 0.08 (second table below). SinkSOAP's
  early lead over the control falls by the same 0.12 over those lrs,
  from +0.076 to −0.045 (Sec. 2.8), so the slower start is not
  special to rank 512; only its final loss responds differently.
  From step 500 rank 512 is ahead of the control in every cell but
  lr 0.08, where it is level (within 0.002) until step 1500 and
  ahead from step 2000. From step 2000 the gap moves by less than
  0.001 in every cell.
- Over training a lower lr or a lower weight decay puts rank 512
  ahead mid-run and behind at the end, as in the other arms (first
  table below; Sec. 2.8 and 2.11).
- Steps to 3.28: 3125 / 3125 at rank 512's best cell and 3150 to 3200
  in its five other cells; the control at its best cell 3175 / 3175,
  SinkSOAP at its best cell 3125 / 3100.
- Cost. Rank 512's steady step is 339.1 ms (338.0–342.4, 11 runs)
  against 297.1 ms for the control on the same node: +14.1%. By
  crossing step times steady step, it reaches 3.28 after 1060 s
  against 943 s for the control at its best cell (+12%). Rank 512
  does not pay in wall-clock at this scale, tuned or not.

Rank 512 at a cell minus rank 512 at its own setting, val loss, mean
of seeds 0/1:

| step | 125 | 250 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|
| lr 0.028 | −0.0896 | −0.0229 | −0.0095 | −0.0161 | −0.0152 | −0.0121 | −0.0079 | +0.0002 | +0.0039 |
| lr 0.056 | +0.1056 | +0.0396 | +0.0196 | +0.0179 | +0.0218 | +0.0197 | +0.0148 | +0.0051 | +0.0003 |
| lr 0.08 | +0.2135 | +0.1166 | +0.0466 | +0.0470 | +0.0518 | +0.0449 | +0.0342 | +0.0128 | +0.0016 |
| wd 0.0125 | +0.0011 | −0.0028 | −0.0081 | −0.0215 | −0.0229 | −0.0203 | −0.0138 | −0.0013 | +0.0045 |
| wd 0.05 | −0.0046 | +0.0078 | +0.0251 | +0.0389 | +0.0446 | +0.0407 | +0.0318 | +0.0125 | +0.0025 |

Control − rank 512 at the same cell, mean of seeds 0/1:

| step | 125 | 250 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|
| lr 0.028, wd 0.025 | +0.0395 | +0.0233 | +0.0087 | +0.0058 | +0.0057 | +0.0035 | +0.0033 | +0.0031 | +0.0029 |
| lr 0.04, wd 0.025 | −0.0182 | +0.0144 | +0.0085 | +0.0018 | +0.0045 | +0.0041 | +0.0045 | +0.0046 | +0.0043 |
| lr 0.056, wd 0.025 | −0.0577 | +0.0015 | +0.0042 | +0.0059 | +0.0026 | +0.0021 | +0.0024 | +0.0025 | +0.0023 |
| lr 0.08, wd 0.025 | −0.0812 | −0.0274 | −0.0013 | +0.0019 | −0.0006 | +0.0035 | +0.0035 | +0.0039 | +0.0036 |
| lr 0.04, wd 0.0125 | −0.0209 | +0.0136 | +0.0067 | +0.0050 | +0.0059 | +0.0050 | +0.0047 | +0.0045 | +0.0042 |
| lr 0.04, wd 0.05 | −0.0221 | +0.0127 | +0.0040 | +0.0055 | +0.0033 | +0.0045 | +0.0045 | +0.0049 | +0.0047 |

Limits. Two seeds per cell. The two seeds of one rank-512 cell differ
by up to 0.0028 (lr 0.056), far more than the 0.0003 between its two
best lrs, so which of lr 0.04 and 0.056 is its best is not resolved;
the rule takes 0.04. With lr 0.056 in its place the three verdicts
are the same (T_R 0.0023, T_C 0.0047, T_RM 0.0074). A parabola in log
lr through lr 0.028 / 0.04 / 0.056 has its minimum at lr 0.046,
0.0003 below the value at 0.04; the same fit through the upper three
lrs puts the control's minimum at 0.055 and SinkSOAP's at 0.054. Such
fits were too flat above the best lr before (Sec. 2.8). The seed gap
is 0.0001 in two of rank 512's cells (its own setting and wd 0.0125)
and 0.0010 to 0.0028 in the other four; the control's is 0.0003 to
0.0020 and SinkSOAP's 0.0006 to 0.0028. Both rank 512 and SinkSOAP rescale their Sinkhorn-balanced updates to
the fixed Muon Frobenius norm sqrt(m) (SinkSOAP via
`scale_update_like_muon`; mandatory in both since Sinkhorn outputs
unit-norm updates), whereas the control in this cross applies the raw
NS12 output scaled by sqrt(max(1, m/n)) (shorter on attention over
steps 2-30, Sec. 2.4). That explains why rank 512 and SinkSOAP lose
the same 0.12 at step 125 relative to the control as lr rises from
0.028 to 0.08, and rules out the final norm rescale as a difference
between rank 512 and SinkSOAP. At the base cell the control ends
0.0008 lower without fixed-norm rescaling (3 seeds, within noise).
Whether rank, residual-block scaling, or seed noise explains rank
512's lower best lr (0.04 vs 0.056) is untested.
A cross, not a grid; for rank 512 the weight decay was varied at its
best lr. The best cell is picked on the same two seeds that give the
three differences; rank 512's best cell has a third seed, run 72 at
3.27077, which the rule does not use (three-seed mean 3.27098). No
arm was retuned for 6500 steps. One model size.

### 2.13 Fresh confirmation seeds and tuned lazy SinkSOAP at 12 × 768 (runs 199–208)

8 GPUs, 3250 steps, all ten runs on node `atl1-1-03-020-2-0`, completed
2026-12-17/18. Rules R17 and R18 (`runs/confirm_stats.py`) were committed before
submission (`fa80509`, `1618826`); personal predictions were kept in
gitignored working notes (`runs/predictions.md`, not committed). Source checks in
`research_stack/test_variant_math_cpu.py` verified every new script
before queueing, and every logged source equals its variant file.

**Fresh seeds at chosen cells (rule R17, runs 199–206).** The tuned
comparisons of Sec. 2.11 and 2.12 chose each arm's best cell of six on
seeds 0/1 and evaluated the gaps on those same two seeds. Runs 199–206
add fresh unseen seeds 2–4 at each arm's chosen cell (control at
`0.056/0.025`, SinkSOAP at `0.056/0.025`, rank 512 at `0.04/0.025`
seeds 3–4 with seed 2 already on disk as run 72; Muon seeds 2–4 at
`0.025/0.05` are runs 61–63):

| arm (chosen cell) | runs | finals, seeds 0–4 | 5-seed mean |
|---|---|---|---|
| Muon (`0.025, 0.05`) | 22, 24, 61, 62, 63 | 3.27790 3.27978 3.27917 3.27778 3.27959 | 3.27884 |
| control (`0.056, 0.025`) | 118, 119, 199, 200, 201 | 3.27339 3.27405 3.27288 3.27345 3.27461 | 3.27368 |
| rank 512 (`0.04, 0.025`) | 70, 71, 72, 205, 206 | 3.27102 3.27115 3.27077 3.27095 3.27060 | 3.27090 |
| SinkSOAP (`0.056, 0.025`) | 122, 123, 202, 203, 204 | 3.26717 3.26626 3.26601 3.26582 3.26748 | 3.26655 |

All five pre-set verdicts are **CONFIRMED** on fresh seeds 2–4 alone:

| comparison | seeds 2–4 (mean) | pre-set verdict | 5-seed mean ± SE (sd) |
|---|---|---|---|
| `D − S` (control − SinkSOAP) | +0.00687 +0.00763 +0.00713 (+0.00721) | GAIN SURVIVES (CONFIRMED) | +0.00713 ± 0.00028 (0.00063) |
| `M − D` (Muon − control) | +0.00629 +0.00433 +0.00498 (+0.00520) | CONTROL BEATS TUNED MUON (CONFIRMED) | +0.00517 ± 0.00037 (0.00083) |
| `D − R` (control − rank 512) | +0.00211 +0.00250 +0.00401 (+0.00287) | REDUCED (CONFIRMED) | +0.00278 ± 0.00033 (0.00075) |
| `R − S` (rank 512 − SinkSOAP) | +0.00476 +0.00513 +0.00312 (+0.00434) | SINKSOAP AHEAD (CONFIRMED) | +0.00435 ± 0.00038 (0.00084) |
| `M − R` (Muon − rank 512) | +0.00840 +0.00683 +0.00899 (+0.00807) | RANK 512 BEATS TUNED MUON (CONFIRMED) | +0.00795 ± 0.00046 (0.00102) |

No detectable selection bias appears on unseen initialization seeds
2–4 (same data order): every gap equals or slightly exceeds the seeds
0/1 value.

**Tuned lazy SinkSOAP at lr 0.056 (rule R18, runs 207–208).** Delayed
lazy SinkSOAP (`on500_lazy10`: control to step 500, then SinkSOAP with
eigenbases refreshed every 10 steps) had previously run only at lr 0.04
(runs 126/127, mean 3.27054). At lr 0.056, seeds 0/1 end at
**3.26875 / 3.26921 (mean 3.26898)**, crossing 3.28 at steps 3125 / 3125:
- Share of SinkSOAP's gain at lr 0.056: `D − Z = +0.00464 / +0.00484`
  (mean `+0.00474`), share `0.75 / 0.62` (mean **0.68**) → **PARTIAL**
  (consistent with 0.71 at lr 0.04).
- Against tuned rank 512 (`Z*` at lr 0.056 vs `R*` at lr 0.04):
  `T_Z = R* − Z* = +0.00211` (`+0.00227 / +0.00194`) → **LAZY AHEAD**.
- Step cost on node `020-2-0`: steady `433.5 / 432.7 ms` (**+7.1% / +6.9%**
  over 404.7 ms across 6 control-path runs on that node), against
  +10.9% for rank 512 on the same node (+14.1% on `014-23-0`). Time to
  3.28 estimate: `1340 / 1338 s` vs `1285 s` (`+4.3% / +4.1%`) → **COSTS**.

Once tuned, delayed lazy full-rank refresh strictly dominates tracked
rank 512 on both final loss (`−0.00211`) and step compute (`+7.0%` vs
`+10.9–14.1%`) at 124M, though it still trails the control in wall-clock.

### 2.14 Larger scale: 350M (24 × 1024) on 8 GPUs (runs 171–198, rule R16)

8 GPUs, 3250 steps, seeds 0/1, `num_layers=24, model_dim=1024` (302M
block parameters vs 85M at 12 × 768; same batch size, data order,
schedule, and AdamW embedding/head learning rates as 12 × 768). Rule
R16 (`runs/scale_stats.py`) was committed before submission
(`fa80509`, `1618826`); personal predictions were kept in gitignored
working notes (`runs/predictions.md`, not committed). All 28 full runs were gated via
`--dependency=afterok:17248985` on a 60-step 8-GPU smoke of all five
arms (`runs/sbatch/smoke/scale8_smoke.sbatch`, done 2026-12-17 in
11m58s, all 5 pass: step times over steps 30–60 `1065.9 / 1066.5 /
1160.1 / 1721.6 / 1127.2 ms`, peak mem `68.2–69.2 GB`, val@60
`5.317–5.421`). Every one of the 28 full runs completed 2026-12-18/19
on the same node (`atl1-1-03-020-2-0`) with zero failures, giving clean
within-node timing across all five arms.

**Final val loss by lr cell (seeds 0 / 1, mean) and R16a brackets**
(each arm keeps its best 12 × 768 weight decay: wd 0.05 for Muon, wd
0.025 for the others):

| arm | low lr | middle lr | high lr | best lr & bracket |
|---|---|---|---|---|
| Muon (wd 0.05) | `0.0175`: **3.11756 / 3.11808 (3.11782)** | `0.025`: 3.11857 / 3.11868 (3.11862) | `0.035`: 3.12488 / 3.12467 (3.12478) | `0.0175`, **CLOSED** (mid−best +0.00080) |
| control (wd 0.025) | `0.04`: 3.10740 / 3.10726 (3.10733) | `0.056`: **3.10630 / 3.10689 (3.10659)** | `0.08`: 3.11120 / 3.11095 (3.11108) | `0.056`, **CLOSED** |
| rank 512 (wd 0.025) | `0.028`: 3.10593 / 3.10660 (3.10626) | `0.04`: **3.10338 / 3.10247 (3.10292)** | `0.056`: 3.10263 / 3.10405 (3.10334) | `0.04`, **CLOSED** |
| SinkSOAP (wd 0.025) | `0.04`: **3.09969 / 3.09915 (3.09942)** | `0.056`: 3.10083 / 3.09851 (3.09967) | `0.08`: 3.10403 / 3.10733 (3.10568) | `0.04`, **CLOSED** (mid−best +0.00025) |
| lazy (`on500_lazy10`) | `0.04`: 3.10250 / 3.10246 (3.10248) | `0.056`: **3.10170 / 3.10209 (3.10190)** | *(not run)* | best of two: `0.056` |

All four main lr brackets are **CLOSED**, so every R16 verdict is final.

**Tuned 350M comparisons and scale ratios against 124M (R16b, R16c):**

| comparison | 350M (`24 × 1024`, s0 / s1) | 350M verdict | 124M (`12 × 768`, s0/1) | ratio (350M / 124M) |
|---|---|---|---|---|
| `G_M = M* − D*` (Muon − control) | **+0.01123** (+0.01126 / +0.01119) | CONTROL BEATS TUNED MUON | +0.00512 | **2.19× (GROWS)** |
| `G_S = D* − S*` (control − SinkSOAP) | **+0.00718** (+0.00661 / +0.00774) | GAIN HOLDS | +0.00700 | **1.02× (ABOUT THE SAME)** |
| `G_R = D* − R*` (control − rank 512) | **+0.00367** (+0.00292 / +0.00442) | GAIN HOLDS | +0.00263 | **1.39× (GROWS)** |
| `G_C = R* − S*` (rank 512 − SinkSOAP) | **+0.00351** (+0.00369 / +0.00332) | SINKSOAP AHEAD | +0.00437 | *(no size rule)* |

**8-GPU step cost, wall-clock to target, and lazy arm at 350M (R16d, R16e; all on `-020-2-0`):**

| arm | steady ms/step | vs control | peak mem | step to target | wall-clock `rho` | R16d/e verdict |
|---|---:|---:|---:|---|---:|---|
| Muon | 1090.3–1096.0 | +0.1% | 68.2 GB | baseline | 1.000 | — |
| control | 1090.7–1094.8 | 0.0% | 68.2 GB | 3150 / 3150 (vs Muon) | **0.969 / 0.969** | **PAYS** (vs Muon) |
| rank 512 | 1174.9–1177.9 | **+7.7%** | 68.3 GB | 3200 / 3175 (vs control) | 1.060 / 1.052 | **COSTS** |
| lazy (`lr 0.04`) | 1151.8–1152.2 | **+5.5%** | 69.2 GB | 3175 / 3175 (vs control) | 1.022 / 1.022 | share 0.61 **PARTIAL**; **COSTS** |
| lazy (`lr 0.056`) | 1153.1–1153.4 | **+5.5%** | 69.2 GB | 3200 / 3200 (vs control) | 1.030 / 1.030 | share 0.71 **PARTIAL**; **COSTS** |
| SinkSOAP | 1825.9–1831.8 | **+67.4%** | 68.7 GB | 3150 / 3150 (vs control) | 1.622 / 1.622 | **COSTS** |

What the 350M batch establishes:
- **Free NorMuon scales up strongly:** The control's gain over tuned
  Muon more than doubles (`+0.0051 → +0.0112`, `2.19×`) at 0% step
  overhead, passing R16d's `PAYS` bar (`rho = 0.969`, reaching Muon's
  final loss at step 3150 inside the 3250-step schedule rather than a
  separate shorter run). Note our harness splits Q, K and V into
  separate matrices, so this is not the fused-QKV artifact identified
  by Sengupta et al. (`arXiv:2611.24644`, Sec. 8.1).
- **Full-rank curvature holds invariant and remains wall-clock slow:**
  `D* − S*` is unchanged (`+0.0070 → +0.0072`, `1.02×`), and SinkSOAP's
  8-GPU step overhead stays at `+67.4%` (`+63.8%` at 124M on the same
  node), so it remains `+62%` slower to the control's final loss.
- **Rank 512 improves relatively with width; lazy full-rank remains
  numerically ahead at lower cost:** Because rank 512 is a smaller
  fraction of width 1024 than 768 (`512/1024` vs `512/768`), its 8-GPU
  step overhead drops from `+10.9%` (124M, same node) to `+7.7%`, and
  its gain over control grows (`+0.0026 → +0.0037`). Delayed lazy
  SinkSOAP (`on500_lazy10` at `lr 0.056`) ends numerically lower on
  both seeds (`3.10190` vs `3.10292`, `−0.00102`: `+0.00168` on seed 0,
  `+0.00038` on seed 1) at lower step cost (`+5.5%` vs `+7.7%`,
  `rho = 1.030` vs `1.056`, and `1.022` at `lr 0.04`). No pre-set rule
  covers lazy vs rank 512 at 350M, and `+0.0010` would be `UNCLEAR`
  under R18's 124M threshold (`≥ 0.0015`).
- **Mid-run shape (arm − control at best lr, seed mean):**
  Muon is ahead through step 2500 (`−0.124` at 125, `−0.011` at 2500,
  due to its lower best lr `0.0175`) before finishing `+0.0112` behind
  during cooldown; rank 512 leads throughout (`−0.029` at 1000 →
  `−0.0037` at 3250); SinkSOAP leads throughout (`−0.086` at 125 →
  `−0.037` at 1000 → `−0.0072` at 3250).

Limits (fixed in `runs/scale_stats.py` before submission): two seeds
per cell; weight decay kept at each arm's 124M optimum; fixed 3250
steps (`1.70B` tokens = `~0.28×` Chinchilla on 302M block params vs
`1.0×` at 124M); AdamW embedding/head learning rates unchanged; and
`c_s` inside a 3250-step cooldown slightly penalizes faster arms
relative to a shorter schedule tuned to stop at `c_s`.

### 2.15 Constant-LR switch test: curvature is rented, not bought (runs 209–220, rule R19)

12 × 768, 8 GPUs, 3250 steps, seeds 0–2, block-matrix lr 0.04 / wd
0.025, `cooldown_frac=0.0` (constant lr throughout instead of linear
cooldown from step 975). All 12 runs completed 2026-12-22 on node
`atl1-1-03-020-2-0`, gated behind a 1-GPU 12-step smoke (`batch209_smoke`,
job `17469653`, all 5 arms passed in 5m44s). Rule R19 (`runs/constlr_stats.py`)
was committed before submission (`ac3f1f3`); personal predictions were
kept in gitignored `runs/predictions.md`. Every script differs from its
Track-3 base only in `cooldown_frac=0.0` (and seed 2 for `s2`), verified
by `test_sources_constlr`, and every logged source equals its variant file.

Why. In Sec. 2.6, cooldown starts at step 975, so switching SinkSOAP on
or off at step 1250 was confounded with the cooldown phase. Running the
exact same step-1250 switches at constant lr separates non-persistence
("curvature is rented, not bought") from a cooldown-specific effect.

Primary endpoint: mean `val_loss` over the 11 validation checkpoints in
steps 3000–3250 (every 25 steps, to average out single-step constant-lr
jitter), with single-step `val@3250` reported alongside as a check:

| arm (`lr 0.04` constant) | tail 3000–3250, s0 / s1 / s2 (mean) | single-step `3250` (mean) | share (`tail` / `3250`) | R19 verdict |
|---|---|---|---|---|
| control (`D`) | 3.47736 / 3.47762 / 3.47772 (**3.47757**) | 3.47296 | 0 | — |
| SinkSOAP (`S`) | 3.46958 / 3.46986 / 3.47003 (**3.46982**) | 3.46541 | 1 (`D−S = +0.00774`) | — |
| Off@1250 (`S → D`) | 3.47862 / 3.47854 / 3.47764 (**3.47827**) | 3.47414 | **−0.09** (−0.16/−0.12/+0.01) / −0.25 | **LOST** |
| On@1250 (`D → S`) | 3.46870 / 3.46937 / 3.46999 (**3.46935**) | 3.46416 | **+1.06** (+1.11/+1.06/+1.01) / +1.22 | **LATE GAIN** |

- **Joint pre-set verdict: `RENTED AT CONSTANT LR`** (identical on both
  the primary 11-checkpoint tail mean and single-step `3250`).
- **Precondition and additivity:** `D − S = +0.00778 / +0.00776 / +0.00769`
  (mean `+0.00774`, remarkably tight across all 3 seeds, well above the
  `0.0040` bar); `share_off + share_on = 0.97` (`−0.09 + 1.06`).
- **Pre-switch sanity checks:** over steps 250–1250, `max|Off − S|` is
  `0.00681 / 0.00458 / 0.00437` and `max|On − D|` is `0.00440 / 0.00398 /
  0.00397` across seeds 0–2 (all well inside the pre-set `0.015` band).

Trajectory of `arm − control` over training (3-seed mean):

| step | 125 | 250 | 500 | 1000 | 1250 | 1500 | 2000 | 2500 | 3000 | 3250 |
|---|---|---|---|---|---|---|---|---|---|---|
| SinkSOAP (`S`) | −0.0397 | −0.0311 | −0.0150 | −0.0101 | −0.0085 | −0.0090 | −0.0081 | −0.0086 | −0.0070 | −0.0076 |
| Off@1250 | −0.0397 | −0.0284 | −0.0148 | −0.0108 | −0.0086 | −0.0089 | −0.0026 | −0.0014 | +0.0005 | +0.0012 |
| On@1250 | +0.0019 | −0.0023 | −0.0005 | −0.0007 | +0.0023 | +0.0011 | −0.0038 | −0.0072 | −0.0083 | −0.0088 |

Reading. Non-persistence is **not** a cooldown artifact. At constant lr,
`Off@1250` loses 100% of its `−0.0086` lead within ~1250 steps, and
`On@1250` builds 100% of SinkSOAP's steady-state offset from scratch
over the same ~1250-step timescale. Comparing Sec. 2.6 with Sec. 2.15
explains the earlier `36% / 68%` split: linear cooldown freezes
relaxation mid-way as the lr decays toward zero, trapping roughly a
third of the pre-switch offset in the final weights; without cooldown,
relaxation runs to completion (`0% / 100%`).

### 2.16 Stock 5-step Muon and NorMuon baselines at 124M and 350M (runs 221–240, rule R20)

8 GPUs, 3250 steps, seeds 0/1, all 20 runs completed 2026-12-22/23 on
node `atl1-1-03-020-2-0`. Rule R20 (`runs/ns5_stats.py`) was committed
before submission (`ac3f1f3`). Each script differs from its Track-3 NS12
base only in replacing `zeropower_via_newtonschulz5`'s 12-step
`(2, −1.5, 0.5)` polynomial with canonical stock 5-step Muon
`(3.4445, −4.7750, 2.0315)`, verified by `test_sources_ns5`, and every
logged source equals its variant file.

**R20a — 124M (`12 × 768`, runs 221–232, both 3-point brackets CLOSED):**

| arm (stock NS5) | low lr | middle lr | high lr | best cell & bracket |
|---|---|---|---|---|
| Stock NS5 Muon (`M5`, wd 0.05) | `0.0175`: 3.28271 / 3.28355 (3.28313) | `0.025`: **3.27800 / 3.27995 (3.27897)** | `0.035`: 3.28103 / 3.28336 (3.28220) | `0.025`, **CLOSED** |
| Stock NS5 control (`D5`, wd 0.025) | `0.04`: 3.27527 / 3.27711 (3.27619) | `0.056`: **3.27506 / 3.27332 (3.27419)** | `0.08`: 3.27472 / 3.27545 (3.27508) | `0.056`, **CLOSED** |

- `M12* − M5* = −0.00013` (`−0.00010 / −0.00017`) → **LEVEL** (`3.27884` vs `3.27897`).
- `D12* − D5* = −0.00047` (`−0.00167 / +0.00073`) → **LEVEL** (`3.27372` vs `3.27419`).
- `G_M5 = M5* − D5* = +0.00479` (`+0.00294 / +0.00663`) → **CONTROL BEATS STOCK MUON** (matching NS12's `+0.00512`).
- `G_S5 = D5* − S12* = +0.00747` (`+0.00789 / +0.00706`) → **GAIN SURVIVES** (more than 2× the pre-set `0.0035` kill bar).

**R20b — 350M (`24 × 1024`, runs 233–240):**

| arm (stock NS5, 350M) | lower lr | higher lr | best of two |
|---|---|---|---|
| Stock NS5 Muon (`M5`, wd 0.05) | `0.0175`: **3.11592 / 3.11823 (3.11707)** | `0.025`: 3.11715 / 3.11712 (3.11714) | `0.0175` (3.11707) |
| Stock NS5 control (`D5`, wd 0.025) | `0.04`: **3.10619 / 3.10487 (3.10553)** | `0.056`: 3.10515 / 3.10637 (3.10576) | `0.04` (3.10553) |

- `M12* − M5* = +0.00074` (`+0.00164 / −0.00015`) → **LEVEL** (`3.11782` vs `3.11707`).
- `D12* − D5* = +0.00107` (`+0.00011 / +0.00202`) → **UNCLEAR** (small ~`0.001` nudge toward stock NS5; `lr 0.04` and `0.056` are within `0.00023`).
- `G_M5 = M5* − D5* = +0.01155` (`+0.00973 / +0.01336`) → **CONTROL BEATS STOCK MUON** (`2.41×` its 124M value, matching NS12's `+0.01123`).
- `G_S5 = D5* − S12* = +0.00611` (`+0.00650 / +0.00572`) → **GAIN SURVIVES** (comfortably above `0.0050` and the `0.0035` kill bar).

**Step time (stock NS5 vs NS12):** At 350M (both Dec 18–23 on `-020-2-0`),
stock NS5 cuts step time by **−1.0% to −1.2%** (`1079.4–1082.4 ms` vs
`1090.3–1096.0 ms`), slightly widening the wall-clock gap against
curvature arms. At 124M, within the same Dec 22 batch on `-020-2-0`,
stock NS5 (`412.4–415.7 ms`, mean `414.4 ms`) is **−0.5%** faster than
same-batch NS12 control runs 209–211 (`416.2–417.5 ms`, mean `416.7 ms`);
note `runs/ns5_stats.py` prints `+2.8% / +3.2%` at 124M because it pools
Dec 22 `-020-2-0` timings (`414 ms`) against Nov 15 `-020-2-0` baselines
(`396 ms`, a ~5% drift on that node over five weeks).

Reading. Neither our NorMuon scaling gain nor SinkSOAP's full-rank gain
is an artifact of Track-3's 12-step Newton-Schulz baseline: every main
conclusion survives against canonical stock 5-step Muon at both 124M and
350M.

## 3. Per-step cost (measured, 1x Blackwell unless marked)

| method | s/step | note |
|---|---|---|
| Muon | 1.82–1.86 | run1/run5/run16/run17 |
| SinkSOAP (eigh every step) | 3.75 | 96–98% eigh; Sinkhorn ~0.5ms |
| amort SinkSOAP (freq=10/T=1) | 1.95 | ~1.8 normal, ~3.7 refresh steps |
| COSMOS (rank-256 QR) | 1.99–2.04 | run6/run9/run10 |
| COSMOS r32/r64/r128/r512 | 1.89/1.93/1.90/2.15 | rank sweep, seed0 |
| SOAP-QR (eigh once + track) | 1.89 | full eigh at init only |
| Newton-Muon port | 1.96 | run7 |
| 8-GPU Muon / COSMOS-r32 | 0.39–0.42 | same-node steady-state; SinkSOAP 0.64 |
| 8-GPU Muon / rank-0 control / COSMOS-r32 | 0.3961 / 0.3963 / 0.4017 | node `atl1-1-03-020-2-0`, 2026-11-15, steps 1000–3250; 3 / 5 / 3 runs |
| 8-GPU COSMOS-r256 / r512 / SinkSOAP | 0.4179 / 0.4394 / 0.6487 | same node, 2026-11-23; +5.5% / +10.9% / +63.8% vs Muon (Sec. 2.4) |

Cost-model closure: microbenchmark-predicted SinkSOAP overhead (1.88s)
matches the measured run2−run1 delta (1.92s). The 2x SinkSOAP slowdown
is an implementation choice (unamortized eigh), not an inherent cost —
but run8 shows aggressive amortization can erase the quality edge
(Sec. 9). 1-GPU timing flatters QR-SOAP (hides distributed sync) and
punishes unamortized SinkSOAP (shards ÷W on multi-GPU); treat these as
1-GPU bounds. NS count barely moves step time (~2% NS8-vs-NS12 within
one node): Newton-Schulz iterations are a small cost fraction.
At 8 GPUs the rank-0 control runs at Muon's step time (+0.03%) and
COSMOS-r32 at +1.4%. Seconds to reach 3.28 on that node: Muon
1309–1319, control 1292–1302 (leaving out the batch's first job, which
paid a cold compile cache), COSMOS-r32 1310–1320.

Larger shapes (1 GPU, 30 steps, one job on node 020-2-0, 2026-12-13;
`runs/sbatch/smoke/scale_smoke.sbatch`, job 16955511). Each arm's
seed-0 script with only the model shape changed, run back to back, to
see whether it runs, what a step costs and how much memory it needs
before a larger model is planned. Not a training result. 24 × 1024 is
the shape usually called 350M: 302M parameters in the block matrices,
against 201M at 16 × 1024 and 85M at 12 × 768. Seconds per step, mean
over steps 20–30 (steps 10–20 are within 1.3% of it):

| layers × width | Muon | control | rank 512 | SinkSOAP |
|---|---|---|---|---|
| 24 × 1024 | 5.22 | 5.24 | 5.94 (+13.4%) | 10.33 (+97%) |
| 16 × 1024 | 3.68 | 3.70 | 4.16 (+12.6%) | 7.08 (+92%) |

Percentages are against the control. Against Muon rank 512 adds
13–14% and SinkSOAP costs 1.93 to 1.98 times; the 1-GPU rows above,
from separate jobs at 12 × 768, give 16–18% and 2.0 to 2.1 times. So
on one GPU the added cost is about the same share of a step at the
larger shapes: the optimizer's work grows with the number and size of
the matrices about as fast as the forward and backward pass. One GPU
does the 8 micro-batches of a step in sequence. At 8 GPUs and 12 ×
768 the shares are +11% to +14% and +64% to +87% (Sec. 2.4 and 2.9);
At 8 GPUs and 24 × 1024 (runs 171–198, all on node `020-2-0`, Sec.
2.14), steady step times are 1091–1096 ms (Muon and control), 1152–1153 ms
(+5.5%, lazy SinkSOAP `on500_lazy10`), 1175–1178 ms (+7.7%, rank 512)
and 1826–1832 ms (+67.4%, SinkSOAP): full-rank overhead holds near
its 124M 8-GPU share (+63.8% on the same node), while rank 512 falls
from +10.9% to +7.7% as 512 becomes a smaller share of width 1024.

## 4. Memory

Optimizer state, 2D block params, fp32 exact: Muon 340MB <
COSMOS-32 360MB < COSMOS-256 548MB < SinkSOAP 1.53GB (grams) <
SOAP 3.06GB (m/v + grams + Qs). Full table: `state_accounting.md`.
Observed peak (`max_memory_allocated`): Muon 31.1, COSMOS-256 31.3,
COSMOS-32 31.1, COSMOS-512 31.6, SinkSOAP-family 33.5, SOAP-ref 41.4
(large transient), Newton-Muon port 33.4 GB.
At the larger shapes (the 30-step test of Sec. 3, one 96 GB GPU), for
Muon / control / rank 512 / SinkSOAP: 70.8 / 70.8 / 72.0 / 75.0 GB at
24 × 1024 and 50.0 / 50.0 / 50.8 / 52.8 GB at 16 × 1024. The scripts
process 64 sequences per GPU at a time at any GPU count, so the peak
per GPU at 8 GPUs should be close to this (at 12 × 768: 31.1 GB on
one GPU, 30.1 GB per GPU on eight). Measured at 8 GPUs and 24 × 1024
(runs 171–198 and `scale8_smoke`, Sec. 2.14): 68.2 / 68.2 / 68.3 /
68.7 / 69.2 GB per GPU for Muon / control / rank 512 / SinkSOAP / lazy.

## 5. Noise and reproducibility

Same-seed, same-GPU, same-code val spread:

| steps | Muon | SinkSOAP | SOAP-QR |
|---|---|---|---|
| 12 | 0 (5-dec) | 7e-5 | ~0.15 (4 runs, high spread) |
| 125–130 | 1.9e-4 | 4.8e-3 | ~0.16 (persists) |

Measured: `torch.linalg.eigh` is bit-identical 20x in-process + 3x
cross-process on CUDA, including rank-deficient 3072 grams
(`research_stack/test_eigh_determinism.py`, job 13848105). fp64
per-step traces show both methods receive last-bit harness flips at
step 1 (consistent with CUDA atomic races in compiled backward);
Muon contracts them below print precision in one step while SinkSOAP
amplifies ~360x. Hypothesized mechanism (unproven): small Gram
eigengaps amplify via Davis-Kahan; SOAP-QR spread via low-rank Grams,
near-tied eigenvalues, and argsort/QR divergence. Decisive tests
pending (tolerance-quantized sort, deterministic rerun, autotune
check).
Practical consequence: ±5e-3 loss jitter maps to ~±70 crossing steps
near target, so single-seed gaps near that floor are inconclusive,
and SOAP-QR needs multi-seed spread before any crossing claim.

## 6. Distributed cost (8-GPU measured + analytical)

Two regimes, with different bottlenecks:
- Data-parallel + optimizer param sharding (this harness). Each rank
  owns whole 2D matrices, so eigh/QR is rank-local compute; per-step
  comm matches Muon's (gradient allreduce + parameter all_gather).
  Measured at 8 GPUs (single node, PCIe-only, no NVLink): Muon and
  COSMOS-r32 both ~0.40 s/step (within 1–3% on one node; runs 22–26
  share `atl1-1-03-020-6-0`); SinkSOAP 0.64 s/step. The 2026-11-15
  batch on `atl1-1-03-020-2-0` puts COSMOS-r32 at +1.4% and the rank-0
  control at +0.03% (Sec. 3).
- Tensor parallelism (single 2D weights sharded across GPUs).
  Assembling each mode's Gram matrix needs a cross-rank AllReduce over
  the sharded dimension, and the eigendecomposition becomes a
  distributed eigensolve — cubic work that parallelizes poorly plus
  fine-grained synchronization. Muon's Newton-Schulz iteration is
  structurally local here (no Gram eigenbasis needed). Untested.
8-GPU wall-clock is node-linked (~30% spread across nodes measured in
the November runs: ~0.30 vs ~0.39 s/step regardless of method), so
step times are compared only within one node. Step-count and loss
comparisons stand across nodes.
Implementation notes: the transplanted SOAP.step does not shard
(redundant optimizer compute + full states per rank; correct but
wasteful, fixable). FSDP all-gather model + width scaling table:
`state_accounting.md` (analytic).

## 7. Method landscape

- Muon: no curvature anywhere; orthogonalization by Newton-Schulz GEMMs.
- Newton-Muon (Du & Su, arXiv:2604.01472): unilateral right
  preconditioning by input activation covariance (ZZᵀ, Cholesky-tracked)
  under an isotropic-output assumption. Status: closed as a footnote —
  v1 (eager hooks) OOM'd twice under compile; v2 (compiled custom op,
  NS12, refresh k=10) ran clean but did not cross (3.31761, run7).
  One ported run; not evidence against the paper.
- Plain SOAP: bilateral gradient covariance (dual eigh/QR). Status:
  unresolved — hot recipe no-cross (+0.066), reference recipe no-cross
  (+0.023, run11), one draw killed early, 0.037 same-seed spread.
  Recipe matters but is not the fix. No claim either way.
- SinkSOAP: bilateral dual eigh every step + Sinkhorn coordinate
  balance. Same rotation cost as SOAP for ~0.5ms of post-processing.
  Warm-started freq-10 amortization (run13) matches it at ~56% cost.
- COSMOS (track-3 variant): rank-r subspace QR tracking + compressed
  Sinkhorn blocks + NorMuon update. Beats Muon by 25–50 steps and
  0.0026 final loss at five paired 8-GPU seeds (r32), and by 50–100
  steps at r256 on 1 GPU (3 paired seeds). Rank 32 ties the rank-0
  control; from rank 256 up the final loss improves with rank
  (Sec. 2.4). The rank-0 control attributes the r32 edge to the
  NorMuon update: removing the subspace moves the final loss by
  +0.0003 (within noise) and removes the 1.4% step-time overhead. The
  control starts slower than rank 32 and has caught up by step 2500
  (the rank-0 path's slow start, Sec. 2.4). The edge is
  not hyperparameter tuning (swap runs; the control also beats Muon at
  Muon's lr/wd). Tolerates NS6 where Muon collapses; cause open
  (Sec. 2.3). Wall-clock flat-to-slower than Muon at measured scales.
- Rank-0 control (NorMuon only): Muon plus the NorMuon second-moment
  update on the rectangular matrices, through the COSMOS code path.
  Matches COSMOS-r32 on final loss at Muon's step time.

## 8. Related work: what is known and what is new

Read on 2026-11-28 and 11-29, after runs 1–115 were analysed and after
the rules for runs 116–129 were committed (`runs/lr_lazy_stats.py`); no
rule or threshold was changed afterwards. Every number and quotation
below was checked against the text of the version listed in Sec. 8.7.
Sec. 8.8 was added on 2026-12-10 and checked that day; it says which
passages it could read only as a summary. Its sentences on the
outcome of rule R14, and the last row of the table below, were added
on 2026-12-13.
"Converted" marks a loss difference computed here as the log of a
perplexity ratio. "No paper was found" reports a search (2026-11-28,
by query and by following citations), not a proof of absence.

| finding here | status | closest published result |
|---|---|---|
| Rank 32 adds nothing to the NorMuon step; the gain starts above rank 128 and grows to full rank (Sec. 2.1, 2.4) | new, and to be read against a published ablation | the COSMOS paper's rank table |
| The full-rank gain is not a head start: switched off early it is lost, switched on late it is earned (Sec. 2.6) | new | switches between Muon and AdamW (River-Valley, Ephemeral Cost) |
| Twice the steps: the full-rank lead grows 1.30 times, and the control's gain over Muon grows (Sec. 2.7) | partly known | gaps to Muon shrink with the token budget (Clarifying Shampoo) |
| Update geometry: damped steps on attention, other directions on the MLP matrices (Sec. 2.5) | partly known | the decomposition (Clarifying Shampoo) and the damping form (Quadratic Lens) |
| Started at step 500 the full-rank method keeps its gain; refreshed every 10 steps it keeps 71%, every 50 steps 13% (Sec. 2.9, run after this reading) | partly known | a longer refresh interval costs SOAP quality (SOAP paper, Frans et al., the SOAP-Muon note); none starts late |
| The share of the gain kept after a switch-off at step 1250 does not follow the weight-decay kernel when the lr or the weight decay is changed, although it is close to it at the base setting (Sec. 2.10; pre-set rule, verdict unresolved) | the kernel is known; its use for an optimizer's gain was not found | weights as a moving average of the updates (Wang and Aitchison; Straight to Zero); the cumulative decay as a forgetting law for training data (Bordt et al.) |

### 8.1 Rank, and what is left at rank 0

The COSMOS paper has its own rank table (Sec. 4.1, Table 4):
LLaMA-130M on 5B tokens of C4, 5000 steps, COSMOS lr fixed at 5e-4,
validation perplexity over rank r and discount factor γ, one value per
cell with no seeds reported.

| r \ γ | 0.1 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| 32 | 20.58 | 20.55 | 20.54 | 20.54 |
| 64 | 20.62 | 20.54 | 20.57 | 20.61 |
| 128 | 20.65 | 20.58 | 20.63 | 20.72 |

Muon is at 20.69 and SOAP at 20.59 (its Table 2, lr tuned per method).
The text: "as rank increases, COSMOS performs slightly worse and is
more sensitive to the choice of γ", which it puts down to one-step
power iteration tracking the smaller of the top-r eigenvalues poorly.
Converted, rank 32 is 0.005–0.007 in loss below Muon, where SOAP is
0.005 below. The paper also runs Muon with COSMOS's normalization
(Sec. 4.1, App. A.3 and D.1; lr tuned): it "does not make much
difference to MUON, while COSMOS consistently outperforms both of
them", so "normalization is not the only driving force". On
modded-NanoGPT at 124M (an earlier version of the harness, 6200
iterations) its Fig. 3 has COSMOS ahead of Muon.

There, a subspace of rank 32 or 64 is what beats Muon, and more rank
does not help. Here, rank 32 adds nothing and the gain starts above
rank 128. The two experiments differ in more than the model:

| | COSMOS paper | this repo |
|---|---|---|
| algorithm | subspace on one side; Adam-style second moment inside it; 5 Newton-Schulz iterations on the residual; rescale to a fixed Frobenius norm | the track-3 variant: subspaces on both sides, tracked the same way; Sinkhorn balance on the four blocks; 12 Newton-Schulz iterations on the residual; the same kind of rescale; NorMuon step on the rectangular matrices |
| what is left at rank 0 | Muon with the rescale: no gain over Muon (its Fig. 5) | Muon with the NorMuon step: 0.0034 below Muon run at its own lr/wd, 0.0050 below Muon run at the control's (seeds 0/1) |
| ranks | 32, 64, 128 | 0, 32, 256, 512, full; 64 and 128 as single 1-GPU runs |
| seeds | not reported; one value per cell | 5 paired seeds for rank 32, the control and Muon; 3 for ranks 256, 512 and full |
| lr | fixed for the rank table, tuned for the main comparison | one lr/wd for every cell |
| model, data | LLaMA-130M, C4 | modded-NanoGPT track 3 (124M), FineWeb |

- The published algorithm has no NorMuon step, and its own control for
  the normalization shows no gain, so in the paper the edge over Muon
  comes from the subspace. The track-3 variant has the NorMuon step,
  and that step accounts for the whole of the rank-32 edge (control −
  rank 32 = +0.0003, five seeds). The two results describe different
  optimizers at rank 0 and need not conflict.
- They do differ where they can be compared. With NorMuon off, rank 32
  of the track-3 variant ends 0.0020 behind Muon at the same lr/wd
  (seeds 0/1, Sec. 2.4); the paper's rank 32 is 0.005–0.007 ahead of
  Muon. Possible reasons, none tested: the algorithm (a Sinkhorn
  balance on four blocks against an Adam-style step on one side); the
  rescale, whose cost to the rank arms is unmeasured (Sec. 2.4); an lr
  chosen for the NorMuon-on cells; no repeats in the paper's table.
- On the direction with rank the two do not overlap. The paper stops
  at rank 128. Here ranks 64 and 128 sit at rank 32's level (thin
  evidence) and the gain appears from rank 256 (0.0013 to 0.0021,
  depending on the control).
- The direct test is not run: the published one-sided algorithm in
  this harness against Muon and against the control, or the control in
  the paper's LLaMA-130M setting.

Other published results that bear on this:

- A variance step on Muon closing most of the gap to SOAP is
  published. Frans et al. (GPT-2 at 162M, 10,000 steps; lr, wd, β1 and
  β2 swept per method; Table 2): Muon 2.964, AdaMuon 2.950, SOAP 2.946
  with the eigenbasis refreshed every 100 steps and 2.939 every 10.
  The variance step covers 0.014 of the 0.018–0.025 from Muon to SOAP.
  Here the control covers 0.0034 of the 0.0104 from Muon to SinkSOAP
  at 3250 steps and 0.0046 of 0.0099 at 6500, each arm at its default
  lr/wd, not swept (Sec. 2.7). AdaMuon keeps a second moment per
  element and NorMuon one per row; Frans et al. name NorMuon as a
  concurrent proposal of the same step.
- The NorMuon paper reports that on modded-NanoGPT at 124M (6200
  iterations) "Muon requires 6% more iterations than NorMuon to
  achieve the same validation loss". By that measure the control's
  0.0034 is about 3–4% here. The figure is rough: Muon's loss
  interpolated between the two lengths of Sec. 2.7 (log-linear 2.8%,
  linear 4.0%), for the step on the rectangular matrices only and 12
  Newton-Schulz iterations.
- Fused QKV vs split Q, K, V (added 2026-12-21). Sengupta, Wang and
  Brunswic (`arXiv:2611.24644`, 124M and 355M) find that fusing Q, K
  and V into one matrix inflates NorMuon's apparent gain over Muon
  because Muon couples their updates when orthogonalizing the fused
  block, and splitting Q, K, V recovers substantial loss on its own.
  Our Track-3 harness already defines `q`, `k` and `v` as separate
  square `Linear(dim, dim)` matrices, so the control's `+0.0052` (124M)
  and `+0.0112` (350M) gains over Muon are measured without the
  fused-QKV confound (and come solely from the rectangular MLP blocks).
- The NorMuon step on square matrices. The NorMuon paper notes that
  under exact orthogonalization every row norm is 1 when m ≤ n, so the
  step does nothing there, and reports that with five Newton-Schulz
  iterations it still helps (Sec. 3.1 and 4.1.3, a 1.1B model).
  DGA-Muon proves the collapse to one global scalar on square and wide
  matrices and reports that removing the step from the attention
  matrices leaves validation "essentially unchanged". Runs 37/38 agree
  with the latter: no detectable effect on the square matrices
  (+0.0001 / +0.0008) at 12 iterations.
- Only the top eigenspace. The SOAP-Muon note lists preconditioning
  with the top eigenspace alone as a direction to try: with
  eigenvalues falling as 1/i, 50 of 1000 directions would cut the
  condition number from 1000 to 20. Here that expectation is not met:
  the top 32 of 768 directions cover 3–4% of the way from Muon's
  update to SinkSOAP's and the top 256 a quarter to a third (Sec.
  2.5), and the loss gains follow.
- The same note gives a size for a full-rank gain on modded-NanoGPT at
  the batch size used here: a gap of "around ∼.005" between Muon and
  one-sided SOAP followed by Muon (an earlier version of the harness).
  Here SinkSOAP is 0.0104 below Muon, 0.0070 of it below the control.

### 8.2 Not a head start

No paper was found that switches a curvature method off or on inside
one pre-training run and measures how much of the final gain is kept.
The closest:

- River-Valley (Sec. 6, Fig. 4): a 250M LLaMA-style model, one seed,
  Muon at a constant lr and then AdamW from step 10k–14k of 15k. Later
  switches end lower, and at 20k steps the hybrids end below Muon
  alone under linear and cosine schedules. The paper reads Muon as an
  "early-stage exploration optimizer". It switches between Muon and
  AdamW; no arm switches a full-matrix method, and none switches a
  method on.
- Ephemeral Cost: 1.2B models with AdamW and Muon mixed step by step
  during pre-training and exchanged between pre-training, continued
  pre-training and fine-tuning. It finds that "final performance is
  largely explained by the independent effects of the pretraining and
  post-training optimizers". The two windows of Sec. 2.6 adding up to
  the whole (0.36 + 0.68) is the same kind of statement inside one
  run.
- Purifying Shampoo (Sec. 4.4, a ViT on Imagewoof): an accurate
  eigenbasis for the first 10% of training gives a final loss of about
  0.04; accurate only for the last 10% gives 0.09–0.10, the same as
  inaccurate throughout. Its reading: "frequent eigenbasis
  computations are most beneficial early in training".

The last result and Sec. 2.6 will be read as opposite. They answer
different questions. Purifying Shampoo varies how accurate the basis
is while the method stays on, and on that question the runs here
agree: a basis refreshed every 10 steps from step 0 fails, and the
same cadence after 200 fresh steps works (runs 8, 12, 13). The
SOAP-Muon note calls this frequency warmup, and Khona et al. report
early instability from a stale basis at large batch (Sec. 5.4). Sec.
2.6 varies whether the curvature method runs at all: what it gains
before step 500 is gone by the end, and running it only from step
1250 earns 68% of the gain (from step 500, 98%: Sec. 2.9). A stale
basis early does lasting damage; the gain itself is earned late. A
stale basis late costs too: refreshed every 50 steps from step 500,
the run keeps 13% of the gain (Sec. 2.9).

Now run (Sec. 2.15, runs 209–220, 3 seeds): the same step-1250
switches under a constant lr (`cooldown_frac=0.0`), yielding −0.09
(LOST) for off@1250 and +1.06 (LATE GAIN) for on@1250 (`RENTED AT
CONSTANT LR`). Still open: an explicit control for any transient the
switch causes by itself. Older work on switching optimizers
(SWATS) and on when in training an intervention matters (Golatkar et
al.) should be cited; both were read as abstracts only.

### 8.3 Twice the steps

- Same direction. Clarifying Shampoo (Table 1; a Llama 3 model at 320M
  on C4, 10 seeds, lr and EMA constants swept per setting): from 1× to
  8× the token budget KL-Shampoo goes from 24.95 ± 0.09 to 20.33 ±
  0.05 in perplexity and Muon from 25.68 ± 0.09 to 20.67 ± 0.05 (±
  2σ), a gap of 0.029 and then 0.017 in loss (converted). "As the
  model size or token budget increases, the absolute perplexity gaps
  between all methods decrease, although the relative ranking of the
  optimizers remains largely unchanged." The baseline there is Muon;
  for the corresponding statement here it is Muon with the NorMuon
  step.
- Opposite direction, outside our range. Wen et al. (130M to 1.2B,
  tuned per setting): "within matrix-based optimizers, Muon performs
  the best at 1-4× Chinchilla ratio but is overtaken by Soap and Kron
  when the Chinchilla ratio increases", and at 16× SOAP beats Muon at
  130M and 300M. On their convention, 20 tokens per non-embedding
  parameter, the runs here are at 1.0× and 2.0× (85M non-embedding
  parameters; 1.70B and 3.41B tokens).
- The SOAP paper (Sec. 6.4) keeps its advantage over AdamW in longer
  runs. MUON+ (Sec. 3.2) finds that a normalization step added to Muon
  still beats Muon at about 200 tokens per parameter.

New here: within one doubling the two parts of SinkSOAP's gain over
Muon move in opposite directions. The full-rank part does not scale
(lead 1.30 times, loss gap 0.0070 to 0.0052); the control's part grows
(0.0034 to 0.0046).

Clarifying Shampoo and Wen et al. tune the hyperparameters at each
length. The runs here do not, at either length, and runs 116–123
check the lr at 3250 steps only, for two arms.

### 8.4 Update geometry

Published:

- The decomposition. Clarifying Shampoo writes Shampoo's update as a
  left adaptation matrix times Muon's polar factor times a right
  adaptation matrix (Eq. 10) and, in App. D.1 (Eq. 49), in the
  momentum's singular bases with a middle matrix. That middle matrix
  is the B of Sec. 2.5; the paper does not measure it.
- The damping form. Quadratic Lens defines the damped polar update
  (Sec. 4.2, App. F.2), which maps each singular value σ to
  σ / sqrt(σ² + ε): the fit of Sec. 2.5 with ε = τ². It shows that a
  finite number of Newton-Schulz steps acts this way, with a damping
  scale of about 0.002 of the Frobenius norm for Muon's five steps.
  That is about 0.05 of the rms singular value at that model's width
  (computed here). The τ fitted in Sec. 2.5, for SinkSOAP against the
  exact polar factor, is 0.25–0.37 of the rms singular value from step
  250 on.
- Attention against MLP. In Quadratic Lens (App. H; an 89.8M model
  trained with Muon at the batch size used here) about a quarter of
  the singular values of the attention momentum matrices lie below
  that damping scale, and none of the MLP ones. This fits Sec. 2.5,
  where the step-size part of the difference is large on attention and
  small on the MLP matrices at the same τ.
- A non-flat update. Frans et al. log the ratio of the largest to the
  mean singular value of the update (Fig. 3): close to 1 for Muon,
  between 2 and 3 for SOAP. Their Eq. 10 writes Adam with β1 = β2 as
  sign(g) / sqrt(1 + σ² / g²), the same form per element.
- Damping tested as a method. PRISM compares Muon with uniform
  Tikhonov damping, which has the same form (gain ‖Mv‖ / sqrt(‖Mv‖² +
  λ)): a final training loss of 3.325 against 3.285 for Muon, on a
  model with 22M non-embedding parameters, in the one comparison it
  reports.
- Over-stepping top singular directions and cooldown spectral tilt
  (added 2026-12-21). Sengupta, Wang and Brunswic (`arXiv:2611.24644`)
  measure local curvature via held-out gradients and HVPs at 124M/355M
  and find Muon over-steps the high-curvature top singular directions
  while under-stepping the tail — agreeing in sign with Spectral
  Allocation and opposite in sign to SinkSOAP's attention damping
  (Sec. 2.5). They introduce a matmul-only `σ^{-1/4}` spectral tilt
  applied during cooldown that stacks additively with NorMuon (+0.0188
  nats at 355M), making it an important cheap competitor to full-matrix
  curvature and directly relevant to whether late curvature gains come
  from cooldown specifically.
- The loss-optimal profile. Spectral Allocation estimates the
  loss-optimal step along each singular direction of Muon's momentum
  (a 64M modded-NanoGPT, held-out batches, a local quadratic
  estimate): smallest on the leading direction, several times larger
  and "mostly flat across the bulk". SinkSOAP's profile slopes the
  other way: a full step on the large directions and less on the small
  ones.
- Methods of this kind exist: Newton-Schulz applied in a
  Shampoo-whitened coordinate system (Mousse), a polar decomposition
  that damps high-variance directions (PRISM), one-sided SOAP followed
  by Muon (the SOAP-Muon note).

New here: the split by matrix family (step sizes on attention;
directions, and the part outside the momentum's span, on the MLP
matrices); the fit itself, with one τ for all three families that
rises over training; and the share-of-the-way table against rank.

Sec. 2.5 already says that which part carries the loss gain is
untested. PRISM and Spectral Allocation are reasons not to expect the
step-size part to carry it: uniform damping hurt in the one published
test, and the measured loss-optimal profile slopes the other way. Both
are indirect, on other models.

### 8.5 Full-rank methods against Muon elsewhere

The full-rank gain here is for one method in one harness. Published
comparisons of SOAP with Muon go both ways. Frans et al. (162M) and
the COSMOS paper (130M and 350M) have SOAP ahead. Wen et al. have Muon
ahead up to 4× the Chinchilla budget and SOAP ahead from 8×. Mousse
has SOAP behind Muon on an 800M model, with the lr searched per
optimizer (2.7638 against 2.7483, its Fig. 1). Clarifying Shampoo
calls the evidence "mixed" and puts the discrepancies down to
confounders in how the methods are run.

In this harness the plain SOAP ports did not reach 3.28 under the two
recipes tried (single 1-GPU runs; no claim, Sec. 7). SinkSOAP
refreshes both eigenbases every step, replaces Adam's second moment
in the rotated basis by a Sinkhorn balance, takes Muon's update scale
and adds the NorMuon step, and it ends 0.0104 below Muon. The claim is
about this method in this setting.

### 8.6 Eigenbasis refresh, for runs 126–129

- The SOAP paper (Sec. 6.2): refreshed every 1 to 100 steps, SOAP
  beats AdamW throughout and degrades as the interval grows.
- Frans et al. (Table 2): every 100 steps instead of every 10 costs
  SOAP 0.007 (2.946 against 2.939).
- The SOAP-Muon note (footnote 5): on modded-NanoGPT "even frequency
  10 did nontrivially worse than frequency 1" (for SOAP by itself, as
  read here), while SOAP followed by Muon ran at 40 "with nearly no
  loss".
- Khona et al. (Sec. 5.4): at large batch a stale basis causes
  instability early in training; refreshing every step, with the
  current gradient included, removes it.

None of these tests a basis that is lazy only late, after a start on
the control's update. Runs 126–129 do (every 10 and every 50 steps,
from step 500). Their rules and predictions were fixed before this
reading.

Outcome (Sec. 2.9, 2026-11-30). Refreshed every 10 steps from step
500, SinkSOAP keeps 71% of its gain, in line with the note's
"nontrivially worse" at frequency 10. Every 50 steps it keeps 13%,
and it is behind the control for several hundred steps after the
switch, so a late start does not make a stale basis safe. The
published costs of a longer interval are smaller: in Frans et al.
SOAP gives up 0.007 of its 0.025 lead over Muon between every 10 and
every 100 steps, and the note's SOAP followed by Muon runs at 40 "with
nearly no loss". Those setups differ from this one in the method, the
model and the tuning, and none was matched here, so the difference is
not explained.

### 8.7 Versions read

- COSMOS paper: Liu et al., "COSMOS: A Hybrid Adaptive Optimizer for
  Memory-Efficient Training of LLMs", arXiv:2502.17410v3.
- NorMuon paper: Li et al., "NorMuon: Making Muon more efficient and
  scalable", arXiv:2510.05491v1.
- SOAP-Muon note: Vyas et al., "Improving SOAP using iterative
  whitening and Muon", nikhilvyas.github.io/SOAP_Muon.pdf, as read on
  2026-11-28.
- Frans et al., "What Really Matters in Matrix-Whitening Optimizers?",
  arXiv:2510.25000v1.
- Clarifying Shampoo: Eschenhagen et al., "Clarifying Shampoo:
  Adapting Spectral Descent to Stochasticity and the Parameter
  Trajectory", arXiv:2602.09314v1.
- Wen et al., "Fantastic Pretraining Optimizers and Where to Find
  Them", arXiv:2509.02046v3.
- River-Valley: Shen et al., "Towards Understanding the Power and
  Limits of the Muon Optimizer: A River-Valley Perspective",
  arXiv:2606.21514v2.
- Ephemeral Cost: Zhao et al., "The Ephemeral Cost of Switching
  Optimizers Across LLM Training Stages", arXiv:2610.22650v2.
- Purifying Shampoo: Eschenhagen et al., "Purifying Shampoo:
  Investigating Shampoo's Heuristics by Decomposing its
  Preconditioner", arXiv:2506.03595v2.
- Quadratic Lens: Shulgin et al., "A Quadratic Lens on Muon's Polar
  Update: Benefits, Pitfalls, and the Role of Newton–Schulz",
  arXiv:2610.30280v1.
- SOAP paper: Vyas et al., "SOAP: Improving and Stabilizing Shampoo
  using Adam", arXiv:2409.11321v2.
- Khona et al., "SOAP, Muon, and Beyond: Pushing LLM Pretraining
  Scales", arXiv:2607.20548v1.
- DGA-Muon: Zhang and Yu, "DGA-Muon: Decoupled Geometry-Aligned
  Adaptive Scaling for Muon", arXiv:2610.06578v2.
- MUON+: Zhang et al., "MUON+: Towards More Effective Muon via One
  Additional Normalization Step for LLM Pre-training",
  arXiv:2602.21545v3.
- PRISM: Yang, "PRISM: Structured Optimization via Anisotropic
  Spectral Shaping", arXiv:2602.03096v1.
- Spectral Allocation: Wu et al., "Spectral Allocation: Why Muon
  Outperforms Adam, and How to Improve Muon", arXiv:2608.25990v1.
- Mousse: Zhang et al., "Mousse: Rectifying the Geometry of Muon with
  Curvature-Aware Preconditioning", arXiv:2603.09697v2.
- Equal Steps, Unequal Curvature (added 2026-12-21, checked via arXiv
  summary/abstract): Sengupta, Wang and Brunswic, "Equal Steps,
  Unequal Curvature: Where Muon's Update Goes Wrong", arXiv:2611.24644.
- For Sec. 8.8, read on 2026-12-10 from the arXiv pages (the abstract
  page where nothing else is said; an HTML page was read in part):
  Wang and Aitchison, "How to set AdamW's weight decay as you scale
  model and dataset size", arXiv:2405.13698; Straight to Zero: Bergsma
  et al., "Straight to Zero: Why Linearly Decaying the Learning Rate
  to Zero Works Best for LLMs", arXiv:2502.15938v2 (HTML, Sec. 1–3
  and 6); Bergsma, Dey and Hestness, "Predicting Training
  Re-evaluation Curves Enables Effective Data Curriculums for LLMs",
  arXiv:2509.25380v2 (HTML, abstract and Sec. 1–3); Kosson et al.,
  "Rotational Equilibrium: How Weight Decay Balances Learning Across
  Neural Networks", arXiv:2305.17212; Li, Lyu and Arora, "Reconciling
  Modern Deep Learning with Traditional Optimization Analyses: The
  Intrinsic Learning Rate", arXiv:2010.02916; Bordt et al., "How Much
  Can We Forget about Data Contamination?", arXiv:2410.03249v4 (HTML,
  abstract and Sec. 5); AdEMAMix: Pagliardini et al., "The AdEMAMix
  Optimizer: Better, Faster, Older", arXiv:2409.03137v2 (HTML, to
  Sec. 3 and from App. C.1.7); Arefin et al., "Delayed Effects of
  Temporary Weight Decay in Muon Pretraining", arXiv:2611.17876v1
  (HTML, abstract and Sec. 1–5.2).
- Read as abstracts only: AdaMuon (Si et al., arXiv:2507.11005;
  described above as in Frans et al. and the NorMuon paper); SWATS
  (Keskar and Socher, arXiv:1712.07628); Golatkar et al.,
  arXiv:1905.13277.

### 8.8 The weight-decay time scale (searched and checked 2026-12-10)

Added after the rest of this section. Each statement below was
checked on 2026-12-10 against text retrieved from the paper's arXiv
page (abstract or HTML, versions in Sec. 8.7); where a passage could
be read only as a summary, that is said.

Known. With decoupled weight decay the weights are a moving average
of past updates: Wang and Aitchison show that "weights learned by
AdamW can be understood as an exponential moving average (EMA) of
recent updates", with a time scale that Bergsma, Dey and Hestness
write as 1/(ηλ). Straight to Zero writes the average out under an lr
schedule: the update of step i enters the weights at step t with
coefficient c_{t,i} = α_i·Π_{j>i}(1 − α_j), where α_t = η_t·λ (its
Eq. 5), and the initial weights with Π(1 − α_j). Bordt et al. write
the same decomposition for AdamW (their Eq. 3 and 4) and call the
product the cumulative weight decay. The identity of Sec. 2.10 is
this one. Straight to Zero adds that the view "may not apply to
approximate second order methods, such as Shampoo". The identity
holds for any update, so what is open for a method of that family is
whether the loss follows it. Li, Lyu and Arora conjecture, from
experiments, that the number of steps a normalized network needs to
reach equilibrium "scales as the inverse of the intrinsic learning
rate", the product of lr and weight decay; Kosson et al. describe the
steady state of weight norm and angular update that weight decay
produces.

Known as a forgetting law, for training data. Bordt et al. continue
training a contaminated 124M model with AdamW at weight decay 0.1, 1,
5 and 50 and find that "empirical forgetting occurs faster than the
cumulative weight decay"; they hypothesize that forgetting is at
least that fast, and note that weight decay is not necessary for it.
Bergsma, Dey and Hestness score each training batch with the final
weights (the training re-evaluation curve) and show that it "can be
predicted in advance from AdamW's implicit EMA coefficients"; when
lr, weight decay or batch size are swept "with matching timescales",
the curves coincide. That is the collapse onto lr·wd that rule R14
looks for, shown for data and not for an optimizer. For the
optimizer's gain here it was not found: the share kept does not rise
as lr·wd falls (Sec. 2.10, runs 147–156).

Not found: the kernel applied to an optimizer's advantage, that is, a
prediction of how much of a gain survives a switch-off, of what a
switch-on earns, or of how the gain changes with lr and weight
decay. The published switches give no time scale: River-Valley and
Ephemeral Cost (Sec. 8.2), and AdEMAMix, which switches from AdamW to
AdEMAMix after 300k iterations (its App. C.1.9) and gives no formula
for how fast the benefit appears. Its Sec. 4.1 and App. C.1.3, with
switches at other steps and in the other direction, were read as a
summary only. Arefin et al. apply weight decay for a window of Muon
pre-training, with zero decay outside the window unless stated, and
report: "Early decay leaves a persistent weight-norm deficit, which
keeps relative steps larger after the intervention ends." For three
schedules matched in total shrinkage D = −Σ log(1 − η_t·λ_t), "the
magnitude of the final improvement more than doubles as the window
lengthens from 700 to 3,564 updates". The cumulative decay alone
does not set the outcome there.

Two cautions for Sec. 2.10 follow. Forgetting can be faster than the
kernel (Bordt et al.), which is what the switches at steps 250 and
500 show. And two schedules with the same cumulative decay need not
end in the same place (Arefin et al.), so equal lr·wd is a prediction
to test and not an identity for the loss. The two cells of rule R14
with equal lr·wd, (0.08, 0.025) and (0.04, 0.05), test it directly.
Their shares came out at 0.43 and 0.41, equal within noise; so did
the shares of cells whose lr·wd differs by a factor of 2.9, so the
agreement says nothing for the clock (Sec. 2.10).

## 9. Claim register

- [measured] Profiler closure: 1.88s predicted vs 1.92s observed;
  SinkSOAP overhead ~97% eigh.
- [measured, low-confidence] SinkSOAP crossed ~100 steps before Muon
  (3100 vs 3200); gap is near the ±70-step noise floor, single
  unseeded draws — suggestive, not conclusive.
- [measured] COSMOS-256 edge over Muon, 3 seeds each: 3150/3150/3175
  vs 3225/3250/3225, no overlap.
- [measured] 1-GPU rank sweep (single runs): r32/r64/r128 cross
  3175/3200/3200 vs r256 3150–3175; r512 3125 (final 3.27021).
  Superseded above rank 128 by the 8-GPU result below.
- [measured] 8-GPU, 3 paired seeds: rank 256, rank 512 and SinkSOAP
  beat the rank-0 control by 0.0021 / 0.0052 / 0.0078 final loss
  (p = 0.003 / 0.002 / 0.005), at +5.5% / +10.9% / +63.8% step time.
  None reaches 3.28 sooner than Muon or the control in wall-clock.
  Against the control without the rescale (runs 105–107, 3 seeds):
  0.0013 / 0.0044 / 0.0070; rank 256 falls below the 0.0015 bar,
  rank 512 and SinkSOAP hold (p = 0.003 / 0.002).
- [measured] NorMuon overlaps with full-rank SinkSOAP: it adds 0.0011
  there against 0.0038 at rank 512 (difference 0.0027, 95% CI +0.0020
  to +0.0034) and 0.0051 at rank 32. Below full rank the overlap is
  not established: the interaction is +0.0025 / +0.0039 / +0.0066 at
  rank 32 / 512 / full against the rank-0 cell (positive at every
  seed), but −0.0020 / +0.0003 / +0.0030 with Muon at the same lr/wd
  in that cell's place (seeds 0/1). With repaired rank-0 cells (Muon
  for NorMuon off, the control without the rescale for NorMuon on;
  seeds 0/1): NorMuon's gain is 0.0050 / 0.0057 / 0.0034 / 0.0008 at
  rank 0 / 32 / 512 / full, an interaction of −0.0008 / +0.0015 /
  +0.0042. One lr for all cells.
- [measured, failed check] Rank 0 with NorMuon off is 0.004 worse than
  Muon at the same lr/wd (seeds 0/1). The only code difference is
  COSMOS's rescale to the nominal Muon norm. The gap opens in the
  first 12 steps (6.496 against 6.33–6.35 for every rank from 32 up)
  and is +0.13 at step 125; at step 2750 the rescale is a no-op.
- [measured, 1 GPU, 1 seed] The rescale is the cause of the slow
  start: with it as the only switch the rank-0 path is 0.14–0.17 worse
  in val loss from step 12 to step 125 (run 114). It multiplies the
  attention updates by 1.6–2.05 on average over steps 3–12, where NS12
  has not lifted the momentum fully, and is within 3% of 1 by step
  150.
- [measured, pre-set rule, 3 seeds] The rescale's early cost does not
  reach the control's final loss: old control − control without the
  rescale = +0.0008 (+0.0016 / +0.0009 / −0.0001), inside the ±0.001
  band set for "no effect". [untested] What it costs the higher-rank
  arms, which share it; rank 32 ends 0.0009 behind the control without
  it (not resolved).
- [measured, descriptive] No arm gains on Muon after about step 1250:
  SinkSOAP's lead over Muon at the same lr/wd is 61 steps at step 500,
  101 at step 1250 and 98 at step 3000 (2 seeds); rank 512 and the
  control have the same shape (Sec. 2.5). Against the control without
  the rescale SinkSOAP's lead is about 50 steps from step 1250 on.
- [measured, pre-set rules, 2 seeds] The SinkSOAP gain is not a head
  start. Switched off at step 250 or 500 the run ends with 0% of the
  gain (−0.04 and 0.00; verdict: lost), switched off at step 1250 with
  36% (partial), switched on at step 1250 with 68% (late gain); the
  last two add to 1.04. One checkpoint of one arm fell outside each of
  the two sanity bands set in advance, within run-to-run noise (Sec.
  2.6).
- [measured, pre-set rule, 2 seeds] The SinkSOAP gain does not scale
  with the length of the run. End lead over the control: 57 steps at
  3250 steps, 75 at 6500; rho = 1.30 (1.304; 1.39 / 1.19 per seed),
  verdict "in between", 0.004 over the bar for "fixed head start".
  The build-up is time-locked: the lead is in place by about step
  1250 under both schedules, which share their first 975 steps.
  [measured, descriptive, 2 seeds] Final loss gap to the control
  0.0070 → 0.0052, lower at both seeds; the control's gain over Muon
  at its own lr/wd 0.0034 → 0.0046; SinkSOAP's over Muon 0.0104 →
  0.0099. [untested] Whether this holds with each arm's lr/wd retuned
  for 6500 steps (Sec. 2.7).
- [measured, pre-set rule, 2 seeds] The SinkSOAP gain survives tuning
  the lr of each arm: control − SinkSOAP = 0.0061 / 0.0070 / 0.0070 /
  0.0065 at lr 0.028 / 0.04 / 0.056 / 0.08, positive at every seed
  (0.0056 to 0.0078). Both arms end lowest at 0.056, 0.0017 below 0.04
  and 0.0025 (control) and 0.0031 (SinkSOAP) below 0.08, so both
  optima are bracketed and the pre-set verdict, "gain survives" with
  a tuned gain of 0.0070 (0.0062 / 0.0078), is final for the lr at
  weight decay 0.025. [untested] The lr at 6500 steps (Sec. 2.8).
- [measured, pre-set rules, 2 seeds] Each arm at its best cell of a
  six-cell lr / weight-decay cross (Sec. 2.11). Muon's own setting,
  lr 0.025 / wd 0.05, is its best: its other five cells end 0.0015 to
  0.0072 higher. The control and SinkSOAP are best at weight decay
  0.025 of 0.0125 / 0.025 / 0.05 (lr 0.04) and at lr 0.056. All six
  brackets are closed. Best cell against best cell: control −
  SinkSOAP = 0.0070 (0.0062 / 0.0078; verdict "gain survives"), Muon
  − control = 0.0051 (0.0045 / 0.0057; "control beats tuned Muon"),
  Muon − SinkSOAP = 0.0121 (0.0107 / 0.0135; no verdict set).
  [measured, descriptive] At the same cell the gain is 0.0061 to
  0.0074 in all six cells and positive at all 12 seed pairs; its
  spread across cells (sd 0.0006) is what two seeds give. [untested]
  The weight decay of the control and SinkSOAP at their best lr (it
  was varied at lr 0.04); 6500 steps.
- [measured, pre-set rule, 2 seeds] Rank 512 at its best cell of the
  same cross (Sec. 2.12). Its own setting, lr 0.04 / wd 0.025, is its
  best; both brackets are closed. Best cell against best cell:
  control − rank 512 = 0.0026 (0.0024 / 0.0029; verdict "reduced",
  from 0.0043 with both at lr 0.04), rank 512 − SinkSOAP = 0.0044
  (0.0039 / 0.0049; "SinkSOAP ahead"), Muon − rank 512 = 0.0078
  (0.0069 / 0.0086; "rank 512 beats tuned Muon"). [measured,
  descriptive] At the same cell rank 512 is below the control by
  0.0023 to 0.0047 and above SinkSOAP by 0.0019 to 0.0047 in all six
  cells, each at all 12 seed pairs; the spread across cells (sd
  0.0009) is within what two seeds give (0.0012). From lr 0.04 to
  0.056 rank 512 ends 0.0003 higher where the control and SinkSOAP
  end 0.0017 lower. Step time +14.1% against the control on the same
  node; no wall-clock gain. [untested] Why rank 512's best lr is
  lower than the control's and SinkSOAP's (both rank 512 and SinkSOAP
  rescale their Sinkhorn outputs to the fixed Muon Frobenius norm
  sqrt(m), whereas the control applies raw NS12 scaling).
- [measured, pre-set rule, 2 seeds] The first 500 steps of SinkSOAP
  are not needed. The control's update to step 500, then SinkSOAP,
  keeps 98% of the gain (0.85 / 1.11; verdict: keeps), as the windows
  of Sec. 2.6 predicted if they add (Sec. 2.9).
- [measured, pre-set rules, 2 seeds] The eigenbasis has to be fresh.
  Refreshed every 10 steps from step 500, SinkSOAP keeps 71% of the
  gain (0.60 / 0.82; partial) at +8.2% step time; every 50 steps, 13%
  (0.11 / 0.15; lost) at +1.3% (node 014-23-0, where rank 256 costs
  +7.4% and rank 512 +14.4%). Time to 3.28 against the control by
  the pre-set estimate: +69% / +5% / +1% for a refresh every step /
  10 / 50 (costs, costs, tie). No arm pays.
  [measured, descriptive, 2 seeds] For 24 ms added per step the
  every-10 arm gains 0.0049 over the control; rank 256 tracked every
  step adds 21–22 ms and gains 0.0010, and rank 512 adds 43 ms and
  gains 0.0043. The two families differ in more than rank and refresh
  (start step, rescale, how the basis is kept; Sec. 2.9). [untested]
  State and communication cost of the lazy full-rank arm; cadences
  between 1 and 10; a slower Gram EMA.
- [measured, descriptive: saved states of run 115 at steps 12–1000
  and of run 13 at step 2750, exact subspaces] The rank-r update covers
  3–4% / 27–29% / 50–53% of the Muon-to-SinkSOAP difference at rank
  32 / 256 / 512 at every state from step 50, against 0% / 27% / 67%
  of the full-rank loss gain. The top eigenvectors are the right
  choice (r random eigenvectors cover 1–2 / 12–13 / 34–35% on attention
  and nothing on MLP proj), but the best 256 of 768 directions cover
  only a quarter to a third of the way.
- [measured, descriptive, same states] The SinkSOAP and Muon updates
  differ most in the first 125 steps (cosine 0.75–0.82 over all
  matrices) and their relation is fixed from step 250 (0.86–0.87),
  while the lead over Muon grows until step 1250.
- [measured, descriptive, same states] On attention half of the
  squared difference is step size along Muon's own directions; on the
  MLP matrices 13–17%, with 43–63% outside the momentum's span on the
  3072-wide side. SinkSOAP's step along the momentum's singular
  directions follows s / sqrt(s² + τ²) (R² 0.91–0.99 from step 125),
  with nearly the same τ on all three matrix families at each state
  and τ rising from 0.01 to 0.37 of the rms singular value over
  training. A per-neuron rescaling of Muon's update covers at most 11%
  of the way. [untested] Which part carries the loss gain.
- [measured, n=2] Rank 512 on the 768-wide side of the MLP matrices
  alone recovers 37% of the uniform-rank-512 gain at +3.6% step time;
  attention 13%, 3072-wide side 21%.
- [measured] Amortized SinkSOAP (freq=10/T=1): 1.95s/step, NO crossing,
  final 3.29182. T exonerated (run12 T=10 also no-cross); warm-start
  recovers (run13 crosses 3125) — the failure is cold-start staleness.
- [measured] SOAP-QR (seed0, lr=0.002, no warmup): no crossing, 3.34559.
- [measured] SOAP reference recipe (lr=0.0018 + warmup): no crossing,
  3.30265 (run11) — closer, but recipe is not the fix.
- [measured] Same-seed SOAP-QR @875 differs by 0.037 (run3 vs run4A).
- [measured] eigh bit-identical 20x + 3x on CUDA (job 13848105).
- [measured] 8-GPU, 5 paired seeds: COSMOS-r32 beats Muon by 0.0026
  final loss (paired t, one-sided p = 0.0006) and 25–50 steps at every
  seed, at +1.4% step time; SinkSOAP 1.6x/step. PCIe-only node.
- [measured] That edge is the NorMuon update, not the subspace: the
  rank-0 control matches COSMOS-r32 (control − r32 = +0.0003, 95% CI
  −0.0006 to +0.0012) and beats Muon by 0.0023 (p = 0.006) at Muon's
  step time. Rank 32 only (higher ranks: next entries).
- [measured] Rank 32 leads the control early (0.10 at step 125), a
  gap that decays to zero by step 2500. At step 125 rank 32 is level
  with Muon at the same lr/wd (+0.004, seeds 0/1) and the control is
  0.10 behind it, so this is the control's slow start, not a lead
  over Muon.
- [measured] The rank-0 control at Muon's lr/wd beats Muon at both
  seeds (0.0035/0.0023, 50 steps each).
- [measured] QR refresh every 2/4/8 steps: 0 to +0.0023 final, not
  ordered in k. Sinkhorn 5/3 iterations within noise; 1 iteration
  +0.0024 at both seeds. Step-time savings under 1%.
- [measured] NorMuon on square matrices (runs 37/38): no detectable
  effect (+0.0001/+0.0008, same crossings).
- [measured] Newton-Muon port (v2): no crossing, 3.31761. Footnote only.
- [measured] 150-step Muon warmup then COSMOS (runs 27/28): no
  detectable effect, no harm — all diffs within Muon seed spread.
- [measured] NS8 ≈ NS12 on final loss (all four within 0.002); Muon
  seed 1 misses the crossing at 3.28071. NS6 splits: COSMOS holds (3225/3200, within +0.002
  of NS12), Muon collapses (no crossing, +0.010–0.013). Interaction,
  not uniform.
- [measured] Hyperparameter swap rules out tuning as the full
  explanation: Muon at COSMOS hypers never matches COSMOS (seed 1 is
  worse than Muon at its own hypers).
- [measured, low-confidence] COSMOS ahead-or-tied in all 4
  matched-hyperparameter comparisons, small margins. Paired stats
  (n=4): sign test on crossings 3/3, one-sided p=0.125; paired t on
  finals t=2.03, one-sided p~0.07 — suggestive, not significant.
  Superseded at default hyperparameters by the 5-seed result above.
- [measured, corrected] Offline NS-residual check: the earlier
  "residual orthogonalizes worse" reading was an artifact of counting
  the 32 deflated (exactly zero) directions as misses. On the nonzero
  support the residual orthogonalizes better than the full momentum at
  6/8/12 iterations, and deflation raises the normalized remaining
  singular values 1.3–1.6x (one late checkpoint, buffer proxy).
- [inconclusive] Spectral-norm start for Muon at NS6 (runs 55/56):
  13–15% of the gap recovered at step 125; the step-500 comparison is
  invalid (500-step schedule). Cause of the NS6 split still open.
- [measured] 8-GPU step time is node-linked (~30% spread across nodes);
  wall-clock compared only within one node. Runs 22–26 share one node.
- [hypothesized] SOAP-QR spread mechanism (low-rank Grams, near-tied
  eigenvalues, argsort/QR divergence). Decisive battery pending.
- [hypothesized] Noise-robustness axis (NS contraction vs eigengap
  amplification); supported by fp64 traces, needs tensor-level proof.
- [literature, checked against the cited texts, 2026-11-29] No
  published counterpart was found for the rank result (rank 32 adds
  nothing to the NorMuon step; gains from rank 256) or for the
  switch-off / switch-on result. The training-length and
  update-geometry results are partly published. The COSMOS paper's
  rank table (rank 32 ahead of Muon, higher rank slightly worse) is
  for an algorithm without the NorMuon step; with NorMuon off, rank 32
  of the track-3 variant is 0.0020 behind Muon (seeds 0/1, one lr).
  [untested] The published algorithm in this harness (Sec. 8).
- [untested] Rank-0 control at NS6; COSMOS lr/wd tuning per cell;
  ranks between 128 and 256; unequal ranks beyond one-group-at-512;
  larger models.
- [analytical] FSDP-vs-TP distributed-cost split; width scaling table.
- [found after the runs, one setting] At lr 0.04 / wd 0.025 the share
  of the SinkSOAP gain kept after a switch-off at step 1250 (0.36)
  and earned by a switch-on at step 1250 (0.68) is close to the
  weight-decay kernel (0.415 and 0.585), and the two windows add up
  at every validation checkpoint from step 1250 (within 0.0018 of a
  gap of 0.0075, seed mean). The switches at steps 250 and 500 forget
  faster than the kernel. The kernel itself is published (Sec. 8.8).
  [measured, pre-set rules, 2 seeds] The match does not carry over to
  five more lr / weight-decay cells (runs 147–156, Sec. 2.10). Share
  kept: 0.22 / 0.41 at wd 0.0125 / 0.05 and 0.42 / 0.47 / 0.43 at lr
  0.028 / 0.056 / 0.08, where the kernel says 0.64 / 0.17 and 0.54 /
  0.29 / 0.17. The pre-set contrasts are d_wd = −0.19 and d_lr = 0.00
  ("weight-decay clock" needed ≥ 0.20 and ≥ 0.15, "phase clock" both
  within ±0.10): verdict unresolved. The gain itself does not grow as
  the weight decay falls: 0.0061 / 0.0070 / 0.0074 at wd 0.0125 /
  0.025 / 0.05, a ratio of 0.82 against 2.65 for a gain forgotten on
  the clock: verdict "gain flat". [descriptive, added after the runs]
  The kernel's contrasts, +0.47 and +0.37, are 3.9 and 2.2 or more of
  the standard deviations stated in advance from the measured ones.
  [untested] A third seed, which the rule allows; whether the lower
  share at wd 0.0125 is real (0.32 / 0.10 at the two seeds).
- [measured, one run] The block weights outlast the weight-decay
  kernel: the cosine between the weights at step K and at step 3000
  is 0.358 / 0.508 / 0.765 for K = 250 / 500 / 1250, against 0.126 /
  0.207 / 0.514 if the later updates were orthogonal to them, and the
  early weights are not overwritten faster than the later ones (run
  134: the control, 1 GPU, seed 0, weights every 250 steps).

- [measured, pre-set rule R17, 5 seeds total (3 fresh unseen seeds 2–4)]
  All five 124M tuned comparisons are CONFIRMED on fresh unseen
  initialization seeds 2–4 (same data order; runs 199–206, Sec. 2.13). Five-seed means at
  chosen cells: Muon 3.27884, control 3.27368, rank 512 3.27090,
  SinkSOAP 3.26655; paired differences D − S = +0.00713 ± 0.00028,
  M − D = +0.00517 ± 0.00037, D − R = +0.00278 ± 0.00033, R − S =
  +0.00435 ± 0.00038, M − R = +0.00795 ± 0.00046.
- [measured, pre-set rule R18, 2 seeds] At 124M and lr 0.056 (runs
  207–208, Sec. 2.13), delayed lazy SinkSOAP (`on500_lazy10`) reaches
  3.26898 (68% share of SinkSOAP's gain, PARTIAL; D* − Z* = +0.00474),
  beating tuned rank 512 by +0.00211 on both seeds (LAZY AHEAD) at
  +7.0% step time on node 020-2-0 (+4.2% wall-clock to 3.28, COSTS).
- [measured, pre-set rule R16, 2 seeds, 8 GPUs on node 020-2-0] At 350M
  (24 × 1024, runs 171–198, Sec. 2.14), all four main lr brackets close
  on the first pass (Muon 0.0175, control 0.056, rank 512 0.04,
  SinkSOAP 0.04). Tuned gains: M* − D* = +0.01123 (CONTROL BEATS TUNED
  MUON, 2.19× GROWS; control PAYS in wall-clock at rho 0.969);
  D* − S* = +0.00718 (GAIN HOLDS, 1.02× ABOUT THE SAME; COSTS at +67.4%
  step, rho 1.622); D* − R* = +0.00367 (GAIN HOLDS, 1.39× GROWS; COSTS
  at +7.7% step, rho 1.056); R* − S* = +0.00351 (SINKSOAP AHEAD).
  Lazy SinkSOAP (`on500_lazy10`) keeps 61% (lr 0.04, 3.10248, rho 1.022
  COSTS) and 71% (lr 0.056, 3.10190, rho 1.030 COSTS) at +5.5% step
  time; descriptively, lr 0.056 ends −0.00102 below tuned rank 512
  (+0.00168 / +0.00038 by seed; no pre-set rule at 350M, unclear under
  R18's 0.0015 threshold) at lower step cost (+5.5% vs +7.7%). Peak memory 68.2–69.2 GB/GPU. [untested] Fresh seeds 2–4
  and weight-decay tuning at 350M; longer horizons at 350M.

- [measured, pre-set rule R19, 3 seeds, 124M constant lr] Switching
  SinkSOAP off at step 1250 at constant lr (`cooldown_frac=0.0`, runs
  209–220, Sec. 2.15) loses 100% of its gain (tail 3000–3250 share −0.09,
  −0.16/−0.12/+0.01, LOST), while switching it on at step 1250 earns 106%
  (+1.11/+1.06/+1.01, LATE GAIN; sum 0.97; single-step 3250 agrees at
  −0.25 / +1.22). Joint verdict: RENTED AT CONSTANT LR. Proves non-
  persistence is not a cooldown artifact; linear cooldown in Sec. 2.6
  merely freezes relaxation mid-way at ~36%.
- [measured, pre-set rule R20, 2 seeds, 124M and 350M] Replacing Track-3's
  12-step `(2, −1.5, 0.5)` baseline with canonical stock 5-step Muon
  `(3.4445, −4.7750, 2.0315)` (runs 221–240, Sec. 2.16) leaves all
  headline verdicts intact. 124M (both brackets CLOSED): M5* 3.27897 and
  D5* 3.27419 are LEVEL with NS12 (−0.00013 / −0.00047), G_M5 = +0.00479
  (CONTROL BEATS STOCK MUON), G_S5 = +0.00747 (GAIN SURVIVES). 350M: M5*
  3.11707 LEVEL (+0.00074), D5* 3.10553 UNCLEAR (+0.00107), G_M5 =
  +0.01155 (CONTROL BEATS STOCK MUON, 2.41×), G_S5 = +0.00611 (GAIN
  SURVIVES). NS5 saves ~0.5% (within-batch 124M) to 1.0–1.2% (350M) per
  step; pooling Nov 15 vs Dec 22 on node 020-2-0 reveals ~5% node drift
  over five weeks.

## 10. Open questions

- The fixed-norm rescale: forcing the raw NS12 output to sqrt(m)
  slows the start of the rank-0 path (run 114) and does not reach the
  control's final loss (runs 105–107). Both SinkSOAP (via
  `scale_update_like_muon`) and the track-3 COSMOS rank arms rescale
  their Sinkhorn outputs to the exact same fixed norm sqrt(m), which
  is mandatory because Sinkhorn outputs unit-norm matrices — so the
  final norm rescale does not distinguish rank 512 from SinkSOAP.
  Why rank 512 peaks at lr 0.04 while SinkSOAP and the control peak
  at 0.056 (Sec. 2.12) remains open.
- Per-cell lr: the NorMuon-off cells run at an lr chosen for the
  NorMuon-on version. Does the full-rank overlap survive tuning, and
  does one appear at rank 512? Not planned for the next round: the
  NorMuon step stays on in every arm.
- Step sizes or directions: SinkSOAP differs from Muon by damping the
  small singular directions (half of the difference on attention) and
  by changing directions (most of it on the MLP matrices, Sec. 2.5).
  Which carries the loss gain? Two arms would separate them: Muon with
  SinkSOAP's damping and no curvature memory, and SinkSOAP's
  directions with flat singular values. Two published results on
  other models suggest the damping arm will not show the gain (Sec.
  8.4).
- Training length: at 6500 steps the full-rank gain is smaller in
  loss (0.0052 against 0.0070, 2 seeds) and the control's gain over
  Muon larger (Sec. 2.7). Is that the optimizers or the lr/wd, which
  no arm had retuned for the longer schedule? What sets the size of
  the gap, given that the current lr alone does not? More seeds at
  6500 steps, an lr check at 6500 steps (the one at 3250 steps is Sec.
  2.8) and a second doubling would say. The published comparisons
  across lengths tune at each length,
  and one of them has SOAP overtaking Muon only from 8 times the base
  budget (Sec. 8.3).
- The tuning brackets: closed for Muon, the control, SinkSOAP and
  rank 512, each on a cross of six lr / weight-decay cells
  (2026-12-13, Sec. 2.8, 2.11 and 2.12). Muon's own setting is its best cell; the control and
  SinkSOAP are best at lr 0.056 / wd 0.025. Still open there: the
  weight decay of the control and SinkSOAP was varied at lr 0.04, so
  the cells next to their best one in weight decay have not been run.
  An extrapolation puts what they could gain at about 0.0005 and
  0.0003 (Sec. 2.11, Limits); two cells per arm would measure it.
  Rank 512's own setting, lr 0.04 / wd 0.025, is its best cell, with
  lr 0.056 0.0003 behind, which two seeds do not separate. Rank 512
  carries the fixed-norm rescale and the control in that cross does
  not, which limits the rank-512-against-control reading (first
  bullet).
- Refresh against rank: a full-rank basis refreshed every 10 steps
  gains more per added millisecond than a low-rank subspace tracked
  every step (Sec. 2.9, descriptive). Where between a refresh every
  step and every 10 does the gain start to go? Does a slower Gram EMA
  make a staler basis usable? Does a low-rank arm with exact top
  eigenvectors, refreshed lazily, do as well as its tracked version?
  What does the lazy full-rank arm cost in state and communication?
- Which steps pay: SinkSOAP's first 500 steps leave nothing at the
  end, its last 2000 steps earn 68% of the gain, and from step 500 it
  keeps all of it (Sec. 2.9). The constant-lr switch test (Sec. 2.15,
  runs 209–220, 3 seeds) now separates schedule from non-persistence:
  at constant lr, off@1250 keeps 0% (−0.09, LOST) and on@1250 earns
  106% (LATE GAIN), proving non-persistence holds without cooldown. A control for
  the transient a switch causes by itself is also missing (Sec. 8.2).
  A candidate answer, found after the fact, was that the gain is
  forgotten on the weight-decay clock, 1/(lr·wd) steps. It fits the
  switches at step 1250 at the base setting and not the earlier
  ones, which forget faster. Runs 147–156 tested it at five more lr
  / weight-decay settings and do not support it: the share kept
  after the step-1250 switch-off is 0.36 to 0.47 in five cells and
  0.22 at the lowest weight decay, where the clock says the most
  should be kept (rule R14, verdict unresolved, Sec. 2.10). So what
  sets how much of an early gain is kept is open, and so is whether
  the lower share at wd 0.0125 is real (0.32 / 0.10 at the two
  seeds; a third seed is allowed by the rule and has not been run).
  Run 134 shows that the weights themselves do not turn over faster
  early on, so the early loss of the gain is the control catching up
  by learning (Sec. 2.10).
- The published COSMOS: its rank table has rank 32 ahead of Muon with
  no NorMuon step, where the track-3 variant with NorMuon off is
  0.0020 behind (Sec. 8.1). Does the published one-sided algorithm
  beat Muon, and the control, in this harness? Does the control match
  it in the paper's LLaMA-130M setting? Not planned for the next
  round.
- Unequal ranks: the 768-wide side of the MLP matrices gives the most
  gain per unit of cost. How far does a high short-side rank with a low
  long-side rank get towards uniform rank 512?
- Larger scale (measured at 350M in Sec. 2.14, runs 171–198): the
  control's free gain over Muon more than doubles (+0.0112, 2.19×) and
  PAYS in wall-clock (rho 0.969); SinkSOAP's gain holds (+0.0072,
  1.02×) and still COSTS (+67.4% step, rho 1.622); rank 512 grows
  (+0.0037, 1.39×, +7.7% step, rho 1.056 COSTS); delayed lazy SinkSOAP
  ends numerically below rank 512 (−0.00102, not pre-set / unclear at
  0.0015 bar) at lower step cost (+5.5% vs +7.7%, rho 1.022–1.030
  COSTS). Still open at 350M+: fresh confirmation seeds (2–4), longer
  token budgets (3250 steps is ~0.28× Chinchilla at 350M), and whether
  lazy full-rank refresh crosses wall-clock break-even at ≥700M or
  under communication-heavy multi-node/FSDP setups.
- NS6 tolerance: the rank-0 control at 6 iterations, and
  spectral-norm Muon at full length (Sec. 2.3).
- COSMOS hyperparameters (lr=0.04/wd=0.025): tuned over the cross
  for the control and SinkSOAP, which are best at lr 0.056 / wd 0.025
  (Sec. 2.11), and for rank 512, which is best at lr 0.04 / wd 0.025
  (Sec. 2.12). Ranks 32 and 256 have been run at lr 0.04 / wd 0.025
  only.
- SOAP-QR spread mechanism: the low-rank-Gram hypothesis needs the
  decisive battery (tolerance-quantized sort, deterministic rerun,
  autotune check).

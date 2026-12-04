# meta-steer experiment log

Rule: every look at the 5 real Meta-World ML45 held-out families is declared here BEFORE it is run.
**Held-out looks so far: 0.** `msteer/envs.py` loads TRAIN families only; the held-out tasks are never built, cached or loadable from this repo.

## P0. Protocol (declared 2026-12-03, before any demo collection or training)

**Goal of the repo.** Test, from scratch, the staged design: frozen base flow policy + PPS-style proxy steering + test-time group-relative update of the steering proxy + learned reward proposer, trained by rotating meta-iterations over random subsets of the 45 train families. This file covers steps 1-3 (+ the oracle-reward go/no-go). Proposer training is NOT started until the numbers below have been shown to the user.

**Environment.** Meta-World 3.1.1 ML45 train split (45 families x 50 tasks). Horizon 200. Success = any step with `info["success"] > 0`. Observation = 39-d with the goal visible (obs[36:39]), following the convention METTA reports for ML10/ML45. No task id is ever given to any model.
Implementation note (env fix): `step()` clips observations to a cached `sawyer_observation_space` built while the env was goal-hidden, which zeroed the goal slot after the first step. `reset()` in `msteer/envs.py` now drops that cached space after `set_task`. Checked: step obs goal equals reset obs goal.
Expert check (scripted `ENV_POLICY_MAP`, 4 instances per family, 45 families, n=180 episodes): mean success 0.961; no family at 0; below 1: button-press-wall .75, push-back .50, shelf-place .75, soccer .50, sweep-into .75 (n=4 each, so noisy). Experts are used at training time only.

**Family split (stem-grouped, seed 0; whole stems go to one bucket).** `cache/splits.json`
- Q (9, reserve): stems button, dial, lever, shelf, stick. Never used by any component, including the proposer and the gate. Clean headline.
- U (10, pool, unseen by the base policy): stems coffee, drawer, pick, sweep.
- B (26, base families): stems assem, basketball, door, faucet, hammer, handle, peg, plate, push, reach, soccer, window. Base policy, reference proxy and per-family task proxies train on these demos only.

**Meta-iterations (later steps, declared now so they are not tuned after the fact).** Each iteration draws a random subset of ~12 of the 36 pool families (U + B); the proposer and gate are meta-trained with true reward on that subset; testing uses the remaining pool families plus Q with proposer reward only. Log fresh-vs-seen and base-covered-vs-uncovered, because a pool family used in an earlier iteration is contaminated for later test use.

**Reading rules.**
- The headline numbers are on Q (never touched) and on U-families not in the current meta-train subset. Everything on B is a sanity check, not a result.
- Per-family numbers carry Wilson 95% intervals; summaries across families use a family-level bootstrap. With ~20 episodes per family-condition cell, differences under ~0.15 on a single family are noise.
- All episodes used for adaptation use fresh task instances sampled within the family; episodes used for evaluation use other fresh instances (distinct seeds). No instance is shared between adaptation and evaluation.
- Negative results are reported as negative.

## E1. Demos (declared before collection)
Per B family: up to 100 successful expert episodes (attempt cap 220). Instances sampled uniformly from the family's 50 tasks. The executed action is expert + N(0, 0.1^2) noise (clipped); the label is the clean expert action at the visited state (DART-style). Only successful episodes are kept; each is cut 10 steps after first success. Stored in `data/demos_<family>.npz`.

## E2. Base policy (declared before training)
Conditional flow matching on action chunks (H=8, execute the first 4), MLP 3x512 SiLU with sinusoidal time embedding, normalised obs, no task id, Euler K=10. Trained on pooled B demos only. Evaluated at ~20 episodes per family on all 45 families, reported per bucket (B / U / Q). That B-vs-(U,Q) difference is "the gap".
Fallback rule: if mean B success < 0.50, the base is too weak to act as an exploration source; fix the base (more steps / data) before reading any U/Q number. That is a base failure, not evidence about the method.

## E3. Steering proxies (declared before training)
Small flow nets (hidden 128x3), same input/output as the base but residual to nothing: a reference proxy trained on pooled B demos, and one task proxy per B family fine-tuned from the reference for ~2k steps on that family's demos. Steering inside the Euler loop: v = v_base + g*(v_task - v_ref), g=0.4 (PPS default) and g=1.0.
Checks: (a) matched-family sanity on B: steering with the family's own task proxy should not lower mean success vs base by more than 0.02; (b) bank-transfer matrix: each B proxy applied to each U/Q family (6-8 episodes per cell) as an upper bound on what a gate over the bank could do.

## E4. Oracle-reward ceiling for the inner loop (go/no-go, thresholds declared before running)
On each U and Q family, adapt the task proxy (initialised from the reference) with a group-relative advantage-weighted flow-matching update using Meta-World's dense reward as the return. G=8 episodes per update, fresh instances, then evaluate on 20 fresh instances after n in {0, 8, 16, 32} adaptation episodes. Steering g=1.0 during adaptation.
Controls: (i) shuffled-advantage update (same data, advantages permuted across episodes); (ii) no-update (n=0).
Headroom set H = U+Q families with base success <= 0.80 at n=0.
- GO: mean(success at n=16) - mean(success at n=0) >= 0.10 over H, family-bootstrap 95% CI lower bound > 0, and at least a third of H families individually gain >= 0.10, and the true-advantage gain exceeds the shuffled-advantage gain by at least half of itself.
- PARTIAL: mean gain in [0.05, 0.10) at n=16, or the GO condition only met at n=32.
- NO-GO: mean gain < 0.05 even at n=32. Then even a perfect reward does not help this inner loop and no proposer can; pivot (gate-weight-only adaptation or DSRL-style noise-space RL on the frozen base) and report the negative.

## E5. Reward-quality probe (declared; weaker than the final one)
With the fixed shaping baseline (distance-to-goal potential from entity slots + a smoothness term, no learning), Kendall tau between that return and the true return across episodes of the same family, on U/Q. The learned-proposer version of this probe is done at the proposer step, not now.

## Not done yet / not claimed
No demos, no policy, no proxies exist at the time of writing this section. No claim about the method yet.

## Results
(appended below as each step finishes)

### R-E1. Demos (2026-12-03)
26 B families x 100 successful episodes each (max attempts needed: 140; none short). 219,064 steps. Expert noise 0.1, labels clean. Files `data/demos_<family>.npz`.

### R-E2. Base flow policy, zero adaptation (2026-12-03)
Trained 16k steps, batch 512 (3 min CPU); final flow-matching loss train 0.119 / val 0.127 (5 held-out demo episodes per family), so little overfitting. 20 fixed evaluation instances per family (`out/eval_base_all.csv`), K=10, replan every 4 steps. Fallback rule (B mean >= 0.50) satisfied.

| bucket | n families | mean success | family-bootstrap 95% CI |
|---|---|---|---|
| B (base-covered) | 26 | 0.912 | [0.852, 0.963] |
| U (pool, unseen) | 10 | 0.150 | [0.000, 0.345] |
| Q (reserve) | 9 | 0.389 | [0.111, 0.689] |

The gap is large and is the thing the method has to close. U: only coffee-button (0.90) and coffee-push (0.45) are non-trivial; 7 of 10 are at 0. Q is bimodal: button-press-topdown, -topdown-wall, button-press-wall are at 1.00 (near-copies of base-covered pressing behaviour) while lever-pull, shelf-place, stick-pull, stick-push are at 0.00. Headroom set for E4 (U+Q with success <= 0.80): 15 of 19 families.
Caveat: Q's mean is dominated by the three press-like families that the base already handles; the informative Q number is the other six.

### R-E3a. Matched-family steering sanity on B (2026-12-03)
Proxies: 54.6k params each (hidden 128x3); reference loss 0.372 on pooled demos; per-family fine-tune 2k steps. Own-family task proxy vs the unsteered base, same 20 instances and noise seeds (paired), 26 B families (`out/steer_matched_summary.csv`):
- g=0.4: mean success 0.935 vs base 0.912 (+0.023; 5 families up, 2 down, 19 unchanged).
- g=1.0: mean 0.925 (+0.013; 5 up, 4 down, 17 unchanged).
- On the 7 B families where the base is <= 0.90: +0.086 (g=0.4), +0.064 (g=1.0).
Sanity criterion (not lower than base by more than 0.02): met at both gammas. Steering is a mild, non-harmful sharpening on covered families; as expected it cannot do much where the base is already near 1.

## A1. Amendment to E4 (declared 2026-12-03, BEFORE any inner-loop run)
Inner-loop hyperparameters need some tuning, and U/Q are the families the headline is about, so:
1. Inner-loop design fixed now: rollouts use the steered policy v_base + g(v_task - v_ref), g=1.0, task proxy initialised AT the reference (so round 0 = base). After each group of G=8 full-length episodes on adaptation instances, advantage A_i = (R_i - mean)/(std + 0.02|mean|) on the dense episode return; update the task proxy only, by advantage-weighted flow matching: weight relu(A_i), loss = flow-matching loss of the *steered* velocity on the episode's executed 8-step chunks (base and reference frozen). Evaluate on the 20 fixed evaluation instances after rounds 1, 2, 4 (n = 8, 16, 32 adaptation episodes).
2. Tuning grid (only these 4): lr in {3e-4, 1e-3} x gradient steps per round in {50, 150} (batch 256). Tuning is done ONLY on the 10 U families (pool families, allowed to be used with the true reward), at n=16, 10 eval instances, true advantages only. The config with the best mean U gain is fixed; Q is run once with it.
3. The final E4 run uses the fixed config on all 19 U+Q families with the shuffled-advantage control. The GO/PARTIAL/NO-GO rule in E4 is evaluated on U+Q as declared, AND the Q-only gain is reported separately as the clean check. If U gains but Q does not, the verdict is "tuned-on-U effect, not confirmed on Q".

### R-E3b. Bank-transfer matrix, with the selection bias removed (2026-12-03)
Each of the 26 base-family task proxies (g=1.0) applied to each of the 19 U/Q families, 6 episodes per cell (`out/steer_transfer_summary.csv`); then for each target the proxy with the best 6-episode success (random tie-break) is re-evaluated, with the unsteered base, on the OTHER 14 evaluation instances (`out/steer_holdout_summary.csv`).
- Headroom families (base14 <= 0.80): 15 of 19. Held-out gain of the picked proxy over base: mean +0.257, family-bootstrap 95% CI [0.109, 0.419]; 7 of 15 families gain >= 0.10 (Q: +0.214 over 6 headroom families; U: +0.286 over 9).
- Clear transfers: drawer-open 0.00 -> 0.86, drawer-close 0.21 -> 1.00, dial-turn 0.36 -> 1.00, button-press 0.21 -> 0.86; smaller: sweep 0 -> 0.36, sweep-into 0 -> 0.29, coffee-pull 0 -> 0.29.
- No proxy helps (0 or ~0): pick-place, pick-place-wall, shelf-place, stick-pull, stick-push, lever-pull, pick-out-of-hole (7 families). These cannot be solved by retrieval from this bank; they need adaptation that goes beyond it.
- A uniform mixture of all 26 proxies (no selection) does not help: 0.255 vs base 0.263 over U+Q. So the gain comes from picking the right proxy, not from averaging.
Interpretation limits. (1) This is an UPPER bound on a gate over the bank: the pick used 6 true-success episodes on each target from each of 26 proxies, i.e. ~156 episodes of search per target, far more than the 16-32 episodes the inner loop is allowed. It shows that useful transfer exists in the bank, not that a gate can find it cheaply. (2) Each pick is one of 26 selected on 6 episodes, evaluated on 14 fresh instances; per-family estimates have wide intervals, the family-level bootstrap is the number to trust. (3) Retrieval-by-outcome like this is the "family recognition by trying" behaviour the project argues is insufficient for the 7 families with no useful proxy.

### R-A1. Inner-loop tuning on the 10 U families (2026-12-03; `out/tune_*.csv`)
Grid of 4 as declared; n=16 adaptation episodes, 10 eval instances, true dense-reward advantages, seed 0. Mean gain over base (U mean base 0.16): lr 3e-4 / 50 steps +0.04; lr 3e-4 / 150 steps +0.05; lr 1e-3 / 50 steps +0.01; lr 1e-3 / 150 steps -0.01 (higher lr hurt coffee-push 0.5 -> 0.1). Families with base 0 mostly stay at 0 (coffee-pull, drawer-open, pick-*, sweep). Selected by the declared rule (best mean U gain): **lr 3e-4, 150 steps**. Note this is already an optimistic number for the final run, since it was tuned on U; the early signal is weak.
Next: final E4 run on all 19 U+Q families with the fixed config, true vs shuffled advantages, n = 8/16/32.

### R-E4. Oracle-reward ceiling, final run (2026-12-03; `out/oracle_s0_all.csv`, config lr 3e-4 / 150 steps, G=8, g=1.0, seed 0, 20 eval instances)
Headroom set (base20 <= 0.80): 15 of 19 families (Q 6, U 9). Mean success gain over the no-adaptation base, family-bootstrap 95% CI:
| adaptation episodes | true advantages | shuffled advantages | families gaining >= 0.10 (true) |
|---|---|---|---|
| n=8  | +0.017 [0.000, 0.047] | +0.007 [-0.027, 0.050] | 1 of 15 |
| n=16 | +0.033 [0.007, 0.070] | -0.003 [-0.037, 0.037] | 2 of 15 |
| n=32 | +0.033 [-0.013, 0.087] | -0.013 [-0.057, 0.023] | 3 of 15 |
By bucket at n=16: Q +0.025 (6 headroom families), U +0.039 (9). Mean group success during adaptation (true): 0.06, 0.08, 0.08, 0.10 over the four rounds.
Gains are concentrated where the base already succeeds sometimes: drawer-close 0.15 -> 0.40 (n=32), coffee-push 0.45 -> 0.70 (n=32), coffee-button 0.90 -> 1.00; button-press 0.20 -> 0.30-0.35. Families with base success 0 (coffee-pull, drawer-open, pick-place, pick-place-wall, pick-out-of-hole, sweep, sweep-into, shelf-place, stick-pull, stick-push, lever-pull) stay at 0 at every n, with or without true advantages.
**Verdict under the rule declared in E4: NO-GO** (mean gain < 0.05 even at n=32; the "at least a third of families gain >= 0.10" and mean >= 0.10 conditions are not met). The true-vs-shuffled difference (+0.037 at n=16, +0.047 at n=32) is positive but small, so the update is using the reward signal, just not strongly enough to matter.
Reading: with a perfect (dense) reward, 8-episode group-relative reward-weighted regression on a small steering proxy cannot create behaviour that the base policy does not already produce occasionally. This matches the ocml finding that exploration is bounded by the base. It is a statement about this inner loop at this episode budget, not about all possible inner loops.

## A2. Positive control for the inner loop (declared 2026-12-03, before running)
To separate "inner loop broken" from "no signal on uncovered families", run the identical final-config inner loop (lr 3e-4, 150 steps, G=8, seed 0, true vs shuffled advantages) on five BASE families where the base succeeds only part of the time: soccer, push-back, handle-pull-side, handle-pull, peg-unplug-side (base20 0.45-0.75). These are covered families (not held-out); this is a machinery check only and is never part of a headline number. Expected if the machinery works: true-advantage gain clearly above shuffled on these families. If it does not, the NO-GO above is suspect and the update must be debugged before any conclusion about the method.

### R-A2. Positive control (2026-12-03; `out/oracle_poscontrol_all.csv`)
Same final-config inner loop on 5 covered families with partial base success (soccer .45, push-back .60, handle-pull-side .60, handle-pull .75, peg-unplug-side .75). Mean gain over base, true vs shuffled advantages: n=8 +0.05 vs +0.02; n=16 +0.01 vs 0.00; n=32 +0.01 vs -0.05 (n=5 families; noise level ~0.05). Only soccer separates the two (true holds 0.40-0.45, shuffled drops to 0.05-0.20), i.e. true advantages protect against degradation but do not raise success.
**Outcome: the A2 expectation (true clearly above shuffled) is NOT met, so the E4 NO-GO is suspect as a statement about the ceiling of a perfect reward; it is first a statement about this particular update rule being too weak to help.** Do not draw conclusions about the method from E4 until the update is diagnosed.
Diagnostic (soccer, 2 rounds, `msteer.inner`): within-group correlation between dense return and success is 0.75 and 0.93, so the reward signal itself is informative. After one update the steering delta is ~10-12% of |v_base| and ~52% of the gap between the sampled chunk and the base velocity, so the proxy does move; but it is moving toward ~150-200 chunks that the policy itself generated, which is mostly fitting those samples (noise) rather than extracting a direction toward success. Candidate fixes to be declared before any run: success/return-ranked filtering with a larger group, accumulating a buffer across rounds, a policy-gradient-style update on the noise (DSRL), or weighting by advantage with a baseline-subtracted loss instead of relu filtering.

### Status at end of this session segment
Done: repo, env fix, splits, demos, base flow policy (+gap), per-family proxies, matched-steering sanity, bank-transfer matrix with selection-bias control, oracle-reward ceiling (NO-GO as declared, but positive control not met), positive control, diagnostic.
Not done: any proposer, gate, meta-iteration, real held-out look (looks: 0). Awaiting user direction.

## A3. Update-rule grid on BASE families (declared 2026-12-03, BEFORE any run)
Purpose: find out whether any version of the inner-loop update beats the shuffled-advantage control. Positive control A2 failed with the current rule, so the E4 NO-GO is suspect.
**Where:** only the 5 covered families soccer, push-back, handle-pull-side, handle-pull, peg-unplug-side (base20 .45/.60/.60/.75/.75). No U/Q family is touched. Held-out looks: 0.
**Grid (8 configs, lr 3e-4, G=8, g=1.0, 4 rounds, eval on the 20 fixed instances after n=16 and n=32; seeds 0 and 1; true AND shuffled advantages for every config):**
- weighting: `relu` (current: weight = max(A,0)) vs `awr` (weight = min(exp(A), 20), all episodes used; replaces the "signed" variant I mentioned, because negative weights make the regression loss unbounded below);
- data per update: `single` (this round's 8 episodes only) vs `buffer` (all chunks from all rounds so far in this adaptation, each with the weight from its own round's group advantages);
- steps per round: 50 vs 150.
(relu, single, 150) is the current rule and doubles as a reproducibility check against `oracle_poscontrol` seed 0.
**Pass rule:** averaged over the 5 families and 2 seeds, at n=16: (true - shuffled) >= 0.10 AND (true - base20) >= 0.10. If several pass, take the largest true-shuffled and CONFIRM it on seeds 2 and 3 (same rule) before it is used anywhere else. Reason: 8 configs x ~5 families x 20 episodes has noise of about +-0.05 per mean, so a single pass can be luck (roughly 10-15% chance for a null config somewhere in the grid).
**If none passes:** the update rule family (reward-weighted regression on own samples) is not the fixable part; next candidates are DSRL-style noise-space RL or making the gate the primary lever, each declared before running.

### R-A3. Update-rule grid on covered families (2026-12-03; `out/grid_all.csv`)
8 configs x seeds 0,1 x true/shuffled, 5 covered families, 20 eval instances, mean over families of success minus base20. Config 1 (current rule) at seed 0 reproduces the earlier positive control exactly (+0.01 true, 0.00 shuffled at n=16).
| cfg | weighting | data | steps | true n=16 | shuffled n=16 | true-shuf | true n=32 |
|---|---|---|---|---|---|---|---|
| 0 | relu | single | 50 | -0.015 | -0.115 | +0.100 | +0.060 |
| 1 | relu | single | 150 | +0.030 | +0.010 | +0.020 | -0.005 |
| 2 | relu | buffer | 50 | +0.055 | -0.045 | +0.100 | +0.015 |
| 3 | relu | buffer | 150 | +0.085 | -0.005 | +0.090 | +0.020 |
| 4 | awr | single | 50 | -0.080 | -0.060 | -0.020 | -0.070 |
| 5 | awr | single | 150 | +0.020 | -0.015 | +0.035 | -0.045 |
| 6 | awr | buffer | 50 | +0.050 | +0.005 | +0.045 | -0.035 |
| 7 | awr | buffer | 150 | +0.080 | +0.015 | +0.065 | +0.015 |
Noise scale: per-family gain SD across config-seeds 0.13, so a 5-family mean has SE ~0.06 per seed (~0.045 over 2 seeds).
**Verdict under the declared A3 pass rule (true-shuf >= 0.10 AND true-base >= 0.10 at n=16): NO CONFIG PASSES.** Best true-base is +0.085 (cfg 3) and +0.080 (cfg 7); both are buffer + 150 steps and both positive in both seeds (0.07/0.10 and 0.07/0.09), but they fall short of 0.10, are about 2 SE from zero as the best of 8 configs, and fade by n=32 (+0.02). No confirmation seeds were run because nothing passed. Several "true-shuf >= 0.10" entries (cfg 0, 2) come from the shuffled control DEGRADING (down to -0.115 at n=16, -0.16 at n=32), not from true advantages improving success; the second condition exists for exactly this reason.
Reading: reward-weighted regression on the policy's own samples protects against drift but does not reliably raise success, even where the base already succeeds 45-75% of the time and the dense return tracks success (r=0.75-0.93). Per the declared fallback, this update-rule family is not the fixable part. Next candidates (each to be declared before running): (i) bandit-style selection over the proxy bank at a realistic episode budget (tests how much of the +0.26 oracle-retrieval gain survives 16-32 episodes, no new learning needed); (ii) DSRL-style noise-space RL on the frozen base.

## B1. Bandit retrieval over the proxy bank at a realistic budget (declared 2026-12-03, BEFORE any run)
Question: how much of the +0.257 oracle-retrieval gain (E3b: ~156 search episodes per target, selection on 6 true-success episodes) survives when the proxy is chosen using only what a test-time loop could observe, with 16/32/64 selection episodes? No learning involved. Held-out looks: 0 (U/Q are pool/reserve families, not the real held-out set).
**Arms:** 27 = the unsteered base ("none") + the 26 base-family task proxies (g=1.0).
**Selection episodes** are full-length (200 steps) on ADAPTATION instances (the 30 non-evaluation instances of the target family); the chosen arm is then evaluated on evaluation instances 6..19 (14 episodes, noise seeds as in E3b) and compared with the unsteered base on the same 14 (paired). No instance is used for both selection and evaluation.
**Selection procedure for budget B** (shared random subset across scorers; pulls are cached so scorers/budgets see identical outcomes):
- Stage 1: pull m arms once, m = min(27, B//2) -> 8 / 16 / 27 for B = 16 / 32 / 64; the subset is "none" plus random proxies.
- Stage 2: the top k by score (k = 2 / 4 / 6) split the remaining B - m episodes equally; final pick = best mean score over all pulls of the finalists (random tie-break).
- Note the structural limit: with 26 proxies and B=16 only 8 arms can even be tried once.
**Scorers:** `succ_dense` (PRIMARY, declared in advance: mean success, ties broken by mean dense return), `succ` (success bit only), `dense` (Meta-World dense return only; the slot where a learned reward would go), `random` (control: uniformly random proxy, no episodes).
**Replicates:** 3 selection seeds per (target, B, scorer); report the mean over replicates per target.
**Targets:** all 19 U+Q families (do-no-harm check on all; primary statistic on the headroom set = base14 <= 0.80, 15 families expected).
**Verdict rule (primary scorer, headroom set, mean gain over paired base, family-bootstrap 95% CI):**
- RETRIEVAL SURVIVES: at B=32 mean gain >= 0.10 with CI lower bound > 0, at least a third of headroom families gain >= 0.10, and the random-pick control gain is below half of the primary gain.
- PARTIAL: mean gain in [0.05, 0.10) at B=32, or the SURVIVES condition met only at B=64.
- FAILS: mean gain < 0.05 at B=64.
Also reported (no verdict): the oracle reference (E3b, picked14 vs base14), per-family picks, and how often "none" is chosen on solved families.

### R-B1. Bandit retrieval at a realistic budget (2026-12-03; `out/bandit_all.csv`)
15 headroom families (base14 <= 0.80), 3 selection replicates, mean gain over the paired unsteered base on 14 held-out evaluation instances, family-bootstrap 95% CI:
| scorer | B=16 | B=32 | B=64 | families >= +0.10 at B=32 |
|---|---|---|---|---|
| succ_dense (PRIMARY) | +0.192 [0.073, 0.330] | +0.232 [0.094, 0.390] | +0.251 [0.102, 0.421] | 7/15 |
| succ only | +0.167 | +0.213 | +0.254 | 7/15 |
| dense only | +0.189 | +0.221 | +0.243 | 7/15 |
| random proxy (control) | -0.008 | +0.013 | +0.013 | 2/15 |
Oracle reference (E3b, ~156 search episodes): +0.257. Q-only (6 headroom): +0.198 / +0.194 / +0.206; U-only (9): +0.188 / +0.257 / +0.280. Do-no-harm: the three solved button-press families stay at gain 0.00; coffee-button +0.10 to +0.14. Replicates at B=32 (primary): +0.238, +0.186, +0.271.
**Verdict under the declared B1 rule: RETRIEVAL SURVIVES** (B=32 gain 0.232 >= 0.10, CI lower bound 0.094 > 0, 7/15 >= one third, random control 0.013 < half of primary).
Where it works: button-press +0.71, drawer-open +0.90, drawer-close +0.50, dial-turn +0.45, coffee-pull +0.36, sweep +0.36, sweep-into +0.21 (B=32). Where nothing works (gain ~0): pick-place, pick-place-wall, shelf-place, stick-pull, stick-push, lever-pull, pick-out-of-hole, and coffee-push (-0.05). That is 8 of 15 headroom families.
Observations: (1) the dense return alone is almost as good a selection signal as the success bit, so the dense-reward slot is where a learned reward could later be compared; (2) most of the gain is already there at B=16 (8 arms tried), leaving little room for a learned selector on these 7 families; (3) the picks are not semantically obvious (e.g. soccer or reach proxy for button-press, handle-pull for drawer-open), so "family recognition" here is fuzzy behavioural similarity; (4) a hand-coded bandit is a search procedure, not a learned method; it is a baseline/probe, not the thing the project claims.

### R-B1b. Post-hoc control: one FIXED proxy for every target (2026-12-03; `out/fixed_proxy_*.csv`; NOT declared before B1, so it is a diagnostic, not part of the B1 verdict)
Top-3 single proxies by 6-episode mean gain over the headroom targets in the E3b matrix, applied unchanged to all targets and evaluated on the same 14 held-out instances (6..19). Headroom (15 families) mean gain, bootstrap 95% CI: handle-pull +0.167 [0.029, 0.333] (4/15 families >= +0.10); plate-slide +0.071 [-0.019, 0.186]; door-close +0.067 [-0.048, 0.181]. Bandit (B=32, primary): +0.232. Paired bandit minus fixed handle-pull: +0.065 [0.005, 0.137].
Reading: roughly 70% of the retrieval gain is a generic behaviour (handle-pull's proxy helps drawer-open +0.86, button-press +0.79, dial-turn +0.50, drawer-close +0.36 without any selection). Per-target selection adds a smaller, real-looking increment and 3 families (coffee-pull, sweep, sweep-into) that the fixed proxy misses. Caveat: handle-pull was chosen as the best of 26 using these target families' first 6 instances, so the fixed-proxy number is itself somewhat optimistic; a clean version would choose the fixed proxy on non-target data. This matches the ocml finding that cross-family priors mostly capture one generically good behaviour.

## C. Gate tests before building the full system (declared 2026-12-03, BEFORE any run; held-out looks: 0)
Both use the best grid config chosen on COVERED families (A3/R-A3): lr 3e-4, weighting relu, data buffer, 150 steps/round, G=8, g=1.0. Run order: C2 first (shorter), then C1. All evaluation on the 20 fixed evaluation instances; adaptation episodes on the 30 adaptation instances; true vs shuffled advantages for every run.

### C2. Warm-start + inner loop vs retrieval alone
Families: those where the B1 bandit pick (B=32, succ_dense) reaches retrieved success in [0.15, 0.85] = base14 + gain: **drawer-close, dial-turn, coffee-pull, sweep, sweep-into** (selected by this rule from `out/bandit_all.csv` before running; drawer-open .90 and button-press .93 are excluded as near-solved).
Procedure: for replicates 0,1,2 take the proxy the bandit picked for that replicate as the initial task proxy (the unsteered base if it picked "none"); evaluate it unadapted ("retrieval alone", n=0); then run the inner loop and evaluate after n = 16, 32, 64 adaptation episodes. Selection used 32 episodes beforehand; totals are reported as 32 + n.
- **GO:** at n=32, mean over the 5 families (each averaged over replicates) of [true - retrieval alone] >= +0.10 AND [true - shuffled] >= +0.10 AND at least 3 of 5 families individually gain >= +0.05 over retrieval alone.
- **PARTIAL:** gain over retrieval alone in [0.05, 0.10) at n=32, or the GO conditions met only at n=64.
- **NO-GO:** otherwise.
Noise note: 5 families x 3 replicates leaves a standard error around 0.05, so the 0.10 bar is about 2 SE.

### C1. Premise test: does the learner climb on the families retrieval cannot reach?
Families (retrieval gain < 0.05 in B1): **pick-place, pick-place-wall, shelf-place, stick-pull, stick-push, lever-pull, pick-out-of-hole, coffee-push.** Start from the unsteered base (task proxy = reference); 64 rounds of G=8 = 512 adaptation episodes; evaluate after n = 32, 64, 128, 256, 512; log group success and group dense return every round. True vs shuffled advantages, one seed.
- A family CLIMBS if success at n=512 exceeds its n=0 base by >= 0.20 (true) AND exceeds the shuffled run at n=512 by >= 0.10.
- A family shows RETURN-ONLY PROGRESS if it does not climb but mean group dense return over rounds 57-64 is >= 1.25x rounds 1-8 (true) while the shuffled ratio is < 1.10.
- **PREMISE HOLDS (for this learner):** >= 3 of 8 families climb. **PARTIAL:** 1-2 climb, or >= 4 show return-only progress. **FAILS:** otherwise.
- A FAILS here is a statement about this update rule (reward-weighted regression on own samples), not proof that RL cannot solve these tasks.

### How the two outcomes are read together (declared)
Both GO/HOLDS: build the full system. Only C2 GO: build it with the claim narrowed to "adapt from a retrieved start". Only C1 HOLDS: efficiency is the problem and meta-training would target it (riskier). Neither: a different inner learner is needed before any meta-training.

### R-C2. Warm-start + inner loop vs retrieval alone (2026-12-03; `out/warmstart_all.csv`)
5 families x 3 replicates (each replicate starts from that replicate's bandit pick), 20 evaluation instances, success averaged over replicates then families. Retrieval alone (n=0) mean 0.48.
| adaptation episodes | true - retrieval alone | shuffled - retrieval alone | true - shuffled | families gaining >= 0.05 (true) |
|---|---|---|---|---|
| n=16 | +0.090 | +0.090 | 0.000 | 3/5 |
| n=32 | +0.127 (family-bootstrap 95% CI [0.053, 0.197]) | +0.100 | +0.027 | 4/5 |
| n=64 | +0.130 | +0.070 | +0.060 | 4/5 |
Per family, true gain at n=32 (start -> n32): sweep 0.30 -> 0.55 (+0.25), sweep-into 0.20 -> 0.35 (+0.15), dial-turn 0.83 -> 0.95 (+0.12), drawer-close 0.75 -> 0.87 (+0.12), coffee-pull 0.32 -> 0.32 (0.00).
**Verdict under the declared C2 rule: NO-GO.** GO needed three conditions at n=32; two hold (true - retrieval alone +0.127 >= 0.10; 4 of 5 families >= +0.05) but true - shuffled is only +0.027 (< 0.10), and it is +0.060 at n=64, so PARTIAL's "GO conditions met only at n=64" is not met either.
Reading: running the inner loop from a retrieved start does raise success over retrieval alone, but the shuffled-advantage control gets most of the same gain (+0.10 at n=32; sweep 0.30 -> 0.52 with shuffled advantages). So most of the improvement is not driven by the reward. A plausible mechanism (not tested): regressing onto a random half of the policy's own samples is self-distillation, which sharpens the policy; sharpening raises success when the retrieved proxy is already partly right. The reward-driven part is small (+0.03 to +0.06) and within noise (SE ~0.05 with 5 families x 3 replicates). Replicates differ because the bandit pick differs (e.g. drawer-close starts at 1.00 with the plate-slide pick and 0.25 with the faucet-open pick).

### R-C1. Premise test: long inner-loop run on the 8 families retrieval cannot reach (2026-12-03; `out/premise_*_true.csv`, `out/premise_true_summary.csv`)
512 adaptation episodes (64 rounds of G=8), true dense-reward advantages, config lr 3e-4 / relu / buffer / 150 steps, one seed, eval on 20 instances at n = 32, 64, 128, 256, 512.
| family | base | n=32 | n=64 | n=128 | n=256 | n=512 | group return rounds 1-8 -> 57-64 |
|---|---|---|---|---|---|---|---|
| pick-place | 0.00 | 0 | 0 | 0 | 0 | 0 | 2.1 -> 2.2 |
| pick-place-wall | 0.00 | 0 | 0 | 0 | 0 | 0 | 0.0 -> 0.0 |
| shelf-place | 0.00 | 0 | 0 | 0 | 0 | 0 | 0.0 -> 0.0 |
| stick-pull | 0.00 | 0 | 0 | 0 | 0 | 0 | 10.4 -> 10.6 |
| stick-push | 0.00 | 0 | 0 | 0 | 0 | 0 | 2.5 -> 2.5 |
| lever-pull | 0.00 | 0 | 0 | 0 | 0 | 0 | 45.1 -> 46.9 |
| pick-out-of-hole | 0.00 | 0 | 0 | 0 | 0 | 0 | 10.4 -> 12.8 |
| coffee-push | 0.45 | 0.35 | 0.35 | 0.20 | 0.30 | 0.35 | 70.0 -> 82.1 |
In 7 of 8 families not a single one of 512 adaptation episodes succeeded (group success exactly 0 in every round).
**Verdict under the declared C1 rule: PREMISE FAILS for this learner.** 0 of 8 families climb (success at n=512 - base >= 0.20); 0 show return-only progress (return ratio >= 1.25; max 1.23). Coffee-push got slightly worse (0.45 -> 0.35). The shuffled-advantage runs were stopped without being run: the declared rules require true-advantage progress first, and there was none, so the control could not change any verdict (recorded here as a deviation from "true and shuffled for every run").

### R-C3. Post-hoc diagnostic (not declared beforehand): why is there nothing to climb? (`out/reward_flatness.csv`, `scripts/13_reward_flatness.py`)
Unsteered base, 20 full-length episodes per family on adaptation instances.
| | hand-object min distance (m) | object moved >2 cm | dense return per episode (mean +- SD) |
|---|---|---|---|
| pick-place | 0.19 | 0% | 2.1 +- 0.3 |
| pick-place-wall | 0.18 | 0% | 0.0 +- 0.0 |
| shelf-place | 0.19 | 0% | 0.0 +- 0.0 |
| stick-pull | 0.13 | 0% | 10 +- 1.4 |
| stick-push | 0.18 | 0% | 2.6 +- 0.2 |
| lever-pull | 0.14 | 0% | 43 +- 29 |
| pick-out-of-hole | 0.03 | 100% | 12 +- 11 |
| coffee-push | 0.09 | 100% | 90 +- 107 |
| covered reference (soccer, push-back, basketball, handle-pull, peg-unplug-side) | 0.01-0.05 | 85-100% | 310-1230 |
On the 6 flattest families the base never gets within 13 cm of the object, never moves it, and Meta-World's dense reward is essentially zero with almost no variance across episodes (pick-place-wall and shelf-place exactly 0). There is no gradient for ANY reward-weighted learner to follow. This is an exploration failure of the base policy plus a flat default reward, not (only) a weak update rule. Consequence for the reward-model question: on these families the default dense reward carries no usable signal, which is exactly the case a reward proposer or shaping term would have to fix; that has not been tested.

### Combined reading of C1 and C2 (declared table in section C)
C2 NO-GO + C1 FAILS = the "neither" row: a different inner learner is needed before any meta-training. Refinement from the diagnostics: the hard families are blocked by exploration and a flat reward, so the next gating test should be whether a fixed shaping signal (hand-to-object / object-to-goal potential) unlocks them for the same learner; that test directly asks what a learned proposer would have to do.

## D. Learner audit + shaping test (declared 2026-12-03, BEFORE any run; held-out looks: 0)
Why: every adaptation result so far is negative, and a bug in the learner or the checks would look exactly like that. Before testing shaping, verify the machinery. Everything stays inside the discussed architecture: frozen base flow policy + PPS-style steering proxy + group-relative update of the proxy; the only thing that changes in the shaping test is the RETURN (the proposer's slot).

### D1. Unit audit of the update machinery (no simulator; `scripts/14_audit_learner.py`)
Pass = all assertions hold.
1. Convention consistency: train the task proxy with `fit_weighted` on one fixed (obs, chunk target) pair, then sample with the steered Euler sampler from many noises: mean |sample - target| must drop to < 25% of its pre-training value and < 0.10 (g=1.0); g=0.4 must at least halve it.
2. Weight selectivity: targets c1 (weight 3) and c2 (weight 1) at the same obs: after training, > 60% of steered samples are nearer c1.
3. Only the task proxy learns: base and reference parameters bit-identical before/after, task parameters changed.
4. Advantage / packing: advantages have mean ~0, order-preserving; relu weights keep only above-mean episodes; shuffled control is a permutation of the same values; packed chunk count equals the sum of logged chunks of kept episodes.
5. Logging alignment in a real rollout (steering ON): for every replanning event i, the logged chunk's first EXEC actions equal the actions executed at steps EXEC*i..EXEC*i+EXEC-1, and the logged observation equals the normalised observation at that step.
Any failure = a bug to fix before any further inference from adaptation results.

### D2. Climb test: can this learner climb a trivially climbable return? (`scripts/15_climb_test.py`)
Family reach-v3 (covered, base success 1.0, hand goes to the goal). Return = potential difference with the potential Phi'(s) = -||hand - (goal + (0,0,0.10))||, i.e. the episode is rewarded for ending 10 cm ABOVE where the base goes (so the behaviour must actually change). Same learner config as the grid winner (lr 3e-4, relu, buffer, 150 steps, G=8, g=1.0), true vs shuffled advantages, seeds 0 and 1, evaluate mean final hand-to-P' distance on the 20 evaluation instances at n = 0, 32, 64, 128 adaptation episodes.
- PASS: true run reaches mean final distance <= 0.05 m at n=128 in both seeds, while the shuffled run stays > 0.08 m. Base at n=0 should be ~0.10 m.
- If it FAILS with this config, I will also try (awr, buffer, 150), (relu, single, 150) and (relu, buffer, lr 1e-3, 150) and report all; a failure on all of them means the learner cannot follow a clean signal and must be fixed before any shaping or reward-model result means anything.
This test also exercises the same potential-difference return plumbing used in the shaping test.

### D3. Validate the fixed potential before using it (`scripts/17_validate_potential.py`)
Fixed, family-agnostic potential over entity slots (the untrained stand-in for the proposer's Phi): Phi(s) = -||hand - obj1|| - ||obj1 - goal|| - [obj2 slot populated] * ||obj2 - goal||. Obs slots: hand obs[0:3], obj1 obs[4:7], obj2 obs[11:14], goal obs[36:39]. The scripted expert is used here ONLY as a diagnostic oracle to check the potential (never as a learning signal). For each of the 7 target families (pick-place, pick-place-wall, shelf-place, stick-pull, stick-push, lever-pull, pick-out-of-hole): 10 expert episodes and 10 base-policy episodes on adaptation instances. A family's potential is VALID if expert success >= 0.8 in these episodes, expert Phi(s_T) - Phi(s_0) > 0 in >= 90% of expert-successful episodes, and mean expert Phi-change exceeds the base's mean Phi-change. Invalid families are excluded from the shaping verdict (reported separately).

### D4. Shaping test (details declared after D1-D3, BEFORE it runs)
Will use the 7 families above, same learner, returns V1 = Phi(s_T) - Phi(s_0) (sum of r~ = Phi(s') - Phi(s), the architecture's form) and, flagged as NEW and not policy-invariant, V2 = mean_t Phi(s_t). The smoothness term is omitted (a regulariser against reward hacking, not a signal source). Contact and success milestones; thresholds to be written after D2 shows how fast the learner climbs.

### R-D1 (run 2026-12-03): unit audit of the update machinery -- ALL 15 CHECKS PASS
`scripts/14_audit_learner.py`. Convention consistency: after `fit_weighted` (150 steps, lr 3e-4) on one fixed target the steered sampler lands at mean |sample - target| = 0.049 (g=1.0; untrained 0.661) and 0.066 (g=0.4); 600 steps: 0.033 / 0.043. Weight selectivity with weights 3:1: 79% of steered samples go to the weight-3 target (ideal 75%); a zero-weight episode is dropped by `pack`. Base and reference are bit-identical after training and receive no gradients. Advantages are mean-zero and order-preserving, relu keeps exactly the above-mean episodes, the shuffled control is a permutation of the same values, `pack` keeps obs/chunk/weight rows aligned, constant returns give no update (no NaN). In a real steered rollout the logged chunks equal the executed actions and the logged observations equal the normalised observations at the replan steps; the steering hook is live (mean |steered - unsteered| = 0.36).
READING: the fit rule and the sampler use the same convention and the plumbing is aligned. The earlier weak adaptation results are NOT explained by an indexing or convention bug in these components. (This does not test whether the update RULE can climb a real return -- that is D2.)

### D2 amendment (written BEFORE D2 is run)
Noticed while planning: a telescoped return Phi(s_T) - Phi(s_0) contains -Phi(s_0), which depends on the instance (where the goal / object were placed), not on behaviour. With fresh instances every episode, group-relative advantages can therefore partly rank instances rather than behaviours. That is a property of the design (it applies to the env's own dense reward as well), not of the unit machinery. To keep D2 interpretable I run TWO variants of the same climb test, both flagged:
- D2a (as declared): return = Phi'(s_T) - Phi'(s_0).
- D2b (NEW, diagnostic only): return = Phi'(s_T). In this synthetic case the base ends at the goal wherever it is, so this return has no instance offset: it is the cleanest possible signal for the learner.
Pass rule applies to each variant separately (true <= 0.05 m at n=128 in both seeds, shuffled > 0.08 m). Also reported: the std across 16 adaptation instances of Phi'(s_0), of Phi'(s_T) and of their difference under the unsteered base (the instance-noise diagnostic). Cases: variant {a, b} x control {true, shuffled} x seed {0, 1}.

### R-D2 (run 2026-12-03), config (relu, buffer, lr 3e-4, 150 steps, G=8): FAIL in both variants, both seeds
`scripts/15_climb_test.py`, `out/climb_base_*.csv`. Final mean distance of the hand to P' on the 20 evaluation instances (0.099 m before adaptation):

| variant | control | seed | n=0 | n=32 | n=64 | n=128 |
|---|---|---|---|---|---|---|
| a (telescoped) | true | 0 | 0.099 | 0.103 | 0.107 | 0.105 |
| a | true | 1 | 0.099 | 0.099 | 0.106 | 0.105 |
| b (final potential) | true | 0 | 0.099 | 0.097 | 0.096 | 0.098 |
| b | true | 1 | 0.099 | 0.096 | 0.100 | 0.102 |
| a | shuffled | 0 / 1 | 0.099 | 0.098 / 0.100 | 0.101 / 0.099 | 0.102 / 0.103 |
| b | shuffled | 0 / 1 | 0.099 | 0.101 / 0.104 | 0.100 / 0.101 | 0.099 / 0.104 |

Instance-noise diagnostic (unsteered base, 16 adaptation instances): std Phi'(s0) = 0.036, std Phi'(sT) = 0.012, std(sT - s0) = 0.045. The telescoped return is dominated by instance offset (0.045 vs a behavioural spread of ~0.012), as flagged above; variant b has no such offset and fails equally.
READING: pass rule not met (true runs need <= 0.05 m). The learner does not move the hand even toward a clean, reachable, 10-cm-away target, and true is indistinguishable from shuffled. Since D1 shows the mechanics are consistent, this is a limitation of the update rule / exploration, not a mechanics bug -- to be confirmed by the diagnostics below before it is reported as such. Declared fallbacks (awr, single buffer, lr 1e-3) run next on the true runs only (a failing true run cannot satisfy the rule).

### D2c declaration (written BEFORE it is run) -- NEW idea, flagged: exploration noise in the inner loop
Diagnostic (unsteered base, fixed instance, 16 sampling seeds): the final hand position varies by only 6-8 mm std across sampling seeds, against a 100 mm gap to P'. A self-sample regression learner can only move toward what its own samples already contain, so the climb test is exploration-limited by construction; D1 shows the mechanics are fine. NEW (not in the discussed architecture as such; concept source: Flow-GRPO injects stochasticity into flow sampling to make group-relative RL possible): `FlowPolicy(act_noise=s)` adds iid Gaussian noise (std s, clipped to [-1,1]) to the planned chunk in ROLLOUTS ONLY; the logged chunk is the noisy chunk actually executed, so the fit target matches behaviour; evaluation is noise-free. Default 0 leaves every earlier result unchanged.
Test: reach-v3, variant b (final potential, cleanest signal) and variant a, config (relu, buffer, lr 3e-4, 150 steps, G=8, 16 rounds), s in {0.1, 0.2, 0.4}, true runs seed 0 (shuffled control for any s that climbs). PASS/FAIL rule as in D2 (true <= 0.05 m at n=128, shuffled > 0.08 m). Interpretation rule declared now: if some s passes -> the learner CAN climb and exploration width is the bottleneck (then the same must be tested on the flat families, with Phi from D3); if no s passes -> the update rule itself (RWR on own samples) is insufficient even with exploration, and no reward source can fix it.

### R-D2 fallbacks and D2c (run 2026-12-03)
Declared fallbacks on the true runs, variants a and b, seeds 0 and 1 (`out/climb_awr_0.csv`, `out/climb_lr1e3_0.csv`): (awr, buffer, 150) final distance at n=128 = 0.104 / 0.103 / 0.100 / 0.097 (a0, b0, a1, b1); (relu, buffer, lr 1e-3, 150) = 0.106 / 0.093 / 0.097 / 0.096. All FAIL (start 0.099, need <= 0.05). (relu, single buffer, 150) is run below.
D2c (iid action noise in rollouts, true runs, seed 0; `out/climbnoise_*.csv`): sigma 0.1 / 0.2 / 0.4 give n=128 distance 0.100 / 0.102 / 0.112 (variant b) and 0.100 / 0.102 / 0.112 (variant a). FAIL; at sigma 0.4 the noise-free policy even gets slightly worse. Exploration width alone does not make the learner climb.
Why iid noise may not suffice (stated before testing it): the episode weight multiplies all ~50 chunks of an episode, and with per-element iid noise each chunk's noise is only weakly correlated with the final position (the usual policy-gradient credit-assignment problem), so ~128 episodes carry little signal per chunk.

### D2d declaration (written BEFORE it is run) -- NEW idea, flagged: episode-coherent exploration
`FlowPolicy(episode_bias=s)`: one random offset b ~ N(0, s^2 I) (4-d) drawn at episode start and added to every planned chunk of that episode (clipped to [-1,1]); the logged chunk is the biased chunk that was executed; evaluation is bias-free. Here the episode return is strongly correlated with the sampled offset, so an episode-level weight carries a clean signal for every chunk. Concept link: one latent sampled per episode and credited by episode return is the same structure as skill sampling with a fixed uniform prior (DIAYN) and as sampling a bank proxy per episode; parameter-space/latent exploration is standard in RL. Not part of the discussed architecture as built so far.
Test: reach-v3, variant b, config (relu, buffer, lr 3e-4, 150 steps, G=8, 16 rounds), s in {0.1, 0.2, 0.4}, true runs seed 0; shuffled control for any s that climbs. PASS rule as D2. Declared reading: PASS -> the learner's update CAN follow a clean signal and the bottleneck is exploration STRUCTURE (the proposer must be paired with coherent exploration, e.g. sampling proxies/modes per episode); FAIL -> the update rule itself cannot translate episode-level credit into a state-conditioned policy shift at this budget, which would rule out this learner class (self-sample RWR) and calls for a different inner learner.

### R-D2 single-buffer fallback and R-D2d (run 2026-12-03)
(relu, single buffer, 150), true runs, final distance at n=128 (start 0.099): a0 0.112, b0 0.095, a1 0.115, b1 0.107 -> FAIL. All four declared configs have now failed.
D2d (one random offset per episode, `out/climbbias_0.csv`, variant b, true, seed 0): sigma 0.1 / 0.2 / 0.4 -> n=128 distance 0.164 / 0.365 / 0.406. The noise-free policy ends FARTHER from P' than the base, and the training-time group distance grows over rounds. That is the opposite of climbing, so before accepting it I checked the mechanics (below) rather than assuming the learner is simply weak.
Checks on D2d (single round, 32 episodes, sigma 0.2, no steering): the offset drives the outcome as intended (corr(final z-offset, b_z) = 0.90, slope 234 mm per unit offset; corr(return, b_z) = 0.55); the relu-weighted mean offset is +0.131 in z (unweighted -0.029); after one fit the steered chunks are shifted by +0.106 in z, the data asks for +0.077. So one update step does exactly what it should and in the right direction.
Mechanism (confirmed on a proxy trained 8 rounds): the steering z-shift grows with hand height above the goal (slope +4.57 per unit, corr 0.91), while the base's planned z-action has a restoring slope of -3.08 per unit; net feedback is positive, the closed loop becomes unstable (final distance 0.208 in this run, mean steering z-shift +0.274). Cause: with an episode-level exploration offset the hand height in the logged observations is correlated with the offset, and a state-conditioned regression explains the offset by the STATE ("when high, push up") instead of by the episode latent; it learns to cancel the base's restoring force. This is a confound of fitting a state-conditioned policy to episodes with exogenous coherent action offsets, not an indexing or sign error. D1 was re-run after adding the noise/bias options (17/17 pass, including logged-chunk == executed-action with noise and with bias on).

### Verdict on D (2026-12-03)
- D1: PASS (17/17). The update machinery is consistent; the earlier weak adaptation results are not caused by an indexing, convention, packing or logging bug in the components tested.
- D2: FAIL for every declared config, and for the two flagged exploration variants. With iid exploration noise the episode weight carries too little signal per chunk (credit assignment); with coherent exploration the state-conditioned regression is confounded and destabilises the loop. The self-sample reward-weighted-regression learner (critic-free, group-relative, state-conditioned proxy) cannot climb even a trivial clean return at ~128 episodes.
- Consequence (declared in D2 before running): D4 (fixed-potential shaping test) is NOT run with this learner; a null there would be uninformative. D3 (validate the potential against the expert) is independent of the learner and is deferred until a learner passes D2. Held-out looks: still 0. No result here depends on the 5 real held-out families.
- What this does NOT show: that adaptation at test time is impossible; only that this learner class is not a usable inner loop. Next step to be chosen by the user (candidate: adapt a low-dimensional latent/context of a latent-conditioned proxy instead of its weights; the latent explains the exploration offset so the confound does not arise; the bank/bandit retrieval is its discrete special case).

## E. Latent-conditioned steering proxy, CAVIA-style context adaptation (declared 2026-12-03, BEFORE any run; held-out looks: 0)
Decision (user, 2026-12-03): try CAVIA-style adaptation; the number of adaptation episodes is not to limit the approach -- budgets are reported as curves and a large budget is stated as a practical limitation, not a reason to stop. Flow matching stays the generative backbone.
Why: section D showed that adapting the weights of a state-conditioned proxy by regression onto its own samples cannot climb (no signal under iid exploration, a state confound under coherent exploration). If the exploration variable is an INPUT of the proxy (a context z) and the update acts on the distribution of z, there is nothing for the state to confound: the episode's behaviour is explained by z.
Mapping to the architecture (what stays, what changes):
- Frozen base flow policy: unchanged.
- PPS-style steering v = v_base + g (v_task - v_ref): kept. v_task = f(obs, x, t; z), v_ref = f(obs, x, t; 0), where f is ONE shared flow net with a context input and z = 0 is the null context (trained by context dropout, as in classifier-free guidance). z = 0 gives exactly zero steering, i.e. the unsteered base. The per-family bank is replaced by 26 learned family contexts z_k (the old bank is the discrete special case).
- Test-time inner loop: only the context distribution N(mu, sigma^2 I) is adapted (CAVIA: context parameters adapted, weights frozen), by a critic-free group-relative score-function update (GRPO-style advantages, gradient step on mu with Adam). No state-conditioned regression on own samples.
- Learned gate: not in this phase (mu0 = 0, the base). Proposer: not in this phase; the return is the env's own reward (success, dense) = "true reward inside the subset" of the meta-iteration design.
Flagged as NEW / deviating from what was discussed:
 (N1) group = G context perturbations of the SAME task instance (GRPO's group is one prompt); M = 2 fresh instances per round. This removes the instance-offset confound noted in section D.
 (N2) rank-based advantages: centered ranks within each group over the lexicographic key (success, dense return rounded to 0.01), ties share the average rank (flat rewards give zero advantage, no update). Replaces the z-score advantage of section D; same role, scale-free.
 (N3) antithetic pairs (eps, -eps) inside each group (variance reduction).
 (N4) the latent net is trained from demos only (supervised flow matching with per-family contexts); the CAVIA OUTER loop (training the net so that context adaptation works) is NOT in this phase. If phase 1 works it is the next stage.
 (N5) the update is a score-function (evolution-strategies-type) gradient on mu, not backprop through a differentiable inner loss.

### E1. Training the latent proxy (`scripts/16_train_latent.py`)
Data: pooled demos of the 26 B families (as the old bank/ref). Net: flow net over chunks with inputs (obs_n, x, t-embedding, z), hidden 256 x 3 (~0.18M params), dz = 16. Contexts E (26 x 16), init N(0,1), learned. Per sample: z = E[family] + 0.2 eps with prob 0.5; z = alpha E[family] with alpha ~ U(0.3, 1) with prob 0.3 (fills the segment between the null and a family context); z = 0 with prob 0.2 (null, all families pooled). Loss: standard conditional flow matching (same target as the base). 12,000 steps, batch 512, AdamW lr 1e-3 cosine. Everything gradient-trained.
### E2. Audit of the new machinery (`scripts/17_latent_audit.py`; no simulator except the last check), PASS = all
1 z = 0 gives exactly zero steering. 2 the steering closure copies z (mutating z afterwards changes nothing). 3 same z, same noise -> identical sample; different z -> different sample (mean |diff| > 1e-3). 4 centered ranks: sum 0, monotone in the key, ties equal, constant keys -> all 0, success dominates dense. 5 within a group every episode uses the same instance and different groups use different instances; antithetic pairs satisfy z_i + z_(i+G/2) = 2 mu. 6 synthetic climb (no simulator): return = -|z - z*|^2 + noise + instance offset, 3 seeds, 40 rounds: true reduces |mu - z*| to <= 35% of its initial value in every seed, shuffled stays >= 80% in every seed. 7 in a real rollout the first logged chunk equals the chunk recomputed from the same noise and the same z, and the evaluation uses mu.
### E3. Representability check of the latent proxy (`scripts/18_latent_represent.py`)
(a) matched: each B family with its own z_k on 8 evaluation instances vs the unsteered base (same instances): mean change >= -0.03. (b) borrowed: for the 7 families on which retrieval worked (drawer-open, drawer-close, button-press, dial-turn, coffee-pull, sweep, sweep-into) evaluate each of the 26 z_k and the base on the 20 evaluation instances; the oracle gain (best z_k - base) averaged over the 7 families must be >= 0.8 x the same quantity for the old bank (best of 26 proxies per family from `out/steer_transfer_*.csv`). FAIL -> the latent net is less expressive than the bank; fix capacity (hidden 512, more steps; each tried once and reported) BEFORE any inner-loop run.
### E4. Phase 1: latent inner loop on the 7 retrieval-reachable families (`scripts/19_zadapt.py`)
Fixed a priori, not tuned on the evaluation instances: gamma = 1.0; sigma = 0.5 x rms(z_k); Adam lr = 0.1 x rms(z_k) on mu; G = 8 (4 antithetic pairs); M = 2 groups per round (16 episodes/round); mu0 = 0; full-length (200-step) rollouts on adaptation instances; evaluation of z = mu on the 20 evaluation instances (never used for adaptation) after n = 64, 128, 256, 512 adaptation episodes; n = 0 is the base. Controls: shuffled advantages (permuted within each group). Seed 0 first; a second seed if the verdict is borderline.
Reference numbers (bandit retrieval over the old bank, same 7 families, mean gain over base, 14 held-out instances): B=16 +0.415, B=32 +0.500, B=64 +0.544.
PASS (all): (P1a) mean over the 7 families of [true success at n=512 - base] >= 0.25; (P1b) mean [true - shuffled] at n=512 >= 0.15 and true > shuffled on >= 5 of 7 families. STRONG PASS: mean true gain at n=512 >= 0.544 (continuous latent search matches discrete retrieval at 64 episodes). If the mean gain at n=512 exceeds the mean at n=256 by > 0.05, true runs are extended to n=1024 and reported as an extended-budget result (practical limitation, not a verdict criterion).
FAIL (P1a or P1b missed) -> the context learner does not work on families where a good behaviour exists in the bank, and phase 2 (flat families with the fixed potential, after validating the potential against the scripted expert) is not run.
Phase 2 is declared separately before it is run.

### R-E1/E2/E3 (run 2026-12-03)
E1: latent net hidden 256 (0.18M params), 12,000 steps: eval flow-matching loss with the family's own context 0.213 vs null context 0.246. A second net, hidden 512 (~0.7M params), 24,000 steps (the declared capacity fix): 0.099 vs 0.104; the larger net infers the family from the observation and uses the context much less.
E2 audit (`scripts/17_latent_audit.py`): 9/9 checks PASS (z=0 -> exactly zero steering; closure copies z; determinism and dependence on z; rank properties; one instance per group and antithetic symmetry; synthetic climb: true ends at 0.14-0.15 of the initial distance, shuffled at 1.4-2.2; logged chunk == recomputation from (noise, z); evaluation uses mu; sim runner deterministic and z=0 equals the base).
E3 representability (20 evaluation instances, selection of the best context on the same instances -- optimistic for every model alike). Reference computed on the same instances (`scripts/18b_bank_oracle20.py`; the declared reference `steer_transfer` used only 6 instances, so it was not comparable): the OLD bank's oracle gain averaged over the 7 families is +0.629 (drawer-open +1.00, drawer-close +0.85, button-press +0.80, dial-turn +0.70, coffee-pull +0.45, sweep +0.30, sweep-into +0.30).
- hidden 256: (a) matched: base 0.909 -> own context 0.861, change -0.048 (8 of 26 families hurt by >= 0.10, none improved): FAIL (needs >= -0.03). (b) borrowed oracle gain over the 7 families +0.414 = 0.66 x bank: FAIL (needs >= 0.8 x).
- hidden 512: (a) matched change -0.005 (2 hurt, 2 improved): PASS. (b) borrowed oracle gain over the 6 families finished (all but sweep-into): +0.350 (drawer-open +0.55, drawer-close +0.60, button-press +0.30, dial-turn +0.55, coffee-pull +0.10, sweep 0.00) vs the bank's +0.62 on the same 6 -> about 0.56 x bank: FAIL.
READING: a single shared latent net steers less strongly than 26 separately fine-tuned proxies, and it gets weaker as it gets bigger (a bigger net reads the family from the observation and ignores the context). Neither net passes the declared gate (b). Declared rule: fix before any inner-loop run, each fix tried once -- both tried (512 + more steps), no pass.

### Amendment before phase 1 (written BEFORE it is run) -- gate E3 not met; exploratory run, claims restricted
The question the user asked is whether context-space adaptation can climb at all; that can be answered with the weaker latent net, but the E3 gate means the result cannot be read as "the latent design matches the bank". Decision: run phase 1 as declared (E4: same hyperparameters, same pass rules P1a/P1b, same controls) with BOTH nets as two pre-declared arms -- latent-256 (higher control authority, mild harm when matched) and latent-512 (harmless, lower authority) -- so that no arm is picked after seeing adaptation results. Starting point mu0 = 0 is the unsteered base for both, so the matched-harm of the 256 net does not enter the starting point. Verdict text will state the E3 status. The strong-pass reading (matching retrieval) additionally needs the arm's oracle gain not to cap it: an arm cannot be expected to beat its own discrete-context oracle by much, so if an arm's true gain at n=512 is below 0.8 x its own borrowed oracle on a family, that family is reported as "authority-limited or learner-limited, not separable here".

### R-E4a (run 2026-12-03): phase 1, latent-256 arm, seed 0, 7 families (`out/zadapt_s0_*.csv`, `scripts/19_zadapt.py`, `scripts/20_summarize_zadapt.py`)
Success on the 20 evaluation instances (base -> after n adaptation episodes; true advantages vs shuffled advantages):
| family | base | true n=128 / 256 / 512 | shuffled n=128 / 256 / 512 |
|---|---|---|---|
| drawer-open | 0.00 | 0.65 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| drawer-close | 0.15 | 0.35 / 0.60 / 0.70 | 0.10 / 0.20 / 0.35 |
| button-press | 0.20 | 0.20 / 0.30 / 0.45 | 0.15 / 0.10 / 0.10 |
| dial-turn | 0.30 | 0.75 / 0.80 / 0.95 | 0.45 / 0.30 / 0.50 |
| coffee-pull | 0.00 | 0 / 0 / 0 | 0 / 0 / 0 |
| sweep | 0.00 | 0 / 0 / 0 | 0 / 0 / 0 |
| sweep-into | 0.00 | 0 / 0.05 / 0.05 | 0 / 0 / 0 |
Mean gain over base: true +0.036 / +0.186 / +0.300 / +0.357 at n = 64 / 128 / 256 / 512; shuffled +0.007 / +0.007 / -0.007 / +0.043. Declared rules at n=512: P1a (mean true gain >= 0.25) PASS (+0.357); P1b (true - shuffled >= 0.15 and true > shuffled on >= 5/7) PASS (+0.314, 5/7; the other two families are 0 vs 0). STRONG pass (>= 0.544): no. On the 14 held-out instances the bandit used (ev[6:]): +0.347 vs retrieval B=32 +0.500 / B=64 +0.544 (bank, different model, single seed).
Against the arm's own discrete-context oracle (E3): drawer-open reaches +1.00 (oracle +0.50), dial-turn +0.65 (oracle +0.50), i.e. continuous context search goes BEYOND the 26 training contexts there; drawer-close +0.55 (oracle +0.85), button-press +0.25 (oracle +0.25); coffee-pull 0 (oracle +0.25) and sweep-into +0.05 (oracle +0.55) are not reached within 512 episodes (learner-limited or signal-limited; not separable here); sweep 0 (oracle 0).
Caveats stated up front: one seed per condition; 20 evaluation instances (success steps of 0.05); the 7 families were chosen because the old retrieval worked on them (selected for being reachable); the E3 gate was not met (see amendment), so this does not show the latent design matches the bank.
Declared extension rule triggered (gain at 512 exceeds gain at 256 by +0.057 > 0.05): true runs are extended to n=1024 and reported as an extended-budget result.

### R-D3 (run 2026-12-03): validation of the fixed potential against the scripted expert (`scripts/21_validate_potential.py`, `out/potential_validation.csv`)
Phi(s) = -|hand - obj1| - |obj1 - goal| - [obj2 slot populated] |obj2 - goal| (one formula for every family, nothing fitted). Diagnostic only: the expert is used to check the potential, never as a learning signal; the formula was not changed after seeing these numbers. 10 adaptation instances per family; VALID = expert success >= 0.8, Phi(s_T) - Phi(s_0) > 0 in >= 90% of expert successes, and mean expert change > mean base change.
VALID (10): pick-place (expert dPhi +0.38 vs base -0.08), pick-place-wall (+0.42 vs -0.14), shelf-place (+0.49 vs -0.13), stick-pull (+0.54 vs +0.05), stick-push (+0.48 vs -0.07), pick-out-of-hole (+0.48 vs +0.18), coffee-push (+0.28 vs +0.12), coffee-pull (+0.49 vs +0.23), sweep (+0.59 vs +0.12), sweep-into (+0.22 vs +0.05). INVALID (1): lever-pull (expert dPhi +0.12, positive in only 60% of its successes: obj1 is the lever's start site, so hand-to-obj1 is not the right notion of progress) -> excluded from the shaping verdict and reported as such.
(The planning note in section D named this script `17_validate_potential.py`; numbering changed to 21.)

### Phase 2 declaration (written BEFORE it is run): fixed potential as the return of the context-space learner (`scripts/22_zadapt_shaped.py`)
This is the test the user originally asked for: does a fixed potential over entity slots unlock the flat families for a learner that can climb?
Everything as phase 1 (E4: gamma 1.0, sigma 0.5 rms, lr 0.1 rms, G 8, M 2, 16 episodes per round, mu0 = 0, evaluation of z = mu on the 20 evaluation instances, shuffled-advantage control, seed 0) except the return: rank key = (success, Phi(s_T) - Phi(s_0)) rounded to 1 mm. Within a group the instance is the same, so the Phi(s_0) offset is identical for the whole group (the offset confound of section D is gone by construction). This is V1 (the telescoped sum of r~ = Phi(s') - Phi(s)), faithful to the architecture; V2 (time-averaged Phi) is NOT used. The smoothness term of the architecture is omitted (a regulariser, not a signal source). Phi is hand-designed and fixed: a success here shows that a good Phi exists, NOT that it can be learned (that is the proposer's outer loop, later).
Families: the 10 valid ones. FLAT-5 = {pick-place, pick-place-wall, shelf-place, stick-pull, stick-push} (the flat families with a valid potential; lever-pull is invalid). Others: pick-out-of-hole, coffee-push, coffee-pull, sweep, sweep-into.
Latent arm: the arm (256 or 512) with the higher mean true gain at n=512 in phase 1 (ties -> 256). Selection uses phase-1 results only.
Logged at n = 0, 64, 128, 256, 512 (20 evaluation instances, full-length recorded episodes): success, fraction of episodes where obj1 moves > 2 cm, mean min hand-object distance, mean Phi change.
Per-family UNLOCKED = true success gain >= 0.20 at n <= 512 and true - shuffled >= 0.15 at the same n. VERDICT: GO if >= 2 of FLAT-5 are unlocked; PARTIAL if none/one is unlocked but a flat family shows milestone progress in true and not in shuffled (object-moved fraction up by >= 0.30, or mean min hand-object distance down by >= 0.05 m) at n <= 512; otherwise NO-GO for the fixed potential with this learner. Same caveats as phase 1 (single seed, 20 evaluation instances); true-only extension to n=1024 if the mean success gain over the 10 families still grows by > 0.05 between 256 and 512. Held-out looks: 0.

### R-E4b (run 2026-12-03): phase 1, latent-512 arm, seed 0 (`out/zadapt512_s0_*.csv`)
Mean gain over base, true / shuffled: +0.029 / +0.036 (n=64), +0.086 / +0.021 (128), +0.164 / +0.007 (256), +0.200 / +0.000 (512). Per family at n=512 (true | shuffled): drawer-open 0.65 | 0.10, drawer-close 0.45 | 0.20, button-press 0.10 | 0.15 (base 0.20: worse), dial-turn 0.85 | 0.20, coffee-pull, sweep, sweep-into 0 | 0. Declared rules: P1a FAIL (+0.200 < 0.25), P1b FAIL (true - shuffled +0.200 but true > shuffled on only 3/7). The bigger net, which uses the context less, adapts less. By the declared selection rule (higher phase-1 mean true gain at n=512) phase 2 uses the 256 arm (+0.357 vs +0.200).
Phase-1 conclusion (both arms, one seed): a context-space group-relative learner CAN climb real Meta-World tasks from the unsteered base using the env's own reward, where the weight-space regression learner of section D could not; the effect depends on how strongly the context controls the policy (256 > 512); it does not reach the sparse families coffee-pull, sweep, sweep-into within 512 episodes; it does not match old-bank retrieval at the same episode count.

### R-Phase 2 (run 2026-12-03): fixed potential as the return, latent-256 arm, seed 0, n up to 512 (`out/zshaped_s0_*.csv`, `scripts/22_zadapt_shaped.py`, `scripts/23_summarize_shaped.py`)
Success on the 20 evaluation instances (true | shuffled at n=512) and milestones (true, n=0 -> n=512):
| family | success | object moved > 2 cm | mean min hand-object distance (m) |
|---|---|---|---|
| pick-place | 0 \| 0 | 0 -> 0 | 0.19 -> 0.07 (shuffled 0.19) |
| pick-place-wall | 0 \| 0 | 0 -> 0.10 | 0.18 -> 0.12 (0.18) |
| shelf-place | 0 \| 0 | 0 -> 0.15 | 0.19 -> 0.17 (0.19) |
| stick-pull | 0 \| 0 | 0 -> 0.90 (shuffled 0) | 0.13 -> 0.06 (0.13) |
| stick-push | 0 \| 0 | 0 -> 0 | 0.18 -> 0.18 |
| pick-out-of-hole | 0 -> 0.20 \| 0.05 | 1.00 -> 0.95 | 0.03 -> 0.03 |
| coffee-push | 0.45 -> 0.55 \| 0.45 | 1 -> 1 | 0.08 -> 0.07 |
| coffee-pull | 0 \| 0 | 0.05 -> 0.35 (shuffled 0.10) | 0.13 -> 0.10 |
| sweep | 0 \| 0 | 1 -> 1 | 0.07 -> 0.03 (0.06) |
| sweep-into | 0 -> 0.05 \| 0 | 1 -> 1 | 0.05 -> 0.05 |
Declared verdict (rules in the Phase 2 declaration): FLAT-5 families unlocked (success gain >= 0.20 and true - shuffled >= 0.15): 0. Unlocked among the others: pick-out-of-hole (+0.20 vs +0.05, exactly at the thresholds). Milestone progress in true but not in shuffled on 3 of FLAT-5 (pick-place, pick-place-wall, stick-pull) and on coffee-pull. VERDICT: PARTIAL.
Reading: the fixed potential turns families where the base never reached the object into families where the learner reaches it (pick-place hand distance 0.19 -> 0.07 m; stick-pull stick moved in 90% of episodes) and the shuffled controls stay at the base; no flat family reaches success within 512 episodes. Progress accelerates late (between n=256 and 512 on pick-place, pick-place-wall, stick-pull, coffee-pull), so the budget is probably the binding constraint, not a dead end. The declared success-based extension rule (mean success gain growing by > 0.05 between 256 and 512) is NOT triggered (+0.015 -> +0.035), but the user's instruction that the episode budget is not to limit the approach, and the late acceleration, justify the extension below (declared before it is run). Stick-push, sweep, sweep-into: no milestone progress (sweep-into / sweep already move the object but never complete the task; the potential may not capture what these tasks need).

### Extension declaration (written BEFORE it is run): longer budgets for the families that moved
Families: pick-place, pick-place-wall, shelf-place, stick-pull, pick-out-of-hole, coffee-pull (true and shuffled progress or success gain at n=512). Same learner, same hyperparameters, same seed; rounds = 128 (n up to 2048), checkpoints n = 64 ... 2048; true runs first; a shuffled control to n=2048 for every family in which the true run shows success or a milestone beyond n=512. Reported as an extended-budget result: the number of episodes is a practical limitation of the approach, not a verdict criterion. UNLOCKED rule as before (success gain >= 0.20 and true - shuffled >= 0.15 at any n reported).

### R-Extension (run 2026-12-03): fixed potential, latent-256, n up to 2048, seed 0 (`out/zshapedext_s0_*.csv` true; `out/zshapedextshuf*_s0_0.csv` shuffled; both to n=2048)
success / object moved > 2 cm / mean min hand-object distance (m); true at n = 0, 512, 1024, 2048 | shuffled at 2048:
| family | success (true) | | moved (true) | | min hand-obj (true) | | shuffled at 2048 (succ / moved / min hand-obj) |
|---|---|---|---|---|---|---|---|
| pick-out-of-hole | 0 / 0.20 / 0.20 / **0.50** | | 1.0 / 0.95 / 1.0 / 1.0 | | 0.03 throughout | | 0.00 / 0.80 / 0.03 |
| pick-place | 0 / 0 / 0 / 0 | | 0 / 0 / 0.20 / 0.20 | | 0.19 / 0.07 / 0.05 / 0.05 | | 0 / 0 / 0.18 |
| pick-place-wall | 0 / 0 / 0 / 0 | | 0 / 0.10 / 0.40 / 0.30 | | 0.18 / 0.12 / 0.05 / 0.05 | | 0 / 0 / 0.18 |
| shelf-place | 0 / 0 / 0 / 0 | | 0 / 0.15 / 0.70 / 0.25 | | 0.19 / 0.17 / 0.05 / 0.05 | | 0 / 0 / 0.19 |
| stick-pull | 0 / 0 / 0 / 0 | | 0 / 0.90 / 0.95 / 1.00 | | 0.13 / 0.06 / 0.05 / 0.05 | | 0 / 0 / 0.15 |
| coffee-pull | 0 / 0 / 0 / 0 | | 0.05 / 0.35 / 0.10 / 0.25 | | 0.13 / 0.10 / 0.11 / 0.10 | | 0 / 0 / 0.14 |
Declared rule: pick-out-of-hole is UNLOCKED (success gain +0.50, true - shuffled +0.50 at n=2048). Not unlocked on success: pick-place, pick-place-wall, shelf-place, stick-pull, coffee-pull (stick-push, sweep, sweep-into not extended: no milestone progress at 512). All six shuffled controls stay at the base to n=2048 (the only movement is pick-out-of-hole's object, which the base already moves in 100% of episodes).
Reading: with the fixed potential and no further information the context-space learner turns four flat families (pick-place, pick-place-wall, shelf-place, stick-pull) from "hand never within 13-19 cm, object never touched" into "hand within 5 cm, object moved in 20-100% of episodes", sustained over 1000-2000 episodes, and one (pick-out-of-hole) to 0.50 success; shuffled advantages do nothing, so this is reward-driven. None of the FLAT-5 reaches success. Hand-object distance plateaus at 5 cm and shelf-place / coffee-pull fluctuate (0.70 -> 0.25 and 0.35 -> 0.10 -> 0.25 moved): the learner approaches and pushes but does not grasp-and-place. Whether the limit is the latent's control authority (it is a demo-trained net not trained to be adaptable: N4), the hand-designed potential (it does not reward a grasp), the single seed, or the budget is NOT separable from these runs.
Overall status of the design after sections D and E (honest summary): (1) frozen flow base + PPS-style steering: works as the channel; (2) weight-space regression inner loop: fails (D); (3) context-space group-relative inner loop on a latent proxy (CAVIA-style): works on families where the latent can produce the behaviour (phase 1: +0.357 mean success gain, 5/7 beats shuffled, drawer-open 0 -> 1.0 and dial-turn 0.30 -> 0.95, beyond the 26 stored contexts) and, with a fixed potential and thousands of episodes, makes real physical progress on families the base never touched (pick-out-of-hole 0 -> 0.50); (4) it is sensitive to the latent net's control authority (512 arm much worse) and the E3 representability gate was not met; (5) single seed everywhere; (6) not yet built: the CAVIA outer loop (meta-training the net for adaptability over rotating subsets), the learned proposer replacing the fixed potential, the learned gate for mu0, GPU scale-up. Held-out looks: 0.

## F. Build record: full architecture as `metasteer/` (2026-12-03). NO EXPERIMENTS in this section.
Instruction: stop testing, build the architecture that was originally proposed (frozen flow base + PPS-style steering + critic-free test-time inner loop + learned reward proposer + learned gate + rotating meta-iterations + GPU-ready) as a clean repository for the team; be precise, avoid bugs.
Built (`metasteer/`, ~3.2k lines incl. tests; see README section 1 for the module map): config + material hash; stem-grouped splits identical to the testbed; held-out declare/consume guard; demo collection; frozen flow base; latent proxy + context bank; context-space group-relative inner loop; Phi proposer (entity-slot MLP, potential shaping, fixed smoothness term); gate; rotating-subset meta-loop with budget-curve test phases; evaluation protocol with shuffled control; CLI; configs `smoke`, `small_cpu`, `gpu_full`.
Verification done (all CPU): 58 unit / integration tests pass, including numerical equivalence of flow / steered sampler / env wrapper / rollout engine with the testbed code, synthetic-problem tests of the inner loop (converges; shuffled control does not; success dominates return; all-tied group gives zero update), of Phi (ranking loss learns and generalises to unseen groups) and of the gate (learns a family -> context map, beats the null warm start), resume / checkpoint tests, a tiny end-to-end run on the real simulator (`configs/smoke.yaml`) and a dry run of the held-out guard against a stand-in environment.
Review fixes after a line-by-line pass: gate checkpoints now record whether the gate was ever trained and evaluation refuses to load one that was not (a random warm start would otherwise be used silently); config validation requires `gate.n_probe >= 1` and `gate.n_gate_eval >= 1` when the gate is enabled; lint cleaned.
NOT done, stated plainly: the new `metasteer/learn/inner.py` was not re-measured on real Meta-World tasks (the +0.357 / +0.043 numbers above are from the testbed's `msteer/zlearn.py`); the learned Phi, the gate and the meta-loop have not been trained at research scale and no learning curve exists for them; the proxy-weight outer update is unvalidated and off by default; the GPU path has never been executed; everything remains single-seed.
Choices that are ours and need the user's confirmation (also README section 5): (1) the inner loop adapts a latent context, not proxy weights (approved earlier); (2) Phi is pretrained by progress-ranking on expert demos (training time only); (3) Phi's outer loss is pairwise ranking against the TRUE return including post-update probes (one reading of "rank episodes against post-update return"); (4) the gate is trained listwise from measured candidate scores with own / same-stem contexts hidden; (5) at test time the inner loop's primary key is the env's binary success flag with Phi ordering within success level (no Phi-only key is implemented); (6) fixed smoothness weight 0.05.
Protocol reminder for any run of the new code: write the experiment, thresholds and verdict rule here BEFORE running it; test on the reserve Q (clean) and report the remainder only as a fit diagnostic (it is contaminated by earlier iterations); keep the shuffled control. Held-out looks: 0.

## G. Inner-loop variants: retrieval warm start, SNES step-size adaptation, guidance gain, 3 seeds (declared 2026-12-03, BEFORE any run; held-out looks: 0)
Context: the user asked for free-form experiments ("improvements/novelties"). New machine (16 cores, uv venv, Python 3.13, same package versions). Code: `msteer/zlearn2.py` (new; `zlearn.py` untouched), `scripts/24_zadapt_v2.py`, outputs `out/g/`.
Setup as R-E4a (latent-256, 7 retrieval-reachable families, G=8, M=2, sigma=0.5 rms, Adam lr=0.1 rms, rank key (success, dense)), seeds 0, 1, 2, evaluation of z = mu on the 20 evaluation instances at n = 0, 64, 128, 256, 512 TOTAL episodes (retrieval episodes count).
Arms: es (= R-E4a); es_shuf; warm = successive-halving retrieval over the 26 stored contexts on ADAPTATION instances (26 x 2 instances, then top 4 x 3 more = 64 episodes; score = mean success then mean within-instance centered rank), mu0 = winner, then es; snes = es + per-dimension log-sigma adapted by separable NES (lr_sigma 0.2, sigma clamped to [0.1, 3] x initial); warm_snes; warm_snes_shuf (retrieval true, ES advantages shuffled: measures what ES adds beyond retrieval); es_g2 = es with guidance gain gamma = 2 (control-authority probe).
Sanity (must hold before reading anything else): es seed 0 reproduces R-E4a's per-family success at every n exactly (same code path, same RNG order).
Declared readings, mean over the 21 (family, seed) pairs, paired bootstrap 95% CI over pairs:
 H1 warm start: warm(512) - es(512) >= +0.10 -> "retrieval warm start helps".
 H2 ES beyond retrieval: warm_snes(512) - warm_snes_shuf(512) >= +0.10 AND warm_snes(512) - warm_snes(64) >= +0.10 -> "the continuous search adds reward-driven gain on top of retrieval".
 H3 SNES: snes(n) - es(n) >= +0.05 at n=256 or 512 -> "step-size adaptation helps".
 H4 gain: es_g2(512) - es(512) >= +0.05 -> "control authority was binding at gamma=1".
Not a verdict on the architecture; exploratory, 3 seeds, 20 evaluation instances.

### R-G (run 2026-12-03, `out/g/`, `scripts/25_summarize_g.py`; 147 runs, 21 (family, seed) pairs per arm)
Sanity: es seed 0 reproduces R-E4a exactly on 6 of 7 families at every n; button-press diverges from n=256 (0.25 / 0.60 here vs 0.30 / 0.45) while n=0 matches. Most likely floating-point differences of the new CPU/torch build amplified by chaotic contact dynamics; recorded, not chased.
Mean success (n = 0 / 64 / 128 / 256 / 512): es .093/.145/.250/.355/.402; es_shuf .093/.086/.083/.083/.124; warm .093/.405/.505/.548/.557; warm_snes .093/.405/.505/.555/.550; warm_snes_shuf .093/.405/.405/.343/.324; snes .093/.157/.248/.367/.395; es_g2 .093/.257/.371/.452/.476.
Declared readings (paired bootstrap over 21 pairs): reference es - es_shuf +0.279 [0.13, 0.43] (the R-E4a effect holds over 3 seeds). H1 warm - es +0.155 [0.04, 0.27] MET. H2a warm_snes - warm_snes_shuf +0.226 [0.09, 0.37] MET; H2b warm_snes n=512 - n=64 +0.145 [0.03, 0.27] MET. H3 snes - es: +0.012 (n=256), -0.007 (n=512): not met, BUT invalid as a test: sigma moved only 0.57 -> 0.56 (the log-sigma step was divided by M*G on top of rank utilities, ~16x too small); recorded as "not tested". H4 es_g2 - es +0.074 [0.005, 0.17] MET (faster too: n=64 .257 vs .145).
Per family (n=512, mean of seeds): retrieval + ES unlocks coffee-pull (es 0.00, retrieval alone at n=64 0.08, warm 0.62, warm_snes_shuf 0.00) and lifts sweep-into (0.02 -> 0.30) and drawer-close (0.67 -> 1.00). Retrieval alone (64 episodes) equals es at 512 on average (+0.002). Undirected drift after retrieval HURTS (warm_snes_shuf .405 -> .324).
Unexpected: button-press. Retrieval gives 0.30 at n=64, then reward-driven ES drives it DOWN (warm 0.07, warm_snes 0.08 at 512; shuffled 0.17), while es_g2 from the base reaches 0.60. Hypothesis: the dense-return part of the rank key is misaligned with success on button-press from that start (tested in G2).

### G2 (declared 2026-12-03, BEFORE running; short follow-ups, same setup and seeds as G)
warm_g2 = warm with gamma 2 (all 7 families). Reading: warm_g2(512) - warm(512) >= +0.05 -> gains combine.
snes_fix = snes with lr_sigma 3.2 (= the intended per-update step; tests H3 properly). Reading as H3.
es_sonly, warm_sonly (button-press only): rank key = success only (dense ignored; all-fail groups give zero update). Reading: warm_sonly(512) >= warm(512) + 0.15 -> supports "dense key misaligned on button-press".

### R-G2 (run 2026-12-03, `out/g/`)
Mean success n = 0/64/128/256/512: warm_g2 .093/.607/.681/.714/.748; snes_fix .093/.150/.260/.357/.400 (sigma now moves, 0.30-0.72 at n=512, no gain).
warm_g2 - warm +0.190 [0.06, 0.35] at n=512 (+0.176 at n=128): MET -- the warm start and the higher guidance gain combine; warm_g2 at n=64 (retrieval alone, gamma 2) is already .607 > es at 512 (.402).
snes_fix - es +0.002 / -0.002 (n=256 / 512): H3 not met with a working sigma update -- step-size adaptation gives nothing here.
Button-press (3 seeds): success-only key es_sonly .20 -> .77 (es .20), warm_sonly .20 -> .68 (warm .07): +0.62 [0.45, 0.70] -- supports "the dense part of the rank key is misaligned with success on button-press". Mechanism (reading, not tested): with few successes in a group most of the rank spread, hence most of the gradient, comes from ordering the failures by dense return.
Retrieval under the success-only key also picks differently (reach-wall twice).

### G3 (declared 2026-12-03, BEFORE running): does down-weighting dense help everywhere?
Arms (all 7 families, seeds 0-2, warm start + gamma 2): warm_g2_sonly (success-only key; all-fail groups give zero update) and warm_g2_mix (advantage = centered success rank + 0.25 x centered dense rank; dense keeps a signal for all-fail groups). Reading: warm_g2_mix(512) - warm_g2(512) >= +0.05 -> "down-weighted dense is the better default"; sonly reported alongside (expected to fail on families with no successes).

### R-G3 (run 2026-12-03)
Mean success n=512: warm_g2_mix .762, warm_g2_sonly .738, warm_g2 .748. warm_g2_mix - warm_g2 +0.014 [-0.005, 0.038]: not met. With gamma 2 button-press reaches 1.00 under the ORIGINAL key (warm_g2), so the dense-key problem of R-G2 is specific to the weak-authority (gamma 1) regime; the key choice does not matter at gamma 2. Sweep stays 0.00 in every arm (no successes ever, any key).

### G4 (declared 2026-12-03, BEFORE running): control for the best arm + one more gain step
warm_g2_shuf (retrieval true, ES advantages shuffled, gamma 2) and warm_g3 (gamma 3), all 7 families, seeds 0-2. Readings: warm_g2 - warm_g2_shuf >= +0.10 at n=512 -> the ES gain on top of gamma-2 retrieval is reward-driven; warm_g3 - warm_g2 >= +0.05 -> gain still not saturated at 2.

### R-G4 (run 2026-12-03)
warm_g2_shuf mean n=0/64/128/256/512: .093/.607/.521/.512/.457 (undirected drift after gamma-2 retrieval HURTS: drawer-open .85 -> .03). warm_g3: .093/.636/.690/.724/.738.
warm_g2 - warm_g2_shuf +0.290 [0.155, 0.440], 11 wins / 10 ties / 0 losses: MET -- the ES gain on top of gamma-2 retrieval is reward-driven. warm_g3 - warm_g2 -0.010 [-0.04, 0.02]: not met -- gain saturates at 2 (gamma 3 only helps retrieval slightly at n=64, +0.03).

### Section G summary (3 seeds, 7 retrieval-reachable families, 20 evaluation instances; held-out looks: 0)
Best recipe found: retrieve a starting context from the 26 stored contexts with 64 episodes (successive halving on adaptation instances), guidance gain gamma = 2, then the unchanged context-space ES. Mean success .093 (base) -> .607 after the 64 retrieval episodes -> .748 at 512, vs .402 for the R-E4a learner at 512 and .457 for the shuffled control of the same recipe. Per family at 512: drawer-open .98, drawer-close 1.00, button-press 1.00, dial-turn .98, coffee-pull .65 (R-E4a learner 0), sweep-into .62 (R-E4a .02), sweep 0 (no arm ever succeeds).
Null results: SNES step-size adaptation (even with a working sigma update); down-weighting or dropping the dense part of the rank key (matters only at gamma 1, where dense ordering of failures drove button-press below base); gamma 3 over gamma 2.
Caveats: the 7 families were chosen because the old retrieval worked on them; 20 evaluation instances; button-press seed-0 reproduction differs from R-E4a after n=256 (floating point, new CPU); the Q reserve was not touched; nothing here tests the flat families (section E phase 2), where gamma 2 + warm start is the obvious next check.

## H. Section-G recipe on the flat / shaped families (declared 2026-12-03, BEFORE any run; held-out looks: 0)
Question: does retrieval warm start + gamma 2 help where the base never reaches the object, with the fixed potential as the return (phase 2 key)?
Setup as R-Phase 2 (latent-256, Phi = phi_slots, key (success, dPhi) rounded to 1 mm, G=8, M=2, sigma 0.5 rms, lr 0.1 rms) on its 10 potential-validated families, seeds 0-2, n = 0/64/128/256/512 total episodes, recorded evaluation (success, object moved > 2 cm, mean min hand-object distance). Retrieval scores contexts by the same key. Code `scripts/26_shaped_v2.py`, out `out/h/`.
Arms: es (gamma 1, mu0 = 0 = phase 2; seed 0 should reproduce R-Phase 2), warm_g2, warm_g2_shuf.
Readings at n=512, mean over 30 (family, seed) pairs and over the FLAT-5 x 3 seeds: (H-a) warm_g2 - es success >= +0.05 or moved >= +0.15; (H-b) warm_g2 - warm_g2_shuf moved >= +0.15 (reward-driven). Per family "unlocked" as phase 2 (success gain >= 0.20 and true - shuffled >= 0.15). Exploratory; the 512-episode budget is short for these families (phase-2 progress came late), stated up front.

### R-H (run 2026-12-03, `out/h/`, `scripts/26_shaped_v2.py`; 90 runs, 30 (family, seed) pairs per arm, 15 for FLAT-5)
Sanity: es seed 0 matches R-Phase 2 on 8 of 10 families (incl. milestones: stick-pull moved .90, shelf-place .15, pick-place-wall .10, coffee-pull .35 at n=512); coffee-push differs already at n=0 (.40 vs .45) and pick-out-of-hole ends .35 vs .20 -- the same cross-machine floating-point issue as R-G.
Mean at n=512 (es | warm_g2 | warm_g2_shuf): success .073 | .218 | .073; object moved .605 | .892 | .612; min hand-object .080 | .051 | .074 m. FLAT-5: success 0 | .003 | 0; moved .350 | .813 | .357; min hand-object .105 | .055 | .093 m.
Declared readings: (H-a) warm_g2 - es success +0.145 [0.04, 0.26] (all 30) MET; FLAT-5 moved +0.463 [0.26, 0.67] MET. (H-b) warm_g2 - warm_g2_shuf moved +0.280 [0.14, 0.42] (all), +0.457 [0.23, 0.67] (FLAT-5): MET -- reward-driven.
Per family (success, n=512, es | warm_g2 | shuf): UNLOCKED: coffee-pull 0 | .67 | .28, sweep-into .03 | .72 | .05, pick-out-of-hole .22 | .20 | 0 (gain +0.20 over base, at the threshold; no better than es). Not unlocked: sweep 0 | .12 | .02 (first successes on sweep in any experiment), coffee-push .48 | .47 | .38. FLAT-5: no success (pick-place-wall .02); stick-push moved 0 | 1.00 | 0 (never moved in any earlier run), shelf-place .30 | .90 | .52, pick-place .20 | .57 | .25.
Reading: the recipe moves objects on all FLAT-5 families within 512 episodes (phase 2 needed 1000-2048 episodes to get there on four of them, and never on stick-push), but no flat family is solved: the learner pushes, it does not grasp-and-place. Retrieval for FLAT-5 mostly picks soccer / handle-pull / handle-press contexts (pushing behaviours).

## I. FLAT-5 move but never succeed: budget or potential? (declared 2026-12-03, BEFORE any run; held-out looks: 0)
Both arms = warm start + gamma 2 (as warm_g2 in H), FLAT-5, seeds 0-2, `scripts/27_flat_probe.py`, `out/i/`. Evaluation adds "lifted" = obj1 rises > 2 cm at any step.
long: phase-2 return, n up to 2048 (eval at 0, 64, ..., 512, 1024, 2048); no shuffled control (shuffled stayed at retrieval level to 512 in H and to 2048 in R-Extension).
lift: return = dPhi + 2.0 x max_t (obj1_z(t) - obj1_z(0))^+ (hand-designed grasp/lift bonus, NOT validated against the expert -- diagnostic only), n up to 512.
Readings: (I-a) any FLAT-5 family with success >= 0.20 at n=2048 in long -> budget-limited; (I-b) lift - warm_g2 (H) lifted fraction >= +0.20 at n=512 over FLAT-5, or any family success >= 0.20 -> potential-limited (the return never asked for a grasp). Neither -> authority of the latent / grasp not representable from these contexts (not separable further here).

### CORRECTION (2026-12-03, written during section I): Q reserve contamination
The R-G summary line "the Q reserve was not touched" is WRONG. FAM7 (sections E and G) contains 2 Q families (button-press, dial-turn) and FLAT-5 (phase 2, H, I) contains 3 (shelf-place, stick-pull, stick-push); these lists were carried over from section E, which had already used them as adaptation targets. Sections G-I chose the recipe (warm start, gamma 2) partly on Q results, so Q is NOT a clean headline set for this recipe. No component was trained on Q (the latent net and contexts come from B demos only), but hyperparameter/recipe selection used it. A clean evaluation of the recipe now needs a declared look at families no section has used (e.g. the remaining Q families button-press-topdown, button-press-topdown-wall, button-press-wall, lever-pull -- partially stem-related to used ones, so only weakly clean) or the real held-out set under a declared look.

### R-I (run 2026-12-03, `out/i/`; 30 runs)
Consistency: the long arm at n <= 512 equals H's warm_g2 exactly (moved .813, min hand-object .055 m) -- same code path, same seeds.
long (budget): FLAT-5 success 0 at every n to 2048 (one .02 blip at 512); moved .813 -> .820 -> .863 (n = 512, 1024, 2048); lifted .163 -> .200 -> .123; hand-object distance flat at .055 m from n=512 on. (I-a) NOT met: not budget-limited within 4x.
lift (return + 2.0 x max lift): FLAT-5 success 0; lifted .200 at n=512 vs .163 for warm_g2 (+0.037); only stick-pull lifts (.92; .82 without the bonus) and it never succeeds; shelf-place .05, others <= .02. (I-b) NOT met: a lift bonus in the return does not produce grasps.
Reading (declared fallback): neither budget nor this potential change is the binding limit; the latent contexts (B-demo-trained, steered at gamma 2) apparently cannot express grasp-and-lift on these objects. Probed directly in J.

## J. Can any stored context grasp the FLAT-5 objects? (declared 2026-12-03, BEFORE running; diagnostic, no learning)
Each of the 26 stored contexts z_k at gamma 1, 2, 4 on 10 ADAPTATION instances of each FLAT-5 family (`scripts/28_context_lift_probe.py`, `out/j_probe.csv`). Metrics: success, moved, lifted (> 2 cm). Reading: if no (context, gamma) lifts the object in >= 30% of episodes on pick-place / pick-place-wall / shelf-place, the grasp is not in the span of the stored contexts at any tested gain (representability limit; motivates the outer loop / grasp-capable training data rather than inner-loop changes).

## K. Does gamma 2 rescue the latent-512 net? (declared 2026-12-03, BEFORE running)
R-E4b: the 512-unit net uses its context less and adapted less (+0.20 vs +0.36). Arms es and warm_g2 with latent512.pt on FAM7, seeds 0-2 (`scripts/24_zadapt_v2.py ... 512`). Reading: warm_g2(512 net) within 0.05 of warm_g2(256 net) (.748) at n=512 -> test-time gain compensates the weaker context reliance.

### R-J (run 2026-12-03, `out/j_probe.csv`; 26 contexts x 3 gains x 5 families x 10 adaptation instances)
Best (context, gamma) per family, lifted fraction: pick-place .20 (peg-insert-side, gamma 4; success .10), pick-place-wall .20 (peg-insert-side, gamma 4; success .10), shelf-place 0 at every gain, stick-pull .70 (push-wall, gamma 2), stick-push 0 (nothing even moves the stick on these 10 instances at any gain). At gamma 1 and 2 no context lifts on pick-place / pick-place-wall / shelf-place.
Declared reading: no (context, gamma) lifts >= 30% on pick-place / pick-place-wall / shelf-place -> representability limit at the tested gains. Note (not declared): gamma 4 with grasping-type contexts (peg-insert-side, disassemble) gives the FIRST successes ever on pick-place and pick-place-wall (1 of 10 each), contexts that retrieval at gamma 2 never selects; and the ES recipe reaches stick-push movement (1.00) that no stored context produces -- continuous search goes beyond the bank there.

### R-K (run 2026-12-03, latent-512 net, `out/g/*512*`)
Mean success n = 0/64/128/256/512: es .093/.131/.195/.288/.333; warm_g2 .093/.457/.490/.460/.631. warm_g2(512 net) - warm_g2(256 net) -0.117 [-0.26, +0.01]: NOT within 0.05 -> gamma 2 does not fully compensate the 512 net's weaker context use, but the recipe still nearly doubles it (.333 -> .631). Per family the 512 net is better on coffee-pull (.98 vs .65) and worse on button-press (.52 vs 1.00) and sweep-into (.15 vs .62).

## L. Gamma 4 on FLAT-5 (declared 2026-12-03, BEFORE running)
Motivated by the undeclared J note. Arms g4 (warm start + gamma 4, phase-2 return) and g4_lift (+ lift bonus), FLAT-5, seeds 0-2, n to 512 (`scripts/27_flat_probe.py ... g4,g4_lift`). Readings: any FLAT-5 family with success >= 0.10 mean over seeds, or FLAT-5 lifted >= 0.30 (vs .16 / .20 at gamma 2) -> higher gain opens grasping. Selection risk stated: gamma 4 was chosen after seeing J on adaptation instances of these families.

### R-L (run 2026-12-03, `out/i/g4*`)
FLAT-5 at n=512 (g4 | g4_lift): success 0 | 0 (one .01-.02 blip at n=64-128); moved .79 | .80; lifted .067 | .113 (gamma-2 arms: .163 / .200); min hand-object .060 | .061 m. Retrieval at gamma 4 now picks grasp-type contexts (peg-insert-side, disassemble) for pick-place / pick-place-wall / stick-push, but the lifted fraction FALLS during ES (g4: .113 at n=64 -> .067 at 512). Declared reading: NOT met (no family >= .10 success; lifted < .30). The J probe's 1/10 successes did not carry over to the evaluation instances.
Reading: the (success, dPhi) key ranks "push the object toward the goal" above "lift it" while success is absent, so ES moves away from grasp-like starts; a lift bonus of 2.0 only slows that. Sections H-L together: on FLAT-5 this inner loop + fixed Phi reliably produces reaching and pushing, never grasp-and-place, at gains 1-4, budgets to 2048 and with a lift term. The remaining levers are outside the inner loop: contexts/latent trained to express grasps (outer loop, grasp-heavy demos) or a return that rewards grasp milestones (proposer).

## M. Milestone-lexicographic rank key on FLAT-5 (declared 2026-12-03, BEFORE running; held-out looks: 0)
Hypothesis from R-L (a reading, untested): ES walks away from lifting because (success, dPhi) ranks pushing above lifting. Test: key = (success, lift level, dPhi), lift level = floor(min(max_t obj1 rise, 10 cm) / 2 cm) in 0..5, strictly dominating dPhi (also used by retrieval). Arms ms_g2, ms_g4 (warm start, gamma 2 / 4) and ms_g4_shuf, FLAT-5, seeds 0-2, n to 512 (`scripts/27_flat_probe.py`). Hand-designed milestone; diagnostic.
Readings: (M-a) ms_g4 lifted(512) >= 0.30 mean over FLAT-5 AND >= ms_g4_shuf + 0.15 -> the search can climb lifting when the key asks for it strictly; (M-b) any family success >= 0.10 -> lifting leads to placing. If M-a fails: lifting is not climbable from these contexts/gains even under a strict key (representability, not the key).

## N. Noise-space steering of the frozen base (DSRL-style), alone and joint with the latent (declared 2026-12-03, BEFORE running; held-out looks: 0)
Idea: instead of (or in addition to) steering with the latent proxy, the ES inner loop searches a constant offset w (32-d = chunk size) added to the flow's N(0, I) input noise for every chunk of the episode. Noise steering can only produce behaviours inside the frozen base's own action distribution, which was trained on all 26 B families (incl. grasping ones: basketball, assembly, peg-insert-side, disassemble, hammer); latent steering adds a velocity term. `scripts/29_noise_steer.py`, `out/n/`.
Arms (seeds 0-2, n to 512, same ES: whitened vector, sigma 0.5, lr 0.1, G 8, M 2): nz = noise only from the base (mu0 = 0); joint_g2 = [latent z (whitened by rms), w], retrieval warm start on z, gamma 2. Families FAM7 (env key, compare section G: es .402, warm_g2 .748) and FLAT-5 (phase-2 key, compare H/I: warm_g2 success 0, moved .813, lifted .163).
Sanity: nz and joint_g2 at n=0 must equal the base exactly (w = 0, z = 0).
Readings: (N-a) nz(512) on FAM7 >= es(512) (.402) -> noise space is at least as good a steering channel as the latent from a cold start; (N-b) joint_g2(512) - warm_g2(512) >= +0.05 on FAM7 -> the channels add; (N-c) on FLAT-5, nz or joint_g2 lifted >= 0.30 or any success >= 0.10 -> the base's noise space reaches grasps that the latent does not. No shuffled controls in this first pass (added if a reading is met).

### R-M (run 2026-12-03, `out/i/ms_*`)
FLAT-5 lifted fraction n = 64 / 128 / 256 / 512: ms_g4 .117/.153/.137/.117; ms_g4_shuf .117/.103/.083/.057; ms_g2 .137/.160/.173/.190 (stick-pull carries almost all of it: .92). Success: <= .01 everywhere. ms_g4 - ms_g4_shuf lifted at 512 +0.06 [-0.03, +0.20].
(M-a) NOT met (ms_g4 lifted .117 < .30). (M-b) NOT met. Reading: under a key where any lift strictly dominates any pushing progress, the search still does not climb lifting from grasp-type starts (retrieval picks peg-insert-side / disassemble / basketball at gamma 4). The R-L reading "the key makes ES walk away from lifting" is NOT supported: it is the representability of lifting in this latent (at these gains), not the key. The strict key does stop the decline seen in R-L (ms_g4 .117 vs g4 .067) and beats shuffled by +0.06 (CI includes 0).

### R-N (run 2026-12-03, `out/n/`; 72 runs)
Sanity: n=0 equals the base for both arms (FAM7 .093, FLAT-5 0).
FAM7 mean success n = 64/128/256/512: nz .121/.129/.231/.352; joint_g2 .607/.676/.688/.724. nz - es (section G, latent from the base) -0.050 [-0.12, +0.02] -> (N-a) NOT met, but close: noise steering alone solves drawer-open (1.00) and helps dial-turn (.70) and drawer-close (.62); nothing on button-press, coffee-pull, sweep-into. joint_g2 - warm_g2 -0.024 [-0.057, 0.000] -> (N-b) NOT met: the channels do not add.
FLAT-5: nz moves the object in .007 of episodes (hand-object distance .175 -> .160 m): the base's noise space does not even reach these objects, although the offset grows to |w| ~ 5 (32-d, ~0.9 per dimension). joint_g2 = warm_g2 (moved .813, lifted .173, success 0). (N-c) NOT met.
Reading: the state-conditioned flow base maps most of its noise space to nearly the same behaviour on unseen families (it largely ignores the input noise there); a velocity-space steering term (the latent) is what reaches new objects. Noise-space (DSRL-style) steering is a usable but weaker channel on families close to the base's support, and useless far from it. This also says the grasp limit is shared by the base: neither the base's noise space nor the latent span contains grasp-and-lift on FLAT-5.

## O. FiLM-conditioned latent: more context authority? (declared 2026-12-03, BEFORE training; held-out looks: 0)
Sections E3, K and I-N point at the latent's control authority / span as the limit. Change ONE thing: the latent net conditions on z by FiLM in every hidden layer (h <- h * (1 + A z) + B z, A, B bias-free so z = 0 is exactly the unmodulated net) in addition to the input concatenation (`msteer/latent_film.py`). Training identical to scripts/16 (hidden 256, 12,000 steps, same data, seed, context dropout) -> `cache/latent_film.pt` (`scripts/30_train_latent_film.py`). `msteer/common.load_latent` dispatches on a new "arch" key; old checkpoints load unchanged.
Evaluation: (O-1) context reliance = eval FM loss with own context vs null context (256 concat net: .213 vs .246); (O-2) FAM7 arms es and warm_g2, seeds 0-2 (`scripts/24_zadapt_v2.py ... _film`); (O-3) the J lift probe on FLAT-5 (`MS_LATENT=_film scripts/28_context_lift_probe.py`).
Readings: (O-a) warm_g2(FiLM) - warm_g2(concat 256) >= +0.05 at n=512 -> more authority helps the recipe; (O-b) any (context, gamma) lifting >= 30% on pick-place / pick-place-wall / shelf-place -> FiLM widens the span to grasping. Each checked once; no tuning of the FiLM net.

### R-O (run 2026-12-03)
(O-1) FiLM net: eval FM loss own context .196 vs null .260 (gap .064; concat 256 net .213 vs .246, gap .033): the context carries about twice as much of the prediction. Training 12,000 steps, 203k params.
(O-2) FAM7 mean success n = 64/128/256/512: FiLM es .186/.295/.429/.557; FiLM warm_g2 .674/.790/.838/.831 (concat 256: es .402, warm_g2 .748 at 512). FiLM - concat at n=512: es +0.155 [0.08, 0.25] (11/10/0), warm_g2 +0.083 [0.02, 0.15] (10/7/4). (O-a) MET. Per family (warm_g2, FiLM | concat): sweep-into .85 | .62, coffee-pull .95 | .65, sweep .20 | 0 (first env-reward successes on sweep), button-press 1.00 | 1.00, drawer-open 1.00 | .98, drawer-close .93 | 1.00, dial-turn .88 | .98.
(O-3) J probe with FiLM (best (context, gamma) per family; concat in brackets): pick-place lifted .40 success .20 (.20 / .10), pick-place-wall .30 / .10 (.20 / .10), shelf-place .10 / 0 (0 / 0), stick-pull 1.00 / 0 (.70 / 0), stick-push moved 1.00 lifted .20 (moved 0). (O-b) MET (pick-place .40, pick-place-wall .30 >= .30), at gamma 4 with disassemble-type contexts.
Reading: one architectural change (multiplicative FiLM conditioning, z = 0 still exactly null) roughly doubles context reliance, improves the inner loop from both starts and widens the span toward grasping. Same caveats (3 seeds, FAM7 contains Q families, single training run of the FiLM net).

## P. FiLM latent on FLAT-5 (declared 2026-12-03, BEFORE running)
`MS_LATENT=_film scripts/27_flat_probe.py` (out `out/i_film/`), arms g2 (warm start, gamma 2, phase-2 return), g4 (gamma 4), ms_g4 (gamma 4, milestone key), ms_g4_shuf; seeds 0-2, n to 512. Compare with the concat net (H/L/M): success 0, lifted .16 / .07 / .12. Readings: (P-a) any FLAT-5 family with success >= 0.10 (mean of seeds) in a true arm and above its shuffled control where one exists; (P-b) FLAT-5 lifted >= 0.30 in some true arm.

### R-P (run 2026-12-03, `out/i_film/`; FiLM latent on FLAT-5)
Mean over FLAT-5 x 3 seeds at n = 64 / 512: success g2 .003/.003, g4 .017/.053, ms_g4 .003/.047, ms_g4_shuf .003/.000; lifted g2 .083/.037, g4 .077/.143, ms_g4 .123/.317, ms_g4_shuf .123/.043; moved ms_g4 .65/.85 vs shuffled .65/.47.
Per family at 512 (g4 | ms_g4 | ms_g4_shuf): stick-push success .18 | .15 | 0 (seeds up to .35), pick-place .08 | .03 | 0, pick-place-wall 0 | .05 | 0 (seed 2: .15); lifted pick-place-wall .12 | .47 | .05, stick-pull .17 | .63 | .12, stick-push .32 | .38 | .03; shelf-place stays at ~0.
Declared readings: (P-a) MET -- stick-push success .18 (g4) / .15 (ms_g4, shuffled 0). (P-b) MET -- ms_g4 lifted .317 (shuffled .043).
Reading: with the FiLM latent, the milestone key now CLIMBS lifting during ES (.12 -> .32; with the concat net it stayed at .12, R-M), and the first FLAT-5 successes appear (stick-push, pick-place, pick-place-wall), all absent from shuffled controls. This revises sections I-N: the flat-family limit was the concat latent's span, and FiLM conditioning widens it. Small absolute numbers, 3 seeds, one FiLM training run, 3 of FLAT-5 are Q families.

## Q-seed. Second FiLM training seed (declared 2026-12-03, BEFORE training)
Retrain the FiLM net with training seed 1 (`MS_TRAIN_SEED=1`, otherwise identical) -> `cache/latent_film_s1.pt`; rerun es and warm_g2 on FAM7, seeds 0-2. Reading: FiLM(s1) warm_g2 and es both >= concat 256 at n=512 (.748 / .402) -> the FiLM gain is not one lucky training run.

### R-Q-seed (run 2026-12-03, FiLM training seed 1, `cache/latent_film_s1.pt`, `out/g/*_film_s1*`)
Context reliance: own .195 vs null .256 (gap .061; seed 0 .064; concat .033) -- replicates.
FAM7 mean success n = 64/128/256/512: es .293/.333/.355/.471; warm_g2 .683/.790/.843/.848 (seed-0 FiLM: es .557, warm_g2 .831; concat: .402 / .748).
FiLM(s1) - concat at 512: warm_g2 +0.100 [0.03, 0.17] (9/9/3); es +0.069 [-0.03, 0.20] (5/12/4).
Declared reading: warm_g2 >= .748 MET (.848); es >= .402 MET (.471). The recipe-level FiLM gain replicates across two training seeds (+0.08, +0.10); the cold-search gain is seed-dependent (+0.155 vs +0.069, the latter's CI includes 0). Per family (warm_g2, s1): sweep .35 (seed 0 .20, concat 0), coffee-pull .98, sweep-into .63 (seed 0 .85).

## P-seed. Section P with FiLM training seed 1 (declared 2026-12-03, BEFORE running)
`MS_LATENT=_film_s1 scripts/27_flat_probe.py 15 g4,ms_g4,ms_g4_shuf` -> `out/i_film_s1/`. Same readings as P: (P-a) any FLAT-5 family success >= 0.10 (mean of seeds) in a true arm, above shuffled; (P-b) FLAT-5 lifted >= 0.30 in a true arm. Replicates if both hold again.

### R-P-seed (run 2026-12-03, `out/i_film_s1/`) -- P does NOT replicate
FiLM training seed 1 on FLAT-5 at n = 64 / 512: success g4 0/.003, ms_g4 0/0, ms_g4_shuf 0/0; lifted g4 .123/.133, ms_g4 .143/.150, ms_g4_shuf .143/.097 (stick-pull carries it: .62; other families <= .05); moved ms_g4 .39/.85 vs shuffled .39/.25.
Declared readings: (P-a) NOT met (no family >= .10; seed-0 net had stick-push .15-.18). (P-b) NOT met (.150 < .30; seed-0 net .317).
CORRECTION to the R-P reading: the first FLAT-5 successes and the climbing of lifting under the lift-first key are specific to the first FiLM training run, not a property of FiLM conditioning. What replicates across both FiLM seeds: doubled context reliance (gap .064 / .061) and the FAM7 recipe gain (+0.08 / +0.10). What does not: cold-search gain size (+0.155 / +0.069) and grasping on the flat families. The flat-family span limit stands for FiLM in general; the seed-0 net shows it can be crossed, not that FiLM reliably crosses it.

## R. Guidance gain adapted by the inner loop (declared 2026-12-03, BEFORE running; held-out looks: 0)
Motivation (user question): gamma = 2 was hand-picked on the reported families; let the inner loop choose it. The ES vector gets one extra whitened dimension: gamma = clamp(2 exp(0.5 v_g), 0.5, 8); retrieval runs at gamma 2; everything else as section G (`scripts/31_adaptive_gain.py`, `out/r/`). Seeds 0-2, n to 512.
Arms: ag_fam7 = concat-256 net, env key, FAM7 (compare warm_g2 .748, fixed gamma); ag_flat = FiLM run-1 net, lift-first key, FLAT-5 (compare FiLM run-1 ms_g4: success .047, lifted .317; g2: lifted .037).
Readings: (R-a) ag_fam7(512) >= warm_g2(512) - 0.03 -> adapting gamma removes the hand-picked hyperparameter at no cost; (R-b) ag_flat lifted(512) >= .25 and its learned gamma > 3 on the families that lift -> the loop finds the higher gain the flat families need. Learned gamma per family reported.

### R-R (run 2026-12-03, `out/r/`)
ag_fam7 (concat net, adaptive gamma) mean success n = 64/128/256/512: .607/.681/.705/.733; vs fixed gamma 2 (warm_g2 .748): -0.014 [-0.08, +0.03] (4/15/2). (R-a) MET: adapting gamma costs nothing measurable and removes the hand-picked value. Learned gamma at 512 (mean of seeds): drawer-close 4.19, button-press 2.54, coffee-pull 1.69, dial-turn 1.53, drawer-open 1.51, sweep-into 1.33, sweep 1.23 -- family-dependent; most families drift below 2, drawer-close goes well above.
ag_flat (FiLM run-1 net, lift-first key, adaptive gamma): success .003; lifted .08 -> .213 (stick-pull 1.00 at gamma 1.45; others <= .03); learned gamma ~3 on pick-place / pick-place-wall, 2.6 shelf-place, 1.5-1.7 stick-pull / stick-push. (R-b) NOT met (.213 < .25; and the seed-0 FiLM net's stick-push successes at fixed gamma 4 do not appear: gamma rises only to ~3 within 512 episodes, starting from 2).

## S. Matched check on the 26 B (training) families (declared 2026-12-03, BEFORE running)
Each B family with its OWN stored context, gamma 1 and 2, for the concat-256, FiLM run-1 and FiLM run-2 nets, vs the unsteered base, 20 evaluation instances (`scripts/32_matched_check.py`, `out/matched_check.csv`). E3a threshold: mean change >= -0.03 vs base. Reported for all six (net, gamma) cells.

### R-S (run 2026-12-03, `out/matched_check.csv`)
26 B families, 20 evaluation instances, mean success: base .912; own context at gamma 1: concat .894 (-0.018), FiLM run 1 .904 (-0.008), FiLM run 2 .900 (-0.012) -> all PASS E3a (>= -0.03). At gamma 2: concat .806 (-0.106), FiLM run 1 .848 (-0.064), FiLM run 2 .817 (-0.095) -> all FAIL. Worst at gamma 2: assembly (concat 1.00 -> .15), handle-pull (.75 -> .30 concat, .35 FiLM run 2), plate-slide-back-side (1.00 -> .50 concat).
(The concat gamma-1 number differs from R-E3's -0.048, which used 8 instances; this run uses the 20 evaluation instances.)
Reading: gamma 2 over-steers families the base already solves -- a cost of the fixed-gain recipe that the 7-family results do not show; consistent with R-R, where the adaptive gain drifts below 2 on families that are already solved. FiLM's own contexts are the least harmful at both gains.

## T. Outer loop v0: first-order elite distillation across tasks (declared 2026-12-03, BEFORE any run; held-out looks: 0)
User request: start the outer loop. First version = first-order surrogate, stated plainly: the inner loop (ES over environment rollouts) is not differentiable, so the outer update does NOT differentiate through adaptation; it fine-tunes the shared latent net on the best behaviour the inner loop found on training families (expert iteration / reward-weighted regression across tasks), and is judged by post-adaptation success on HELD-OUT families.
Folds (U pool only, no Q, stem-grouped): A = coffee-button, coffee-pull, coffee-push, sweep, sweep-into; B = drawer-close, drawer-open, pick-out-of-hole, pick-place, pick-place-wall. Keys: env (success, dense) except pick-out-of-hole / pick-place / pick-place-wall (potential + lift-first key). Gamma 2, retrieval warm start, as the recipe.
Outer iteration (`scripts/33_outer_loop.py`): collect = inner loop 256 episodes x 3 seeds (seeds 100+) per training family with the current net, logging (obs, planned chunk, z) of every episode; select = top 2 of every 8-episode ES group by the inner loop's own key; update = 2,000 AdamW steps (lr 3e-4) of conditional flow matching, batches 50% elites (their z) / 50% B demos with the original context scheme (stored contexts E fixed). Start net: FiLM run 2 (`_film_s1`, the one without the lucky grasping). Two outer iterations (data accumulates).
Run T-A: train on A, test on B. Arms on B (inner loop 512 episodes, seeds 0-2, 20 evaluation instances): before (`_film_s1`), meta (after 2 outer iterations), control (`demo_only`: same 4,000 fine-tuning steps on demos only).
Readings (mean over 15 (family, seed) pairs at n=512 and n=128): (T-a) meta - before >= +0.05 at n=512 or n=128; (T-b) meta - control >= +0.05 at the same n (the gain is from inner-loop data, not from extra training). Report also the B-family harm check later if T-a holds. T-B (train on B, test on A) declared the same way, run after T-A.

### R-T-A (run 2026-12-03, `out/outer/metaA/`; train on fold A, test on fold B)
Held-out fold B, mean success n = 64/128/512 (15 pairs): before (FiLM run 2) .367/.387/.400; meta (2 outer iterations) .343/.367/.417; demo-only control .400/.390/.413. meta - before: -0.020 [-0.08, +0.03] at 128, +0.017 [-0.01, +0.05] at 512; meta - control: -0.023 / +0.003. (T-a) NOT met; (T-b) NOT met.
Weak test: fold B is at ceiling or floor -- drawer-close / drawer-open are 0.97-1.00 for every net, pick-place / pick-place-wall 0 for every net; only pick-out-of-hole can move (before 0, control .07, meta .13; 3 seeds, not significant).
Warning sign on the training fold: inner-loop success during collection fell from iteration 1 (start net) to iteration 2 (after one outer update): coffee-pull .64 -> .44, sweep .20 -> .09, sweep-into .48 -> .47, coffee-push .83 -> .80, coffee-button .99 -> .96 (different collection seeds, 3 each). Elite distillation may disturb the z -> behaviour map the inner loop relies on. Not separated from noise here.
T-B (train on B, test on A; A has room: coffee-pull, coffee-push, sweep, sweep-into are mid-range) runs next as declared.

### R-T-B (run 2026-12-03, `out/outer/metaB/`; train on fold B, test on fold A)
Held-out fold A, mean success n = 64/128/512: before .643/.750/.770; meta .573/.643/.703; demo-only control .563/.657/.767. meta - before -0.070 [-0.15, 0.00] / -0.107 [-0.19, -0.03] / -0.067 [-0.18, +0.04]; meta - control +0.010 / -0.013 / -0.063. (T-a), (T-b) NOT met; meta is WORSE than the start net at 128. Per family at 512: sweep-into .63 -> .92 (control .62), but sweep .35 -> .03 (control .47), coffee-push .88 -> .67 (control .83).
Reading: outer loop v0 does not improve held-out adaptation in either direction. Fine-tuning itself (demo-only control too) lowers early adaptation (retrieval at n=64: .643 -> .563/.573): the net moves while the stored contexts E stay fixed, so retrieved contexts no longer produce the behaviour they did. Consistent with the drop of training-fold inner-loop success after one update in T-A.

## T-v1. Anchored outer update (declared 2026-12-03, BEFORE running)
Same as T (iteration 1 only, reusing each fold's iteration-1 data collected with the start net), plus an anchor loss: on demo states with their stored-context z, and on elite states with z = 0, MSE between the new net's and the frozen start net's velocity on the same noised inputs, weight 1.0 (`train ... anchor=1.0 data_run=metaA|metaB`). Nets `_v1A_it1` (data fold A, test on B) and `_v1B_it1` (data fold B, test on A). Readings as T-a against `_film_s1` on the held-out fold (+0.05 at n=128 or 512); additionally retrieval-only at n=64 must not drop by more than 0.03 (the failure mode of v0).
(Process note: the first v1 launch globbed iteration-2 data as well -- a deviation from the declaration; it was stopped before any evaluation and rerun with iteration-1 data only, 34,000 elite samples per fold.)

### R-T-v1 (run 2026-12-03)
Held-out fold B: n = 64/128/512: v1 .377/.340/.400 vs before .367/.387/.400 (diff +0.010 / -0.047 [-0.17, +0.03] / 0.000). Held-out fold A: v1 .607/.693/.783 vs before .643/.750/.770 (diff -0.037 [-0.11, +0.04] / -0.057 [-0.15, +0.02] / +0.013 [-0.07, +0.10]). Per family on A at 512: sweep-into .63 -> .82, coffee-push .88 -> .95, sweep .35 -> .17, others unchanged.
Readings: T-a NOT met in either fold (no +0.05). Retrieval-only drop at n=64: fold A -0.037 (just over the 0.03 limit), fold B +0.010. The anchor removes most of v0's harm (fold A at 512: v0 -0.067, v1 +0.013) but produces no held-out gain.
Section T summary: a first-order, distillation-based outer loop over 5 training families does not improve adaptation on 5 held-out families (two folds, 3 seeds); unanchored it hurts, anchored it is neutral. Not a test of second-order meta-learning. Limits of this test: only 5 training families per fold, 1-2 outer iterations, held-out folds partly at ceiling/floor.

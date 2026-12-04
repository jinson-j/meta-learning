# meta-steer

Test-time learning on Meta-World ML45 held-out families. Staged design:

1. a **frozen base flow-matching policy** (action chunks, state obs, no task id) trained on demos of 26 "base" families,
2. **PPS-style proxy steering**: `v = v_base + g * (v_task - v_ref)` inside the Euler denoising loop, with a per-family task-proxy bank,
3. a **test-time inner loop** that updates the task proxy from a group of episodes (critic-free, group-relative),
4. (not built yet) a **learned reward proposer** and a **learned gate over the bank**, meta-trained with rotating subsets of the 45 train families.

Everything here is CPU-only and small on purpose: it is a set of go/no-go probes for the design, run before scaling. **Read `exp_log.md` first** (protocol, every threshold declared before its run, every result including the negative ones) and `REFERENCES.md` (module -> concept it is grounded in -> what is ours).

## Quickstart
```
pip install -r requirements.txt          # versions used; CPU torch is enough
python scripts/00_smoke.py               # ~1 min; checks goal visibility, experts, splits, base policy
```
Checkpoints (`cache/base.pt`, `cache/proxies.pt`), demos (`data/`) and all result CSVs (`out/`) are included, so every analysis script can be re-run without regenerating data. Run two processes at most on a 2-core box and set `MS_THREADS=1` for each (otherwise thread oversubscription made evaluation ~10x slower).

## Pipeline (scripts/, in order)
| script | what it does | ~time (2 CPUs) |
|---|---|---|
| `01_collect_demos.py` | scripted-expert demos on the 26 base families (noise-injected execution, clean labels) | 2 min |
| `02_train_base.py` | base flow policy (0.6M params, 16k steps) | 3 min |
| `03_eval_base.py` | zero-adaptation success on all 45 families, 20 fixed instances each | 3 min |
| `04_train_proxies.py` | reference proxy + 26 per-family task proxies (54.6k params each) | 2 min |
| `05_steer_checks.py` | matched-family steering sanity; bank-transfer matrix (26 proxies x 19 unseen families) | 10 min |
| `06_transfer_holdout.py` | removes the best-of-26 selection bias from the matrix | 5 min |
| `07_oracle_ceiling.py` | inner loop with Meta-World's dense reward (tune / final) | 20 min |
| `08_update_grid.py` | 8 update-rule variants on covered families (positive control) | 28 min |
| `09_bandit_retrieval.py` | choose a proxy with 16/32/64 selection episodes | 25 min |
| `10_fixed_proxy_control.py` | one fixed proxy for every target (no selection) | 2 min |
| `11_premise_rl.py` | 512-episode inner-loop run on the 8 families retrieval cannot reach | 40 min |
| `12_warmstart.py` | inner loop starting from the retrieved proxy vs retrieval alone | 17 min |
`run_gate_tests.sh` runs 12 then 11.

## Code (msteer/)
`envs.py` ML45 train families, stem-grouped Q/U/B split, goal-visible observations, fixed evaluation/adaptation instance split. `flow.py` flow-matching policy and sampler (with a steering hook). `steer.py` proxy steering and bank mixing. `inner.py` the test-time update (weighting, buffer, warm start). `data.py` demo loading.

## Protocol you must keep
- **Real held-out families are never touched.** `msteer/envs.py` loads the 45 TRAIN families only; the 5 ML45 test families (bin-picking, box-close, door-lock, door-unlock, hand-insert) are not loadable from this repo. Any future look at them must be written in `exp_log.md` BEFORE it is run (looks so far: 0).
- **Splits** (`cache/splits.json`, stem-grouped so near-duplicates never straddle buckets): B = 26 base families (the only ones with demos / proxies), U = 10 pool families unseen by the base, Q = 9 reserve families no component may touch except for the final headline.
- **Declare first, then run.** Write the experiment, thresholds and verdict rule in `exp_log.md` before the run; report negative results as negative; post-hoc controls are labelled post-hoc.
- 20 fixed evaluation instances per family (shared by every condition so comparisons are paired); adaptation uses the other 30. No instance is used for both.
- No task id to any model; no expert at test time (experts are used only to make training demos); goal is visible in the observation (obs[36:39]).
- Environment fix worth knowing: Meta-World caches an observation space built while the goal is hidden and clips every `step()` observation to it, which zeroes the goal slot after the first step. `envs.reset()` drops that cache. `00_smoke.py` checks it.

## Where things stand (details and numbers: `exp_log.md`)
| question | result |
|---|---|
| Is there a gap? | Base policy: 0.91 success on base families, 0.15 on 10 unseen pool families, 0.39 on 9 reserve families (zero adaptation). |
| Does steering help? | Matched own-family proxy: +0.02 (harmless). Borrowed proxy picked by a bandit with 32 episodes: +0.23 on the 15 families with headroom (CI 0.09-0.39; random proxy +0.01). |
| ...is it per-family recognition? | Partly. One fixed proxy (handle-pull) gets +0.17 with no selection; selection adds +0.07 and 3 more families. 8 of 15 headroom families (pick-place x2, shelf-place, stick-pull/push, lever-pull, pick-out-of-hole, coffee-push) get nothing from any proxy. |
| Does the test-time update help? | From the base with the oracle dense reward: +0.03 at 16-32 episodes (declared NO-GO); update-rule grid on covered families: best +0.085 (no config passes). From a retrieved start: +0.13 over retrieval alone at 32 episodes, but a shuffled-advantage control gets +0.10, so most of that is sharpening, not reward-driven learning (declared NO-GO, narrowly). |
| Premise test: 512 episodes of the inner loop on the 8 families retrieval cannot reach | Fails: 0 of 8 families improve; in 7 of 8 not one episode succeeded. Diagnostic: on 6 of them the base never gets within 13 cm of the object and Meta-World's dense reward is ~0 with no variance, so there is no signal for any reward-weighted learner (exploration failure + flat reward). A fixed shaping signal has not been tested (see next row for why it was held back). |
| Is the update machinery buggy? Can it climb a trivially climbable return? (D1/D2, `scripts/14`, `15`, `15b`) | D1 unit audit: 17/17 checks pass (fit rule and steered sampler share conventions, weights select, only the task proxy trains, logged chunks/observations align with what was executed). D2 climb test on reach-v3 (return = ending 10 cm above where the base goes; base ends 0.099 m from that point; pass needs <= 0.05 m): FAIL for all four update-rule configs, both seeds, true same as shuffled. iid exploration noise: still fails (credit assignment per chunk). One random offset per episode: gets WORSE (0.16-0.41 m), because the state-conditioned proxy learns to cancel the base's restoring force (confirmed: steering z-shift slope +4.6 vs base restoring slope -3.1 per unit height error). So the self-sample regression learner cannot serve as the inner loop, and the fixed-shaping test was not run with it. |
| Does a context-space inner loop climb? (CAVIA-style latent proxy, `msteer/latent.py`, `msteer/zlearn.py`, `scripts/16`-`23`) | Yes where the latent can produce the behaviour. A shared flow net f(obs,x,t;z) with a null context z=0 (zero steering), steering v_base + g(f(z)-f(0)); the inner loop adapts only the mean of a Gaussian over z with group-relative (same-instance) rank advantages. Env reward, 7 families where retrieval worked, 512 episodes, 256-unit net: mean success gain +0.357 (true) vs +0.043 (shuffled), 5/7 families beat shuffled (drawer-open 0 -> 1.0, dial-turn 0.30 -> 0.95; beyond the best of the 26 stored contexts); coffee-pull, sweep, sweep-into stay 0. The 512-unit net adapts much less (+0.200; it reads the family from the observation and ignores the context). Does not match old-bank retrieval at the same episode count (+0.54). The latent net was less expressive than the old bank on the declared representability gate (borrowed-context oracle 0.66x / 0.56x of the bank). Single seed. |
| Does a fixed shaping potential unlock the flat families? (`scripts/21`-`23`) | Partly. Potential Phi = -|hand-obj1| - |obj1-goal| (- obj2 term), validated against the scripted expert on 10 of 11 families (lever-pull invalid). Used as the return of the context learner: at 512 episodes verdict PARTIAL; to 2048 episodes pick-out-of-hole 0 -> 0.50 success (shuffled 0), and pick-place, pick-place-wall, shelf-place, stick-pull go from never touching the object to hand within 5 cm and the object moved in 20-100% of episodes (shuffled: unchanged); none of them reaches success; stick-push, sweep, sweep-into show no progress. Single seed; Phi is hand-designed (a good Phi exists; learning it is not tested). |
| Not built | CAVIA outer loop (meta-training the net for adaptability over rotating subsets), learned reward proposer, learned gate for the starting context, GPU-scale training. |

## Suggested next experiments
(1) More seeds and 50 evaluation instances for the context-space results (everything above is one seed). (2) The meta-training outer loop: rotate random subsets of the 45 train families, adapt z with the true reward inside the subset, test on the rest, and train the net/contexts so that adaptation gets better (this is what should fix the control-authority problem of the demo-trained net and the weak E3 gate). (3) A learned proposer Phi in place of the fixed potential, ranked against post-adaptation return. (4) A learned gate for the starting context. (5) GPU: the simulator is CPU-bound (about 0.3-0.5 s per 200-step episode per core), so the GPU only helps network training; throughput needs many CPU cores (or vectorised envs) alongside it. Keep the shuffled-advantage control in every adaptation experiment, and run `scripts/14_audit_learner.py` and `scripts/17_latent_audit.py` after any change to the learners.

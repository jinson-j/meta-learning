# meta-steer

Test-time learning on Meta-World ML45 for families the policy was never trained on. Target gap: in-context meta-RL adapts by *recognising* a training family and fails on uncovered ones. Our answer is a **frozen flow-matching base policy that is steered at test time by a small latent context, which is learned by a critic-free, group-relative inner loop, with a learned reward proposer and a learned gate meta-trained over rotating subsets of the 45 train families.**

> **Read this first: status.** The full architecture is implemented, unit-tested and smoke-tested end to end on the real simulator at toy scale. It has **not** been run at research scale, the learned reward proposer / gate / meta-loop have **not** been shown to work on real Meta-World, and the GPU path has **never been executed** (no GPU was available). The section "What is validated" is the honest list. All results from the earlier research testbed (`msteer/`, `scripts/`, `exp_log.md`, `docs/TESTBED_README.md`) are single-seed.

## 1. Architecture and where it lives

| Piece | What it does | Code |
|---|---|---|
| **Frozen base policy** | Conditional flow matching over action chunks (H=8, execute 4), state observation incl. goal, **no task id**; trained on expert demos of the base families B only. Frozen afterwards. | `models/flow.py`, `learn/stages.py::train_base` |
| **PPS-style steering** | Inside the Euler denoising loop: `v = v_base + γ (f(obs,x,t; z) − f(obs,x,t; 0))`. `f` is a shared **latent-conditioned proxy**; `z = 0` is a learned null context (context dropout) and gets *exactly* zero steering. | `models/flow.py::sample_steered`, `models/proxy.py` |
| **Context bank** | One learned context vector per base family (auto-decoder style), row 0 = null. Warm starts and the gate choose among these. | `models/proxy.py::ContextBank`, `learn/stages.py::train_proxy` |
| **Test-time inner loop** | Critic-free, group-relative. Adapts only the *mean* of a Gaussian over contexts (CAVIA-style). A group = one task instance × G sampled contexts (antithetic pairs); advantages = centered ranks of (success, return) inside the group; Adam on the mean. | `learn/inner.py` |
| **Learned reward proposer Φ** | Small MLP over entity-relative features (hand / obj1 / obj2 / goal slots). Potential shaping `r̃ = Φ(s′) − Φ(s)`, so an episode return telescopes to `Φ(s_T) − Φ(s_0)`, plus a fixed smoothness term `−λ·mean‖a_t − a_{t−1}‖²`. | `models/proposer.py` |
| **Learned gate** | Reads `n_probe` unsteered probe episodes (initial observation + summary statistics; no env reward, no task id) → softmax over {null} + bank → warm-start context `μ0`. | `models/gate.py`, `eval/protocol.py::warm_start` |
| **Rotating meta-iterations** | Each iteration draws a random subset S_k of the meta-pool (B∪U). Inside S_k the true reward is available; the inner loop runs, Φ and the gate are updated from what happened; every `eval_every` iterations the system is tested on the remainder + reserve with budget curves. | `learn/meta.py` |
| **Held-out guard** | The 5 real held-out families are reachable only through a declare-then-consume procedure. | `data/heldout.py`, CLI `heldout-declare` / `heldout-eval` |

### What one meta-iteration does (`learn/meta.py`)
1. Draw S_k ⊂ meta-pool (`meta.n_inner` families). True reward (env dense reward + success) is legitimate *inside* S_k only.
2. For `meta.fams_per_iter` families of S_k: gate warm start → inner loop (ranked by the **true** return during the first `phi_warmup_iters` iterations, by the current **Φ** afterwards) → post-update probe group(s) around the adapted mean, scored with the true return.
3. **Φ outer update**: pairwise logistic ranking loss so that Φ's potential return orders same-instance episodes the way the true return does (episodes from all inner rounds + post-update probes).
4. **Gate outer update**: candidate contexts (null + random bank members; the family's own and same-stem contexts hidden so it looks *uncovered*) are measured on the true score; the gate is trained with a listwise KL to `softmax(score / T)` from its probe features.
5. Optional, **off by default and unvalidated**: reward-weighted flow-matching update of the proxy weights on the best episodes of each group, anchored on the null branch (`meta.proxy_update`).
6. Every `eval_every` iterations: test phase (no true reward in the loop: success + learned Φ only) on remainder + reserve, reported as budget curves (success vs episodes used).

At **test time** (reserve / held-out evaluation, `eval/protocol.py`): probe → gate warm start → inner loop ranked by (env success flag, learned-Φ return). The env's dense reward is never used. Budget accounting = probe + adaptation episodes; the 20 evaluation instances per family are measurement, not budget, and never overlap the 30 adaptation instances.

## 2. Quickstart

```bash
pip install -r requirements.txt                       # CPU torch is enough for the tests / smoke run
python -m pytest tests -q                             # 58 tests, ~2 min on 2 cores (includes real-simulator tests)
python -m metasteer.cli all --config configs/smoke.yaml   # tiny end-to-end run; the numbers it prints mean NOTHING
```

| Config | Purpose |
|---|---|
| `configs/smoke.yaml` | 3 base / 2 unseen / 2 reserve families, tiny nets; proves every stage runs |
| `configs/small_cpu.yaml` | full ML45 split, testbed network sizes, sandbox-scale budgets. Can adopt the testbed's trained base + proxy via `import-legacy` |
| `configs/gpu_full.yaml` | full-scale starting point for a GPU box with many cores. **Untested.** Tune `env.n_workers` / `env.n_slots` to the machine |

Stages (each resumable and idempotent; `--set section.key=value` overrides any config value, `--run-dir` redirects outputs):
```bash
python -m metasteer.cli demos         --config CFG   # expert demos on base families (noise-injected execution, clean labels; training time only)
python -m metasteer.cli base          --config CFG   # frozen base flow policy
python -m metasteer.cli proxy         --config CFG   # latent proxy + context bank on base families
python -m metasteer.cli phi           --config CFG   # Φ pretraining: progress ranking on demos (later state > earlier state)
python -m metasteer.cli meta          --config CFG   # rotating-subset meta-training (Φ, gate; optional proxy weights); resumable
python -m metasteer.cli eval-reserve  --config CFG --controls   # budget curves on reserve Q, with shuffled-advantage control
python -m metasteer.cli status        --config CFG   # which checkpoints exist
python -m metasteer.cli all           --config CFG   # demos -> base -> proxy -> phi -> meta -> eval-reserve (never touches held-out)
python -m metasteer.cli import-legacy --config configs/small_cpu.yaml --legacy-root .   # adopt testbed cache/base.pt + cache/latent.pt
```
Outputs land in `paths.run_dir`: `ckpt/` (base.pt, proxy.pt, phi_pretrained.pt, phi.pt, gate.pt, meta_state.pt), `logs/*.jsonl`, `results/*.csv`, `config.yaml` (the exact config used).

## 3. Protocol you must keep
- **Real held-out families** (bin-picking, box-close, door-lock, door-unlock, hand-insert) are not part of any split and cannot be loaded without a token. Procedure: `heldout-declare --purpose … --measure … --rule …` appends a block to `exp_log.md` (config hash, purpose, what will be measured, decision rule) and runs nothing; `heldout-eval --declaration HL-00N` requires an unconsumed block with the same config hash, writes `CONSUMED` *before* touching anything, then evaluates with no context hidden from the gate. This is a research-process guard, not security. **Looks so far: 0.**
- **Splits** (stem-grouped so near-duplicates never straddle buckets; identical to the testbed): B 26 base families (demos, base policy, context bank, Φ pretraining), U 10 unseen pool families (never given demos), Q 9 reserve families (never used by any component; clean evaluation). Meta-pool = B ∪ U.
- **Per family** 50 task instances: 20 fixed evaluation (shared by every condition → paired comparisons) + 30 adaptation.
- No task id anywhere; no expert / imitation at test time (experts only generate training demos); goal visible in the observation.
- Declare thresholds before running; report negative results as negative; keep the shuffled-advantage control in every adaptation result.
- Environment quirk handled in `envs/meta_world.py::reset_env`: Meta-World caches an observation space built while the goal is hidden and clips every step observation to it (goal reads zero after step 1). We drop that cache after `set_task`.

## 4. What is validated, and what is not

| Component | Evidence | Status |
|---|---|---|
| Flow policy, steered sampler, env wrapper, rollout engine | Numerical-equivalence tests against the testbed code; unit tests | **Verified** (CPU) |
| Base-policy gap (zero adaptation) | Testbed: success 0.912 on B, 0.150 on U, 0.389 on Q (single seed, 20 eval instances) | **Measured**, single seed |
| Context-space group-relative inner loop on real tasks | Testbed implementation (`msteer/zlearn.py`): +0.357 mean success gain (true) vs +0.043 (shuffled) at 512 episodes on 7 families; drawer-open 0→1.0, dial-turn 0.30→0.95 | **Measured with the testbed code**, single seed. `metasteer/learn/inner.py` is a **re-implementation**; verified on synthetic problems (converges, shuffled control does not, success dominates return, all-tie group = zero update) but **not re-measured on real Meta-World** |
| Fixed hand-designed potential as the return | Testbed: pick-out-of-hole 0→0.50 at 2048 episodes (shuffled 0); four flat families go from never touching the object to hand within 5 cm, none reaches success | **Measured**, single seed, hand-designed Φ |
| **Learned Φ** (pretraining + outer ranking) | Synthetic tests only: ranking loss learns and generalises to unseen groups | **Not validated on Meta-World** |
| **Learned gate** | Synthetic tests only: learns a family→context map and beats a null warm start | **Not validated on Meta-World** |
| **Rotating meta-loop** end to end | Smoke run on the simulator (3 iterations, tiny nets); resume / checkpoint tests | **Runs; learning curves not measured** |
| Proxy-weight outer update | Code + a smoke test that it runs; null branch anchored | **Off by default, unvalidated** |
| GPU execution | Code is device-aware; reviewed, never run | **Untested** |
| Held-out guard | Dry run with a stand-in environment; unit tests of declare / authorize / single-use | **Verified plumbing**; never run on the real 5 families |
| Multiple seeds | — | **None** anywhere |

Known caveats (also in the logs):
- **Remainder contamination.** A family in the "remainder" at iteration k may have been in S_j for j < k, so remainder curves track fit. Only the **reserve Q** and the guarded real held-out families are clean generalisation measurements.
- The proxy-weight anchor is a trade-off: a strong null-branch anchor also suppresses movement of the context branch.
- Batched rollouts are not bitwise reproducible across batch compositions (float-level differences).
- In the testbed a larger proxy (512 hidden) adapted *less* (it reads the family from the observation and ignores the context). Scaling the proxy is an experiment, not a default.
- Flat-reward families (stick-push, sweep, sweep-into) showed no progress even with the fixed potential in the testbed; the learned Φ is not expected to fix that by itself.

## 5. Choices that are ours (please confirm or redirect)
1. **Inner loop adapts a latent context, not proxy weights** (approved earlier; the weight-space variant failed in the testbed, `exp_log.md` §D). Episode counts are reported as budget curves; large budgets are stated as a practical limitation.
2. **Φ is pretrained by progress-ranking on expert demos** (training time only) before the meta-loop. New; ablation available (`eval.phi_source: pretrained`).
3. **Φ's outer loss = pairwise ranking against the TRUE return, including post-update probes.** This is our reading of "rank episodes against post-update return"; other readings exist (e.g. rank by return *after* the inner update across contexts).
4. **Gate training**: listwise from *measured* candidate scores, own / same-stem contexts hidden so each training family looks uncovered; the real held-out families are not in the bank, so nothing is hidden for them.
5. **Success flag at test time**: the inner loop's primary key is the env's binary `info["success"]`; Φ only orders episodes within the same success level, and the dense env reward is never used. A Φ-only key (no success bit) is *not* implemented; `eval.key_mode: success_only` gives the opposite ablation. Decide which you want as the headline.
6. Smoothness term is a fixed hand-set penalty (λ = 0.05), not learned.

## 6. Repository layout
```
metasteer/            new research code (this is the architecture above)
  config.py runtime.py components.py cli.py
  data/    splits.py heldout.py demos.py
  envs/    meta_world.py vec.py rollout.py       (simulator workers + batched policy inference)
  models/  flow.py proxy.py proposer.py gate.py
  learn/   inner.py meta.py stages.py
  eval/    protocol.py metrics.py
configs/   smoke.yaml small_cpu.yaml gpu_full.yaml
tests/     58 tests (fakes + synthetic problems + a few real-simulator tests)
msteer/ scripts/ out/ cache/ data/ exp_log.md   research testbed + its recorded results (docs/TESTBED_README.md explains them)
REFERENCES.md                                    which known idea each module is grounded in, and what is ours
```
`exp_log.md` is append-only: protocol, every threshold declared before its run, every result including negative ones, and the held-out declarations.

## 7. Suggested first experiments for whoever picks this up
1. `import-legacy` → `phi` → a short `meta` run on `small_cpu.yaml`; check `logs/meta.jsonl` first: `families[*].phi_acc_pre` (Φ's ranking accuracy on a group *before* that group trains Φ, i.e. a held-back measurement), `phi_update.acc/loss`, `gate_update.top1/loss`, and `families[*].tie_frac` (fraction of all-tied groups, i.e. no learning signal). Trust no success curve before those look sane.
2. `eval-reserve --controls` with `eval.phi_source: pretrained` vs `meta`, and `key_mode: success_only`: does meta-training Φ help at all?
3. More seeds and 50 evaluation instances (everything so far is one seed).
4. Only then scale (`gpu_full.yaml`), and only then declare a held-out look.

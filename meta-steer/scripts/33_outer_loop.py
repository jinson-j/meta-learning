"""Section T: first-order outer loop for the latent steering net (elite distillation across tasks).
Outer iteration k on a TRAINING fold of families:
  1. collect: run the inner loop (retrieval warm start + gamma 2 + ES, 256 episodes) with the current net on each training family x 3 seeds, logging
     every ES episode's (obs_n, planned chunk) pairs and the context z it was run with;
  2. select: inside every ES group (8 episodes, one instance) keep the top 2 by the inner loop's own rank key (elites);
  3. update: fine-tune the latent net by conditional flow matching on elites (conditioned on their z) mixed 50/50 with the original B demos
     (same context scheme as scripts/16, so stored contexts and the null context keep their meaning). Contexts E stay fixed.
Test: the standard inner loop (warm start + gamma 2, 512 episodes) on the HELD-OUT fold, before vs after, vs a demo-only fine-tune control.
Concepts: meta-learning with an outer loop over task subsets (CAVIA's split of context vs shared parameters), expert iteration / reward-weighted
regression (distil the best behaviour the inner loop finds), CEM-style elite selection. Ours: a first-order, distillation-based outer update in place of
differentiating through a non-differentiable ES inner loop. NOT second-order meta-learning: the outer objective is a surrogate (likelihood of elites).
usage:
  python scripts/33_outer_loop.py collect <run> <iter> <net_tag> <fold>        -> out/outer/<run>/data_it<iter>/*.npz
  python scripts/33_outer_loop.py train <run> <iter> <from_tag> <steps> [demo_only]  -> cache/latent_<run>_it<iter>.pt (all data_it<=iter of the run)
  python scripts/33_outer_loop.py eval <run> <net_tags,> <fold>               -> out/outer/<run>/eval_<tag>_<family>_s<seed>.csv"""
import sys, os, time, warnings, csv, json, glob; warnings.filterwarnings("ignore")
ROOTDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOTDIR)
os.environ.setdefault("MS_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

FOLDS = {"A": ["coffee-button-v3", "coffee-pull-v3", "coffee-push-v3", "sweep-v3", "sweep-into-v3"],
         "B": ["drawer-close-v3", "drawer-open-v3", "pick-out-of-hole-v3", "pick-place-v3", "pick-place-wall-v3"]}
LIFT_KEY = {"pick-out-of-hole-v3", "pick-place-v3", "pick-place-wall-v3"}      # potential + lift-first key; others: env key (success, dense)
GAMMA = 2.0; EVAL_AT = (0, 64, 128, 256, 512)
_M = {}

def _setup(tag):
    from msteer import envs, common
    if "base" not in _M: _M["base"], _M["nrm"], _, _ = common.load_models(); _M["tasks"] = envs.load_tasks()
    if tag not in _M: _M[tag] = common.load_latent(tag)
    return _M["base"], _M["nrm"], _M["tasks"], _M[tag]

def _runner_factory(name, tag, sink=None):
    import numpy as np
    from msteer import envs, flow, returns
    from msteer.latent import make_extra_v_latent
    base, nrm, tasks, (lnet, E, names, rms) = _setup(tag); phi = returns.phi_slots; lifted = name in LIFT_KEY
    lift = lambda O: float(max(0.0, (O[:, 6] - O[0, 6]).max()))
    def runner(z, task, s):
        pol = flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, z, GAMMA), seed=s)
        r = envs.run_episode(name, task, pol, seed=s % 100000, record=lifted)
        if lifted: p = phi(r["obs"]); key = float(p[-1] - p[0]) + 100.0 * np.floor(min(lift(r["obs"]), 0.10) / 0.02)
        else: key = float(r["rew_sum"])
        if sink is not None:
            sink.append(dict(task=id(task), z=z.detach().clone().numpy().astype(np.float32), succ=float(r["success"]), key=key,
                             O=np.stack([o.numpy() for o, _ in pol.log]).astype(np.float32), C=np.stack([c.numpy() for _, c in pol.log]).astype(np.float32)))
        return float(r["success"]), key
    def evf(z, ev_tasks):
        S = []
        for j, tk in enumerate(ev_tasks):
            S.append(envs.run_episode(name, tk, flow.FlowPolicy(base, nrm, extra_v_fn=make_extra_v_latent(lnet, z, GAMMA), seed=1000 + j), seed=j, stop_after_success=0)["success"])
        return np.array(S, float)
    return runner, evf, (0.001 if lifted else 0.01)

def collect_job(run, it, tag, name, seed, budget=256):
    import numpy as np
    from msteer import envs, zlearn2
    from msteer.zlearn import centered_ranks
    base, nrm, tasks, (lnet, E, names, rms) = _setup(tag); sink = []
    runner, evf, dr = _runner_factory(name, tag, sink)
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20)
    zlearn2.adapt_z2(pool, ev, runner, lambda z, t: np.zeros(1), lnet.dz, 0.5 * rms, 0.1 * rms, budget=budget, eval_at=(budget,), seed=seed, E=E, warm=True, dense_round=dr)
    groups, cur = [], []                                           # consecutive calls on the same task object = one group; keep ES groups (size 8)
    for e in sink:
        if cur and e["task"] != cur[-1]["task"]: groups.append(cur); cur = []
        cur.append(e)
    if cur: groups.append(cur)
    O, C, Z, nsucc, nel = [], [], [], 0, 0
    for g in groups:
        if len(g) != 8: continue
        A = centered_ranks([e["succ"] for e in g], [e["key"] for e in g], dr)
        for i in np.argsort(-A, kind="stable")[:2]:
            e = g[i]; O.append(e["O"]); C.append(e["C"]); Z.append(np.repeat(e["z"][None], len(e["O"]), 0)); nsucc += e["succ"]; nel += 1
    od = os.path.join(ROOTDIR, "out", "outer", run, f"data_it{it}"); os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, f"{name}_s{seed}.npz"), O=np.concatenate(O), C=np.concatenate(C), Z=np.concatenate(Z))
    es = [e for g in groups if len(g) == 8 for e in g]
    return dict(family=name, seed=seed, episodes=len(sink), es_succ=float(np.mean([e["succ"] for e in es])), elites=nel, elite_succ=nsucc / max(nel, 1))

def eval_job(run, tag, name, seed):
    import numpy as np
    from msteer import envs, zlearn2
    base, nrm, tasks, (lnet, E, names, rms) = _setup(tag); runner, evf, dr = _runner_factory(name, tag)
    ev, pool = envs.eval_and_adapt_tasks(name, tasks, 20); t0 = time.time()
    o = zlearn2.adapt_z2(pool, ev, runner, evf, lnet.dz, 0.5 * rms, 0.1 * rms, budget=max(EVAL_AT), eval_at=EVAL_AT, seed=seed, E=E, warm=True, dense_round=dr)
    r = dict(run=run, tag=tag, family=name, seed=seed, **{f"s_n{k}": float(o["eval"][k].mean()) for k in EVAL_AT}, retrieved=names[o["retrieval"]["best"]], secs=round(time.time() - t0))
    with open(os.path.join(ROOTDIR, "out", "outer", run, f"eval{tag}_{name}_s{seed}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, r.keys()); w.writeheader(); w.writerow(r)
    return r

def train(run, it, from_tag, steps, demo_only=False, anchor=0.0, data_run=None):
    import numpy as np, torch
    torch.set_num_threads(14)
    from msteer import flow, envs, common
    from msteer.latent import fm_loss_z
    from msteer.data import load_demos
    torch.manual_seed(1000 + it); np.random.seed(1000 + it)
    import copy
    net, E, names, rms = common.load_latent(from_tag); ref = copy.deepcopy(net).eval(); ck = torch.load(os.path.join(ROOTDIR, "cache", f"latent{from_tag}.pt"), weights_only=False)
    for p in net.parameters(): p.requires_grad_(True)
    net.train(); E = E.float()
    nrm = flow.Normalizer.from_state(torch.load(os.path.join(ROOTDIR, "cache", "base.pt"), weights_only=False)["norm"])
    D = load_demos(val_eps_per_family=0); dch = torch.from_numpy(flow.make_chunks(D["act"], D["ep"])); don = torch.from_numpy(nrm(D["obs"])); dfam = torch.from_numpy(D["fam"])
    if not demo_only:
        files = sorted(glob.glob(os.path.join(ROOTDIR, "out", "outer", data_run or run, ("data_it1" if data_run else "data_it*"), "*.npz")))   # data_run: reuse only that run's iteration-1 data (collected with the start net)
        X = [np.load(f) for f in files]; eo = torch.from_numpy(np.concatenate([x["O"] for x in X])); ec = torch.from_numpy(np.concatenate([x["C"] for x in X])); ez = torch.from_numpy(np.concatenate([x["Z"] for x in X]))
        print(f"elite samples {len(eo)} from {len(files)} files", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); bs = 512; nd = bs if demo_only else bs // 2; t0 = time.time()
    for s in range(steps):
        idx = torch.randint(len(don), (nd,)); zk = E[dfam[idx]]; u = torch.rand(nd)
        z = torch.where((u < 0.5)[:, None], zk + 0.2 * torch.randn_like(zk), torch.where((u < 0.8)[:, None], (0.3 + 0.7 * torch.rand(nd, 1)) * zk, zk))
        z = torch.where((torch.rand(nd) < 0.2)[:, None], torch.zeros_like(z), z); o, c = don[idx], dch[idx]
        if not demo_only:
            j = torch.randint(len(eo), (bs - nd,)); o = torch.cat([o, eo[j]]); c = torch.cat([c, ec[j]]); z = torch.cat([z, ez[j]])
        l = fm_loss_z(net, o, c, z)
        if anchor > 0:                                   # v1: keep stored contexts (demo states) and the null context (all states) where the start net had them
            za = torch.cat([z[:nd], torch.zeros(len(z) - nd, z.shape[1])]); x0 = torch.randn_like(c); ta = torch.rand(len(c)); xt = (1 - ta[:, None]) * x0 + ta[:, None] * c
            with torch.no_grad(): tgt = ref(o, xt, ta, za)
            l = l + anchor * ((net(o, xt, ta, za) - tgt) ** 2).mean()
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if (s + 1) % 500 == 0: print(f"step {s+1} loss {float(l):.4f} ({time.time()-t0:.0f}s)", flush=True)
    out = dict(ck); out["net"] = net.state_dict(); out["outer"] = dict(run=run, it=it, from_tag=from_tag, steps=steps, demo_only=demo_only, anchor=anchor, data_run=data_run)
    tag = f"_{run}_it{it}"; torch.save(out, os.path.join(ROOTDIR, "cache", f"latent{tag}.pt")); print("saved", tag, flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "train":
        kw = dict(a.split("=") for a in sys.argv[6:] if "=" in a)
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), "demo_only" in sys.argv[6:], float(kw.get("anchor", 0)), kw.get("data_run")); sys.exit()
    run = sys.argv[2]; os.makedirs(os.path.join(ROOTDIR, "out", "outer", run), exist_ok=True)
    if mode == "collect":
        it, tag, fold = int(sys.argv[3]), sys.argv[4], sys.argv[5]
        jobs = [(run, it, tag, f, 100 + 10 * it + s) for f in FOLDS[fold] for s in range(3)]; fn = collect_job
    else:
        tags, fold = sys.argv[3].split(","), sys.argv[4]
        jobs = [(run, t, f, s) for t in tags for s in range(3) for f in FOLDS[fold]
                if not os.path.exists(os.path.join(ROOTDIR, "out", "outer", run, f"eval{t}_{f}_s{s}.csv"))]; fn = eval_job
    print(f"{mode}: {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(15) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for fu in as_completed(futs):
            try: r = fu.result(); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            except Exception as e: print("FAIL", futs[fu], repr(e), flush=True)

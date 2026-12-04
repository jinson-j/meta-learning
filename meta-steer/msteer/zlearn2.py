"""Section G variants of the context-space inner loop (msteer/zlearn.py is left untouched).
Additions, each switchable:
  (a) retrieval warm start: successive halving over the K stored family contexts on ADAPTATION instances, mu0 = winner; its episodes count in n.
  (b) SNES step-size adaptation: a per-dimension log-sigma is adapted with the same rank advantages (Schaul et al. 2011, separable NES).
Concepts: CAVIA context adaptation, ES with centered ranks + antithetic pairs (Salimans et al. 2017), separable NES, successive halving (Karnin et al. 2013).
Ours: combining discrete retrieval over a learned context table with continuous context search inside one episode budget."""
import numpy as np, torch
from msteer.zlearn import centered_ranks


def retrieve(pool, runner, E, rng, n1=2, top=4, n2=3, dense_round=0.01):
    """Stage 1: every context on the same n1 fresh instances; stage 2: the top contexts on n2 more instances. Score = mean over instances of the
    within-instance centered rank (success first, then dense), so instance offsets cancel. Returns (best index, episodes used, per-context scores)."""
    K = len(E); ctr = [0]
    def run_on(idx, tasks):
        sc = np.zeros(len(idx)); S = np.zeros(len(idx))
        for task in tasks:
            s_d = []
            for k in idx:
                ctr[0] += 1; s_d.append(runner(E[k], task, 900_000 + int(rng.integers(1 << 20))))
            s, d = map(np.array, zip(*s_d)); sc += centered_ranks(s, d, dense_round); S += s
        return sc / len(tasks), S / len(tasks)
    t1 = [pool[i] for i in rng.choice(len(pool), n1, replace=False)]
    sc1, s1 = run_on(list(range(K)), t1)
    order = np.lexsort((sc1, s1))[::-1][:top]            # primary key mean success, then mean rank
    t2 = [pool[i] for i in rng.choice(len(pool), n2, replace=False)]
    sc2, s2 = run_on(list(order), t2)
    tot_s = (s1[order] * n1 + s2 * n2) / (n1 + n2); tot_r = (sc1[order] * n1 + sc2 * n2) / (n1 + n2)
    best = int(order[np.lexsort((tot_r, tot_s))[::-1][0]])
    return best, ctr[0], dict(stage1_succ=s1.tolist(), stage1_rank=sc1.tolist(), top=order.tolist())


def adapt_z2(pool, ev_tasks, runner, eval_fn, dz, sigma, lr, G=8, M=2, budget=512, eval_at=(0, 64, 128, 256, 512), shuffle=False, seed=0,
             E=None, warm=False, snes=False, lr_sigma=0.2, sigma_bounds=(0.1, 3.0), dense_round=0.01, dense_weight=None):
    """budget/eval_at are in EPISODES (retrieval episodes included). Evaluation of z = mu on ev_tasks at each eval_at point that is reached.
    shuffle permutes ES advantages only (retrieval, when used, is always reward-driven; the shuffled arm then measures 'retrieval + undirected drift')."""
    assert G % 2 == 0
    rng = np.random.default_rng(seed); srng = np.random.default_rng(seed + 777); torch.manual_seed(seed)
    out = dict(eval={}, mu={}, sig={}, grp_succ=[], retrieval=None); n = 0
    mu = torch.zeros(dz)
    if 0 in eval_at: out["eval"][0] = eval_fn(mu.clone(), ev_tasks)
    if warm:
        best, used, info = retrieve(pool, runner, E, rng, dense_round=dense_round); n += used
        mu = E[best].clone().float(); out["retrieval"] = dict(best=best, used=used, **info)
    mu = torch.nn.Parameter(mu); opt = torch.optim.Adam([mu], lr=lr)
    lo, hi = sigma_bounds[0] * sigma, sigma_bounds[1] * sigma; logsig = torch.full((dz,), float(np.log(sigma)))
    pending = sorted(k for k in eval_at if k > 0)
    def maybe_eval():
        while pending and n >= pending[0]:
            k = pending.pop(0); out["eval"][k] = eval_fn(mu.detach().clone(), ev_tasks); out["mu"][k] = mu.detach().clone(); out["sig"][k] = float(logsig.exp().mean())
    maybe_eval(); ctr = 0
    while n + M * G <= budget:
        sig = logsig.exp(); g_mu = torch.zeros(dz); g_ls = torch.zeros(dz); S_all = []
        for m in range(M):
            task = pool[int(rng.integers(len(pool)))]
            e = torch.randn(G // 2, dz, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30)))); eps = torch.cat([e, -e])
            S, D = [], []
            for i in range(G):
                ctr += 1; s, d = runner(mu.detach() + sig * eps[i], task, 10_000 * (seed + 1) + ctr); S.append(s); D.append(d)
            if dense_weight is None: A = centered_ranks(S, D, dense_round)
            else: A = centered_ranks(S, np.zeros(G), 1.0) + dense_weight * centered_ranks(np.zeros(G), D, dense_round)   # success ranks + down-weighted dense ranks
            if shuffle: A = srng.permutation(A)
            A = torch.tensor(A, dtype=torch.float32)[:, None]
            g_mu += (A * eps).sum(0); g_ls += (A * (eps ** 2 - 1)).sum(0); S_all += S
        n += M * G
        opt.zero_grad(); mu.grad = -(g_mu / (M * G)) / sig; opt.step()      # same as zlearn.adapt_z when sigma is constant and isotropic
        if snes: logsig = (logsig + 0.5 * lr_sigma * g_ls / (M * G)).clamp(float(np.log(lo)), float(np.log(hi)))
        out["grp_succ"].append(float(np.mean(S_all))); maybe_eval()
    return out

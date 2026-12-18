"""Global counterexample search for Hypothesis 4 (parametric class P), GPU-ready (Apple MPS / CUDA / CPU).

Model: attention-only transformer (decoder by default), L layers, H heads, residual, linear readout ||w_c|| <= 1.
Per head: bilinear logit form A (||A||_op <= beta), value-output map B (||B||_op <= R).
Embeddings: pair token (j, pi(j)) -> P_j + V_{pi(j)} with ||P_j||, ||V_v|| <= 1/2; query token s -> Q_s, ||Q_s|| <= 1.
Task k: answer pi^k(s); the query is the last position.

Strategies per (config, seed):
  constr : hand construction from the formal-model doc (contrast heads), then margin polish. Reference value.
  constr uses all H heads (H//2 contrast pairs), so it is the fair reference for every H.
  direct : RANDOM init at the target caps, sharp cross-entropy (temperature T) to discover a mechanism,
           then worst-case-margin polish. This is the independent search for a counterexample.
  warm:s : construction + noise of relative size s (s=1 ~ noise as large as the construction), then the
           same discover + polish. Explores the neighbourhood of the known mechanism.
  curr   : random init, caps start at 4x target and shrink geometrically to target over 70% of discovery
           (constraint annealing), then polish at the target caps.
Usage for v2: python3 global_search.py --strategies warm,curr --seeds 0,1 --only 'n=8|16|32' --out results_v2.jsonl
Calibration rule: trust 2-hop 'direct' results only if 1-hop 'direct' reaches >= 50% of 1-hop 'constr'
at the same n (otherwise the optimiser, not the theory, is the bottleneck).
Final check: exact spectral norms on CPU, rescale into the constraint set, then evaluate the min margin
on a fixed test set ('gamma', optimistic). The best model is then re-evaluated by worstcase(): random and
structured inputs plus adversarial coordinate descent ('gamma_wc', what Hypothesis 4 is about).
Output: one JSON line per run.

Usage (macOS):  python3 global_search.py --out results.jsonl            # full grid, see GRID below
                python3 global_search.py --quick --out quick.jsonl      # ~10 min smoke test
"""
import argparse, json, math, time, sys
import torch

def pick_device(name):
    if name != 'auto': return torch.device(name)
    if torch.backends.mps.is_available(): return torch.device('mps')
    if torch.cuda.is_available(): return torch.device('cuda')
    return torch.device('cpu')

class Net:
    def __init__(self, n, L, H, d, dev, gen):
        self.n, self.L, self.H, self.d, self.dev = n, L, H, d, dev
        r = lambda *s: (torch.randn(*s, generator=gen) / math.sqrt(d)).to(dev)
        self.P = r(n, d); self.V = r(n, d); self.Q = r(n, d)
        self.A = r(L, H, d, d); self.B = r(L, H, d, d); self.W = r(n, d)
        for t in self.params(): t.requires_grad_()
        self.u = {k: torch.randn(L, H, d, 1, generator=gen).to(dev) for k in ('A', 'B')}

    def params(self): return [self.P, self.V, self.Q, self.A, self.B, self.W]

    @torch.no_grad()
    def construct(self, k, beta, R):
        # subspaces K, V, Q, S(pointer), O(output); requires d >= 5n
        n, d = self.n, self.d; assert d >= 5 * n
        K, Vs, Qs, S, O = [torch.arange(i * n, (i + 1) * n) for i in range(5)]
        E = torch.eye(d)
        self.P.copy_(0.5 * E[K]); self.V.copy_(0.5 * E[Vs]); self.Q.copy_(E[Qs]); self.W.copy_(E[O])
        self.A.zero_(); self.B.zero_(); N = n + 1
        pairs = self.H // 2   # every pair of heads (2p, 2p+1) is one contrast unit; an odd last head stays zero
        def contrast(l, src, val_to, delta):
            A = torch.zeros(d, d); A[src[:, None], K[None, :]] = torch.eye(n)
            Bm = torch.zeros(d, d); Bm[val_to[:, None], Vs[None, :]] = R * torch.eye(n)
            lam = N / (math.exp(delta) + N - 1)
            for p in range(pairs):
                self.A[l, 2 * p] = (beta * A).to(self.A.device)
                self.B[l, 2 * p] = Bm.to(self.B.device); self.B[l, 2 * p + 1] = -lam * self.B[l, 2 * p]
        if k == 1:
            contrast(0, Qs, O, beta * 0.5)
        else:
            contrast(0, Qs, S, beta * 0.5)
            e1 = math.exp(beta * 0.5); k1 = (e1 - 1) / (e1 + N - 1)
            # layer-1 pointer amplitude = pairs * kappa1 * 0.5R, read against 0.5-coded keys
            contrast(1, S, O, beta * 0.5 * pairs * k1 * 0.5 * R)

    @torch.no_grad()
    def perturb(self, sigma, beta, R, gen):
        # noise comparable to the construction: sigma=1 gives a random matrix of operator norm ~ cap
        d = self.d
        for M, cap in ((self.A, beta), (self.B, R)):
            M.add_((sigma * cap / (2 * math.sqrt(d)) * torch.randn(M.shape, generator=gen)).to(M.device))
        for M, r in ((self.P, .5), (self.V, .5), (self.Q, 1.), (self.W, 1.)):
            M.add_((sigma * r / math.sqrt(d) * torch.randn(M.shape, generator=gen)).to(M.device))

    @torch.no_grad()
    def project(self, beta, R, exact=False):
        for M, r in ((self.P, .5), (self.V, .5), (self.Q, 1.), (self.W, 1.)):
            nr = M.norm(dim=-1, keepdim=True).clamp(min=1e-12); M.mul_(torch.clamp(r / nr, max=1.))
        for key, M, cap in (('A', self.A, beta), ('B', self.B, R)):
            if exact:
                s = torch.linalg.matrix_norm(M.detach().cpu(), ord=2).to(M.device)[..., None, None]
            else:  # power iteration (runs on MPS), persistent vectors
                u = self.u[key]
                for _ in range(3):
                    v = M.transpose(-1, -2) @ u; v = v / v.norm(dim=-2, keepdim=True).clamp(min=1e-12)
                    u = M @ v; u = u / u.norm(dim=-2, keepdim=True).clamp(min=1e-12)
                self.u[key] = u
                # no safety factor: it would shrink matrices sitting exactly at the cap (e.g. one head of a
                # contrast pair but not the other) and break exact distractor cancellation; feasibility of the
                # reported margins is guaranteed by the exact projection before every evaluation
                s = (u.transpose(-1, -2) @ M @ v).abs()
            M.mul_(torch.clamp(cap / s.clamp(min=1e-12), max=1.))

    def scores(self, pi, s, k, causal=True):
        Bsz, n = pi.shape
        X = torch.cat([self.P[None].expand(Bsz, -1, -1) + self.V[pi], self.Q[s][:, None]], 1)
        T = n + 1
        if causal: mask = torch.ones(T, T, device=X.device).tril().bool()
        for l in range(self.L):
            upd = 0
            for h in range(self.H):
                lg = (X @ self.A[l, h]) @ X.transpose(1, 2)
                if causal: lg = lg.masked_fill(~mask, -1e9)
                upd = upd + lg.softmax(-1) @ (X @ self.B[l, h].T)
            X = X + upd
        sc = X[:, -1] @ self.W.T
        tgt = s
        for _ in range(k): tgt = pi.gather(1, tgt[:, None]).squeeze(1)
        return sc, tgt

def margins(sc, tgt):
    true = sc.gather(1, tgt[:, None]).squeeze(1)
    other = sc.scatter(1, tgt[:, None], -1e9).max(1).values
    return true - other

@torch.no_grad()
def worstcase(net, k, causal=True, n_rand=100_000, starts=512, rounds=3, seed=7, chunk=8192, log=None):
    """Heuristic WORST-CASE margin over all inputs (pi, s): an upper bound on the true worst case.
    Random inputs + structured families (constant pi, shifts, 2-valued pi, every start s), then adversarial
    coordinate descent from the `starts` worst ones: each step tries every value of one coordinate pi(j) or s."""
    n, dev = net.n, net.dev
    def marg(pi, s):
        return torch.cat([margins(*net.scores(pi[i:i + chunk], s[i:i + chunk], k, causal))
                          for i in range(0, len(pi), chunk)])
    gr = torch.Generator().manual_seed(seed); ar = torch.arange(n)
    fam = [torch.randint(n, (n_rand, n), generator=gr),
           torch.stack([torch.full((n,), c) for c in range(n)]),
           torch.stack([(ar + c) % n for c in range(n)]),
           torch.randint(2, (2000, n), generator=gr) * torch.randint(1, n, (2000, 1), generator=gr)]
    pis = [fam[0]] + [P.repeat_interleave(n, 0) for P in fam[1:]]
    ss = [torch.randint(n, (n_rand,), generator=gr)] + [ar.repeat(len(P)) for P in fam[1:]]
    pi, s = torch.cat(pis).to(dev), torch.cat(ss).to(dev)
    m = marg(pi, s)
    if log: log(f"  random+structured: {m.min().item():.4e}")
    idx = m.argsort()[:starts]; pi, s, cur = pi[idx].clone(), s[idx].clone(), m[idx].clone()
    for rnd in range(rounds):
        for coord in range(n + 1):           # 0..n-1: pi(j); n: start s
            best, arg = cur.clone(), torch.full_like(s, -1)
            for v in range(n):
                p2, s2 = pi.clone(), s.clone()
                if coord < n: p2[:, coord] = v
                else: s2[:] = v
                mv = marg(p2, s2); better = mv < best
                best = torch.where(better, mv, best); arg = torch.where(better, torch.full_like(arg, v), arg)
            ch = arg >= 0
            if coord < n: pi[ch, coord] = arg[ch]
            else: s[ch] = arg[ch]
            cur = best
        if log: log(f"  adversarial round {rnd + 1}: {cur.min().item():.4e}")
    w = cur.argmin().item()
    return cur[w].item(), pi[w].tolist(), s[w].item()

def smoothmin_loss(mg):
    scale = mg.detach().abs().median().clamp(min=1e-12)
    tau = 0.3 * scale
    return tau * torch.logsumexp(-mg / tau, 0) / scale

def run(n, k, H, beta, R, seed, dev, strategy='direct', steps=(20000, 4000), T=300., bs=256, causal=True, d_mult=5,
        save=None, wc=True):
    """save: optional path; the parameters of the best (exactly projected) model are written there with torch.save.
    wc: also report gamma_wc, the adversarial worst-case margin of that best model (see worstcase)."""
    L = k  # depth = number of hops (the regime of Hypothesis 4)
    gen = torch.Generator().manual_seed(seed)
    net = Net(n, L, H, d_mult * n, dev, gen)
    gt = torch.Generator().manual_seed(999)
    pit = torch.randint(n, (2048, n), generator=gt).to(dev); st = torch.randint(n, (2048,), generator=gt).to(dev)
    batch = lambda: (torch.randint(n, (bs, n), device=dev), torch.randint(n, (bs,), device=dev))
    evalm = lambda: margins(*net.scores(pit, st, k, causal)).min().item()
    t0 = time.time()
    base, sigma = (strategy.split(':') + ['0'])[:2]; sigma = float(sigma)
    g_init = None
    if base == 'constr':
        net.construct(k, beta, R); s1 = 0
    elif base == 'warm':
        # no cross-entropy phase: it optimises the average and destroys the tiny-margin mechanism;
        # the whole budget goes to worst-case polish instead
        net.construct(k, beta, R); net.perturb(sigma, beta, R, gen); s1 = 0
        with torch.no_grad():
            net.project(beta, R, exact=True); g_init = evalm()
    else:   # direct / curr: random init
        s1 = steps[0]
    # curr: caps start at c0 x target and shrink geometrically to target over the first 70% of discovery
    c0, ramp = (4.0, max(1, int(0.7 * s1))) if base == 'curr' else (1.0, 1)
    cap = lambda it: c0 ** max(0., 1. - it / ramp)
    net.project(beta * cap(0), R * cap(0), exact=True)
    opt = torch.optim.Adam(net.params(), lr=1e-3 if base == 'warm' else 3e-3)
    for it in range(s1):   # discover (at target caps, except during the curr ramp)
        sc, tgt = net.scores(*batch(), k, causal)
        loss = torch.nn.functional.cross_entropy(T * sc, tgt)
        opt.zero_grad(); loss.backward(); opt.step(); net.project(beta * cap(it), R * cap(it))
    with torch.no_grad():
        net.project(beta, R, exact=True); g_disc = evalm()
    best = g_disc if g_init is None else max(g_init, g_disc)   # (for warm, s1 = 0: both are the same state)
    keep = {}
    def dump():   # remember the best exactly-projected parameters (and write them to disk if asked)
        keep['state'] = [t.detach().clone() for t in net.params()]
        if save: torch.save({kk: t.cpu() for kk, t in zip('P V Q A B W'.split(), keep['state'])}, save)
    dump()
    s2 = steps[0] + steps[1] if base == 'warm' else steps[1]
    opt = torch.optim.Adam(net.params(), lr={'constr': 1e-5, 'warm': 1e-4}.get(base, 3e-4))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, s2))
    for it in range(s2):   # polish worst-case margin
        sc, tgt = net.scores(*batch(), k, causal)
        loss = smoothmin_loss(margins(sc, tgt))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); net.project(beta, R)
        if (it + 1) % 500 == 0 or it == s2 - 1:
            with torch.no_grad():
                net.project(beta, R, exact=True); g = evalm()
                if g > best: best = g; dump()
    t_wc = time.time(); g_wc, wc_pi, wc_s = None, None, None
    if wc:   # the reported 'gamma' is a min over 2048 random inputs; re-evaluate the best model adversarially
        with torch.no_grad():
            for t, v in zip(net.params(), keep['state']): t.copy_(v)
        g_wc, wc_pi, wc_s = worstcase(net, k, causal)
    return dict(n=n, k=k, H=H, beta=beta, R=R, seed=seed, strategy=strategy, T=T, causal=causal,
                gamma_init=g_init, gamma_discover=g_disc, gamma=best, gamma_wc=g_wc, wc_pi=wc_pi, wc_s=wc_s,
                sec=round(t_wc - t0, 1), sec_wc=round(time.time() - t_wc, 1), device=str(dev))

GRID = dict(n=[8, 16, 32, 64], k=[1, 2], H=[2, 4], beta=[2.0], R=[1.0], seed=[0, 1, 2, 3], T=[300., 1000.])
QUICK = dict(n=[8, 16], k=[1, 2], H=[2], beta=[2.0], R=[1.0], seed=[0], T=[300.])
SIGMAS = [0.003, 0.03]   # warm-start noise; 2-hop margin is ~1e-3 of the weight scale, sigma >= 0.003 already flips it

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results.jsonl'); ap.add_argument('--device', default='auto')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--encoder', action='store_true')
    ap.add_argument('--steps', default='20000,4000')
    ap.add_argument('--only', default='', help='filter, alternatives with |, e.g. n=8|16|32,k=2')
    ap.add_argument('--strategies', default='direct', help='comma list of direct, warm, curr (constr always runs)')
    ap.add_argument('--seeds', default='', help='override grid seeds, e.g. 0,1')
    ap.add_argument('--no-wc', action='store_true', help='skip the adversarial worst-case evaluation')
    a = ap.parse_args()
    dev = pick_device(a.device); dtype = torch.float32
    torch.set_default_dtype(dtype)
    grid = QUICK if a.quick else GRID
    steps = tuple(int(x) for x in a.steps.split(','))
    only = {kk: v.split('|') for kk, v in (kv.split('=') for kv in a.only.split(',') if kv)}
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else grid['seed']
    strategies = [x for x in a.strategies.split(',') if x]
    done = set()
    try:
        for l in open(a.out):
            r = json.loads(l); done.add((r['n'], r['k'], r['H'], r['seed'], r['strategy'], r['T'], r['causal']))
    except FileNotFoundError: pass
    print(f'device={dev}', file=sys.stderr)
    jobs = []
    for n in grid['n']:
        for k in grid['k']:
            for H in grid['H']:
                jobs.append((n, k, H, 0, 'constr', 0.))
                for seed in seeds:
                    for strat in strategies:
                        if strat == 'warm':
                            jobs += [(n, k, H, seed, f'warm:{s}', grid['T'][0]) for s in SIGMAS]
                        else:
                            jobs += [(n, k, H, seed, strat, T) for T in grid['T']]
    for (n, k, H, seed, strat, T) in jobs:
        if only and any(str(dict(n=n, k=k, H=H, seed=seed, strategy=strat).get(key)) not in v
                        for key, v in only.items()): continue
        if (n, k, H, seed, strat, T, not a.encoder) in done: continue
        res = run(n, k, H, grid['beta'][0], grid['R'][0], seed, dev, strategy=strat, steps=steps, T=T, causal=not a.encoder,
                  wc=not a.no_wc)
        print(json.dumps(res), flush=True)
        with open(a.out, 'a') as f: f.write(json.dumps(res) + '\n')

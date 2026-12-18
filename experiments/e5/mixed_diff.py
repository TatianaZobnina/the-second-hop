"""E5: direct check of the two-token interaction lemma (Lemma 7.2) in the parametric class P_0 (attention-only).

Four-input design for 2-hop (positions s, t1, t2; values c1 != c3):
  X : pi(s)=t1, pi(t1)=c1, pi(t2)=c3  -> answer c1      X': values at t1,t2 swapped -> c3
  Y : pi(s)=t2, values as in X         -> answer c3      Y': pi(s)=t2, swapped     -> c1
Mixed difference MD = h(X) - h(X') - h(Y) + h(Y') at the query position.  Any model with 2-hop margin gamma
satisfies 4*gamma <= 2*||MD||, i.e. gamma <= ||MD||/2.  Lemma 7.2 predicts ||MD|| = O(1/n^2) in P_0.
First-order control FD = h(X) - h(X') (change of the value group only): predicted O(1/n).
Measured on: (a) the P-construction of Prop. 3 (2-hop), (b) random P_0 networks at the norm caps,
(c) networks optimised to MAXIMISE ||MD|| under the caps, (d) the F-class construction (W_Q gain ~ n) -- control
that should violate 1/n^2.
"""
import torch, math, json, sys, time
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)

def clip_spec(M, r):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ torch.diag_embed(S.clamp(max=r)) @ Vh
def clip_rows(M, r):
    return M * torch.clamp(r / M.norm(dim=-1, keepdim=True).clamp(min=1e-12), max=1.)

class Net:
    def __init__(self, n, L, H, d, gen):
        r = lambda *s: torch.randn(*s, generator=gen) / math.sqrt(d)
        self.n, self.L, self.H, self.d = n, L, H, d
        self.P, self.V, self.Q = r(n, d), r(n, d), r(n, d)
        self.A, self.B = r(L, H, d, d), r(L, H, d, d)
    def params(self): return [self.P, self.V, self.Q, self.A, self.B]
    @torch.no_grad()
    def project(self, beta, R, saturate=False):
        self.P.copy_(clip_rows(self.P, .5)); self.V.copy_(clip_rows(self.V, .5)); self.Q.copy_(clip_rows(self.Q, 1.))
        if saturate:  # rescale random matrices so that the operator norm equals the cap
            self.A.mul_(beta / torch.linalg.matrix_norm(self.A, ord=2)[..., None, None])
            self.B.mul_(R / torch.linalg.matrix_norm(self.B, ord=2)[..., None, None])
            for M, r in ((self.P, .5), (self.V, .5), (self.Q, 1.)): M.mul_(r / M.norm(dim=-1, keepdim=True))
        self.A.copy_(clip_spec(self.A, beta)); self.B.copy_(clip_spec(self.B, R))
    def hq(self, pi, s, causal=True):
        Bsz, n = pi.shape
        X = torch.cat([self.P[None].expand(Bsz, -1, -1) + self.V[pi], self.Q[s][:, None]], 1)
        T = n + 1; mask = torch.ones(T, T).tril().bool()
        for l in range(self.L):
            upd = 0
            for h in range(self.H):
                lg = (X @ self.A[l, h]) @ X.transpose(1, 2)
                if causal: lg = lg.masked_fill(~mask, -1e300)
                upd = upd + lg.softmax(-1) @ (X @ self.B[l, h].T)
            X = X + upd
        return X[:, -1]

def construct(net, beta, R, functional=False, Delta=None):
    """Prop. 3 construction on the first pair of heads (needs d >= 5n). functional=True: layer-2 query gain
    chosen so that the layer-2 logit gap equals Delta (F-class, violates the P cap)."""
    n, d = net.n, net.d; N = n + 1
    K, Vs, Qs, S, O = [torch.arange(i * n, (i + 1) * n) for i in range(5)]
    E = torch.eye(d)
    with torch.no_grad():
        net.P.copy_(0.5 * E[K]); net.V.copy_(0.5 * E[Vs]); net.Q.copy_(E[Qs]); net.A.zero_(); net.B.zero_()
        def contrast(l, src, val_to, gain, delta):
            A = torch.zeros(d, d); A[src[:, None], K[None, :]] = gain * torch.eye(n); net.A[l, 0] = A
            Bm = torch.zeros(d, d); Bm[val_to[:, None], Vs[None, :]] = R * torch.eye(n); net.B[l, 0] = Bm
            net.B[l, 1] = -(N / (math.exp(delta) + N - 1)) * Bm
        contrast(0, Qs, S, beta, beta * 0.5)
        e1 = math.exp(beta * 0.5); k1 = (e1 - 1) / (e1 + N - 1); amp = k1 * 0.5 * R   # pointer amplitude
        if functional:
            contrast(1, S, O, Delta / (amp * 0.5), Delta)        # logit gap Delta regardless of amp
        else:
            contrast(1, S, O, beta, beta * 0.5 * amp)

def designs(n, m, gen):
    """m random four-input designs; returns pi tensors (4m, n), s (4m,)"""
    pis, ss = [], []
    for _ in range(m):
        perm = torch.randperm(n, generator=gen)
        s, t1, t2 = perm[0].item(), perm[1].item(), perm[2].item()
        c = torch.randperm(n, generator=gen); c1, c3 = c[0].item(), c[1].item()
        base = torch.randint(n, (n,), generator=gen)
        def mk(target, v1, v2):
            p = base.clone(); p[s] = target; p[t1] = v1; p[t2] = v2; return p
        pis += [mk(t1, c1, c3), mk(t1, c3, c1), mk(t2, c1, c3), mk(t2, c3, c1)]   # X, X', Y, Y'
        ss += [s] * 4
    return torch.stack(pis), torch.tensor(ss)

def measure(net, pi, s):
    h = net.hq(pi, s).view(-1, 4, net.d)
    MD = h[:, 0] - h[:, 1] - h[:, 2] + h[:, 3]
    FD = h[:, 0] - h[:, 1]
    return MD.norm(dim=-1), FD.norm(dim=-1)

def maximise(n, L, H, beta, R, d, seed, steps=400, m=32, target='MD'):
    gen = torch.Generator().manual_seed(seed)
    net = Net(n, L, H, d, gen); net.project(beta, R, saturate=True)
    for t in net.params(): t.requires_grad_()
    opt = torch.optim.Adam(net.params(), lr=3e-3)
    for it in range(steps):
        pi, s = designs(n, m, gen)
        md, fd = measure(net, pi, s)
        v = (md if target == 'MD' else fd)
        tau = 0.2 * v.detach().median()
        softmin = -tau * torch.logsumexp(-v / tau, 0)      # maximise the WORST design (what the theorem needs)
        opt.zero_grad(); (-torch.log(softmin.clamp(min=1e-30))).backward(); opt.step(); net.project(beta, R)
    with torch.no_grad():
        pi, s = designs(n, 512, torch.Generator().manual_seed(7))
        md, fd = measure(net, pi, s)
    return md.min().item(), fd.min().item(), md.median().item()

if __name__ == '__main__':
    beta, R, H, L = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0, float(sys.argv[3]) if len(sys.argv) > 3 else 1.0, 2, 2
    ns = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [8, 16, 32, 64]
    out = []
    for n in ns:
        t0 = time.time(); row = dict(n=n)
        g = torch.Generator().manual_seed(1)
        pi, s = designs(n, 128, g)
        with torch.no_grad():
            net = Net(n, L, H, 5 * n, g); construct(net, beta, R)
            md, fd = measure(net, pi, s); row['constr_MDmin'] = md.min().item(); row['constr_FDmin'] = fd.min().item()
            netF = Net(n, L, H, 5 * n, g); construct(netF, beta, R, functional=True, Delta=1.0)
            md, fd = measure(netF, pi, s); row['F_MDmin'] = md.min().item()
            rmin, rmax = [], []
            for sd in range(8):
                nr = Net(n, L, H, 4 * n, torch.Generator().manual_seed(100 + sd)); nr.project(beta, R, saturate=True)
                m_ = measure(nr, pi, s)[0]; rmin.append(m_.min().item()); rmax.append(m_.max().item())
            row['rand_MDmin'] = max(rmin); row['rand_MDmax'] = max(rmax)
        if n <= 64:
            r1 = max(maximise(n, L, H, beta, R, 4 * n, sd) for sd in range(2))
            row['opt_MDmin'], row['opt_MDmedian'] = r1[0], r1[2]
            row['opt_FDmin'] = max(maximise(n, L, H, beta, R, 4 * n, sd, target='FD') for sd in range(2))[1]
        row['sec'] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True); out.append(row)
    json.dump(out, open(f'e5_results_b{beta}_R{R}.json', 'w'), indent=1)

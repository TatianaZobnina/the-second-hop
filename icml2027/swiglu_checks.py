"""Reproduce the two SwiGLU numerical checks with NumPy and float64."""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "experiments" / "e5_mlp"
sys.path.insert(0, str(DATA))
from swiglu_scaling import run
from swiglu_bound_compare import theorem_caps
from swiglu_gap_decomposition import coordinate_recurrence as coarse_recurrence

BETA, R, PRODUCT = 0.05, 0.25, 0.01
NS = (64, 128, 256, 512, 1024)


def coordinate_recurrence(layers, H):
    # Evaluate the unexpanded D3--D6 polynomials before collecting powers.
    p = q = t = 0.
    out = []
    for row in layers:
        K, B, O = row["K_cap"], row["Kpaper_cap"], row["O_cap"]
        m, c = row["m_cap"], row["c_cap"]
        E = p + O
        F = K*(p*p + 2*p*E + (p*p+2*O*p)/2 + E*E/2)
        G = K*(O*p + 2*O*E + O*(p+2*O)/2 + O*E)
        P = p + H*B*E
        Q = q + H*(2*B*q + B*t + G)
        parts = dict(theta_carry=(1+m)*(1+H*B)*t, pprime_to_theta=(1+m)*H*B*q,
                     attention_injection=(1+m)*H*F, swiglu_curvature=c*P**2)
        p, q, t = (1+m)*P, (1+m)*Q+2*c*row["Omlp_cap"]*P, sum(parts.values())
        out.append(dict(theta=t, theta_update_components=parts))
    return out


def caps():
    data = theorem_caps(2, 2, BETA, R, PRODUCT)
    theta = coordinate_recurrence(data["layers"], 2)[-1]["theta"]
    delta = data["delta_max"]
    # Independent evaluation of the paper recurrence in (7)--(8).
    p = q = t = 0.
    for layer in data["layers"]:
        d, f = 2*layer["Kpaper_cap"], 2*layer["K_cap"]
        o = layer["O_cap"]
        P = (1+d)*p + d*o
        Q = (1+2*d)*q + d*t + f*(4.5*o*p+4*o**2)
        T = (1+d)*t + d*q + f*(4*p**2+4*p*o+o**2/2)
        m, c = layer["m_cap"], layer["c_cap"]
        p = (1+m)*P
        q = (1+m)*Q + 2*c*layer["r_mlp_cap"]*P
        t = (1+m)*T + c*P**2
    assert math.isclose(t, theta, rel_tol=1e-14)
    return data, theta, delta


def exhaustive(trace=None):
    """Enumerate all maps [5] -> [5] and all five starts. No training."""
    n = 5
    N = n+1
    d = 5*n
    blocks = np.eye(d).reshape(5,n,d)
    key, value, query, pointer, answer = blocks
    maps = np.array(list(itertools.product(range(n), repeat=n)))
    pi = np.repeat(maps, n, axis=0)
    s = np.tile(np.arange(n), len(maps))
    idx = np.arange(len(s))
    target = pi[idx, pi[idx,s]]
    if trace is not None:
        corners = []
        for i,j in [(0,0),(1,0),(0,1),(1,1)]:
            table = np.arange(n)
            table[-3:] = [n-2+i,n-2+j,n-1-j]
            k, = np.flatnonzero((s==n-3) & (pi==table).all(axis=1))
            corners.append(k)
        assert list(target[corners]) == [n-2,n-1,n-1,n-2]
    x = np.empty((len(s),N,d))
    x[:,:n] = (key[None]+value[pi])/2
    x[:,n] = query[s]
    assert np.linalg.norm(x,axis=-1).max() <= 1
    assert np.linalg.norm(answer,axis=-1).max() <= 1
    # Active gate maps on the newly written block, no bias.
    w = 0.2
    amp = 1.
    mask = np.tri(N,dtype=bool)
    peak_error = []
    for source,dest in [(query,pointer),(pointer,answer)]:
        gap = BETA*amp/2
        lam = N/(math.exp(gap)+N-1)
        B = BETA*(source.T@key)
        V = R*(dest.T@value)
        W1 = W3 = w*dest
        W2 = w*dest.T
        assert np.linalg.norm(B,2) <= BETA and np.linalg.norm(V,2) <= R and np.linalg.norm(-lam*V,2) <= R
        assert 0 < lam <= 1 and w**3 <= PRODUCT
        assert max(np.linalg.norm(W,2) for W in (W1,W2,W3)) <= PRODUCT**(1/3)
        u = x.copy()
        for logits,values in ((B,V),(np.zeros_like(B),-lam*V)):
            scores = (x@logits)@x.transpose(0,2,1)
            a = np.exp(np.where(mask,scores,-np.inf))
            u += (a/a.sum(axis=-1,keepdims=True))@(x@values.T)
        gate = u@W1.T
        x = u + (gate/(1+np.exp(-gate))*(u@W3.T))@W2.T
        if trace is not None:
            if source is pointer:
                trace.append(u[corners])
            trace.append(x[corners])
        z = (R/2)*math.expm1(gap)/(N+math.expm1(gap))
        amp = z + w*(w*z)**2/(1+math.exp(-w*z))
        wanted = pi[idx,s] if source is query else target
        err = np.max(np.abs(x[:,n]@dest.T-amp*np.eye(n)[wanted]))
        assert err < 1e-14
        peak_error.append(float(err))
    scores = x[:,n]@answer.T
    correct = scores[idx,target]
    scores[idx,target] = -np.inf
    gaps = correct-scores.max(axis=1)
    assert len(gaps)==n**(n+1) and np.all(gaps>0)
    return dict(n=n, inputs=len(gaps), minimum=float(gaps.min()), maximum=float(gaps.max()),
                predicted=amp, max_block_errors=peak_error)


def gap_diagnostic(trace, common, theta, delta, pc):
    """Nested evaluations for the four tables of Section 3, not independent effects."""
    n = pc["n"]
    N = n + 1
    root2 = math.sqrt(2)
    s, t, u = n-3, n-2, n-1
    def metrics(x):
        # Order 00, 10, 01, 11. All early rows coincide.
        dif = x[3]-x[1]-x[2]+x[0]
        d = np.linalg.norm(dif, axis=1)
        edges = np.linalg.norm(x[[1,3,2,3]]-x[[0,2,0,1]], axis=2)
        assert not np.any(edges[:, :s])
        p = max(edges[:2, np.arange(N)!=s].max(),
                edges[2:, ~np.isin(np.arange(N), [t,u])].max())
        return dict(P=float(p), Q=float(d[n]), Qprime=float(d[s:n].max()),
                    edge=float(edges.max()), query_edges=edges[:,n].tolist())

    first, pre, final = map(metrics, trace)
    actual = theorem_caps(2, 2, BETA, R, 0.2**3)
    coords = coordinate_recurrence(actual["layers"], 2)
    last = actual["layers"][1]
    a = 4*math.exp(actual["delta_max"])/N
    m, c = last["m_cap"], last["c_cap"]
    K, Kp = last["K_cap"], last["Kpaper_cap"]
    P, Q, Qp = first["P"], first["Q"], first["Qprime"]

    def last_mlp(q, p):
        return ((1+m)*q+c*p**2)/2

    def propagate(o):
        e = P + a*o
        p = P + 2*Kp*e
        q = Q + 2*(Kp*(Q+a*Qp) + K*(4*P**2+4*a*o*P+(a*o)**2/2))
        return last_mlp(q, p)

    z, amp, contrast = [], [1.], []
    for _ in range(2):
        v = math.expm1(amp[-1]/40)
        contrast.append((2+v)/v)
        z.append(v/(8*(N+v)))
        amp.append(z[-1]+.2*(z[-1]/5)**2/(1+math.exp(-z[-1]/5)))
    assert math.isclose(amp[2], pc["predicted"], rel_tol=1e-14)
    for got,want in [(first["query_edges"][0],root2*amp[1]),(first["query_edges"][2],0),
                     (first["Q"],0),(pre["Q"],2*root2*z[1]),(final["Q"],2*root2*amp[2])]:
        assert math.isclose(got,want,rel_tol=1e-9,abs_tol=1e-15), (got,want)
    # Hold the last MLP edge input fixed to isolate the attention estimate.
    o = first["edge"]
    transport = Q + 2*Kp*(Q+a*Qp)
    q_general = transport + 2*K*(4*P**2+4*a*o*P+(a*o)**2/2)
    # The second T switch affects values only. The first switch moves
    # the query by sqrt(2)*a1, and each T value moves by 1/sqrt(2).
    # In D4 only the first head contributes. Its two affected rows
    # have weights <= exp(g2)/N along the whole interpolation.
    g2 = amp[1]/40
    q_d4 = K*amp[1]*2*math.exp(g2)/N
    assert pre["Q"] <= q_d4 <= q_general
    stages = dict(common=pc["bound"], weight_budget=a*a*coords[-1]["theta"]/2,
                  measured_first=propagate(last["O_cap"]),
                  measured_edges=propagate(first["edge"]),
                  measured_pre_edge=last_mlp(q_general,pre["P"]),
                  only_d4=last_mlp(q_d4,pre["P"]),
                  measured_attention=last_mlp(pre["Q"],pre["P"]),
                  measured_mlp=final["Q"]/2, exact_margin=amp[-1])
    steps = list(stages.values())
    ratios = [x/y for x,y in zip(steps, steps[1:])]
    assert all(r>=1 for r in ratios)
    assert math.isclose(math.prod(ratios), pc["bound"]/pc["minimum"], rel_tol=1e-9)
    parts = coordinate_recurrence(common["layers"], 2)[-1]["theta_update_components"]
    assert math.isclose(sum(parts.values()),theta)
    coeff = 8*theta*math.exp(2*delta)
    return dict(first=first, before_gate=pre, final=final, stages=stages, ratios=ratios,
                attention_Q=dict(general=q_general, only_d4=q_d4,
                                 measured=pre["Q"]),
                attention_contrast=contrast, signals=z, amplitudes=amp,
                theta_parts=parts, largest_term_fraction=parts["attention_injection"]/theta,
                observed_ratio=pc["bound"]/pc["minimum"],
                asymptotic_ratio=coeff/(math.expm1(1/40)/2560),
                layerwise_scalar_over_coordinate=10**common["log10_theta_layerwise"]/theta)


def sample(data,theta,delta):
    archived = [json.loads(x) for x in (DATA/"swiglu_bound_compare_results.jsonl").read_text().splitlines()]
    selected = [r for r in archived if r["case"]=="margin_hypothesis_satisfied"]
    archive = {(r["N"],r["seed"]):r for r in selected}
    assert len(archive)==len(selected)==40
    rows = []
    for N in NS:
        assert 4*math.exp(delta)<=N
        bound = 16*theta*math.exp(2*delta)/N**2
        vals = []
        for seed in range(8):
            row = archive[N,seed]
            assert row["length_hypothesis_met"] and (row["d"],row["L"],row["H"]) == (8,2,2)
            assert (row["beta"],row["R"],row["mlp_target"]) == (BETA,R,PRODUCT)
            def observe(stage,states,S,T):
                if stage=="input":
                    assert len(S)==1 and len(T)==2 and len(set(S+T))==3
                    assert min(S+T)>=N//2 and max(S+T)<N-1
                    for i,j in states:
                        for p,q,changed in [(1-i,j,S),(i,1-j,T)]:
                            diff = (states[i,j]!=states[p,q]).any(axis=1)
                            assert set(np.flatnonzero(diff))<=set(changed)
                if stage=="input" or stage.startswith(("mlp","att")):
                    cap = 1.
                    if stage!="input":
                        layer = data["layers"][int(stage[-1])]
                        cap = layer["r_mlp_cap"]*(1+layer["m_cap"] if stage.startswith("mlp") else 1)
                    assert max(np.linalg.norm(x,axis=1).max() for x in states.values()) <= cap+1e-12
            def before(i,states,heads,S,T):
                for B,V in heads:
                    assert np.linalg.norm(B,2)<=data["caps"]["beta0"]
                    assert np.linalg.norm(V,2)<=data["caps"]["R0"]
            def mlp(i,fn):
                weights = dict(zip(fn.__code__.co_freevars,fn.__closure__))
                for name in ("W1","W2","W3"):
                    assert np.linalg.norm(weights[name].cell_contents,2)<=data["caps"]["W"]
            value = run(N,8,2,2,BETA,R,PRODUCT,seed,observe=observe,
                        before_attention=before,observe_mlp=mlp)
            assert math.isclose(value,row["mixed_difference_final"],rel_tol=1e-6,abs_tol=1e-15)
            assert 0<value<=bound
            vals.append(value)
        med = float(np.median(vals))
        rows.append(dict(N=N,values=vals,median=med,maximum=max(vals),bound=bound,
                         ratio=bound/med,scaled_median=N*N*med))
        print(N,med,max(vals),bound,bound/med,flush=True)
    return rows


if __name__=="__main__":
    data,theta,delta=caps()
    trace=[]
    pc=exhaustive(trace)
    assert 4*math.exp(delta)<=pc["n"]+1
    pc["bound"]=8*theta*math.exp(2*delta)/(pc["n"]+1)**2
    coarse = coarse_recurrence(data["layers"], 2)[-1]["theta"]
    pc["coarse_bound"] = 8*coarse*math.exp(2*delta)/(pc["n"]+1)**2
    assert 28.19637440 < pc["coarse_bound"] < 28.19637445
    assert 5.76301586 < pc["bound"] < 5.76301588
    assert pc["maximum"]<=pc["bound"]
    print(pc,theta,delta,4*math.exp(delta),flush=True)
    gap=gap_diagnostic(trace,data,theta,delta,pc)
    print("Gap stages:",gap["stages"])
    rows=sample(data,theta,delta)
    slope=math.log(rows[-1]["median"]/rows[0]["median"])/math.log(NS[-1]/NS[0])
    print("Endpoint slope:",slope)
    result=dict(numpy=np.__version__,theta=theta,delta=delta,threshold=4*math.exp(delta),
                pc=pc,random=rows,slope=slope,gap=gap)
    (HERE/"swiglu_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    def sci(x):
        mantissa, exp = f"{x:.2e}".split("e")
        return rf"$ {mantissa}\times10^{{{int(exp)}}}$"

    table = [str(row["N"])+" & "+" & ".join(
        sci(row[key]) for key in ("median","maximum","bound","ratio")
    )+r" \\" for row in rows]
    (HERE/"swiglu_rows.tex").write_text("\n".join(table)+"\n")

    # Appendix D.3, successive substitutions for the same four inputs.
    labels = {
        "common": r"Common numerical budgets",
        "weight_budget": r"Use $w=0.2$ and recompute radii and $\Delta$",
        "measured_first": r"Insert observed $(P,Q,Q')$ into~\eqref{eq:actual-att}",
        "measured_edges": r"Replace $O$ by the largest observed edge norm",
        "measured_pre_edge": r"Use observed $\tilde P$ in~\eqref{eq:actual-mlp}",
        "only_d4": r"Keep only the active interaction (D4) as below",
        "measured_attention": r"Insert observed $\tilde Q$ into~\eqref{eq:actual-mlp}",
        "measured_mlp": r"Use $\|\delta h_N^{(2)}\|/2$",
        "exact_margin": r"Use the actual readout gap",
    }
    table = []
    previous = None
    for key, label in labels.items():
        value = gap["stages"][key]
        if value < 0.001:
            mantissa, exp = f"{value:.3e}".split("e")
            printed = rf"{mantissa}\times10^{{{int(exp)}}}"
        else:
            printed = f"{value:.5g}"
        ratio = "--" if previous is None else f"{previous / value:.4g}"
        table.append(label + " & $" + printed + "$ & " + ratio + r" \\")
        previous = value
    (HERE/"gap_rows.tex").write_text("\n".join(table)+"\n")

"""Recompute the E4/E5 table bodies from archived outputs, without retraining."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "experiments"


def rows(path):
    return [json.loads(line) for line in (DATA / path).read_text().splitlines() if line.strip()]


def sci(x):
    m, e = f"{x:.2e}".split("e")
    return rf"$ {m}\times10^{{{int(e)}}}$"


def e4():
    records = [r for r in rows("gpu/results_v3_wc.jsonl") if r["k"] == 2]
    assert len(records) == 54
    assert all(r["causal"] and r["beta"] == 2 and r["R"] == 1 for r in records)
    totals = [0, 0, 0]
    ratios = []
    out = []
    for n in (8, 16, 32):
        for h in (2, 4):
            group = [r for r in records if (r["n"], r["H"]) == (n, h)]
            base, = [r for r in group if r["strategy"] == "constr"]
            runs = [r for r in group if r["strategy"] != "constr"]
            assert len(runs) == 8
            assert {(r["strategy"], r["seed"], r["T"]) for r in runs} == {
                (s, i, t) for i in (0, 1) for s, t in
                [("warm:0.003", 300), ("warm:0.03", 300), ("curr", 300), ("curr", 1000)]}
            assert all(math.isfinite(r[k]) for r in group for k in ("gamma", "gamma_wc"))
            pos = [r for r in runs if r["gamma"] > 0]
            failed = sum(r["gamma_wc"] < 0 for r in pos)
            totals = [a+b for a,b in zip(totals, (len(runs), len(pos), failed))]
            best = max(r["gamma_wc"] for r in runs)
            ref = base["gamma_wc"]
            assert ref > 0 and math.log((n+1)/4) < 4*(1+h)**2
            ratios.append((best/ref,n,h))
            out.append(f"{n} & {h} & {len(pos)} & {failed} & {sci(best)} & {sci(ref)}" + r" \\")
    print("E4 searched / initially positive / then negative:", totals)
    print("E4 best ratio, n, H:",max(ratios))
    assert totals == [48,26,14] and sum(q>1 for q,_,_ in ratios)==1
    return out


def e5():
    out = []
    for file,beta,R in [("run_b2.log",2,1), ("run_b05.log",0.5,0.5)]:
        data = rows("e5/"+file)
        assert [x["n"] for x in data] == [8,16,32,64]
        for row in data:
            n = row["n"]
            N = n+1
            assert math.log(N/4) < 2*beta*(1+2*R)**2
            # Verify the log-to-budget assignment using both closed-form controls.
            def kappa(gap):
                v = math.expm1(gap)
                return v/(v+N)
            gap2 = beta*R*kappa(beta/2)/4
            for key, gap in [("constr_MDmin",gap2),("F_MDmin",1)]:
                expected = math.sqrt(2)*R*kappa(gap)
                assert math.isclose(row[key],expected,rel_tol=1e-8), (file,n,key)
        for key,label in [("constr_MDmin","Fixed"),("opt_MDmin","Optimized"),("F_MDmin","Growing gain")]:
            vals = [row[key] for row in data]
            slope = math.log(vals[-1]/vals[0])/math.log(64/8)
            out.append(f"$({beta},{R})$ & {label} & "+" & ".join(map(sci,vals))+f" & $ {slope:.2f}$"+r" \\")
    return out


if __name__ == "__main__":
    for name, result in [("e4",e4()),("e5",e5())]:
        (HERE / f"{name}_rows.tex").write_text("\n".join(result)+"\n")
        print(*result,sep="\n")

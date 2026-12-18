"""Reproduce the reported numbers and build the paper without modifying its sources."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "icml2027"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def lean():
    subprocess.run(["lake", "build"], cwd=ROOT, check=True)
    counts = {
        "icml2027/CheckClaims.lean": 49,
        "audits/SwiGLUFiniteCheck.lean": 12,
        "audits/SwiGLUScalarCheck.lean": 3,
        "audits/RegroupCheck.lean": 36,
        "audits/ReLUPolynomial.lean": 22,
        "audits/OneHeadComparison.lean": 9,
        "audits/OneHeadLabels.lean": 14,
        "audits/OneHeadLabelBump.lean": 12,
        "audits/OneHeadLabelBalls.lean": 9,
        "audits/OneHeadLabelSum.lean": 9,
        "audits/OneHeadLabelMargin.lean": 8,
        "audits/OneHeadLabelTwoHop.lean": 6,
        "audits/OneHeadCubic.lean": 18,
        "audits/OneHeadLipschitz.lean": 8,
        "audits/OneHeadReLU.lean": 12,
        "audits/OneHeadSmooth.lean": 21,
        "audits/OneHeadSmoothMargin.lean": 12,
        "audits/OneHeadUpper.lean": 12,
    }
    for name, count in counts.items():
        text = subprocess.check_output(["lake", "env", "lean", name], cwd=ROOT, text=True)
        rows = re.findall(r"^'([^']+)' depends on axioms: \[([^\]]+)\]", text, re.M)
        names = {k for k, _ in rows}
        axioms = {x.strip() for _, line in rows for x in line.split(",")}
        check(len(names) == len(rows) == count, name + " count")
        check(axioms <= {"propext", "Classical.choice", "Quot.sound"}, str(axioms))
        if name.startswith("icml"):
            table = (PAPER / "lean_declarations.tex").read_text()
            table += (PAPER / "label_geometry.tex").read_text()
            check((ROOT / name).read_text().count("#check ") == 18, "statement count")
            listed = re.findall(r"\\path\{(\w+\.[^}]+)\}", table)
            check(len(listed) == len(names) and set(listed) == names, "Appendices B/F mismatch")
        print(name, len(names), sorted(axioms), flush=True)


def compare(x, y, key="result"):
    if isinstance(x, dict):
        check(x.keys() == y.keys(), key)
        for k in x:
            compare(x[k], y[k], key + "." + k)
    elif isinstance(x, list):
        check(len(x) == len(y), key)
        for i, (a, b) in enumerate(zip(x, y)):
            compare(a, b, f"{key}[{i}]")
    elif isinstance(x, float):
        check(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-15), f"{key}: {x} vs {y}")
    else:
        check(x == y, f"{key}: {x} vs {y}")


def reproduce(dest, skip_pdf=False):
    if (ROOT / "SHA256SUMS").exists():
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        paper = base / "icml2027"
        shutil.copytree(PAPER, paper, ignore=shutil.ignore_patterns("*.pdf", "__pycache__"))
        for rel in ("e5/run_b2.log", "e5/run_b05.log", "gpu/results_v3_wc.jsonl"):
            path = base / "experiments" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "experiments" / rel, path)
        folder = base / "experiments/e5_mlp"
        folder.mkdir(parents=True)
        for name in ("swiglu_bound_compare.py", "swiglu_layerwise.py", "swiglu_scaling.py",
                     "swiglu_gap_decomposition.py", "swiglu_bound_compare_results.jsonl"):
            shutil.copyfile(ROOT / "experiments/e5_mlp" / name, folder / name)
        for script in (ROOT / "audits/relu_polynomial_check.py",
                       ROOT / "audits/swiglu_interval.py", paper / "search_tables.py",
                       paper / "swiglu_checks.py"):
            subprocess.run([sys.executable, "-I", str(script)], cwd=base, check=True)
        for name in ("e4_rows.tex", "e5_rows.tex", "swiglu_rows.tex", "gap_rows.tex"):
            check((paper/name).read_bytes() == (PAPER/name).read_bytes(), name)
        data = "swiglu_checks.json"
        compare(json.loads((PAPER/data).read_text()), json.loads((paper/data).read_text()))
        print("All four tables match exactly. Numerical checks passed.", flush=True)
        shutil.copyfile(paper/data, dest/data)
        if skip_pdf:
            print("PDF build skipped by request.")
            return
        if not all((paper / f).exists() for f in ("icml2027.sty", "icml2027.bst")):
            raise SystemExit("Use --skip-pdf for table checks. See REPRODUCE.md for the external styles.")
        subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=paper, check=True)
        log = (paper / "main.log").read_text()
        check(not re.search(r"undefined|Overfull|multiply defined", log, re.I), "TeX log")
        check("Warning--" not in (paper/"main.blg").read_text(), "Bibliography warning")
        for name in ("main.pdf", "main.log", "main.blg"):
            shutil.copyfile(paper/name, dest/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="also build and inspect the Lean proofs")
    parser.add_argument("--skip-pdf", action="store_true", help="check tables without the ICML template or Tectonic")
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    if args.lean:
        lean()
    reproduce(args.out.resolve(), args.skip_pdf)

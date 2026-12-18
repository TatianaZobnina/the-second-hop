"""Build a named Lean source release from this repository."""
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

PUB = Path(__file__).resolve().parent
ROOT = PUB.parent
OUT = PUB / "named"
NAME = "Sharp-Margins-Zobnina-Lean"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    paths = [ROOT / name for name in ("Math.lean", "lean-toolchain", "lakefile.toml",
             "lake-manifest.json", "icml2027/CheckClaims.lean")]
    paths.extend((ROOT / "Math").rglob("*.lean"))
    paths.extend((ROOT / "audits").glob("*.lean"))
    files = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in paths}
    paper = "\n".join((ROOT / "icml2027" / name).read_text()
                      for name in ("lean_declarations.tex", "label_geometry.tex"))
    return files, re.findall(r"\\path\{([\w.]+)\}", paper)


def guide(files, names):
    checks = files["icml2027/CheckClaims.lean"].decode()
    expected = [n.removeprefix("AttentionHead.") for n in names]
    if len(set(names)) != 49 or expected != re.findall(r"^#print axioms (\S+)", checks, re.M):
        raise ValueError("Reconcile the paper index and Lean checks")
    sections = {
        0: "Theorem 1 · Multilayer bound and attention-only case",
        2: "Theorem 2 · Comparison on a common uniform head",
        8: "Four inputs and the mixed difference",
        13: "Head derivatives, residual layers and depth induction",
        20: "SiLU and SwiGLU derivative bounds",
        24: "Proposition 5 and Appendix D.1 · Two-layer SwiGLU witness",
        30: "Regrouped recurrence and numerical certificate",
        37: "Proposition 3 · Three-head polynomial ReLU construction",
        38: "Proposition 4 · Variable heads and optimal order",
        41: "Appendix F · Arbitrary labels and two-hop specialization",
    }
    modules = {4:"OneHeadLipschitz", 6:"OneHeadReLUCircuit", 24:"SwiGLULowerMargin",
               35:"RegroupNumeric", 37:"ReLUMargin", 38:"ReLUUpper", 39:"ReLUOptimal",
               41:"OneHeadLabels", 46:"OneHeadLabelMargin"}
    rows = ["# Proof index", "", "The order follows Appendix B, then Appendix F. "
            "If your reader ignores line anchors, search the linked file for the declaration's last component."]
    links = {}
    for i, name in enumerate(names):
        if i in sections:
            rows += ["", "## " + sections[i], "", "| Lean declaration | File and line |",
                     "|---|---|"]
        pattern = re.compile(r"\b(?:theorem|lemma|abbrev|def|structure)\s+(?:[\w.]+\.)?"
                             + re.escape(name.split(".")[-1]) + r"\b")
        matches = [(p, j) for p, data in files.items() if p.startswith("Math/")
                   and (i not in modules or Path(p).stem == modules[i])
                   for j, line in enumerate(data.decode().splitlines(), 1) if pattern.search(line)]
        if len(matches) != 1:
            raise ValueError((name, matches))
        p, j = matches[0]
        links[i] = f"[{Path(p).name} L{j}]({p}#L{j})"
        rows.append(f"| `{name}` | {links[i]} |")
    return "\n".join(rows) + "\n", links


def build():
    files, names = sources()
    index, links = guide(files, names)
    files["PROOFS.md"] = index.encode()
    readme = (PUB / "named_README.md.in").read_text()
    files["README.md"] = re.sub(r"@(\d+)@", lambda m: links[int(m[1])], readme).encode()
    for name in ("LICENSE", "NOTICE"):
        files[name] = (ROOT / name).read_bytes()
    files["SHA256SUMS"] = "".join(f"{sha(v)}  {k}\n" for k,v in sorted(files.items())).encode()
    OUT.mkdir(exist_ok=True)
    archive = OUT / (NAME + ".zip")
    with ZipFile(archive, "w") as z:
        for k,v in sorted(files.items()):
            info = ZipInfo(NAME + "/" + k)
            info.external_attr = 0o100644 << 16
            z.writestr(info, v, ZIP_DEFLATED)
    (OUT / "SHA256SUMS").write_text(f"{sha(archive.read_bytes())}  {archive.name}\n")
    print(archive, len(files), "files")


if __name__ == "__main__":
    build()

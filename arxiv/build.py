"""Build the named preprint in a temporary directory using supplied style files."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "icml2027"
TEMPLATE = {
    "icml2027.sty": "3a61b88dc041e0f1db75cd8ff0a8e5396979cfb88cbde684333eb1a0ae585e30",
    "icml2027.bst": "2293922aac5d59628b33d333cf3a3bc9e53f3c8a2c6d2cc4e1b0df2c32a708f8",
}


def build(styles, out):
    files = {p.name: p.read_bytes() for p in PAPER.glob("*.tex")}
    files["references.bib"] = (PAPER / "references.bib").read_bytes()
    for name, digest in TEMPLATE.items():
        data = (styles / name).read_bytes()
        # The distributed bibliography style adds one trailing space in a comment.
        if (name == "icml2027.bst" and sha256(data).hexdigest() ==
                "0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764"):
            data = data.replace(b"natbib package \n", b"natbib package\n", 1)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Different template version: {name}. See REPRODUCE.md")
        files[name] = data
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "arxiv-source.zip"
    with ZipFile(archive, "w") as z:
        for name, data in sorted(files.items()):
            z.writestr(ZipInfo(name), data, ZIP_DEFLATED)
    with TemporaryDirectory() as tmp:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        subprocess.run(["tectonic", "--keep-logs", "--keep-intermediates", "main.tex"],
                       cwd=tmp, check=True)
        log = (Path(tmp) / "main.log").read_text()
        if any(t in log for t in ("undefined references", "undefined citations", "multiply defined", "Overfull")):
            raise ValueError("Check references and page layout")
        if (Path(tmp) / "main.bbl").read_text().count(r"\bibitem") != 30:
            raise ValueError("Check bibliography")
        (out / "main.pdf").write_bytes((Path(tmp) / "main.pdf").read_bytes())
    print(f"Local build in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("styles", type=Path, help="Directory with the two ICML 2027 style files")
    build(parser.parse_args().styles, ROOT / "reproduced" / "preprint")

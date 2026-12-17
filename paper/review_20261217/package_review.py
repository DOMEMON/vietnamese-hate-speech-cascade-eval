"""Check and package the review copy. Supply the path to the Tectonic executable."""
import argparse
import csv
import hashlib
import re
import runpy
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
SUPP = HERE / "supplement"
BASE = HERE / "build"
PDF = BASE / "main.pdf"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pack(root, paths, dest):
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            z.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(dest) as z:
        check(z.testzip() is None, dest)


def verify_content():
    tex = (SOURCE/"main.tex").read_text(encoding="utf8")
    keys = set(re.findall(r"@\w+\{([a-z0-9]+),", (SOURCE/"references.bib").read_text(encoding="utf8")))
    used = set(k for group in re.findall(r"\\cite[a-z]*\{([^}]+)\}",tex) for k in group.split(","))
    check(keys == used and len(keys) == 30, "reference keys")
    log = (BASE/"main.log").read_text(encoding="utf8")
    check(not re.search(r"Overfull|undefined|Missing character|multiply defined|LaTeX Warning:", log), "TeX log")
    check((BASE/"main.bbl").read_text(encoding="utf8").count(r"\bibitem") == 30, "bibliography")
    with fitz.open(PDF) as doc:
        text = "\n".join(p.get_text() for p in doc)
        check(doc.metadata["author"] == "Anonymous" and "Anonymous" in doc[0].get_text(), "title")
        check(not re.search(r"@gmail|@fpt|ORCID|\?\?|development screen|journal-era|guarded|Use of generative AI",text,re.I), "review version")
        check("\ufffd" not in text, "replacement glyph")
        names = doc.resolve_names()
        for category, count in {"table":11,"figure":3,"algorithm":3,"equation":11,"proposition":1}.items():
            check(sum(k.startswith(category+".") for k in names)==count, category)
        for p in doc:
            for link in p.get_links():
                target = link.get("nameddest")
                if target:
                    check(target in names and names[target]["page"]==link["page"], target)
        links = {l.get("uri") for p in doc for l in p.get_links()}
        check("https://github.com/DOMEMON/vietnamese-hate-speech-cascade-eval" in links, "code")
        check("https://doi.org/10.1109/ETECOM71863.2026.11811247" in links, "PAC DOI")
        flat = re.sub(r"-\s+", "-", re.sub(r"\s+", " ", text))
        check("Bui, H., & Le, N.-T. (2026). PAC-HateDet: A hybrid PhoBERT-attention pooling-CNN" in flat and "944–949" in flat, "conference details")
        print(len(doc), "pages;", len(used), "references")
    with (SUPP/"confusion_by_seed.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        check(len(rows)==60 and all(int(r["support"])==sum(int(r["pred_"+k]) for k in
              ["clean","offensive","hate"]) for r in rows), "confusion matrices")
    for path in SUPP.iterdir():
        if path.is_file():
            data = path.read_text(encoding="utf-8-sig")
            check(not re.search(r"@gmail|@fpt|[A-Za-z]:[\\/]|row_id|user_id|raw_text|free_text|review_text",data), path)


def same_pages(first, second):
    with fitz.open(first) as a, fitz.open(second) as b:
        check(len(a)==len(b), "page count")
        for p,q in zip(a,b):
            check(p.get_text()==q.get_text(), "page text")
            check(p.get_pixmap().digest==q.get_pixmap().digest, "rendered page")


def package(exe):
    verify_content()
    src = BASE / "LaTeX_Review.zip"
    esm = BASE / "ESM_1.zip"
    files = ["main.tex","references.bib","sn-jnl.cls","sn-apacite.bst",
             "figures/Fig1.pdf","figures/Fig2.pdf","figures/Fig3.pdf"]
    pack(SOURCE, [SOURCE/f for f in files], src)
    agg = [p for p in SUPP.iterdir() if p.suffix in {".csv",".json"} or p.name in {"README.txt","plot_results.py"}]
    check(len(agg)==20, "supplement manifest")
    pack(SUPP, agg, esm)
    with tempfile.TemporaryDirectory(dir=BASE) as t:
        fresh = Path(t)
        for path,folder in ((src,"source"),(esm,"aggregate")):
            with zipfile.ZipFile(path) as z:
                z.extractall(fresh/folder)
        res=subprocess.run([exe,"--only-cached","main.tex"],cwd=fresh/"source",capture_output=True)
        if res.returncode:
            raise RuntimeError(res.stderr.decode(errors="replace")[-1300:])
        same_pages(PDF, fresh/"source/main.pdf")
        runpy.run_path(str(fresh/"aggregate/plot_results.py"),run_name="__main__")
        for label in ("Fig2.pdf","Fig3.pdf"):
            same_pages(SOURCE/"figures"/label,fresh/"aggregate/figures"/label)
    for f,name in [(PDF,"Journal_Review.pdf"),(src,src.name),(esm,esm.name)]:
        shutil.copyfile(f,HERE/name)
        print(name, f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()[:12])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tectonic")
    package(parser.parse_args().tectonic)

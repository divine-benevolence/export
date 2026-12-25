#!/usr/bin/env python3
"""Write labs.md: every lab of the guide on one page, in the order of the chapters. --check only compares."""
import pathlib, re, sys, yaml
root = pathlib.Path(__file__).resolve().parent.parent
nav = yaml.safe_load((root / "_data/nav.yml").read_text()); out, n = [], 0
for g in nav:
    for p in g["pages"]:
        f = root / (p["url"][1:] + ".md")
        if not p.get("n") or not f.exists(): continue
        labs = re.findall(r'<div class="lab" data-lab="([\w-]+)"></div>', f.read_text())
        if labs: n += len(labs); out.append(f"## [{p['title']}]({f.name})\n\n" + "\n".join(f'<div class="lab" data-lab="{l}"></div>' for l in labs) + "\n")
t = f"---\ntitle: All labs\ndek: The {n} live labs of this guide on one page, in the order of the chapters.\nwide: true\nbodyclass: no-terms\n---\n" + "\n".join(out)
f = root / "labs.md"
if "--check" in sys.argv: sys.exit(not f.exists() or f.read_text() != t)
f.write_text(t); print(n, "labs")

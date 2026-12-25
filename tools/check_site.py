#!/usr/bin/env python3
"""Check the site: structure rules, figure and lab ids, sources, links. Run after `jekyll build`.

usage: python3 tools/check_site.py [_site] [/baseurl]
"""
import json, pathlib, re, subprocess, sys
import html as H
from html.parser import HTMLParser

ROOT = pathlib.Path(__file__).resolve().parent.parent
site = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site")
base = sys.argv[2] if len(sys.argv) > 2 else re.search(r'^baseurl:\s*"?([^"\n]*)', (ROOT / "_config.yml").read_text(), re.M).group(1)
errs = []
err = errs.append

import yaml
data = lambda n: yaml.safe_load((ROOT / "_data" / n).read_text(encoding="utf-8"))
nav, sources, gloss = data("nav.yml"), data("sources.yml"), data("glossary.yml")
pages = [dict(p, part=g["part"]) for g in nav for p in g["pages"]]

# 1. Sources & Further Reading is the last page
if pages[-1]["url"] != "/sources": err("the last navigation entry must be /sources")

# 2. the appearance button is a palette icon with no label
lay = (ROOT / "_layouts/default.html").read_text()
btn = re.search(r'<button[^>]*id="prefsOpen".*?</button>', lay, re.S).group(0)
if "palette-ic" not in btn or re.sub(r"<[^>]+>", "", btn).strip(): err("the appearance button must be the palette icon only")

# 3. ids registered in JS
js = "const w={};globalThis.window=globalThis;globalThis.addEventListener=()=>{};" + "".join(
    (ROOT / "assets/js" / f).read_text() + "\n;" for f in ["viz.js", "more.js", "data.js", "figs.js", "labs.js"]) + "console.log(JSON.stringify(V._ids()))"
ids = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)

# 4. page rules
used = set()
for p in pages:
    if p["url"] == "/": continue
    f = next((x for x in [ROOT / (p["url"][1:] + e) for e in (".md", ".html")] if x.exists()), None)
    if not f: err(f"{p['url']}: no source file"); continue
    t = f.read_text(encoding="utf-8"); fm = yaml.safe_load(t.split("---", 2)[1])
    if p.get("n"):
        for k in ("dek", "sum", "near", "ten", "try", "quiz", "src"):
            if not fm.get(k): err(f"{f.name}: front matter lacks '{k}'")
        if not re.search(r'data-fig="|class="shot|class="pics', t): err(f"{f.name}: no figure")
        if 'data-lab="' not in t: err(f"{f.name}: no lab")
    for s in fm.get("src") or []:
        used.add(s)
        if s not in sources: err(f"{f.name}: unknown source '{s}'")
for g in gloss:
    if g.get("u") and not any(g["u"].split("#")[0] == p["url"] for p in pages): err(f"glossary '{g['t']}': page {g['u']} is not in the navigation")

# the periodic table: unique symbols, known groups and categories, links to real pages
el = data("elements.yml"); seen = {}
for e in el["els"]:
    if e["s"] in seen: err(f"elements: symbol {e['s']} used by {seen[e['s']]} and {e['name']}")
    seen[e["s"]] = e["name"]
    if e["c"] not in [c["id"] for c in el["cats"]] or not 0 <= e["g"] < len(el["groups"]): err(f"elements: {e['name']}: unknown group or category")
    if not any(e["u"].split("#")[0] == p["url"] for p in pages): err(f"elements: {e['name']}: page {e['u']} is not in the navigation")
# every source is used, and labs.md is up to date
for s in sorted(set(sources) - used): err(f"source '{s}' is not used by any page")
if subprocess.run([sys.executable, str(ROOT / "tools/build_labs.py"), "--check"]).returncode: err("labs.md is stale: run tools/build_labs.py")

# 5. built pages: figure ids, internal links, anchors, unrendered Liquid
class P(HTMLParser):
    def __init__(s): super().__init__(); s.ids, s.links, s.figs, s.labs = set(), [], [], []
    def handle_starttag(s, tag, at):
        a = dict(at)
        if a.get("id"): s.ids.add(a["id"])
        if tag == "a" and a.get("href"): s.links.append(a["href"])
        if a.get("src"): s.links.append(a["src"])
        if a.get("data-fig"): s.figs.append(a["data-fig"])
        if a.get("data-lab"): s.labs.append(a["data-lab"])
doc = {}
for f in site.rglob("*.html"):
    p = P(); raw = f.read_text(encoding="utf-8"); p.feed(raw); doc[f.relative_to(site).as_posix()] = p
    body = re.sub(r"<(pre|code|script|style)[^>]*>.*?</\1>", "", raw, flags=re.S)
    for bad in ("{{", "{%", "markdown=\"1\""):
        if bad in body: err(f"{f.name}: unrendered {bad}")
    if re.search(r"<p>\s*\|", body): err(f"{f.name}: a table did not render")
def find(path):
    path = path[len(base):].lstrip("/") if path.startswith(base) else None
    if path is None: return None
    for c in (path, path + ".html", (path + "/index.html").lstrip("/")):
        if (site / c).is_file(): return c
for name, p in doc.items():
    for x in p.figs:
        if x not in ids["figs"]: err(f"{name}: unknown figure '{x}'")
    for x in p.labs:
        if x not in ids["labs"]: err(f"{name}: unknown lab '{x}'")
    for l in p.links:
        l = H.unescape(l)
        if re.match(r"^(https?:|mailto:|data:)", l): continue
        path, _, frag = l.partition("#")
        tgt = name if not path else find(path) if path.startswith("/") else find(base + "/" + (pathlib.PurePosixPath(name).parent / path).as_posix().replace("./", ""))
        if not tgt: err(f"{name}: broken link {l}")
        elif frag and tgt.endswith(".html") and frag not in doc[tgt].ids: err(f"{name}: missing anchor {l}")
for j in ("assets/search.json", "assets/glossary.json"): json.loads((site / j).read_text(encoding="utf-8"))
allfig = {x for p in doc.values() for x in p.figs}; alllab = {x for p in doc.values() for x in p.labs}
for x in sorted(set(ids["figs"]) - allfig): err(f"figure '{x}' is never used")
for x in sorted(set(ids["labs"]) - alllab): err(f"lab '{x}' is never used")
print("\n".join(errs) or f"ok: {len(doc)} pages, {len(allfig)} figures, {len(alllab)} labs, {len(gloss)} terms, {len(sources)} sources, {len(el['els'])} elements")
sys.exit(bool(errs))

#!/usr/bin/env python3
"""Run the example of every tile of the periodic table (`x`) and write what it printed to _data/elements_out.json.
A tile whose example needs a graphics card, a download or a device carries `norun: true` and shows no output. --check compares."""
import json, os, pathlib, subprocess, sys, tempfile, yaml
from concurrent.futures import ThreadPoolExecutor
root = pathlib.Path(__file__).resolve().parent.parent; D = yaml.safe_load((root / "_data/elements.yml").read_text()); pre = D.get("prelude", "")
def go(e):
    with tempfile.TemporaryDirectory() as w:
        env = {**os.environ, "PYTHONPATH": str(root / "code"), "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONWARNINGS": "ignore", "PYTHONHASHSEED": "0"}
        r = subprocess.run([sys.executable, "-c", pre + "\n" + e["x"]], capture_output=True, text=True, cwd=w, env=env, timeout=200)
        return e["s"], r.returncode, r.stdout.rstrip(), r.stderr[-500:]
with ThreadPoolExecutor(4) as ex: res = list(ex.map(go, [e for e in D["els"] if e.get("x") and not e.get("norun")]))
bad = [r for r in res if r[1]]
for r in bad: print("==", r[0], r[3])
out = json.dumps({s: o for s, c, o, _ in res if o}, indent=1, ensure_ascii=False) + "\n"; f = root / "_data/elements_out.json"
if "--check" in sys.argv: bad = bad or (f.read_text() != out and ["stale"])
else: f.write_text(out)
print(len(res), "examples,", len(bad), "problems"); sys.exit(bool(bad))

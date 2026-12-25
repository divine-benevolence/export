#!/usr/bin/env python3
"""Run every ```python or ```bash block that is followed by a ```text block, and write or check its output.

python3 tools/run_snippets.py [page ...]           fill in the outputs
python3 tools/run_snippets.py --check [page ...]   fail if a printed output is stale

Every block starts in a new empty folder, on one thread, without a graphics card. The files of code/ can be imported.
Numbers may differ by 2 in the last printed digit, because processors round differently. A block that begins with
"# timed" is run too, but its numbers are not compared: they belong to the machine named on the page.
A block that begins with "# network" downloads something; --offline leaves it out. Set HF_HOME to keep the downloads.
"""
import os, pathlib, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
root = pathlib.Path(__file__).resolve().parent.parent
check = "--check" in sys.argv; only = [a.removesuffix(".md") for a in sys.argv[1:] if not a.startswith("-")]
RX = re.compile(r"```(python|bash)\n((?:(?!```).)*?)```\n```text\n(.*?)```", re.S); NUM = re.compile(r"-?\d+\.?\d*(?:e[-+]?\d+)?")
def go(job):
    f, m = job
    with tempfile.TemporaryDirectory() as home:
        work = pathlib.Path(home, "work"); work.mkdir()
        env = {**os.environ, "HOME": home, "PATH": str(pathlib.Path(sys.executable).parent) + ":" + os.environ["PATH"], "PYTHONPATH": str(root / "code"), "OMP_NUM_THREADS": "1", "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "100",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "", "TORCH_CPP_LOG_LEVEL": "ERROR", "TQDM_DISABLE": "1", "JAX_PLATFORMS": "cpu", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TRANSFORMERS_VERBOSITY": "error"}
        cmd = [sys.executable, "-c", m[2]] if m[1] == "python" else ["bash", "-c", m[2]]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=work, env=env, timeout=280)
        out = "\n".join(l.rstrip() for l in r.stdout.replace(str(work), ".").replace(home, "~").rstrip().splitlines()) + "\n"
    return r.returncode, out, r.stderr
def same(a, b, timed):
    if a == b: return True
    if NUM.sub("#", a) != NUM.sub("#", b): return False
    if timed: return True
    for x, y in zip(NUM.findall(a), NUM.findall(b)):
        if x != y and ("." not in x or abs(float(x) - float(y)) > max(2.01 * 10 ** -len(x.split("e")[0].split(".")[1]), abs(float(x)) * 2e-3)): return False
    return True
pages = {f: f.read_text() for f in sorted(root.glob("*.md")) if not only or f.stem in only}
jobs = [(f, m) for f, t in pages.items() for m in RX.finditer(t) if not ("--offline" in sys.argv and m[2].startswith("# network"))]; bad = 0
clock = [i for i, (f, m) in enumerate(jobs) if m[2].startswith("# timed")]; rest = [i for i in range(len(jobs)) if i not in clock]; res = {}
with ThreadPoolExecutor(4) as ex: res.update(zip(rest, ex.map(go, [jobs[i] for i in rest])))
for i in clock: res[i] = go(jobs[i])           # alone, so that nothing disturbs the clock
new = dict(pages)
for (f, m), (code, out, er) in zip(jobs, (res[i] for i in range(len(jobs)))):
    if code: bad += 1; print("==", f.name, "\n", m[2][:300], "\n", er[-900:]); continue
    if check:
        if not same(out, m[3], m[2].startswith("# timed")): bad += 1; print(f"== {f.name}: stale output\n{out}--- page says\n{m[3]}")
    elif not (m[2].startswith("# timed") and m[3].strip() and same(out, m[3], True)): new[f] = new[f].replace(m[0], f"```{m[1]}\n{m[2]}```\n```text\n{out}```")
for f, t in new.items():
    if t != pages[f]: f.write_text(t)
print(f"{len(jobs)} snippets, {bad} problems"); sys.exit(bool(bad))

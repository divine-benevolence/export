#!/usr/bin/env python3
"""Make the film of this guide from script.yml: voice, timing, pictures, captions.

    python3 shots.py NAME .cache/shots/NAME            the Blender shots, one after the other (bpy; about 5 minutes each; FILM_FINE=1 for fast ones)
    python3 make.py [--stills DIR]      everything else, about five minutes

1. Speaks every scene with Pocket TTS (Kyutai, CC BY 4.0, runs on a processor), checks each clip with a speech recognizer
   and speaks it again if words are missing. Clips are kept in .cache/voice.
2. Finds the pauses between the sentences; they are the cues for what appears on the screen.
3. Turns the Blender frames (10 per second) into 24 per second with ffmpeg.
4. Draws the film in Chromium (stage.html, render.js), 1280 x 720, and adds sound at -16 LUFS.
Writes assets/video/{film.mp4,poster.jpg,film.en.vtt,film.chapters.vtt} and _data/video.json.
Needs: pocket-tts, transformers, pyyaml, soundfile, numpy; ffmpeg; node with playwright."""
import argparse, hashlib, json, os, pathlib, re, subprocess, sys
import numpy as np, soundfile as sf, yaml
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent.parent; C = pathlib.Path(os.environ.get("FILM_CACHE", HERE / ".cache")); OUT = ROOT / "assets/video"
ap = argparse.ArgumentParser(); ap.add_argument("--stills"); ap.add_argument("--workers", default="3"); ap.add_argument("--audio", action="store_true"); A = ap.parse_args(); F = yaml.safe_load((HERE / "script.yml").read_text()); A.voice, PACE = F["voice"], F.get("pace", .93); SR = 24000
# respellings for the voice only; captions keep the written form
SAY = {"JAX": "Jacks", "jit": "jit", "vmap": "vee map", "ONNX": "Onnix", "LiteLLM": "Lite L L M", "LiteRT": "Lite R T", "ExecuTorch": "Execu Torch", "PyTorch": "Pie Torch", "TensorRT": "Tensor R T", "GRPO": "G R P O", "DPO": "D P O", "torch.export": "torch export", "PyPI": "Pie P I", "Core AI": "Core A I"}
def spoken(t):
    for k, v in SAY.items(): t = re.sub(r"(?<![\w.])" + re.escape(k) + r"(?!\w)", v, t)
    return t
W_ = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
def words(t): return [w for w in re.sub(r"[^a-z' ]", " ", re.sub(r"[-–]", " ", t.lower())).split() if w not in W_ and w not in ("hundred", "thousand", "million", "point", "percent", "and", "a", "the")]
def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
path = lambda t: C / "voice" / (hashlib.sha1(f"{A.voice}|{t}".encode()).hexdigest()[:14] + ".wav")
def voices(texts):
    """one clip per scene; the best of up to four attempts"""
    (C / "voice").mkdir(parents=True, exist_ok=True); todo = [t for t in texts if not path(t).exists()]
    if todo:
        import torch, torchaudio.functional as AF; from pocket_tts import TTSModel; from transformers import WhisperForConditionalGeneration as WG, WhisperProcessor as WP
        torch.set_num_threads(3); m = TTSModel.load_model(); st = m.get_state_for_audio_prompt(A.voice); wp, wm = WP.from_pretrained("openai/whisper-base.en"), WG.from_pretrained("openai/whisper-base.en")
        def hear(a): x = wp(AF.resample(torch.tensor(a), SR, 16000).numpy(), sampling_rate=16000, return_tensors="pt"); return wp.batch_decode(wm.generate(x.input_features), skip_special_tokens=True)[0]
        for t in todo:
            best = None
            for k in range(4):
                torch.manual_seed(k); a = m.generate_audio(st, spoken(t)).numpy().astype("float32"); i = np.where(np.abs(a) > .004)[0]; a = a[max(0, i[0] - 700):i[-1] + 2400]; h = " ".join(hear(a[s:s + 28 * SR]) for s in range(0, len(a), 28 * SR)); e = distance(words(spoken(t)), words(h)) / max(1, len(words(t)))
                if best is None or e < best[0]: best = (e, a, h)
                if e < .08: break
            sf.write(C / "raw.wav", best[1], SR); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(C / "raw.wav"), "-af", f"atempo={PACE}", str(path(t))], check=True); print(f"{len(best[1]) / SR:5.1f} s  words wrong {best[0]:.0%}  {t[:50]}", "" if best[0] < .12 else "\n      heard: " + best[2], flush=True)
    return [sf.read(path(t), dtype="float32")[0] for t in texts]
_asr = None
def heard(a, f):
    """what was said and when, from the speech recognizer; kept next to the clip"""
    global _asr
    if not f.exists():
        import torch, torchaudio.functional as AF; from transformers import pipeline; torch.set_num_threads(2)
        _asr = _asr or pipeline("automatic-speech-recognition", "openai/whisper-base.en"); r = _asr(AF.resample(torch.tensor(a), SR, 16000).numpy(), return_timestamps=True, chunk_length_s=28); f.write_text(json.dumps([(c["text"], c["timestamp"][0], c["timestamp"][1]) for c in r["chunks"]]))
    return json.loads(f.read_text())
def cues(a, say, f):
    """where each sentence begins: the pause nearest to the time at which its first words were heard"""
    import difflib
    n = SR // 100; e = np.sqrt(np.convolve(a ** 2, np.ones(n * 3) / (n * 3), "same"))[::n]; q = e < max(.006, np.percentile(e, 92) * .045); P = []; s = None
    for i, v in enumerate(np.append(q, False)):
        if v and s is None: s = i
        if not v and s is not None:
            if i - s >= 9: P.append((s / 100, i / 100))
            s = None
    key = lambda w: re.sub(r"[^a-z0-9]", "", w.lower()); H = []; T, first = [], []
    for c, x, y in heard(a, f):                                             # a piece is about a sentence; inside it, share the time by letters
        ws = [w for w in c.replace("-", " ").split() if key(w)]; ln = np.cumsum([0] + [len(w) + 1 for w in ws]); H += [(key(w), x + ((y or len(a) / SR) - x) * ln[k] / ln[-1]) for k, w in enumerate(ws)]
    for line in say: first.append(len(T)); T += [key(w) for w in line.replace("-", " ").split() if key(w)]
    at = {}
    for m in difflib.SequenceMatcher(None, T, [w for w, _ in H], False).get_matching_blocks():
        for k in range(m.size): at[m.a + k] = H[m.b + k][1]
    D, L = len(a) / SR, np.cumsum([0] + [len(w) + 1 for w in T]); known = sorted(at); est = lambda i: at[i] if i in at else float(np.interp(L[i], [0] + [L[k] for k in known] + [L[-1]], [0] + [at[k] for k in known] + [D])); B, E = [0.], []
    for i in first[1:]:
        w = est(i); c = [g for g in P if g[1] > B[-1] + .4] or [(w, w)]; g = min(c, key=lambda g: abs(g[1] - w - .05) - .5 * min(.5, g[1] - g[0])); E.append(g[0]); B.append(g[1] - .02)
    return B, E + [D]
def frames(shot):
    src, dst = C / "shots" / shot, C / "f24" / shot; n = len(list(src.glob("*.jpg")))
    if not n: sys.exit(f"no frames of the shot {shot}: run shots.py first")
    if n > 60:                                                              # a fine shot: no interpolation needed
        if len(list(dst.glob("*.jpg"))) != n: dst.mkdir(parents=True, exist_ok=True); [f.unlink() for f in dst.glob("*.jpg")]; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src / "%04d.jpg"), "-vf", "scale=1280:720:flags=lanczos,unsharp=5:5:0.4", "-q:v", "2", str(dst / "%05d.jpg")], check=True)
    elif len(list(dst.glob("*.jpg"))) < (n - 2) * 2.4 * .9: dst.mkdir(parents=True, exist_ok=True); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(src / "%04d.jpg"), "-vf", "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none,scale=1280:720:flags=lanczos,unsharp=5:5:0.4", "-q:v", "2", str(dst / "%05d.jpg")], check=True)
    return dst, len(list(dst.glob("*.jpg")))
def ts(t): return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"
def split(a, b, text, width=80):
    out, cur = [], ""
    for w in text.split(): cur, out = (w, out + [cur]) if cur and len(cur) + 1 + len(w) > width else ((cur + " " + w).strip(), out)
    out.append(cur); t = a; T = sum(map(len, out)); r = []
    for c in out: d = (b - a) * len(c) / T; r.append((t, t + d, c)); t += d
    return r
clips = voices([" ".join(s["say"]) for s in F["scenes"]]); t, au, vtt, chap, data = 0., [], [], [], []
for i, (s, a) in enumerate(zip(F["scenes"], clips)):
    lead, tail = (1.3, .9) if i == 0 else (.7, .9); tail = 3.4 if i == len(clips) - 1 else tail; a0, a1 = cues(a, s["say"], path(" ".join(s["say"])).with_suffix(".json")); s["start"] = round(t, 3); s["at"] = [round(lead + x, 3) for x in a0]; s["dur"] = round(lead + len(a) / SR + tail, 3); s["at"][0] = .25
    for x, y, line in zip(a0, a1, s["say"]): vtt += split(t + lead + x, t + lead + y, line)
    chap.append((t, t + s["dur"], s["h"])); data.append(dict(start=round(t, 2), h=s["h"], text=" ".join(s["say"]))); au += [np.zeros(int(lead * SR), "float32"), a, np.zeros(int(round((s["dur"] - lead) * SR)) - len(a), "float32")]; t += s["dur"]
    if s.get("shot") and not A.audio: d, n = frames(s["shot"]); s["dir"], s["frames"] = "file://" + str(d), n
back = None                                                                 # behind the slides: the last shot, out of focus
for s in F["scenes"]:
    if s.get("frames"): back = C / f"back_{s['shot']}.jpg"; back.exists() or subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", s["dir"][7:] + "/00050.jpg", "-vf", "scale=160:90,gblur=sigma=11,scale=1280:720:flags=bicubic", "-q:v", "2", str(back)], check=True)
    elif back: s["back"] = "file://" + str(back)
F["dur"], F["img"], F["fonts"] = round(t, 3), "file://" + str(ROOT / "assets/img"), yaml.safe_load((ROOT / "_data/site.yml").read_text())["fonts"]; C.mkdir(exist_ok=True, parents=True); (C / "film.json").write_text(json.dumps(F)); print(f"{t:.0f} seconds, {len(F['scenes'])} scenes")
OUT.mkdir(parents=True, exist_ok=True); sf.write(C / "voice.wav", np.concatenate(au), SR); (OUT / "film.en.vtt").write_text("WEBVTT\n\n" + "\n\n".join(f"{ts(a)} --> {ts(b)}\n{c}" for a, b, c in vtt) + "\n"); (OUT / "film.chapters.vtt").write_text("WEBVTT\n\n" + "\n\n".join(f"{ts(a)} --> {ts(b)}\n{c}" for a, b, c in chap) + "\n"); (ROOT / "_data/video.json").write_text(json.dumps(dict(title=F["title"], seconds=round(t), scenes=data), ensure_ascii=False, indent=1) + "\n")
if A.audio: sys.exit()
node = ["node", str(HERE / "render.js"), str(C / "film.json")]
if A.stills: subprocess.run(node + [A.stills, "1", "scenes"], check=True); sys.exit()
subprocess.run(node + [str(C / "silent.mp4"), A.workers], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(C / "silent.mp4"), "-i", str(C / "voice.wav"), "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=9,aresample=48000", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ac", "1", "-movflags", "+faststart", "-shortest", str(OUT / "film.mp4")], check=True)
m = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(OUT / "film.mp4"), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr; gain = -16 - float(re.findall(r"I:\s+(-[\d.]+) LUFS", m)[-1])
if abs(gain) > .4: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "film.mp4"), "-af", f"volume={gain:.2f}dB,alimiter=limit=.84:level=false", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(C / "level.mp4")], check=True); (C / "level.mp4").replace(OUT / "film.mp4")
p = F["scenes"][0]; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(F.get("poster", p["start"] + p["dur"] - 1.2)), "-i", str(OUT / "film.mp4"), "-frames:v", "1", "-q:v", "3", str(OUT / "poster.jpg")], check=True); print(round((OUT / "film.mp4").stat().st_size / 1e6, 1), "MB")

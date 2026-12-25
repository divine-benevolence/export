---
title: Shipping it
dek: An exported model is a file that will outlive your memory of how it was made. Treat it like software, with a version, a test, a signature and a way back.
sum:
  - "Keep the **source** (code, weights, export script, versions) and treat every lowered file as something that can be built again."
  - "Put a **manifest** beside each file: hash, input names and shapes, preprocessing, tool versions, test results."
  - "Test on the device, with the same file, before release. A simulator does not have the same kernels."
  - "Release step by step and keep the old version ready."
near:
  - { u: "software/20_ml_system_design", t: "Software: ML system design", w: "Where the model sits in the larger system." }
  - { u: "software/11_containerization_and_reproducibility", t: "Software: Reproducibility", w: "Pinning the toolchain that builds the file." }
  - { u: "security/", t: "Security", w: "Signatures and the supply chain of model files." }
quiz:
  - { q: "Why is the ONNX file not the source?", a: "It can be produced from the model, but the model cannot be produced from it: comments, training code and freedom to change are lost. A new opset, chip or bug fix needs the original." }
  - { q: "What belongs in a manifest that the file itself does not say?", a: "How the input has to be prepared, what the outputs mean, with which data it was calibrated, which tests it passed, and who released it." }
  - { q: "The model is new and accuracy drops for a few users only. What saves you?", a: "Having released it to a small share first, recording the model version with each result, and being able to switch back without an update of the app." }
ten: |
  When a factory makes medicine, each box has a number on it. If something is wrong, they know exactly on which day it was made, from what, and who has it. And they still have the old, good medicine in the store.

  A model file looks like any other file. So you write a label for it. Then nobody has to guess in two years' time whether this was the good one.
try: "Write a label for something you made: a drawing, a cake, a program. What is it, when did you make it, from what, and how can you tell that it is all right?"
src: [onnx-spec, pt2-archive, ort-docs, sigstore-models, et-docs, google-mltest]
---

## A manifest

```python
import hashlib, json, torch, net, onnx, onnxruntime as ort

m = net.load(); x, y, xt, yt = net.digits()
torch.onnx.export(m, (xt[:2],), dynamic_shapes={"x": {0: "batch"}}, verbose=False).save("digits.onnx")
s = ort.InferenceSession("digits.onnx"); out = s.run(None, {"x": xt.numpy()})[0]

manifest = {
    "file": "digits.onnx",
    "sha256": hashlib.sha256(open("digits.onnx", "rb").read()).hexdigest()[:16] + "…",
    "input": {i.name: [i.type, i.shape] for i in s.get_inputs()},
    "preprocessing": "grey values 0 to 16, divided by 16, ink is 1",
    "output": "ten scores, index = digit, no softmax",
    "opset": onnx.load("digits.onnx").opset_import[0].version,
    "made_with": {"torch": torch.__version__.split("+")[0], "onnx": onnx.__version__, "tested_on_ort": ort.__version__},
    "test": {"accuracy": round(float((out.argmax(1) == yt.numpy()).mean()), 4), "images": len(xt)},
}
print(json.dumps(manifest, indent=1, ensure_ascii=False))
```
```text
{
 "file": "digits.onnx",
 "sha256": "35a3a02f3e96c3a6…",
 "input": {
  "x": [
   "tensor(float)",
   [
    "batch",
    1,
    8,
    8
   ]
  ]
 },
 "preprocessing": "grey values 0 to 16, divided by 16, ink is 1",
 "output": "ten scores, index = digit, no softmax",
 "opset": 20,
 "made_with": {
  "torch": "2.16.0",
  "onnx": "1.24.0",
  "tested_on_ort": "1.29.0"
 },
 "test": {
  "accuracy": 0.9889,
  "images": 360
 }
}
```

Most formats have room for such notes inside: `metadata_props` in ONNX, `extra_files` in `.pt2`, key-value pairs in GGUF. Use it, and keep a copy outside.

## The pipeline

<figure class="plate" data-fig="pipe"><figcaption><b>One source, several files.</b> Each arrow is a script that runs without a person. The gate in the middle compares every file with the original.</figcaption></figure>

The export script belongs in the repository, next to the model. It runs on every change, and it fails when a file differs more than allowed or has grown more than allowed.

<div class="lab" data-lab="release"></div>

## On the device

- **Measure there.** Desktop numbers say little about a phone, and a cold phone says little about a warm one. Run for ten minutes and look at the last one.
- **First start.** Compiling for an NPU can take many seconds. Do it at installation or in the background, and store the result.
- **Fall back.** If the accelerator refuses, run on the processor and record it. Never show an empty result.
- **Record the version** with every prediction you log. Without it, no complaint can be traced.

## Trust the file

A model file comes from somewhere and is loaded by a program with rights. Prefer formats that contain only data, such as ONNX, safetensors, GGUF or `.pt2`, over pickles. Check the hash after a download. Sign releases if others install them. [Security](https://divine-benevolence.github.io/security/) explains how signatures for models work and what has already gone wrong.

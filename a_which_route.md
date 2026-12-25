---
title: Which route?
dek: Start at the bottom, with the device, and walk up. The target decides the format, not the other way round.
sum:
  - "Fixed target: use the maker's own runtime. Many targets: ONNX Runtime or ExecuTorch."
  - "Stay in PyTorch as long as you can. `torch.compile` needs no export."
  - "Language models have their own answers; see chapter 16."
  - "If two routes look equal, take the one whose error messages you can read."
near:
  - { u: "inference/interchange", t: "Inference: The Interchange", w: "A map of every tool between model and chip." }
  - { u: "model-optimization/finder", t: "Model Optimization: Technique finder", w: "What to do to the model before you export it." }
quiz:
  - { q: "A vision model has to run in a Python web service on NVIDIA cards. First step?", a: "`torch.compile` with FP16 and proper batching. Only if measurement shows that this is not enough, try TensorRT." }
  - { q: "An Android app should support phones from five makers. ONNX, ExecuTorch or LiteRT?", a: "LiteRT or ExecuTorch, with the processor as a safe default and an accelerator where one is available. Test on real devices from each maker." }
ten: |
  If you want to send a parcel, first ask where it is going. To the neighbour you carry it. Across the sea it needs a sturdy box and stamps. Only a silly person buys the stamps first and then thinks about who should get it.
try: "Think of five people you could give a drawing to. How would you get it to each one? What would you have to change about the drawing?"
src: [pt-export, ort-docs, et-docs, litert-docs, coreai-guide, trt-docs]
---

<div class="lab" data-lab="route"></div>

## The table

| Where it runs | First choice | Second choice |
| --- | --- | --- |
| Python service, NVIDIA | `torch.compile` | TensorRT, or Torch-TensorRT |
| C++ service, NVIDIA | TensorRT | ONNX Runtime with CUDA |
| Service on Intel or AMD processors | OpenVINO, ONNX Runtime | `torch.compile` |
| Windows application | ONNX Runtime (Windows ML) | |
| iPhone, iPad, Mac | Core AI from version 27 | Core ML, ExecuTorch |
| Android | LiteRT | ExecuTorch |
| Browser | ONNX Runtime Web, LiteRT.js | Transformers.js, which uses the first |
| Microcontroller | ExecuTorch with Ethos-U, LiteRT for Microcontrollers | generated C code |
| Your own chip | StableHLO or TOSA through MLIR | ONNX |
| TPU | JAX, or PyTorch/XLA | |
| Language model on a server | vLLM, SGLang | TensorRT-LLM |
| Language model on a laptop | llama.cpp, MLX | ONNX Runtime GenAI |

<figure class="plate" data-fig="routes"><figcaption><b>The main lines.</b> Nearly all of them now begin with the same step.</figcaption></figure>

## Before you begin

1. Is the model the slow part? Measure.
2. Is the architecture right? Half the resolution brings more than any runtime.
3. Which operators does the target lack? Try exporting the **untrained** model first. It is a pity to find out after two weeks of training.
4. Who maintains the file in a year?

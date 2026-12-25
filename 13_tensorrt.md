---
title: TensorRT
dek: TensorRT does not run your graph as it is. It tries many versions of it on your graphics card, times them, and writes down the fastest as an engine.
sum:
  - "TensorRT takes ONNX or a PyTorch program, chooses kernels by **measuring** them on the card, and produces an **engine**."
  - "An engine belongs to one TensorRT version and one GPU family. Build it on the target machine or ship several."
  - "Version 11 has removed **weak typing**: precision comes from the graph, through casts and Q/DQ nodes, not from a build flag."
  - "Language models go through **TensorRT-LLM** or another engine; plain TensorRT is for vision, speech, diffusion and recommendation."
near:
  - { u: "nvidia/05_optimization_stack", t: "NVIDIA: The optimization stack", w: "TensorRT among its siblings." }
  - { u: "quantization/39_deployment_toolchains", t: "Quantization: Vendor toolchains", w: "Placing Q and DQ the way TensorRT wants them." }
  - { u: "inference/04_runtimes_and_backends", t: "Inference: Runtimes", w: "When something simpler is enough." }
quiz:
  - { q: "Why does building an engine take minutes?", a: "The builder generates and times many kernels for each group of layers on the real card, with different layouts and precisions. That is a search, not a translation." }
  - { q: "You used `--fp16` with version 10 and move to 11. What changes?", a: "The flag belonged to weak typing, which is gone. Export a graph that contains the types: convert the model to FP16 or mixed precision before export, or with a tool such as Model Optimizer's AutoCast." }
  - { q: "Can you copy an engine from an RTX 4090 to an A100?", a: "No. The kernels were chosen for another architecture. Ship the ONNX file and build on the target, or build one engine per GPU family." }
ten: |
  You want the fastest way to school. You could look at a map and guess. Or you take a week and really try every way with a stopwatch, on your own bike. At the end you know it for certain.

  But the result belongs to you. For a friend with a scooter, or in another town, it is worth nothing. TensorRT is the friend with the stopwatch, and your graphics card is the bike.
try: "Tie your shoes in three different ways and time each one three times. Which is fastest for you? Let someone else do the same. Is their winner the same?"
src: [trt-docs, trt-11, torch-trt, trt-qdq, trtllm, modelopt]
---

This chapter was written without an NVIDIA card. The commands are from the documentation of TensorRT 11, and there are no measurements here. For numbers on real cards see the guide [NVIDIA](https://divine-benevolence.github.io/nvidia/).

<figure class="plate" data-fig="trt"><figcaption><b>Build once, run often.</b> The search happens on the card on which the engine will run.</figcaption></figure>

## Three ways in

```bash
# 1. from an ONNX file, on the command line
trtexec --onnx=digits.onnx --saveEngine=digits.engine --shapes=x:32x1x8x8
```

```python
# no-run  2. from PyTorch, staying in PyTorch
import torch, torch_tensorrt, net
program = torch.export.export(net.load().cuda(), (torch.randn(32, 1, 8, 8).cuda(),))
fast = torch_tensorrt.dynamo.compile(program, inputs=[torch.randn(32, 1, 8, 8).cuda()], enabled_precisions={torch.float16, torch.float32})
torch_tensorrt.save(fast, "digits_trt.pt2", inputs=[torch.randn(32, 1, 8, 8).cuda()])
```

```python
# no-run  3. through ONNX Runtime, which keeps what TensorRT cannot do
session = ort.InferenceSession("digits.onnx", providers=["TensorrtExecutionProvider", "CUDAExecutionProvider"])
```

The first gives the most control and the smallest program. The second falls back to PyTorch for operators TensorRT does not have, and needs PyTorch at run time. The third is the easiest to add to an existing service.

## Precision is part of the graph

Up to version 10 you could ask for `--fp16` or `--int8` and TensorRT decided layer by layer which precision to use. The results changed from build to build, and accuracy was hard to pin down. Version 11 removed this **weak typing**. Now every tensor has the type that the graph gives it:

- **FP16 or BF16:** convert the model before export, with casts around the few layers that need FP32.
- **INT8, FP8, INT4 or FP4:** Q and DQ nodes with scales, usually placed by NVIDIA Model Optimizer.

<div class="lab" data-lab="qplace"></div>

The rule behind the lab: quantize the **inputs** of the expensive operations and leave their outputs alone, so that TensorRT is free to fuse what follows. This differs from ONNX Runtime and most phone runtimes, which want outputs quantized too. It is the most common reason why a model quantized elsewhere is slow here.

## When it is worth it

| Situation | Advice |
| --- | --- |
| A vision model, fixed input size, many requests | TensorRT is made for this |
| Many different input sizes | give ranges with `--minShapes`, `--optShapes`, `--maxShapes`; or several engines |
| A language model | TensorRT-LLM, vLLM or SGLang |
| Jetson | TensorRT 10.x with JetPack 6; version 11.5 does not support JetPack |
| It must run on other makers' cards too | ONNX Runtime with several providers |

<div class="pitfall" markdown="1">
**Engines are not portable.** The file starts with a version tag and refuses to load elsewhere. Treat it like a compiled binary: build it in a pipeline on the target GPU, and keep the ONNX file as the source.
</div>

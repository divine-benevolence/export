---
title: ONNX and ONNX Runtime
dek: ONNX is a file format with a specification. ONNX Runtime is the program that most people use to run it. One is a contract, the other one way to fulfil it.
sum:
  - "An ONNX file is a graph of standard operators plus weights, stored as a protocol buffer. The **opset** number says which version of the operators is meant."
  - "Export with `torch.onnx.export(model, args, dynamic_shapes=…)`. Since PyTorch 2.9 it is built on `torch.export`."
  - "ONNX Runtime optimizes the graph when it loads it, and hands parts to **execution providers**: CUDA, TensorRT, CoreML, QNN, OpenVINO, or its own processor kernels."
  - "Use the oldest opset that has what you need. The newest is 29, the exporter writes 20 unless told otherwise."
near:
  - { u: "inference/08_model_formats", t: "Inference: Model formats", w: "ONNX beside safetensors, GGUF and the others." }
  - { u: "inference/04_runtimes_and_backends", t: "Inference: Runtimes and backends", w: "Where ONNX Runtime stands among its rivals." }
  - { u: "quantization/37_other_formats", t: "Quantization: Every other format", w: "Int4 and block quantization inside ONNX." }
quiz:
  - { q: "What is an execution provider?", a: "A plug-in for a certain device. When a model is loaded, each provider says which nodes it can run. ONNX Runtime cuts the graph accordingly and runs the rest on the processor." }
  - { q: "A colleague's runtime rejects your file with *unsupported opset 23*. What do you do?", a: "Export again with `opset_version=20` or whatever the runtime supports. If you only have the file, `onnx.version_converter` can sometimes bring it down." }
  - { q: "You listed CUDA first, and the model still runs on the processor. Why might that be, and how do you notice?", a: "The CUDA provider could not be loaded, for example because of a wrong library version, and ONNX Runtime fell back with a warning. Check `session.get_providers()` after loading." }
ten: |
  If you write a piece of music with notes, any orchestra in the world can play it. The sheet does not say who plays the violin or how old it is. It only says which sound comes when.

  ONNX is sheet music for models. ONNX Runtime is an orchestra. And because orchestras are different, one can play faster than another, but it is always the same piece.
try: "Clap a rhythm and invent signs for it. Write it down, and let someone play it who did not hear it. Which sign did you have to explain?"
src: [onnx-spec, onnx-ops, pt-onnx, ort-docs, ort-graph-opt, ort-ep]
---

```python
import torch, net, onnx, onnxruntime as ort

m = net.load(); x, y, xt, yt = net.digits()
program = torch.onnx.export(m, (xt[:2],), dynamic_shapes={"x": {0: "batch"}}, verbose=False)
program.save("digits.onnx")

f = onnx.load("digits.onnx")
print("opset", f.opset_import[0].version, " written by", f.producer_name)
print("input ", f.graph.input[0].name, [d.dim_param or d.dim_value for d in f.graph.input[0].type.tensor_type.shape.dim])
for n in f.graph.node: print(f"{n.op_type:12} {list(n.input)} -> {list(n.output)}")

s = ort.InferenceSession("digits.onnx", providers=["CPUExecutionProvider"])
out = s.run(None, {"x": xt.numpy()})[0]
print("accuracy", round(float((out.argmax(1) == yt.numpy()).mean()), 4), " largest difference to PyTorch", float(abs(out - m(xt).detach().numpy()).max()))
```
```text
opset 20  written by pytorch
input  x ['batch', 1, 8, 8]
Conv         ['x', 'conv.weight', 'conv.weight_bias'] -> ['getitem']
Relu         ['getitem'] -> ['relu']
AveragePool  ['relu'] -> ['avg_pool2d']
Reshape      ['avg_pool2d', 'val_19'] -> ['view']
Gemm         ['view', 'fc.weight', 'fc.bias'] -> ['linear']
accuracy 0.9889  largest difference to PyTorch 5.7220458984375e-06
```

Five nodes, and all 360 decisions are the same. `Gemm` is a matrix product with a bias, the ONNX name for a linear layer.

## A format with version numbers

<figure class="plate" data-fig="onnxfile"><figcaption><b>What is in the file.</b> Two version numbers matter: the IR version for the container and the opset for the meaning of the operators.</figcaption></figure>

ONNX grows by about two opsets a year. Operators are added or given a sharper definition, and old numbers keep their old meaning. Version 1.24 of the library knows 211 standard operators, among them whole building blocks of language models: `Attention`, `RotaryEmbedding`, `RMSNormalization`, and since recently `LinearAttention`.

```python
import onnx

latest = {}
for s in onnx.defs.get_all_schemas_with_history():
    if s.domain == "" and s.name in ("Relu", "Attention", "RotaryEmbedding", "RMSNormalization", "Swish", "GroupNormalization", "LinearAttention"):
        latest.setdefault(s.name, []).append(s.since_version)
print("newest opset:", onnx.defs.onnx_opset_version())
for k, v in sorted(latest.items(), key=lambda q: min(q[1])): print(f"{k:20} changed in opsets {sorted(v)}")
```
```text
newest opset: 29
Relu                 changed in opsets [1, 6, 13, 14]
GroupNormalization   changed in opsets [18, 21]
RotaryEmbedding      changed in opsets [23]
RMSNormalization     changed in opsets [23]
Attention            changed in opsets [23, 24, 25]
Swish                changed in opsets [24]
LinearAttention      changed in opsets [27, 29]
```

A runtime usually supports the newest opset some months after it appears, and a chip vendor's converter years after. That is why the exporter does not write the newest one by default.

## Execution providers

<div class="lab" data-lab="ep"></div>

```python
# no-run
session = ort.InferenceSession("digits.onnx", providers=[
    ("TensorrtExecutionProvider", {"trt_fp16_enable": True}),   # first choice
    "CUDAExecutionProvider",                                    # what TensorRT cannot do
    "CPUExecutionProvider",                                     # everything else
])
print(session.get_providers())                                  # what was really loaded
```

The order is a list of wishes. Each provider takes the largest pieces it can run, the next one gets the rest. Two or three pieces are fine. Twenty mean constant copying, and the model should be changed.

## Optimization levels

ONNX Runtime rewrites the graph on loading. `BASIC` folds and deletes, `EXTENDED` fuses for the chosen provider, `ALL` also changes the layout for the processor at hand. For the digit net this takes it from 17.2 to 13.1 microseconds. If loading is slow, save the optimized model with `optimized_model_filepath` and load that. A model saved at level `ALL` belongs to the kind of processor that wrote it.

<div class="pitfall" markdown="1">
**Weights beside the file.** A protocol buffer cannot be larger than 2 GB. Larger models keep their weights in a second file, `model.onnx.data`, which has to travel along. The usual reason for "file not found" in production is that somebody copied only one of the two.
</div>

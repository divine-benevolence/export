---
title: "Core ML, OpenVINO, LiteRT"
dek: Apple, Intel and Google each have a runtime of their own. All of them now begin with torch.export, and each rewrites the digit net in its own way.
sum:
  - "**Apple** introduced **Core AI** in 2026, with iOS 27, as the home for neural networks. Core ML stays for older systems and classic models."
  - "**OpenVINO** serves Intel processors, graphics and NPUs. It reads PyTorch, ONNX and its own `.xml` and `.bin` files."
  - "**LiteRT**, the successor of TensorFlow Lite, is the usual choice on Android. `litert-torch` converts from PyTorch to `.tflite`."
  - "All three gave the same answers as PyTorch on all test digits."
near:
  - { u: "inference/05_hardware_landscape", t: "Inference: The hardware landscape", w: "What the three makers build." }
  - { u: "quantization/39_deployment_toolchains", t: "Quantization: Vendor toolchains", w: "The quantization rules of each." }
  - { u: "computational-photography/", t: "Computational Photography", w: "The most demanding user of these runtimes sits in your phone's camera." }
quiz:
  - { q: "An app has to support iOS 17 and iOS 27. Core ML or Core AI?", a: "Core ML for now, or both with a switch by system version. Core AI needs the 27 systems." }
  - { q: "Why does Core ML's program show `fp16` although your model was `float32`?", a: "The converter targets the Neural Engine and the GPU, which compute in 16 bits. For models that need more, ask for `compute_precision=ct.precision.FLOAT32`." }
  - { q: "Why do vendors want `ExportedProgram` as their input?", a: "It is a complete graph with fixed meaning and a small operator set. They no longer have to understand Python or a framework's internals." }
ten: |
  Three families live in the same street and each has its own language. You have one recipe. You do not learn three languages. You write the recipe once, very clearly, and in each family somebody translates it.

  The cake tastes the same in all three houses. But one family has a stone oven, the second a microwave, the third a grill. So each of them changes the steps a little, to suit what is in their kitchen.
try: "Say 'I am hungry, please pass the bread' without words, to three different people. Did you use the same signs each time? What did they understand first?"
src: [coreai-guide, coreai-torch, coreml-docs, openvino-docs, litert-docs, litert-torch, wwdc-326]
---

## Apple: Core AI and Core ML

At its developer conference in June 2026 Apple presented **Core AI**, a framework built for neural networks on Apple silicon. Its models have the ending `.aimodel`. The converter is an open package that also runs on Linux:

```python
import re, pathlib, torch, net
from coreai_torch import TorchConverter, get_decomp_table

program = torch.export.export(net.load(), (torch.randn(1, 1, 8, 8),))
core = program.run_decompositions(get_decomp_table())
asset = TorchConverter().add_exported_program(core).to_coreai()

text = re.sub(r"dense<.*?> :", "dense<…> :", str(asset), flags=re.S).split("{-#")[0]
print("\n".join(l[:118] for l in text.splitlines() if "constant" not in l and l.strip()))
```
```text
coreai-torch 0.4.4: converting 1 program(s) to Core AI
module {
  coreai.graph @main(%arg0: tensor<1x1x8x8xf32> {coreai.name = "x"}) -> (tensor<1x10xf32> {coreai.name = "addmm"}) att
    %13 = coreai.conv2d %12, %1, %7, %7, %6 : (tensor<1x1x10x10xf32>, tensor<16x1x3x3xf32>, tensor<2xui32>, tensor<2xu
    %14 = coreai.decomposable.broadcasting_add %13, %0 : (tensor<1x16x8x8xf32>, tensor<1x16x1x1xf32>) -> tensor<1x16x8
    %15 = coreai.relu %14 : (tensor<1x16x8x8xf32>) -> tensor<1x16x8x8xf32>
    %16 = coreai.sum_pool_2d %15, %5, %5, %7 : (tensor<1x16x8x8xf32>, tensor<2xui32>, tensor<2xui32>, tensor<2xui32>)
    %17 = coreai.decomposable.broadcasting_divide %16, %4 : (tensor<1x16x4x4xf32>, tensor<f32>) -> tensor<1x16x4x4xf32
    %18 = coreai.reshape %17, %2 : (tensor<1x16x4x4xf32>, tensor<2xui32>) -> tensor<1x256xf32>
    %19 = coreai.transpose %8, %3 : (tensor<10x256xf32>, tensor<2xui32>) -> tensor<256x10xf32>
    %20 = coreai.decomposable.broadcasting_batch_matmul %18, %19 : (tensor<1x256xf32>, tensor<256x10xf32>) -> tensor<1
    %21 = coreai.decomposable.broadcasting_add %20, %9 : (tensor<1x10xf32>, tensor<10xf32>) -> tensor<1x10xf32>
    coreai.output %21 : tensor<1x10xf32>
  }
}
```

You recognize the syntax: it is MLIR with a dialect of its own, `coreai`. The batch normalization is gone here too. On a Mac the asset can be compiled ahead of time with `xcrun coreai-build compile MyModel.aimodel --platform iOS`, which shortens the first start on the phone. `coreai-opt` holds the tools for compression.

For everything before the 27 systems there is **Core ML**. Its converter takes the same exported program:

```python
import torch, net, coremltools as ct

program = torch.export.export(net.load(), (torch.randn(1, 1, 8, 8),)).run_decompositions({})
model = ct.convert(program, minimum_deployment_target=ct.target.iOS17)
for op in model._mil_program.functions["main"].operations:
    if op.op_type != "const": print(f"{op.op_type:10} -> {op.outputs[0].shape} {op.outputs[0].dtype.__name__}")
```
```text
cast       -> (1, 1, 8, 8) fp16
conv       -> (1, 16, 8, 8) fp16
relu       -> (1, 16, 8, 8) fp16
avg_pool   -> (1, 16, 4, 4) fp16
reshape    -> (1, 256) fp16
linear     -> (1, 10) fp16
```

The types say `fp16`. Core ML assumes that the model should run on the Neural Engine or the GPU, and both compute in half precision. Core ML Tools 9.0 was last tested with PyTorch 2.7, and it says so. New work goes into Core AI.

## Intel: OpenVINO

```python
import torch, net, openvino as ov

m = net.load(); x, y, xt, yt = net.digits()
model = ov.convert_model(torch.export.export(m, (xt[:2],), dynamic_shapes={"x": {0: torch.export.Dim("batch", max=512)}}))
print("from PyTorch:", [o.get_type_name() for o in model.get_ordered_ops() if o.get_type_name() not in ("Constant", "Parameter", "Result")])
compiled = ov.Core().compile_model(model, "CPU")
print("compiled:    ", [k for o in compiled.get_runtime_model().get_ordered_ops() if (k := o.get_rt_info()["layerType"].astype(str)) not in ("Const", "Input", "Output")])
print("accuracy", round(float((compiled(xt.numpy())[0].argmax(1) == yt.numpy()).mean()), 4))
```
```text
from PyTorch: ['Convolution', 'Add', 'Relu', 'AdaptiveAvgPool', 'Reshape', 'MatMul', 'Add']
compiled:     ['Reorder', 'Reshape', 'Convolution', 'AdaptivePooling', 'Reorder', 'Reshape', 'FullyConnected']
accuracy 0.9889
```

The compiled model shows two `Reorder` steps. OpenVINO's convolution wants its numbers in blocks of 8 or 16 channels, so the data is rearranged before and after. Replace `"CPU"` by `"GPU"`, `"NPU"` or `"AUTO"` and the same model runs on the other parts of an Intel chip.

## Google: LiteRT

```python
import os, contextlib, io, numpy as np, torch, net
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import litert_torch
    m = net.load(); x, y, xt, yt = net.digits()
    edge = litert_torch.convert(m, (xt[:1],)); edge.export("digits.tflite")
from ai_edge_litert.interpreter import Interpreter

it = Interpreter("digits.tflite", num_threads=1); it.allocate_tensors()
print([o["op_name"] for o in it._get_ops_details() if o["op_name"] != "DELEGATE"])
def run(a):
    it.set_tensor(it.get_input_details()[0]["index"], a.numpy()); it.invoke(); return it.get_tensor(it.get_output_details()[0]["index"])
print("accuracy", round(float(np.mean([run(xt[i:i + 1]).argmax() == yt[i].item() for i in range(360)])), 4), " file", os.path.getsize("digits.tflite"), "bytes")
```
```text
['RESHAPE', 'DEPTHWISE_CONV_2D', 'AVERAGE_POOL_2D', 'TRANSPOSE', 'RESHAPE', 'FULLY_CONNECTED']
accuracy 0.9889  file 13792 bytes
```

Two things are unusual. The first layer has become a `DEPTHWISE_CONV_2D`, because with a single input channel the two kinds of convolution are the same and this kernel is faster. And there is a `TRANSPOSE` before the last layer: LiteRT keeps the channels last, but the linear layer was trained on numbers in PyTorch's order. This version was the fastest of all on our little net, 4.3 microseconds, because its interpreter does very little besides calling XNNPACK. LiteRT 2 has added a new interface, `CompiledModel`, which chooses between processor, GPU and NPU by itself. Support for each vendor's NPU is a separate package.

## Side by side

<figure class="plate" data-fig="vendors"><figcaption><b>One net, three dialects.</b> The same six layers after each vendor's converter.</figcaption></figure>

<div class="lab" data-lab="pick"></div>

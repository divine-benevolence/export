---
title: Quantized graphs
dek: A quantized model is an ordinary graph with extra nodes that say where numbers become small integers and where they become real again. Whether anything gets faster depends on who reads them.
sum:
  - "**Q** turns a float into an 8-bit integer with a scale, **DQ** turns it back. A graph with Q and DQ pairs still computes in floats; it only *describes* quantization."
  - "The backend looks for *DQ, operation, Q* and replaces the group by one integer kernel. A group it does not recognize stays in floats, with extra work."
  - "In PyTorch: `prepare_pt2e`, run calibration data, `convert_pt2e`. The `Quantizer` object describes what the target can do."
  - "On this tiny net int8 made the file a third smaller and the model **slower**. Always measure."
near:
  - { u: "quantization/05_graph_representation", t: "Quantization: Q/DQ in the graph", w: "Every pattern and its pitfalls, in depth." }
  - { u: "quantization/06_calibration", t: "Quantization: Calibration", w: "Where the scales come from." }
  - { u: "quantization/43_handson_export_and_deploy", t: "Quantization: Export and deploy", w: "The full recipe for a real ConvNet." }
  - { u: "hardware/21_mac_unit", t: "Hardware: A fixed-point MAC", w: "What the integer kernel becomes in silicon." }
quiz:
  - { q: "A graph contains `DQ → Conv → Relu → Q`. Why is there no Q between Conv and Relu?", a: "Because the integer kernel does both in one go. A Q between them would force the backend to round twice and could prevent the fusion." }
  - { q: "The quantized model has a skip connection whose two inputs have different scales. What does the kernel have to do?", a: "Bring both to a common scale before adding, which costs an extra multiplication and rounding. Many quantizers therefore force both inputs to share one scale." }
  - { q: "After conversion you still see `DequantizeLinear → Softmax → QuantizeLinear` in the optimized graph. What happened?", a: "The runtime has no integer softmax, so this part runs in floats. That is correct, and it costs two conversions." }
ten: |
  You send a friend the heights of your plants. Instead of 12.7 and 25.4 centimetres you agree: one step is 1.27 centimetres, and you send only 10 and 20. That is shorter, and your friend can work it out.

  Now your friend wants to know how much taller the second one is. She can turn both numbers back into centimetres and subtract. Or she subtracts at once: ten steps. That is the trick. If you do the calculating in steps, you hardly ever need the long numbers.
try: "Measure five things with a paper clip as the unit and write down whole clips only. Now add up all lengths: once in clips, once by turning them into centimetres first. Is it the same?"
src: [pt2e, ort-quant, onnx-ops, jacob-paper, xnnpack, qdq-nvidia]
---

```python
import torch, net
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config

m = net.load(); x, y, xt, yt = net.digits()
graph = torch.export.export(m, (x[:2],), dynamic_shapes={"x": {0: torch.export.Dim("b", max=512)}}).module()

quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
prepared = prepare_pt2e(graph, quantizer)          # puts observers into the graph
for i in range(0, 320, 32): prepared(x[i:i + 32])  # calibration: they see real data
quantized = convert_pt2e(prepared)                 # observers become Q and DQ

short = {"quantize_per_tensor": "Q", "dequantize_per_tensor": "DQ", "dequantize_per_channel": "DQ (weights)"}
print([short.get(n.target._opname, n.target._opname) for n in quantized.graph.nodes if n.op == "call_function" and hasattr(n.target, "_opname")])
out, ref = quantized(xt), m(xt)
print("accuracy", round((out.argmax(1) == yt).float().mean().item(), 4), " largest change of an output", round((out - ref).abs().max().item(), 2), " decisions changed", int((out.argmax(1) != ref.argmax(1)).sum()), "of 360")
```
```text
['DQ (weights)', 'DQ (weights)', 'Q', 'DQ', 'conv2d', 'relu', 'Q', 'DQ', 'adaptive_avg_pool2d', 'Q', 'DQ', 'flatten', 'Q', 'DQ', 'linear', 'Q', 'DQ']
accuracy 0.9889  largest change of an output 1.39  decisions changed 1 of 360
```

The outputs have moved by up to 1.39, and the accuracy is the same. Whether that is acceptable is a question for [chapter 17](./17_parity.md).

## A promise, not a speed-up

Each Q and DQ is an ordinary operation on floats. If you run this graph as it stands, it does all the old work and the rounding as well. The pairs are a **description** of the integer calculation. It becomes one when a backend recognizes the groups.

<figure class="plate" data-fig="qdq"><figcaption><b>From description to integer kernel.</b> The scales of input, weights and output are multiplied into one number, which the kernel applies as a multiplication and a shift.</figcaption></figure>

ONNX Runtime does this when it loads the file:

```python
import torch, net, onnx, onnxruntime as ort, os, logging
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
logging.disable(logging.WARNING)

m = net.load(); x, y, xt, yt = net.digits()
torch.onnx.export(m, (xt[:2],), dynamic_shapes={"x": {0: "batch"}}, verbose=False).save("digits.onnx")

class Reader(CalibrationDataReader):
    def __init__(self): self.it = iter([{"x": x[i:i + 32].numpy()} for i in range(0, 320, 32)])
    def get_next(self): return next(self.it, None)
quantize_static("digits.onnx", "int8.onnx", Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)

o = ort.SessionOptions(); o.log_severity_level = 3; o.optimized_model_filepath = "int8_opt.onnx"
s = ort.InferenceSession("int8.onnx", o)
kinds = lambda f: [n.op_type for n in onnx.load(f).graph.node]
print(len(kinds("int8.onnx")), "nodes in the file, of which Q or DQ:", sum("Linear" in k for k in kinds("int8.onnx")))
print("after loading:", kinds("int8_opt.onnx"))
print("size:", os.path.getsize("digits.onnx"), "->", os.path.getsize("int8.onnx"), "bytes")
```
```text
18 nodes in the file, of which Q or DQ: 14
after loading: ['QuantizeLinear', 'Transpose', 'QLinearConv', 'Transpose', 'QLinearAveragePool', 'Reshape', 'QGemm', 'DequantizeLinear']
size: 16805 -> 11062 bytes
```

Eighteen nodes became eight. `QLinearConv`, `QLinearAveragePool` and `QGemm` work on integers from end to end. The two `Transpose` nodes are new: this integer kernel wants its channels last.

<div class="lab" data-lab="qdqlab"></div>

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

## Why it was slower

| Route | Time per digit | File |
| --- | --- | --- |
| ONNX Runtime, float | 13.1 µs | 16.4 KB |
| ONNX Runtime, int8 | 20.7 µs | 10.8 KB |

The arithmetic of this net takes about a microsecond. The int8 version adds two transposes, a conversion at each end and a rescaling per layer, and these cost more than the smaller numbers save. For a ResNet the balance is the other way round, usually by a factor of 2 to 4 on processors with integer instructions, and on many NPUs int8 is the only thing that runs at all.

<div class="pitfall" markdown="1">
**The scheme has to match the target.** Symmetric or not, per channel or per tensor, 8-bit or 16-bit activations, which layers in floats: each backend has its own rules. A model quantized for one chip can be slow or wrong on another. The `Quantizer` belongs to the backend for this reason; take the one the vendor supplies.
</div>

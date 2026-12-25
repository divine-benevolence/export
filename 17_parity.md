---
title: Is it still the same model?
dek: After five rewrites the numbers are never exactly the same. You need to know how different they may be, find the place where a difference begins, and decide by what the model is for.
sum:
  - "Compare on three levels: **numbers**, **layers**, **decisions**. Only the last one matters to users, and the first two tell you where to look."
  - "Rounding alone gives differences near 0.00001 for float models. A thousand times more is not rounding."
  - "To find the culprit, compare the outputs of each layer in turn and look for the first jump."
  - "Most differences come from **preprocessing**: a resize, a colour order, a normalization that was done differently in the application."
near:
  - { u: "quantization/48_evaluating_quantized_models", t: "Quantization: Evaluating honestly", w: "Which test sets reveal a quantized model's weak spots." }
  - { u: "hardware/12_the_four_models", t: "Hardware: The four models", w: "How chip designers do this, down to the last bit." }
  - { u: "metrics/", t: "Metrics", w: "Choosing the number that decides." }
  - { u: "vision/01_image_fundamentals", t: "Vision: Image fundamentals", w: "Everything that can go wrong before the first layer." }
quiz:
  - { q: "PyTorch and ONNX Runtime differ by 0.000006. Is that a bug?", a: "No. Additions are done in another order and with fused instructions, and floating-point addition is not associative." }
  - { q: "All single layers agree when you test them alone, yet the whole model differs. Where do you look?", a: "At the borders: layout, types, the order of inputs, and preprocessing. And at state, such as a cache that was not reset." }
  - { q: "Why is accuracy on 1,000 images not enough to accept a model?", a: "Because it hides rare changes. The model may have become better on easy images and worse on an important kind. Also count how many decisions changed, and look at them." }
ten: |
  You copy a picture by hand, and then your friend copies your copy, and so on. The fifth copy is never exactly the same. Most of the time it does not matter. The house is still a house.

  But suppose the picture is a map, and somewhere a bridge has been lost. Then the small difference is a big one. So you do not only ask how similar the copies are. You ask: can you still find your way with it?
try: "Fold a paper so that you only see a small strip, copy the strip, unfold and go on. At which strip did your copy go wrong? That is how you look for the guilty layer."
src: [ort-docs, pt-export, goldberg, onnx-ops, polygraphy, et-devtools]
---

## Three levels

```python
import numpy as np, torch, net, onnxruntime as ort, logging
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
logging.disable(logging.WARNING)

m = net.load(); x, y, xt, yt = net.digits()
torch.onnx.export(m, (xt[:2],), dynamic_shapes={"x": {0: "batch"}}, verbose=False).save("float.onnx")
class Reader(CalibrationDataReader):
    def __init__(self): self.it = iter([{"x": x[i:i + 32].numpy()} for i in range(0, 320, 32)])
    def get_next(self): return next(self.it, None)
quantize_static("float.onnx", "int8.onnx", Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
quantize_static("float.onnx", "int4.onnx", Reader(), quant_format=QuantFormat.QDQ, per_channel=False, activation_type=QuantType.QInt4, weight_type=QuantType.QInt4)

ref = m(xt).detach().numpy()
print("file     largest diff   signal/noise   decisions changed   accuracy")
for f in ("float", "int8", "int4"):
    out = ort.InferenceSession(f + ".onnx").run(None, {"x": xt.numpy()})[0]
    snr = 10 * np.log10((ref ** 2).sum() / ((out - ref) ** 2).sum())
    print(f"{f:8} {np.abs(out - ref).max():10.2g} {snr:10.0f} dB {(out.argmax(1) != ref.argmax(1)).sum():14} of 360 {(out.argmax(1) == yt.numpy()).mean():12.4f}")
```
```text
file     largest diff   signal/noise   decisions changed   accuracy
float       5.7e-06        139 dB              0 of 360       0.9889
int8            1.4         41 dB              1 of 360       0.9889
int4            4.7         16 dB              5 of 360       0.9806
```

Read the rows from right to left. The float version is the same model. The int8 version has other numbers, and one digit of 360 is now read differently. It was wrong before and is wrong in another way now, so the accuracy has not moved. The int4 version, quantized carelessly with one scale per layer, changes decisions, and that needs a look.

<div class="lab" data-lab="accept"></div>

## Find the first jump

When a model differs too much, do not stare at the output. Compare every layer.

```python
import torch, net

m = net.load(); x, y, xt, yt = net.digits()
broken = net.load(); broken.bn.eps = 1e-1                         # someone got a setting wrong

def layers(model, x):
    out, hooks = {}, []
    for name, mod in model.named_children():
        hooks.append(mod.register_forward_hook(lambda _, __, o, name=name: out.__setitem__(name, o)))
    model(x); [h.remove() for h in hooks]; return out

a, b = layers(m, xt), layers(broken, xt)
for name in a:
    d = (a[name] - b[name]).norm() / a[name].norm()
    print(f"{name:5} relative difference {d.item():.6f}")
```
```text
conv  relative difference 0.000000
bn    relative difference 0.430588
pool  relative difference 0.367146
fc    relative difference 0.370329
```

The convolution agrees, the batch normalization does not. The search is over after one glance. ExecuTorch, OpenVINO and TensorRT (with Polygraphy) have tools that do this for compiled models. For ONNX, mark the inner values as outputs and run again.

<figure class="plate" data-fig="jump"><figcaption><b>Three typical pictures.</b> A sudden jump: one layer is wrong. A steady climb: rounding adds up, look at the quantization scheme. Wrong from the start: preprocessing.</figcaption></figure>

## It is usually the preprocessing

```python
import torch, net

m = net.load(); x, y, xt, yt = net.digits()
acc = lambda a: round((m(a).argmax(1) == yt).float().mean().item(), 3)
print("as in training              ", acc(xt))
print("forgot to divide by 16      ", acc(xt * 16))
print("rows and columns swapped    ", acc(xt.transpose(2, 3)))
print("inverted, black on white    ", acc(1 - xt))
print("rounded to 8 bits first     ", acc((xt * 255).round() / 255))
```
```text
as in training               0.989
forgot to divide by 16       0.983
rows and columns swapped     0.108
inverted, black on white     0.0
rounded to 8 bits first      0.989
```

Forgetting the division hardly hurts this net, because a brighter picture mostly makes all scores larger. Swapped axes or inverted colours ruin it. The graph is innocent in all of these cases. The best protection is to put the preprocessing **into** the graph, as far as the target allows, and to keep a folder with ten raw inputs and their expected outputs that every version has to pass.

## How much difference is allowed?

| Change | Expect | Accept if |
| --- | --- | --- |
| Other runtime, float32 | 0.00001 relative | no decision changes |
| float16 | 0.001 | decisions change in fewer than 1 of 1,000 cases |
| int8 | 1 to 5 percent, over 20 dB | the metric that matters drops by less than you agreed beforehand |
| int4 weights | depends on the method | the full evaluation says so |

Write the limit down **before** you measure. Afterwards every number looks acceptable.

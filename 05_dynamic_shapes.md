---
title: Dynamic shapes
dek: By default an exported program accepts exactly the shape of the example. Everything that may change has to be declared, and the exporter checks whether the model really allows it.
sum:
  - "Without `dynamic_shapes`, every size is frozen. A batch of 2 in the example means a batch of 2 forever."
  - "`Dim.AUTO` lets the exporter find out what can vary. `Dim('batch', min=1, max=64)` states what you require and fails if the model disagrees."
  - "A dynamic size is a **symbol** in the graph, with a range. Operations compute with it: `(batch, 1, 8, 8)` becomes `(batch, 256)`."
  - "The more is open, the less a compiler can plan. Many devices want everything fixed, so export a few sizes instead of one flexible model."
near:
  - { u: "jax-essentials/03_jit", t: "JAX: jit", w: "Buckets: a few fixed shapes instead of one open one." }
  - { u: "inference/batching", t: "Inference: Batching", w: "Why the batch size changes from moment to moment." }
quiz:
  - { q: "You use an example with batch size 1 and mark the batch as dynamic. Why is this a bad choice of example?", a: "Sizes of 0 and 1 are special: with 1 a tensor broadcasts. The exporter may specialize on it. Use an example with at least 2." }
  - { q: "Export says the dimension was specialized to 8 although you declared it dynamic. What does that mean?", a: "Something in the model only works for 8, for example `x.view(-1, 256)` with a fixed number behind it, or an `if` on the size. The message names the line. Change the line or give up the freedom." }
  - { q: "When would you rather export three fixed sizes?", a: "When the target compiles per shape anyway, as NPUs and TensorRT with static shapes do, or when you need the last bit of speed. The application then picks the next larger size and pads." }
ten: |
  A box for exactly twelve eggs is easy to make. Every egg has its own hollow, and nothing rattles. A bag holds any number of eggs, but they bump into each other.

  With models it is the same. If the size is fixed, everything can be planned and it goes fast. If any size is allowed, someone has to look each time. So people often make three boxes, small, medium and large, and take the next one that fits.
try: "Pack your school bag for tomorrow. What always has the same place, and what goes in 'somehow' because it is different every day? Which half did you pack faster?"
src: [pt-dynamic, pt-export, pt-216, ort-shapes, trt-docs]
---

```python
import torch, net

m, x = net.load(), torch.randn(2, 1, 8, 8)
fixed = torch.export.export(m, (x,)).module()
try:
    fixed(torch.randn(5, 1, 8, 8))
except Exception as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])

batch = torch.export.Dim("batch", min=1, max=1024)
program = torch.export.export(m, (x,), dynamic_shapes={"x": {0: batch}})
print(program.module()(torch.randn(5, 1, 8, 8)).shape, " ranges:", program.range_constraints)
```
```text
AssertionError: Guard failed: x.size()[0] == 2
torch.Size([5, 10])  ranges: {s77: VR[1, 1024]}
```

The frozen program refuses a batch of 5, and that is right: nobody promised that it works. The second one carries a **symbol** in place of the number, and a range in which it is valid.

## Symbols flow through the graph

```python
import torch, net

m = net.load()
program = torch.export.export(m, (torch.randn(2, 1, 8, 8),), dynamic_shapes={"x": {0: torch.export.Dim("batch", max=1024)}})
for n in program.graph.nodes:
    if n.op == "call_function": print(f"{n.name:22}", list(n.meta["val"].shape))
```
```text
conv2d                 [s77, 16, 8, 8]
batch_norm             [s77, 16, 8, 8]
relu                   [s77, 16, 8, 8]
adaptive_avg_pool2d    [s77, 16, 4, 4]
flatten                [s77, 256]
linear                 [s77, 10]
```

From `(s, 16, 4, 4)` the exporter derives `(s, 256)`. Symbols are computed with, not guessed.

<figure class="plate" data-fig="symbols"><figcaption><b>A size that stays open.</b> The batch passes through every layer untouched. Height and width do not: the pooling layer has fixed the output at 4 × 4, so they may vary as well, but only above it.</figcaption></figure>

## Ask what is possible

If you do not know what a model allows, let the exporter find out:

```python
import torch, net
from torch.export import Dim

m, x = net.load(), torch.randn(2, 1, 8, 8)
program = torch.export.export(m, (x,), dynamic_shapes={"x": {0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO}})
print([n.meta["val"].shape for n in program.graph.nodes if n.name == "x"][0])
print(program.range_constraints)

try:
    torch.export.export(m, (x,), dynamic_shapes={"x": {1: Dim("channels", max=8)}})
except Exception as e:
    print([l for l in str(e).splitlines() if "channels" in l or "specialized" in l][0].strip()[:150])
```
```text
torch.Size([s77, 1, s53, s0])
{s77: VR[2, int_oo], s53: VR[2, int_oo], s0: VR[2, int_oo]}
Constraints violated (channels)! For more information, run with TORCH_LOGS="+dynamic".
```

With `AUTO`, batch, height and width stay open and the channel became 1, because the first layer has weights for exactly one channel. With a named `Dim` the same situation is an error. Use `AUTO` to explore and named dimensions in production: when somebody changes the model later, you want to hear about it.

<div class="lab" data-lab="dims"></div>

## What it costs

| Shape | Compiler can | Typical target |
| --- | --- | --- |
| Everything fixed | place every buffer, unroll, choose the best layout | NPUs, microcontrollers |
| Batch open, rest fixed | plan for the largest batch | ONNX Runtime, OpenVINO |
| A range with a maximum | reserve memory once | ExecuTorch, TensorRT |
| Everything open | decide at run time | processors, GPUs with a dynamic runtime |

<div class="pitfall" markdown="1">
**Sizes that depend on each other.** If an image must have sides that are multiples of 32, say so: `h = Dim("h32", max=40)` and then `{2: 32 * h}`. Otherwise the exporter accepts 33 and the model fails in the skip connection, long after you have shipped it.
</div>

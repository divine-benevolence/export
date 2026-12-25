---
title: Operators and decompositions
dek: PyTorch has more than two thousand operator variants. No chip maker wants to write two thousand kernels, so large operators are rewritten as small ones until only a short list is left.
sum:
  - "**ATen** is PyTorch's operator library: 2,172 variants in version 2.16. **Core ATen** is the subset meant for backends: 189."
  - "`program.run_decompositions()` rewrites composite operators with rules until only core ones are left."
  - "Decomposing too far costs speed. A backend with a fast attention kernel wants to see *attention*, not dozens of small operations."
  - "When a backend lacks an operator you can decompose it, replace it in the model, leave it on the processor, or write a kernel. Try them in this order."
near:
  - { u: "inference/11_compiler_stack", t: "Inference: The compiler stack", w: "How other compilers choose their operator set." }
  - { u: "hardware/09_accelerator_anatomy", t: "Hardware: Anatomy of an accelerator", w: "Why the list is short: each entry is silicon or firmware." }
  - { u: "models/", t: "Models", w: "Which operators real architectures need." }
quiz:
  - { q: "Why keep `scaled_dot_product_attention` in one piece?", a: "Because most backends have a tuned kernel for it. Once it is broken into products, a division, a mask and a softmax, the backend has to find the pattern again, and often fails." }
  - { q: "What does the overload name in `aten.add.Scalar` say?", a: "That the second argument is a plain number. `aten.add.Tensor` is the version for two tensors. A backend may support one and not the other." }
  - { q: "Your model uses GELU and the chip knows only ReLU, tanh, exp and arithmetic. Three options?", a: "Decompose GELU into its tanh approximation, retrain or fine-tune with ReLU, or run that operator on the processor and pay for two copies." }
ten: |
  You have a set of building bricks with two thousand different pieces. That is fun, but the shop next door sells only twenty kinds. If you want your friend to build the same castle, you have to describe it with those twenty.

  Nearly everything works: a window is a frame and a pane, a roof is many slanted pieces. Only sometimes the whole window is available in the shop as one piece. Then it would be silly to take it apart first.
try: "Take a recipe and replace every bought product by what it is made of: butter by cream, bread by flour. How long is the list now? Where would you stop?"
src: [pt-core-aten, pt-export, pt-export-ir, onnx-ops, stablehlo-spec, tosa]
---

```python
import torch

aten = [getattr(p, o) for n in dir(torch.ops.aten) if hasattr(p := getattr(torch.ops.aten, n), "overloads") for o in p.overloads()]
core = [o for o in aten if torch.Tag.core in o.tags]
print(len(aten), "variants in ATen,", len(core), "of them marked as core")
```
```text
2172 variants in ATen, 189 of them marked as core
```

<figure class="plate" data-fig="sets"><figcaption><b>How many words does each language have?</b> ATen and Core ATen counted in PyTorch 2.16, the others from their specifications in December 2026, rounded. A small vocabulary is easier to support and harder to read.</figcaption></figure>

## One floor down

```python
import torch, net

program = torch.export.export(net.load(), (torch.randn(2, 1, 8, 8),))
core = program.run_decompositions()
names = lambda p: [str(n.target).removeprefix("aten.") for n in p.graph.nodes if n.op == "call_function"]
print("before:", names(program))
print("after: ", names(core))
```
```text
before: ['conv2d.default', 'batch_norm.default', 'relu.default', 'adaptive_avg_pool2d.default', 'flatten.using_ints', 'linear.default']
after:  ['convolution.default', '_native_batch_norm_legit_no_training.default', '<built-in function getitem>', 'relu.default', '_adaptive_avg_pool2d.default', 'view.default', 'permute.default', 'addmm.default']
```

Every line has changed. `conv2d` became the general `convolution`, which also covers one and three dimensions. `flatten` became `view`. And `linear` became `permute` and `addmm`, a matrix product plus a bias. Nothing has been computed, only rewritten.

## A rule is a small function

```python
import torch

class Block(torch.nn.Module):
    def forward(self, x): return torch.nn.functional.gelu(x, approximate="tanh")

program = torch.export.export(Block(), (torch.randn(4),))

def gelu_from_parts(x, approximate="none"):
    inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))

table = {torch.ops.aten.gelu.default: gelu_from_parts}
lower = program.run_decompositions(table)
print([str(n.target).removeprefix("aten.") for n in lower.graph.nodes if n.op == "call_function"])
x = torch.randn(1000)
print("largest difference below 0.0001:", bool((Block()(x) - gelu_from_parts(x)).abs().max() < 1e-4))
```
```text
['mul.Tensor', 'mul.Tensor', 'mul.Tensor', 'add.Tensor', 'mul.Tensor', 'mul.Tensor', 'tanh.default', 'add.Tensor', 'mul.Tensor']
largest difference below 0.0001: True
```

The table maps an operator to a Python function. Export traces the function and puts the result in place of the node. This is how a new chip gets support for hundreds of operators with a few dozen kernels.

## How far down?

<div class="lab" data-lab="howfar"></div>

The default table goes all the way to core. For a backend with good large kernels that is too far, so you take entries out:

```python
import torch
import torch.nn.functional as F

class Attention(torch.nn.Module):
    def forward(self, q, k, v): return F.scaled_dot_product_attention(q, k, v, is_causal=True)

x = torch.randn(1, 4, 16, 32)
program = torch.export.export(Attention(), (x, x, x))
everything = torch.export.default_decompositions()
print("all the way down:", sum(n.op == "call_function" for n in program.run_decompositions(everything).graph.nodes), "nodes")
keep = torch.export.default_decompositions()
for op in list(keep.keys()):
    if "scaled_dot_product" in str(op): del keep[op]
print("attention kept: ", [str(n.target) for n in program.run_decompositions(keep).graph.nodes if n.op == "call_function"])
```
```text
all the way down: 37 nodes
attention kept:  ['aten.scaled_dot_product_attention.default']
```

## When an operator is missing

<figure class="plate" data-fig="missing"><figcaption><b>Four ways round a missing operator</b>, from cheap to expensive.</figcaption></figure>

The third way hides a trap. One unsupported operator in the middle cuts the graph in two. The data travels from the accelerator to the processor and back, and those two copies often cost more than the operator itself. Look at the number of **partitions** a backend reports, not only at the share of supported operators.

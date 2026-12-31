---
title: Rewriting the graph
dek: Once a model is a graph, programs can improve it. A pass looks for a pattern and replaces it by something cheaper that gives the same result.
sum:
  - "Four passes do most of the work: **constant folding**, **dead code elimination**, **common subexpressions**, and **fusion**."
  - "Folding batch normalization into the convolution before it removes a whole layer for free. The ONNX exporter does it without being asked."
  - "A pass is a loop over nodes: find, replace, erase, check. Yours fits into twenty lines."
  - "Every pass needs a test with random inputs. Graphs that are nearly equivalent are the expensive kind of bug."
near:
  - { u: "model-optimization/18_graph_optimization", t: "Model Optimization: Graph optimization", w: "The catalogue of passes and what each brings." }
  - { u: "model-optimization/16_compact_architectures", t: "Model Optimization: Reparameterization", w: "Folding whole branches of a net into one." }
  - { u: "code/", t: "Code", w: "Graph algorithms, the tools of the trade." }
quiz:
  - { q: "Why may batch normalization be folded for inference but not for training?", a: "In inference its mean and variance are constants, so it is a fixed scaling and shift that the convolution can absorb. In training they come from the current batch." }
  - { q: "A fusion makes the graph shorter by one node, yet the program is not faster. Why might that be?", a: "The removed operation was cheap, or the runtime already did the same internally, or the fused kernel is less well optimized than the two separate ones." }
  - { q: "Why does the order of passes matter?", a: "One pass creates chances for the next. Folding constants may reveal a dead branch, and removing it may put two operations next to each other that can then be fused." }
ten: |
  Your shopping list says: buy milk. Go home. Buy bread. Go home. Buy milk. You read it once and laugh. You make one trip, and buy the milk once.

  You did not change what will be in the fridge. You only looked at the whole list before you started. A graph optimizer reads the list of a model in this way, and it is never tired, not even with ten thousand lines.
try: "Write down everything you do between waking up and leaving the house. Which two steps could you combine? Which one has no effect at all? Which one do you do twice?"
src: [ort-graph-opt, fx-paper, pt-fx, bn-fold, relay-paper, onnx-spec]
---

<figure class="plate" data-fig="passes"><figcaption><b>Four rewrites.</b> On the left what the graph says, on the right what it could say. The result is the same for every input.</figcaption></figure>

## See it happen

ONNX Runtime will save the graph after its own optimizations, so we can read what it did to the digit net.

```python
import torch, net, onnx, onnxruntime as ort

m = net.load()
torch.onnx.export(m, (torch.randn(2, 1, 8, 8),), dynamic_shapes={"x": {0: "batch"}}, verbose=False).save("digits.onnx")
print("PyTorch layers:       conv, batch norm, relu, pool, flatten, linear")
print("in the ONNX file:    ", [n.op_type for n in onnx.load("digits.onnx").graph.node])
o = ort.SessionOptions(); o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
o.optimized_model_filepath = "better.onnx"; ort.InferenceSession("digits.onnx", o)
print("after ONNX Runtime:  ", [n.op_type for n in onnx.load("better.onnx").graph.node])
```
```text
PyTorch layers:       conv, batch norm, relu, pool, flatten, linear
in the ONNX file:     ['Conv', 'Relu', 'AveragePool', 'Reshape', 'Gemm']
after ONNX Runtime:   ['FusedConv', 'AveragePool', 'Reshape', 'Gemm']
```

The batch normalization had disappeared before ONNX Runtime saw the model: the exporter folded it into the convolution's weights. Then the runtime fused the convolution with the ReLU. Six layers, four kernels.

## How folding works

In inference, batch normalization is one line with fixed numbers:

<div class="eq">y = γ · (x − μ) / √(σ² + ε) + β<small>μ and σ² are the stored mean and variance of the channel, γ and β are learned.</small></div>
That is a multiplication and an addition per channel, and a convolution can do both by itself:

```python
import torch, net

m = net.load(); c, b = m.conv, m.bn
scale = b.weight / torch.sqrt(b.running_var + b.eps)
folded = torch.nn.Conv2d(1, 16, 3, padding=1)
folded.weight.data = c.weight * scale[:, None, None, None]
folded.bias.data = b.bias - b.running_mean * scale

x = torch.randn(8, 1, 8, 8)
print("largest difference below 0.0001:", bool((folded(x) - b(c(x))).abs().max() < 1e-4))
print("range of the weights before", [round(v, 2) for v in (c.weight.min().item(), c.weight.max().item())], "after", [round(v, 2) for v in (folded.weight.min().item(), folded.weight.max().item())])
```
```text
largest difference below 0.0001: True
range of the weights before [-0.48, 0.6] after [-4.39, 7.33]
```

The second line is a warning to anyone who quantizes. Folding is exact, but it changes the range of the weights, and it differs from channel to channel. Fold first, then choose the scales, and choose them **per channel**.

<details class="walk" id="walk-constfold" data-walk="net/constfold"><summary>Constant folding, common subexpressions and dead code</summary></details>

<details class="walk" id="walk-bnfold" data-walk="net/bnfold"><summary>BatchNorm folding: the normalisation disappears into the weights</summary></details>

## A pass of your own

Suppose a chip has a fused kernel for `relu(x) * number`. This pass finds the pair and replaces it.

```python
import torch

class Tiny(torch.nn.Module):
    def forward(self, x): return torch.relu(x + 1) * 2 + torch.relu(x) * 3

def scaled_relu(x, k): return torch.clamp(x, min=0) * k        # stands for the chip's kernel

def fuse_scaled_relu(gm):
    aten = torch.ops.aten
    for mul in list(gm.graph.nodes):
        if mul.op != "call_function" or mul.target != aten.mul.Tensor: continue
        relu, k = mul.args
        if not (isinstance(relu, torch.fx.Node) and relu.target == aten.relu.default and isinstance(k, (int, float))): continue
        if len(relu.users) > 1: continue                         # someone else needs the plain relu
        with gm.graph.inserting_before(mul):
            new = gm.graph.call_function(scaled_relu, (relu.args[0], k))
        mul.replace_all_uses_with(new); gm.graph.erase_node(mul); gm.graph.erase_node(relu)
    gm.graph.lint(); gm.recompile(); return gm

m = torch.export.export(Tiny(), (torch.randn(5),)).module()
names = lambda g: [getattr(n.target, "__name__", str(n.target)) for n in g.graph.nodes if n.op == "call_function"]
print("before", names(m)); x = torch.randn(5); before = m(x)
fuse_scaled_relu(m)
print("after ", names(m)); print("same result:", torch.equal(before, m(x)))
```
```text
before ['add.Tensor', 'relu.default', 'mul.Tensor', 'relu.default', 'mul.Tensor', 'add.Tensor']
after  ['add.Tensor', 'scaled_relu', 'scaled_relu', 'add.Tensor']
same result: True
```

Look at the line with `users`. Without it, the pass would delete a ReLU whose result another branch still needs. Most bugs in passes are of this kind: the pattern was right, and its surroundings were not checked.

<div class="lab" data-lab="fold"></div>

---
title: When export fails
dek: Export refuses when the calculation depends on something it cannot see. There are six usual reasons. Each has a small rewrite, and the rewrite nearly always makes the model better.
sum:
  - "**A decision on data**: use `torch.where` or `torch.cond`."
  - "**A size that depends on data**, such as `nonzero`: pad to a maximum, or tell the exporter the bounds with `torch._check`."
  - "**Numbers pulled out with `.item()`**, NumPy calls and printing: keep everything in tensors."
  - "`torch.export.draft_export` goes on after errors and lists all of them at once. Start there with an unknown model."
near:
  - { u: "jax-essentials/07_control_flow", t: "JAX: Control flow", w: "The same rewrites, needed there from the first day." }
  - { u: "object-detection/", t: "Object Detection", w: "Non-maximum suppression, the classic operation with an unknown size." }
  - { u: "vectorization/08_control_flow", t: "Vectorization: When not everybody has to row", w: "Masks instead of branches." }
quiz:
  - { q: "`if x.shape[0] > 1:` exports without complaint. Why, and what is the catch?", a: "A shape is known while exporting, so Python can decide. The catch is that the decision is frozen: the graph contains only the branch for that shape, and a dynamic batch size will either raise an error or be limited to one side." }
  - { q: "Which is better in a graph, `torch.where` or `torch.cond`?", a: "`where` computes both sides and is supported everywhere. `cond` computes one, needs support in the backend, and pays off only when a branch is expensive." }
  - { q: "Your detector ends with NMS and the target chip does not know it. What do you do?", a: "Cut the model before NMS and run it on the processor afterwards, or use a detector that needs none, such as a DETR or an NMS-free YOLO." }
ten: |
  You are writing directions for a robot. "Turn right if somebody is standing at the corner" does not work, because the robot has to know the whole way before it starts.

  There are three ways out. Write down both ways and let it choose at the corner. Or let it walk both ways and throw one result away. Or say: the corner does not matter, always go straight. Each one works. "We will see" does not.
try: "Write directions from your bed to the kitchen for someone with a blindfold. Did you use the word 'if'? Try again without it."
src: [pt-export, pt-draft, pt-cond, pt-export-faq, pt-216]
---

## Six reasons

<figure class="plate" data-fig="six"><figcaption><b>What export cannot see, and what to write instead.</b></figcaption></figure>

### 1. A decision that depends on data

```python
import torch

class Gate(torch.nn.Module):
    def forward(self, x):
        return torch.cond(x.sum() > 0, lambda x: x * 2, lambda x: x - 1, (x,))

program = torch.export.export(Gate(), (torch.ones(3),))
print(program.graph_module.code.strip())
f = program.module(); print(f(torch.ones(3)).tolist(), f(torch.full((3,), -3.0)).tolist())
```
```text
def forward(self, x):
    sum_1 = torch.ops.aten.sum.default(x)
    gt = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
    true_graph_0 = self.true_graph_0
    false_graph_0 = self.false_graph_0
    cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (x,));  gt = true_graph_0 = false_graph_0 = x = None
    getitem = cond[0];  cond = None
    return (getitem,)
[2.0, 2.0, 2.0] [-4.0, -4.0, -4.0]
```

`torch.cond` puts both branches into the graph as small graphs of their own. If both sides are cheap, `torch.where(x.sum() > 0, x * 2, x - 1)` is simpler and works on every backend.

### 2. A size that depends on data

```python
import torch

class Keep(torch.nn.Module):
    def forward(self, scores):
        idx = torch.nonzero(scores > 0.5).squeeze(1)      # how many? nobody knows
        return scores[idx]

class KeepTop(torch.nn.Module):
    def forward(self, scores):
        top, idx = scores.topk(4)                         # always four
        return torch.where(top > 0.5, top, 0.0)           # and a zero where there were fewer

s = torch.tensor([0.9, 0.1, 0.7, 0.2, 0.3])
a = torch.export.export(Keep(), (s,)); b = torch.export.export(KeepTop(), (s,))
size = lambda p: p.graph.output_node().args[0][0].meta["val"].shape
print("result of Keep:", size(a), "  result of KeepTop:", size(b))
print(b.module()(s))
```
```text
result of Keep: torch.Size([u0])   result of KeepTop: torch.Size([4])
tensor([0.9000, 0.7000, 0.0000, 0.0000])
```

The first version exports, with a symbol such as `u0` for the unknown size. Many backends then refuse it, because they plan memory in advance. The second version runs anywhere. This is why detectors for small chips return a fixed number of boxes.

### 3. A tensor that becomes a number

`.item()`, `int(x)`, `float(x)` and `.tolist()` leave the tensor world. If the number is only used in a formula, leave the call out. If it is used as a size, see above.

### 4. Another library in the middle

NumPy, OpenCV or SciPy inside `forward` cannot be recorded. Move the step into preprocessing, or write it with torch operations.

### 5. State outside the tensors

Counters in Python attributes, caches in dictionaries, `random.random()`. Use registered buffers for state and pass random numbers in.

### 6. An operation the target does not know

Export succeeds and a later step fails. [Chapter 6](./06_decompositions.md) is about this.

<div class="lab" data-lab="fixit"></div>

## All problems at once

With an unfamiliar model, going from error to error is slow. **Draft export** notes each problem, assumes something reasonable and goes on.

```python
import torch

class Messy(torch.nn.Module):
    def forward(self, x):
        n = int(x.abs().max().item())
        if n > 2: x = x / n
        return x[: n + 1]

program = torch.export.draft_export(Messy(), (torch.tensor([1.0, -3.0, 2.0, 0.5, 0.1]),))
report = program._report
print("ready for export:", report.successful())
for f in report.failures: print("-", f.failure_type.name)
```
```text
ready for export: False
- DATA_DEPENDENT_ERROR
```

The result runs for inputs like the example. It is a working list, not something to ship.

## Cut, do not fight

Often the difficult part is at the edge: decoding a JPEG, tokenizing, non-maximum suppression, beam search. Export the middle, which is where the arithmetic is, and write the edges in the language of the application. The cut should run where few tensors with fixed shapes pass.

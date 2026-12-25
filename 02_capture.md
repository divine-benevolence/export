---
title: Capturing a graph
dek: The first step down is the hardest. Something has to watch a Python program and write down the calculation. PyTorch has had four such watchers, and since version 2.16 one of them is gone.
sum:
  - "**`torch.export.export`** is the way in. It runs the model with stand-in tensors and returns an `ExportedProgram` that contains only tensor operations."
  - "**TorchScript is gone.** PyTorch 2.16, in December 2026, removed `torch.jit.trace`, `script`, `load`, `save` and `freeze`. Old files need PyTorch 2.15 or C++."
  - "Tracing records one path. If the code takes another path for other inputs, an old-style trace was silently wrong. `torch.export` raises an error instead."
  - "`torch.compile` captures too, but only for itself. It may leave parts in Python, and there is no file."
near:
  - { u: "pytorch-essentials/15_torch_compile", t: "PyTorch: torch.compile", w: "The same capture used without leaving Python." }
  - { u: "jax-essentials/02_tracing", t: "JAX: Tracing", w: "The same idea in a framework that was built around it." }
  - { u: "programming/", t: "Programming", w: "What bytecode is, and why it can be read." }
quiz:
  - { q: "What is the difference between `torch.compile` and `torch.export`?", a: "`torch.compile` speeds up a function inside Python. If it cannot capture a piece, it falls back to Python there. `torch.export` must capture everything, or it fails, because there will be no Python to fall back to." }
  - { q: "You find an old service that starts with `torch.jit.load('model.pt')`. What are the options on PyTorch 2.16?", a: "Load the file from C++ with `torch::jit::load`, stay on PyTorch 2.15 for this service, or, best, go back to the source model and export it with `torch.export`." }
  - { q: "Why does export use fake tensors?", a: "It only needs shapes and types. With fake tensors, a model that does not fit into memory can still be exported." }
ten: |
  You want to know the way to school that your friend walks. You could follow her once and note every turn. That works, if she always walks the same way. But perhaps she turns left only when it rains, and today the sun was shining.

  A good notebook does not just write down the turn. It also asks: did you turn because of the weather? If yes, stop, we have to write down both ways.
try: "Follow someone in your home for five minutes and note what they do. Then ask why they did each thing. Which steps would have been different on another day?"
src: [pt-export, pt-216, pt-jit-removed, pep523, dynamo-paper, fx-paper]
---

```python
import torch, net

m = net.load()
program = torch.export.export(m, (torch.randn(2, 1, 8, 8),))
print(type(program).__name__)
for node in program.graph.nodes:
    if node.op == "call_function":
        print(f"{str(node.target):40} {tuple(node.meta['val'].shape)}")
```
```text
ExportedProgram
aten.conv2d.default                      (2, 16, 8, 8)
aten.batch_norm.default                  (2, 16, 8, 8)
aten.relu.default                        (2, 16, 8, 8)
aten.adaptive_avg_pool2d.default         (2, 16, 4, 4)
aten.flatten.using_ints                  (2, 256)
aten.linear.default                      (2, 10)
```

Six operations. The classes, the `forward` methods and the attribute lookups have gone. What is left is what the model does to a tensor.

## How the watcher works

<figure class="plate" data-fig="watch"><figcaption><b>Fake tensors walk through the real code.</b> They know shape, type and device, and hold no data. Every operation they meet is recorded.</figcaption></figure>

Export calls your `forward` with **fake tensors**. When one of them reaches an operation such as `conv2d`, PyTorch works out the shape of the result, writes a line into the graph, and hands back another fake tensor. Python itself, with its loops, `if`s and helper functions, runs normally and leaves no trace. A loop over twelve layers becomes twelve copies.

There is a second way, `strict=True`. It reads the bytecode of your functions with **Dynamo**, the front end of `torch.compile`, instead of running them. It notices more unsafe things and accepts less code. The default since PyTorch 2.7 is the first way.

## The one that was silently wrong

For years the usual tool was `torch.jit.trace`. It recorded one run with real numbers. This is what went wrong with it, shown with a few lines of our own, since the function no longer exists:

```python
import torch

def model(x):
    if x.sum() > 0:                 # a decision that depends on the data
        return x * 2
    return x - 1

recorded = []                       # an old-style trace: note what happened, once
class Recorder(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        out = op(*args, **(kwargs or {})); recorded.append(op.name()); return out
with Recorder():
    model(torch.ones(3))
print("recorded:", recorded)
x = torch.full((3,), -3.0)
print("right answer for -3:", model(x).tolist(), "  the recording would give:", (x * 2).tolist())

try:
    torch.export.export(type("M", (torch.nn.Module,), {"forward": lambda self, x: model(x)})(), (torch.ones(3),))
except Exception as e:
    print("torch.export:", type(e).__name__)
```
```text
recorded: ['aten::ones', 'aten::sum', 'aten::gt.Scalar', 'aten::_local_scalar_dense', 'aten::mul.Tensor']
right answer for -3: [-4.0, -4.0, -4.0]   the recording would give: [-6.0, -6.0, -6.0]
torch.export: GuardOnDataDependentSymNode
```

The recording contains `sum` and `gt`, but nothing says that the multiplication was only one of two possibilities. `torch.export` sees that Python wants a definite answer from a tensor without data, and refuses. An error in time is worth more than a graph that is right for most inputs.

## Where the others went

| Tool | What it did | Today |
| --- | --- | --- |
| `torch.jit.trace` | Recorded one run | Removed in 2.16 |
| `torch.jit.script` | Compiled a subset of Python | Removed in 2.16 |
| `torch.fx.symbolic_trace` | Recorded with symbols, no shapes | Still there, for tools that rewrite models |
| `torch.compile` | Captures pieces, keeps Python around them | For speed inside Python |
| `torch.export` | Captures everything or fails | The way out |

```python
import torch

for name in ("trace", "script", "load", "save", "freeze", "is_scripting"):
    print(f"torch.jit.{name:13}", "exists" if hasattr(torch.jit, name) else "removed")
```
```text
torch.jit.trace         removed
torch.jit.script        removed
torch.jit.load          removed
torch.jit.save          removed
torch.jit.freeze        removed
torch.jit.is_scripting  exists
```

The C++ side still reads old archives through `torch::jit::load`, so shipped applications go on working. From Python, only version 2.15 and older can open them.

<div class="lab" data-lab="paths"></div>
